import type { VolumeMetadata, VoxelDataType, VoxelTypedArray } from '../types.js';
import { VolumeData } from '../data/VolumeData.js';
import { StreamingVolumeData } from '../data/StreamingVolumeData.js';
import type { LoadProgress } from './VolumeLoader.js';
import { needsByteSwap, swapBytesInPlace } from '../data/byteOrder.js';
import { parseMetadataFile } from './rawMetadata.js';
import { allocateExtremes } from '../data/extremes.js';
import FillWorker from '../data/fillWorker.ts?worker';
import type { FillChunkRequest, FillResponse, FillSliceRequest } from '../data/fillWorker.js';

/** Preview slices read before the sequential fill, so XZ/YZ show a coarse image early. */
const PREVIEW_SLICE_TARGET = 48;
/** Fill chunk: small enough for frequent progress, large enough for fast reads. */
const FILL_CHUNK_BYTES = 32 * 1024 * 1024;
/**
 * File reads in flight at once. Chrome delivers a single Blob read at roughly
 * 250 MB/s however fast the disk is; four at a time measured 3-4x that.
 */
const READ_CONCURRENCY = 4;
/** The 3D view uses a 4x-downsampled copy of large volumes (same as createDownsampledVolume(4)). */
const LOW_RES_SCALE = 4;

/**
 * Load a RAW volume progressively, optimizing time to first image:
 *   1. Read just the center XY slice and return a VolumeData immediately
 *      (min/max estimated from that slice), so the viewer can draw.
 *   2. In the background, read ~48 evenly spaced preview slices so XZ/YZ
 *      show a coarse image and the 3D view gets an early preview volume, then
 *      read the whole file from z=0 upward into the same buffer, several
 *      chunks at a time.
 *   3. A worker scans each chunk as it lands, producing min/max and the 4x
 *      low-res 3D volume, so neither needs a pass over the data afterwards.
 *   4. volume.whenLoaded() resolves with the exact range once everything is in.
 *
 * Throws (before returning) if the buffer can't be allocated, so the caller
 * can fall back to streaming. `signal` aborts the background fill.
 */
export async function loadRawProgressive(
    rawFile: File,
    metadataSource: File | VolumeMetadata,
    onProgress?: LoadProgress,
    signal?: AbortSignal,
): Promise<VolumeData> {
    onProgress?.('Reading metadata...');
    const metadata = await resolveMetadata(metadataSource);
    const [nx, ny, nz] = metadata.dimensions;
    const dataType = metadata.dataType;
    const bpe = bytesForType(dataType);
    const sliceBytes = nx * ny * bpe;
    const totalBytes = sliceBytes * nz;
    if (totalBytes > MAX_ARRAY_BUFFER_BYTES) {
        throw new Error(
            `Volume is too large for in-memory loading (${(totalBytes / (1024 ** 3)).toFixed(2)} GB). ` +
            `Browser ArrayBuffer limit is 2 GB. Use streaming mode for files this large.`,
        );
    }
    if (rawFile.size < totalBytes) {
        throw new Error(
            `RAW file is smaller than its metadata describes: expected ${totalBytes} bytes `
            + `(${nx}x${ny}x${nz} ${dataType}), got ${rawFile.size}.`,
        );
    }

    const buffer = new ArrayBuffer(totalBytes);
    const bytes = new Uint8Array(buffer);
    const swap = needsByteSwap(metadata);
    const readInto = async (start: number, end: number): Promise<ArrayBuffer> => {
        signal?.throwIfAborted();
        const chunk = await rawFile.slice(start, end).arrayBuffer();
        signal?.throwIfAborted();
        if (swap) swapBytesInPlace(chunk, bpe);
        bytes.set(new Uint8Array(chunk), start);
        return chunk;
    };

    onProgress?.('Reading volume data...');
    const centerZ = Math.floor(nz / 2);
    const centerChunk = await readInto(centerZ * sliceBytes, (centerZ + 1) * sliceBytes);
    const estimate = metadata.min !== undefined && metadata.max !== undefined
        ? { min: metadata.min, max: metadata.max }
        : rangeOf(bufferToTypedArray(centerChunk, dataType, nx * ny));

    const volume = VolumeData.createFilling(
        bufferToTypedArray(buffer, dataType, nx * ny * nz),
        metadata,
        centerZ,
        estimate,
    );
    void fillVolume(volume, readInto, {
        nx, ny, nz, sliceBytes, dataType,
        exactRange: metadata.min !== undefined && metadata.max !== undefined ? estimate : null,
    });
    return volume;
}

async function fillVolume(
    volume: VolumeData,
    readInto: (start: number, end: number) => Promise<ArrayBuffer>,
    layout: {
        nx: number;
        ny: number;
        nz: number;
        sliceBytes: number;
        dataType: VoxelDataType;
        exactRange: { min: number; max: number } | null;
    },
): Promise<void> {
    const { nx, ny, nz, sliceBytes, dataType } = layout;
    const [sx, sy, sz] = volume.spacing;
    const dnx = Math.ceil(nx / LOW_RES_SCALE);
    const dny = Math.ceil(ny / LOW_RES_SCALE);
    const planeVoxels = dnx * dny;

    const worker = new FillWorker();
    const pending = new Map<number, (res: FillResponse) => void>();
    worker.onmessage = (e: MessageEvent<FillResponse>) => {
        pending.get(e.data.id)?.(e.data);
        pending.delete(e.data.id);
    };
    let nextId = 0;
    const send = (req: Omit<FillSliceRequest, 'id'> | Omit<FillChunkRequest, 'id'>): Promise<FillResponse> =>
        new Promise((resolve) => {
            const id = nextId++;
            pending.set(id, resolve);
            worker.postMessage({ ...req, id }, [req.buffer]);
        });

    // Run `lane` READ_CONCURRENCY times in parallel; the first failure stops the others.
    let failed = false;
    const runLanes = async (lane: () => Promise<void>): Promise<void> => {
        await Promise.all(Array.from({ length: READ_CONCURRENCY }, async () => {
            try {
                await lane();
            } catch (err) {
                failed = true;
                throw err;
            }
        }));
    };

    try {
        // Preview slices: coarse XZ/YZ now, and a coarse 3D volume as soon as the
        // worker has downsampled them. Don't wait for it; start the fill right away.
        const step = Math.ceil(nz / PREVIEW_SLICE_TARGET);
        if (step > 1) {
            const previewZ: number[] = [];
            for (let z = 0; z < nz; z += step) previewZ.push(z);
            const previewPlanes = new Array<Promise<FillResponse>>(previewZ.length);
            let nextPreview = 0;
            await runLanes(async () => {
                while (nextPreview < previewZ.length && !failed) {
                    const i = nextPreview++;
                    const slice = await readInto(previewZ[i] * sliceBytes, (previewZ[i] + 1) * sliceBytes);
                    previewPlanes[i] = send({ type: 'slice', buffer: slice, dataType, nx, ny });
                }
            });
            volume.markPreviewReady(step);
            volume.advanceFill(0, 0);
            void Promise.all(previewPlanes).then((planes) => {
                if (volume.isLoadComplete) return;
                const data = new Float32Array(planeVoxels * planes.length);
                planes.forEach((plane, i) => data.set(plane.lowRes, i * planeVoxels));
                volume.setPreview3D(new VolumeData(data, {
                    dimensions: [dnx, dny, planes.length],
                    dataType: 'float32',
                    // Same physical extent as the full volume: thicker z spacing per preview plane.
                    spacing: [sx * LOW_RES_SCALE, sy * LOW_RES_SCALE, (sz * nz) / planes.length],
                    min: volume.min,
                    max: volume.max,
                }));
            });
        }

        // Fill in runs of whole 4-slice groups, so each worker result is a
        // contiguous block of the low-res volume. Chunks are claimed in z order
        // by READ_CONCURRENCY lanes; each lane waits for its chunk's scan before
        // reading the next, so at most that many chunks are ever held outside
        // the volume buffer.
        const chunkSlices = Math.max(LOW_RES_SCALE,
            Math.floor(FILL_CHUNK_BYTES / sliceBytes / LOW_RES_SCALE) * LOW_RES_SCALE);
        const chunkCount = Math.ceil(nz / chunkSlices);
        const lowRes = new Float32Array(planeVoxels * Math.ceil(nz / LOW_RES_SCALE));
        const extremes = allocateExtremes(dataType, lowRes.length);
        let min = Infinity;
        let max = -Infinity;
        const chunkRead = new Uint8Array(chunkCount);
        let nextChunk = 0;
        let chunksRead = 0;
        let contiguous = 0; // chunks [0, contiguous) are in the buffer
        await runLanes(async () => {
            while (nextChunk < chunkCount && !failed) {
                const c = nextChunk++;
                const z0 = c * chunkSlices;
                const z1 = Math.min(nz, z0 + chunkSlices);
                const chunk = await readInto(z0 * sliceBytes, z1 * sliceBytes);
                const scan = send({ type: 'chunk', buffer: chunk, dataType, nx, ny, slices: z1 - z0 });
                chunkRead[c] = 1;
                chunksRead++;
                while (contiguous < chunkCount && chunkRead[contiguous]) contiguous++;
                volume.advanceFill(Math.min(nz, contiguous * chunkSlices), chunksRead / chunkCount);
                const res = await scan;
                const offset = (z0 / LOW_RES_SCALE) * planeVoxels;
                lowRes.set(res.lowRes, offset);
                extremes.min.set(res.extremes.min, offset);
                extremes.max.set(res.extremes.max, offset);
                if (res.min < min) min = res.min;
                if (res.max > max) max = res.max;
            }
        });

        const range = layout.exactRange ?? { min, max };
        volume.setPrebuiltLowRes(new VolumeData(lowRes, {
            ...volume.metadata,
            dimensions: [dnx, dny, Math.ceil(nz / LOW_RES_SCALE)],
            dataType: 'float32',
            spacing: [sx * LOW_RES_SCALE, sy * LOW_RES_SCALE, sz * LOW_RES_SCALE],
            min: range.min,
            max: range.max,
        }, extremes));
        volume.completeFill(range);
    } catch (err) {
        volume.failFill(err);
    } finally {
        worker.terminate();
    }
}

function rangeOf(values: VoxelTypedArray): { min: number; max: number } {
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < values.length; i++) {
        const v = values[i];
        if (v < min) min = v;
        if (v > max) max = v;
    }
    return { min, max };
}

/**
 * Open a RAW file in streaming mode (too large to hold in memory). Only the
 * center slice and a sparse preview are read before this resolves; see
 * StreamingVolumeData.open().
 */
export async function loadRawStreaming(
    rawFile: File,
    metadataSource: File | VolumeMetadata,
    onProgress?: LoadProgress,
): Promise<StreamingVolumeData> {
    onProgress?.('Reading metadata...');
    const metadata = await resolveMetadata(metadataSource);
    return StreamingVolumeData.open(rawFile, metadata, onProgress);
}

function bytesForType(dt: VoxelDataType): number {
    switch (dt) {
        case 'uint8': return 1;
        case 'uint16': return 2;
        case 'float32': return 4;
    }
}

/** Create a typed array view over an ArrayBuffer for the given data type */
function bufferToTypedArray(buf: ArrayBuffer, dt: VoxelDataType, count: number): VoxelTypedArray {
    switch (dt) {
        case 'uint8': return new Uint8Array(buf, 0, count);
        case 'uint16': return new Uint16Array(buf, 0, count);
        case 'float32': return new Float32Array(buf, 0, count);
    }
}

/** Metadata comes from a sidecar file, or ready-made from a container header (VXL). */
async function resolveMetadata(source: File | VolumeMetadata): Promise<VolumeMetadata> {
    return source instanceof File ? parseMetadataFile(source) : source;
}

// ---- Binary loading ----

/** Browser ArrayBuffer limit — 2 GiB minus 1 byte. */
const MAX_ARRAY_BUFFER_BYTES = 2 * 1024 * 1024 * 1024 - 1;
