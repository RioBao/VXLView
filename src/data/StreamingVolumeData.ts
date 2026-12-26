import type { VolumeMetadata, VoxelDataType, VoxelTypedArray, SliceData, ViewAxis } from '../types.js';
import { VolumeData } from './VolumeData.js';
import { upscaleLowResSlice } from './upscaleLowRes.js';
import { needsByteSwap, swapBytesInPlace } from './byteOrder.js';
import { addSliceExtremes, allocateExtremes, createExtremes, type Extremes } from './extremes.js';
import FillWorker from './fillWorker.ts?worker';
import type { CacheRequest, CacheResponse, FillChunkRequest, FillResponse, FillSliceRequest } from './fillWorker.js';
import { CACHE_BRICK, type CacheMeta } from './brickCacheFormat.js';
import { planBrickCache, type CachePlan } from './VolumeCache.js';

/** Memory for cached full-res XY slices (a slice count would be 1.6 GB for 2048² float32). */
const XY_CACHE_BUDGET_BYTES = 256 * 1024 * 1024;
const PREFETCH_RADIUS = 10;
const MAX_CONCURRENT_PREFETCH = 4;
/**
 * File reads in flight at once. Chrome delivers a single Blob read at roughly
 * 250 MB/s however fast the disk is; four at a time measured 3-4x that.
 */
const READ_CONCURRENCY = 4;
/** A read is only split when each part is at least this big. */
const PARALLEL_READ_MIN_PART_BYTES = 8 * 1024 * 1024;
/**
 * Chunks handed to the worker but not yet processed. The reader waits when
 * more than this is queued, so a worker slower than the disk (it also writes
 * the brick cache) can't pile up gigabytes of buffers.
 */
const SCAN_BACKLOG_LIMIT_BYTES = 256 * 1024 * 1024;
/** How long the load waits for the brick cache files to be created before going on without the cache. */
const CACHE_BEGIN_TIMEOUT_MS = 5000;
/** Evenly spaced XY slices read right after opening for the coarse XZ/YZ/3D preview. */
const PREVIEW_SLICE_TARGET = 48;
/** Background reader chunk: whole 32-slice groups (one brick-cache layer), about this many bytes. */
const READ_CHUNK_BYTES = 64 * 1024 * 1024;
/** Memory for full-res XZ/YZ planes per axis (the current band plus recently viewed). */
const CROSS_PLANE_BUDGET_BYTES = 96 * 1024 * 1024;
/** The 3D view and slice fallbacks use a 4x-downsampled copy. */
const LOW_RES_SCALE = 4;
/**
 * Repaint/progress rate while the reader runs. File reads cost CPU (data is
 * copied between browser processes), and repainting three views after every
 * chunk measurably slowed the reads; twice a second still looks progressive.
 */
const REPAINT_INTERVAL_MS = 500;

/** Bytes per element for a given voxel data type */
function bytesForType(dt: VoxelDataType): number {
    switch (dt) {
        case 'uint8': return 1;
        case 'uint16': return 2;
        case 'float32': return 4;
    }
}

/** Create a typed array view over an ArrayBuffer at a byte offset (zero-copy) */
function typedArrayView(buf: ArrayBuffer, dt: VoxelDataType, byteOffset: number, length: number): VoxelTypedArray {
    switch (dt) {
        case 'uint8': return new Uint8Array(buf, byteOffset, length);
        case 'uint16': return new Uint16Array(buf, byteOffset, length);
        case 'float32': return new Float32Array(buf, byteOffset, length);
    }
}

/** Create a typed array view over an entire ArrayBuffer */
function bufferToTypedArray(buf: ArrayBuffer, dt: VoxelDataType, count: number): VoxelTypedArray {
    return typedArrayView(buf, dt, 0, count);
}

/** The low-res volume as stored with the brick cache: averages, then block minima, then block maxima. */
function packLowRes(average: Float32Array, { min, max }: Extremes): ArrayBuffer {
    const out = new Uint8Array(average.byteLength + min.byteLength + max.byteLength);
    let offset = 0;
    for (const part of [average, min, max]) {
        out.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), offset);
        offset += part.byteLength;
    }
    return out.buffer;
}

function unpackLowRes(buffer: ArrayBuffer, dataType: VoxelDataType): { average: Float32Array; extremes: Extremes } {
    const bpe = bytesForType(dataType);
    const voxels = buffer.byteLength / (4 + 2 * bpe);
    return {
        average: new Float32Array(buffer, 0, voxels),
        extremes: {
            min: typedArrayView(buffer, dataType, voxels * 4, voxels),
            max: typedArrayView(buffer, dataType, voxels * (4 + bpe), voxels),
        },
    };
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

function allocTyped(dt: VoxelDataType, length: number): VoxelTypedArray {
    switch (dt) {
        case 'uint8': return new Uint8Array(length);
        case 'uint16': return new Uint16Array(length);
        case 'float32': return new Float32Array(length);
    }
}

/**
 * A full-resolution XZ or YZ plane assembled by the background reader. A RAW
 * file stores whole XY slices one after another, so a plane needs one row (XZ)
 * or column (YZ) from every z: it fills in as the reader passes each slice.
 */
interface CrossPlane {
    data: VoxelTypedArray; // width * nz, native dtype
    filled: Uint8Array;    // per z: 1 once that row/column is in
    missing: number;       // z rows still to fill
    lastUsed: number;
}

type WithoutId<T> = T extends unknown ? Omit<T, 'id'> : never;

/**
 * Small client for a fill worker (see fillWorker.ts). A streaming volume runs
 * two: one scans chunks (downsampling, min/max) during the first pass, the
 * other owns the brick cache.
 */
class FillWorkerClient {
    private readonly worker = new FillWorker();
    private readonly pending = new Map<number, (res: unknown) => void>();
    private nextId = 0;

    constructor() {
        this.worker.onmessage = (e: MessageEvent<{ id: number }>) => {
            this.pending.get(e.data.id)?.(e.data);
            this.pending.delete(e.data.id);
        };
    }

    send(req: Omit<FillSliceRequest, 'id'> | Omit<FillChunkRequest, 'id'>): Promise<FillResponse> {
        return new Promise((resolve) => {
            const id = this.nextId++;
            this.pending.set(id, resolve as (res: unknown) => void);
            this.worker.postMessage({ ...req, id }, Array.isArray(req.buffer) ? req.buffer : [req.buffer]);
        });
    }

    cache(req: WithoutId<CacheRequest>, transfer: Transferable[] = []): Promise<CacheResponse> {
        return new Promise((resolve) => {
            const id = this.nextId++;
            this.pending.set(id, resolve as (res: unknown) => void);
            this.worker.postMessage({ ...req, id }, transfer);
        });
    }

    terminate(): void {
        this.worker.terminate();
        this.pending.clear();
    }
}

/**
 * Streaming volume for RAW files too large to hold in memory. Keeps a File
 * reference and reads on demand:
 *
 * - XY slices are contiguous in the file: one read each, LRU-cached, with
 *   prefetch of neighbours.
 * - XZ/YZ planes need data from every z. A single background reader walks the
 *   file sequentially (wrapping around when needed) and fills all requested
 *   planes at once: the displayed XZ and YZ positions plus a band of
 *   neighbours, so nearby scrolling is instant. Each plane fills progressively
 *   and missing rows show the low-res fallback.
 * - Opening is fast (see open()): only the center slice is read before the
 *   volume is shown. ~48 preview slices follow for a coarse XZ/YZ/3D image;
 *   the reader's first full pass then builds the exact 4x low-res volume
 *   (3D + fallbacks) and value range.
 * - Brick cache (VolumeCache.ts): the first pass also writes a 32³-bricked copy
 *   to local browser storage when enabled and space allows. Once complete, XZ/YZ
 *   planes load from bricks (~1/32 of the file per brick row instead of a full
 *   pass), and reopening the same file reuses the copy without any pass.
 */
export class StreamingVolumeData {
    readonly isStreaming = true;
    readonly dimensions: [number, number, number];
    readonly dataType: VoxelDataType;
    readonly spacing: [number, number, number];
    readonly metadata: VolumeMetadata;
    /** Value range. From metadata when present; else estimated, then exact after the first pass. */
    min: number;
    max: number;

    /**
     * Changes whenever the content any slice would return may have changed.
     * The renderer re-extracts and re-uploads a slice only when this (or the
     * slice index) differs from what it last drew.
     */
    dataGeneration = 0;

    /** Callback fired when an async slice is ready — ViewerApp should re-render */
    onSliceReady: ((axis: ViewAxis, index: number) => void) | null = null;
    /** Progress of the first full pass (fraction 0..1). */
    onFillProgress: ((fraction: number) => void) | null = null;
    /** Coarse 3D volume from the preview slices, shown until the exact low-res is built. */
    preview3D: VolumeData | null = null;
    onPreview3D: ((preview: VolumeData) => void) | null = null;
    /** Fired once the preview slices are in: low-res fallbacks change from blank to coarse. */
    onPreviewReady: (() => void) | null = null;

    private file: File | null;
    private lowRes: VolumeData | null;
    private bpe: number; // bytes per element
    /** RAW file is big-endian: every read buffer is swapped before use. */
    readonly byteSwap: boolean;
    private sliceBytes: number; // bytes per XY slice in file

    // XY slice LRU cache (Map insertion order for LRU), sized by bytes
    private xyCache = new Map<number, SliceData>();
    private readonly xyCacheCapacity: number;
    // Serialized I/O queue for XY reads only
    private xyQueue: Promise<void> = Promise.resolve();
    // Prefetch tracking — limits concurrent reads
    private prefetchInProgress = new Set<number>();

    // ---- Background reader ----
    private readonly planes: Record<'xz' | 'yz', Map<number, CrossPlane>> = { xz: new Map(), yz: new Map() };
    /** Last index each cross axis asked for; drives band placement and repaint callbacks. */
    private readonly requestedIndex: Record<'xz' | 'yz', number> = { xz: -1, yz: -1 };
    private readonly chunkSlices: number;
    private cursorZ = 0;
    private lastProgressAt = 0;
    private readonly lastRepaintAt: Record<'xz' | 'yz', number> = { xz: 0, yz: 0 };
    private readerRunning = false;
    private useCounter = 0;
    /** True until the preview slices are in: there is no low-res data to fall back on yet. */
    private previewPending = false;
    /** Bytes handed to the worker during the first pass and not yet processed. */
    private scanBacklogBytes = 0;
    private scanBacklogWaiter: (() => void) | null = null;
    /** First full pass state; null once the exact low-res volume is built. */
    private firstPass: {
        /** Two scan alternate chunks: one can't keep up with a fast disk. */
        workers: FillWorkerClient[];
        scans: Promise<void>[];
        lowRes: Float32Array;
        extremes: Extremes;
        min: number;
        max: number;
    } | null = null;
    /** Kept alive after the first pass while a brick cache is open for reading. */
    private worker: FillWorkerClient | null = null;
    /** 'building' while the first pass writes the copy; 'ready' once planes can come from it. */
    private cacheState: 'off' | 'building' | 'ready' = 'off';
    private cacheMeta: Omit<CacheMeta, 'lowResDims' | 'min' | 'max' | 'complete' | 'lastUsed'> | null = null;
    /** One cache read per axis at a time, so a burst of scrolling doesn't queue stale reads. */
    private readonly cacheReadBusy: Record<'xz' | 'yz', boolean> = { xz: false, yz: false };
    private readonly loaded: Promise<void>;
    private resolveLoaded: () => void = () => {};
    private rejectLoaded: (err: unknown) => void = () => {};

    private disposed = false;

    /**
     * Open a RAW file for streaming. Reads only the center XY slice before
     * returning, so the first image is on screen after one slice read; the
     * preview slices and the background reader follow (see buildPreview()).
     */
    static async open(
        file: File,
        metadata: VolumeMetadata,
        onProgress?: (stage: string, pct?: number) => void,
    ): Promise<StreamingVolumeData> {
        const [nx, ny, nz] = metadata.dimensions;
        const bpe = bytesForType(metadata.dataType);
        const sliceBytes = nx * ny * bpe;
        if (file.size < sliceBytes * nz) {
            throw new Error(
                `RAW file is smaller than its metadata describes: expected ${sliceBytes * nz} bytes `
                + `(${nx}x${ny}x${nz} ${metadata.dataType}), got ${file.size}.`,
            );
        }
        const swap = needsByteSwap(metadata);
        const centerZ = Math.floor(nz / 2);
        onProgress?.('Reading volume data...');
        // Started first: it overlaps the brick-cache lookup below.
        const centerRead = file.slice(centerZ * sliceBytes, (centerZ + 1) * sliceBytes).arrayBuffer().then((buf) => {
            if (swap) swapBytesInPlace(buf, bpe);
            return buf;
        });
        centerRead.catch(() => {}); // reported where it is awaited

        const worker = new FillWorkerClient();
        const plan = await planBrickCache(file, metadata);

        if (plan.mode === 'attach') {
            // A complete copy from an earlier session: no preview, no first pass.
            onProgress?.('Opening cached copy...');
            const attached = await worker.cache({ type: 'cache-attach', key: plan.key });
            if (attached.ok && attached.meta && attached.lowRes) {
                const meta = attached.meta;
                const [sx, sy, sz] = metadata.spacing;
                const range = metadata.min !== undefined && metadata.max !== undefined
                    ? { min: metadata.min, max: metadata.max }
                    : { min: meta.min, max: meta.max };
                const { average, extremes } = unpackLowRes(attached.lowRes, metadata.dataType);
                const lowRes = new VolumeData(average, {
                    ...metadata,
                    dimensions: meta.lowResDims,
                    dataType: 'float32',
                    spacing: [sx * LOW_RES_SCALE, sy * LOW_RES_SCALE, sz * LOW_RES_SCALE],
                    min: range.min,
                    max: range.max,
                }, extremes);
                const volume = new StreamingVolumeData(file, metadata, lowRes, range, worker, { attached: true });
                const center = await centerRead;
                volume.putXYCache(centerZ, { data: bufferToTypedArray(center, metadata.dataType, nx * ny), width: nx, height: ny });
                console.info(`Brick cache: reusing the copy of ${file.name}.`);
                return volume;
            }
            console.warn('Brick cache: could not open the cached copy; loading normally.', attached.ok ? '' : attached.error);
        }

        // Building runs in parallel with the preview reads; awaited before the first chunk.
        const begin = plan.mode === 'build'
            ? worker.cache({ type: 'cache-begin', key: plan.key, dims: metadata.dimensions, dataType: metadata.dataType })
            : null;
        if (plan.mode === 'off') console.info(`Brick cache off for ${file.name}: ${plan.reason}.`);

        const centerData = bufferToTypedArray(await centerRead, metadata.dataType, nx * ny);
        // Without a range in the metadata, the center slice gives the first
        // estimate (same as progressive in-memory loading); exact after the first pass.
        const range = metadata.min !== undefined && metadata.max !== undefined
            ? { min: metadata.min, max: metadata.max }
            : rangeOf(centerData);
        // Stands in for the low-res volume until the preview slices are read.
        const placeholder = new VolumeData(new Float32Array(1), {
            dimensions: [1, 1, 1],
            dataType: 'float32',
            spacing: metadata.spacing,
            min: range.min,
            max: range.max,
            histogram: metadata.histogram,
        });
        const volume = new StreamingVolumeData(file, metadata, placeholder, range, worker, { attached: false });
        volume.putXYCache(centerZ, { data: centerData, width: nx, height: ny });
        void volume.buildPreview(plan, begin);
        return volume;
    }

    /**
     * Read every step-th XY slice (several at a time), have the worker
     * downsample them 4x in x/y, and install the result as the coarse low-res
     * volume for XZ/YZ fallbacks and the early 3D view. Then start the reader.
     */
    private async buildPreview(plan: CachePlan, begin: Promise<CacheResponse> | null): Promise<void> {
        try {
            const file = this.file;
            const workers = this.firstPass?.workers;
            if (!file || !workers) return;
            const [nx, ny, nz] = this.dimensions;
            const step = Math.max(1, Math.ceil(nz / PREVIEW_SLICE_TARGET));
            const previewZ: number[] = [];
            for (let z = 0; z < nz; z += step) previewZ.push(z);
            const planes = new Array<FillResponse>(previewZ.length);
            let next = 0;
            await Promise.all(Array.from({ length: READ_CONCURRENCY }, async () => {
                while (next < previewZ.length && !this.disposed) {
                    const i = next++;
                    const z = previewZ[i];
                    const buffer = await this.readBytes(file, z * this.sliceBytes, (z + 1) * this.sliceBytes);
                    if (this.disposed) return;
                    planes[i] = await workers[i % workers.length].send({ type: 'slice', buffer, dataType: this.dataType, nx, ny });
                }
            }));
            if (this.disposed) return;

            const dnx = Math.ceil(nx / LOW_RES_SCALE);
            const dny = Math.ceil(ny / LOW_RES_SCALE);
            const previewData = new Float32Array(dnx * dny * planes.length);
            planes.forEach((plane, i) => previewData.set(plane.lowRes, i * dnx * dny));
            const [sx, sy, sz] = this.spacing;
            const preview = new VolumeData(previewData, {
                dimensions: [dnx, dny, planes.length],
                dataType: 'float32',
                // Same physical extent as the full volume: thicker z spacing per preview plane.
                spacing: [sx * LOW_RES_SCALE, sy * LOW_RES_SCALE, (sz * nz) / planes.length],
                min: this.min,
                max: this.max,
                histogram: this.metadata.histogram,
            });

            if (begin && plan.mode === 'build') {
                // Creating the copy can stall (storage still locked by a tab that is
                // closing): give up on the cache rather than hold up the load.
                const begun = await Promise.race([
                    begin,
                    new Promise<CacheResponse>((resolve) => setTimeout(
                        () => resolve({ id: -1, ok: false, error: 'timed out creating the copy' }), CACHE_BEGIN_TIMEOUT_MS)),
                ]);
                if (this.disposed) return;
                if (begun.ok) {
                    this.cacheState = 'building';
                    this.cacheMeta = plan.meta;
                } else {
                    console.warn('Brick cache: could not create the copy; continuing without it.', begun.error);
                }
            }

            this.lowRes = preview;
            this.preview3D = preview;
            this.previewPending = false;
            this.dataGeneration++;
            this.onPreview3D?.(preview);
            // Views drawn before the preview existed are blank outside the center slice.
            this.onPreviewReady?.();
            this.kickReader();
        } catch (err) {
            if (this.disposed) return;
            console.warn('Streaming preview failed:', err);
            this.failFirstPass(err);
        }
    }

    private constructor(
        file: File,
        metadata: VolumeMetadata,
        lowRes: VolumeData,
        range: { min: number; max: number },
        worker: FillWorkerClient,
        options: { attached: boolean },
    ) {
        this.file = file;
        this.metadata = metadata;
        this.dimensions = metadata.dimensions;
        this.dataType = metadata.dataType;
        this.spacing = metadata.spacing;
        this.min = range.min;
        this.max = range.max;
        this.lowRes = lowRes;
        this.worker = worker;
        // An attached copy already has the exact low-res volume: no preview, no first pass.
        // Otherwise `lowRes` is a placeholder until buildPreview() replaces it.
        this.previewPending = !options.attached;
        if (options.attached) this.cacheState = 'ready';

        this.bpe = bytesForType(metadata.dataType);
        this.byteSwap = needsByteSwap(metadata);
        const [nx, ny, nz] = metadata.dimensions;
        this.sliceBytes = nx * ny * this.bpe;
        // Always room for the prefetch window around the current slice.
        this.xyCacheCapacity = Math.max(2 * PREFETCH_RADIUS + 1, Math.floor(XY_CACHE_BUDGET_BYTES / this.sliceBytes));
        // Whole brick-cache layers (32 slices), which are also whole low-res groups (4).
        this.chunkSlices = Math.max(CACHE_BRICK,
            Math.floor(READ_CHUNK_BYTES / this.sliceBytes / CACHE_BRICK) * CACHE_BRICK);

        const lowResVoxels = Math.ceil(nx / LOW_RES_SCALE) * Math.ceil(ny / LOW_RES_SCALE) * Math.ceil(nz / LOW_RES_SCALE);
        this.firstPass = options.attached ? null : {
            workers: [new FillWorkerClient(), new FillWorkerClient()],
            scans: [],
            lowRes: new Float32Array(lowResVoxels),
            extremes: allocateExtremes(metadata.dataType, lowResVoxels),
            min: Infinity,
            max: -Infinity,
        };
        this.loaded = new Promise<void>((resolve, reject) => {
            this.resolveLoaded = resolve;
            this.rejectLoaded = reject;
        });
        this.loaded.catch(() => {}); // failures are reported via whenLoaded()
    }

    /** True once the first full pass built the exact low-res volume and value range. */
    get isLoadComplete(): boolean {
        return this.firstPass === null;
    }

    /** Resolves when the first full pass completes. */
    whenLoaded(): Promise<void> {
        return this.isLoadComplete ? Promise.resolve() : this.loaded;
    }

    /** Read a byte range from the RAW file in native (little-endian) element order. */
    private async readBytes(file: File, start: number, end: number): Promise<ArrayBuffer> {
        const buf = await file.slice(start, end).arrayBuffer();
        if (this.byteSwap) swapBytesInPlace(buf, this.bpe);
        return buf;
    }

    /**
     * Read XY slices [z0, z1) as several buffers at once, each holding whole
     * slices. The parts are not joined here: at ~1 GB/s that copy alone kept
     * the main thread busy for over a second of a 4 GB load.
     */
    private async readSliceParts(file: File, z0: number, z1: number): Promise<{ z0: number; z1: number; buffer: ArrayBuffer }[]> {
        const slices = z1 - z0;
        const count = Math.max(1, Math.min(READ_CONCURRENCY, slices,
            Math.floor((slices * this.sliceBytes) / PARALLEL_READ_MIN_PART_BYTES)));
        const perPart = Math.ceil(slices / count);
        const ranges: { z0: number; z1: number }[] = [];
        for (let z = z0; z < z1; z += perPart) ranges.push({ z0: z, z1: Math.min(z1, z + perPart) });
        return Promise.all(ranges.map(async (range) => ({
            ...range,
            buffer: await this.readBytes(file, range.z0 * this.sliceBytes, range.z1 * this.sliceBytes),
        })));
    }

    private makeEmptySlice(axis: ViewAxis): SliceData {
        const [nx, ny, nz] = this.dimensions;
        if (axis === 'xy') {
            return { data: new Float32Array(nx * ny), width: nx, height: ny, isLowRes: true };
        }
        if (axis === 'xz') {
            return { data: new Float32Array(nx * nz), width: nx, height: nz, isLowRes: true };
        }
        return { data: new Float32Array(ny * nz), width: ny, height: nz, isLowRes: true };
    }

    /**
     * Synchronous slice access — returns cached full-res data, a partially
     * filled plane (missing rows from low-res), or the upscaled low-res fallback.
     */
    getSlice(axis: ViewAxis, index: number): SliceData {
        if (this.disposed) return this.makeEmptySlice(axis);
        if (axis === 'xy') {
            const cached = this.xyCache.get(index);
            if (cached) {
                this.xyCache.delete(index);
                this.xyCache.set(index, cached);
                return cached;
            }
            return this.getLowResSlice(axis, index);
        }

        const plane = this.planes[axis].get(index);
        if (!plane) return this.getLowResSlice(axis, index);
        plane.lastUsed = ++this.useCounter;
        const [nx, ny, nz] = this.dimensions;
        const width = axis === 'xz' ? nx : ny;
        if (plane.missing === 0) return { data: plane.data, width, height: nz };

        // Partially filled: start from the low-res fallback, overlay the rows we have.
        const composite = this.getLowResSlice(axis, index);
        const out = composite.data as Float32Array;
        for (let z = 0; z < nz; z++) {
            if (plane.filled[z]) out.set(plane.data.subarray(z * width, (z + 1) * width), z * width);
        }
        composite.fullResFraction = (nz - plane.missing) / nz;
        return composite;
    }

    /**
     * Slice for drawing only. Like getSlice(), but where that would upscale the
     * low-res volume to full size on the CPU, this returns the small low-res
     * slice itself (with displayWidth/Height) and the GPU stretches it.
     */
    getRenderSlice(axis: ViewAxis, index: number): SliceData {
        if (this.disposed) return this.makeEmptySlice(axis);
        if (axis === 'xy') {
            const cached = this.xyCache.get(index);
            if (cached) {
                this.xyCache.delete(index);
                this.xyCache.set(index, cached);
                return cached;
            }
            return this.lowResRenderSlice(axis, index);
        }
        // A plane with rows filled is composited at full size by getSlice(); one
        // that is still empty (just requested) is all low-res.
        const plane = this.planes[axis].get(index);
        if (!plane || plane.missing === this.dimensions[2]) return this.lowResRenderSlice(axis, index);
        return this.getSlice(axis, index);
    }

    /** The low-res volume's own slice covering full-resolution slice `index`, to be stretched for display. */
    private lowResRenderSlice(axis: ViewAxis, index: number): SliceData {
        const [nx, ny, nz] = this.dimensions;
        const displayWidth = axis === 'yz' ? ny : nx;
        const displayHeight = axis === 'xy' ? ny : nz;
        const lowRes = this.lowRes;
        if (!lowRes || this.previewPending) {
            return { data: new Float32Array(1), width: 1, height: 1, isLowRes: true, displayWidth, displayHeight };
        }
        const fullCount = axis === 'xy' ? nz : axis === 'xz' ? ny : nx;
        const lowCount = lowRes.dimensions[axis === 'xy' ? 2 : axis === 'xz' ? 1 : 0];
        const lowIndex = Math.min(lowCount - 1, Math.floor((index * lowCount) / fullCount));
        const slice = lowRes.getSlice(axis, lowIndex);
        return { data: slice.data, width: slice.width, height: slice.height, isLowRes: true, displayWidth, displayHeight };
    }

    /**
     * Start loading a slice that isn't complete yet, without building a
     * stand-in for it; onSliceReady fires as data arrives.
     */
    requestSlice(axis: ViewAxis, index: number): void {
        if (this.disposed) return;
        if (axis === 'xy') {
            if (!this.xyCache.has(index)) void this.readXYSlice(index);
        } else {
            this.requestCrossBand(axis, index);
        }
    }

    /**
     * Async slice access. XY: one contiguous read. XZ/YZ: asks the background
     * reader for this plane (and its neighbours) and returns what's there now;
     * onSliceReady fires as rows arrive.
     */
    getSliceAsync(axis: ViewAxis, index: number): Promise<SliceData> {
        if (this.disposed) return Promise.resolve(this.makeEmptySlice(axis));
        if (axis === 'xy') {
            const cached = this.xyCache.get(index);
            if (cached) {
                this.xyCache.delete(index);
                this.xyCache.set(index, cached);
                return Promise.resolve(cached);
            }
            return this.readXYSlice(index);
        }
        this.requestCrossBand(axis, index);
        return Promise.resolve(this.getSlice(axis, index));
    }

    /** Returns the 4x-downsampled volume (coarse preview until the first pass completes). */
    getMIPVolume(): VolumeData {
        const lowRes = this.lowRes;
        if (!lowRes) {
            throw new Error('Streaming volume has been disposed.');
        }
        return lowRes;
    }

    /** Trigger prefetch of nearby XY slices */
    prefetch(axis: ViewAxis, index: number): void {
        if (axis !== 'xy') return; // XZ/YZ neighbours come from the reader's band

        const nz = this.dimensions[2];
        const toFetch: number[] = [];

        // Build ordered list nearest-first
        for (let d = 1; d <= PREFETCH_RADIUS; d++) {
            const forward = index + d;
            if (forward < nz && !this.xyCache.has(forward) && !this.prefetchInProgress.has(forward)) {
                toFetch.push(forward);
            }
            const backward = index - d;
            if (backward >= 0 && !this.xyCache.has(backward) && !this.prefetchInProgress.has(backward)) {
                toFetch.push(backward);
            }
        }

        // Only launch up to available concurrent slots
        const available = MAX_CONCURRENT_PREFETCH - this.prefetchInProgress.size;
        const batch = toFetch.slice(0, Math.max(0, available));

        for (const z of batch) {
            this.prefetchInProgress.add(z);
            this.readXYSlice(z)
                .then(() => this.prefetchInProgress.delete(z))
                .catch(() => this.prefetchInProgress.delete(z));
        }
    }

    /** Get the value at a specific 3D coordinate (from low-res approximation) */
    getValue(x: number, y: number, z: number): number | null {
        const [nx, ny, nz] = this.dimensions;
        if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return null;
        const lowRes = this.lowRes;
        if (!lowRes || this.previewPending) return null;
        const [lx, ly, lz] = lowRes.dimensions;
        const lxi = Math.min(lx - 1, Math.floor((x * lx) / nx));
        const lyi = Math.min(ly - 1, Math.floor((y * ly) / ny));
        const lzi = Math.min(lz - 1, Math.floor((z * lz) / nz));
        return lowRes.getValue(lxi, lyi, lzi);
    }

    /** Volume info summary */
    getInfo(): {
        dimensions: [number, number, number];
        dataType: string;
        spacing: [number, number, number];
        range: [number, number];
        totalVoxels: number;
        memorySizeMB: string;
    } {
        const totalVoxels = this.dimensions[0] * this.dimensions[1] * this.dimensions[2];
        return {
            dimensions: this.dimensions,
            dataType: this.dataType,
            spacing: this.spacing,
            range: [this.min, this.max],
            totalVoxels,
            memorySizeMB: ((totalVoxels * this.bpe) / (1024 * 1024)).toFixed(2),
        };
    }

    isSingleSlice(): boolean {
        return this.dimensions[2] === 1;
    }

    isRGB(): boolean {
        return this.metadata.isRGB === true;
    }

    getChannelLabel(zIndex: number): string | null {
        if (this.metadata.isRGB && this.dimensions[2] === 3) {
            return ['Red', 'Green', 'Blue'][zIndex] || null;
        }
        return null;
    }

    /** For package export only — returns the raw file handle, or null if disposed. */
    getExportFile(): File | null { return this.file; }

    /** For package export only — returns the 4x low-res volume, or null if disposed. */
    getExportLowRes(): VolumeData | null { return this.lowRes; }

    /** Cleanup file reference, caches and the background reader */
    dispose(): void {
        this.disposed = true;
        this.xyCache.clear();
        this.prefetchInProgress.clear();
        this.planes.xz.clear();
        this.planes.yz.clear();
        this.onSliceReady = null;
        this.onFillProgress = null;
        this.onPreview3D = null;
        this.onPreviewReady = null;
        if (this.firstPass) {
            this.firstPass.workers.forEach(w => w.terminate());
            this.firstPass = null;
            this.rejectLoaded(new DOMException('Streaming volume disposed', 'AbortError'));
        }
        this.scanBacklogWaiter?.();
        // Also closes the brick cache; an unfinished copy has no complete marker and is never used.
        this.worker?.terminate();
        this.worker = null;
        this.cacheState = 'off';
        // Release large retained objects so GC can reclaim them even if
        // pending promise chains still reference `this`.
        this.file = null;
        this.lowRes = null;
        this.preview3D = null;
    }

    // ========================================================================
    // XY slice reading (serialized queue)
    // ========================================================================

    /** Read a single XY slice — contiguous in file, fast */
    private readXYSlice(index: number): Promise<SliceData> {
        if (this.disposed) {
            return Promise.resolve(this.makeEmptySlice('xy'));
        }
        const cached = this.xyCache.get(index);
        if (cached) {
            this.xyCache.delete(index);
            this.xyCache.set(index, cached);
            return Promise.resolve(cached);
        }

        const [nx, ny] = this.dimensions;
        const offset = index * this.sliceBytes;

        // Enqueue serialized read (prevents I/O thrashing)
        return new Promise<SliceData>((resolve) => {
            this.xyQueue = this.xyQueue.then(async () => {
                if (this.disposed) {
                    resolve(this.makeEmptySlice('xy'));
                    return;
                }
                // Re-check cache (may have been loaded by a concurrent path)
                const c = this.xyCache.get(index);
                if (c) {
                    resolve(c);
                    return;
                }
                const file = this.file;
                if (!file) {
                    resolve(this.makeEmptySlice('xy'));
                    return;
                }
                const buf = await this.readBytes(file, offset, offset + this.sliceBytes);
                if (this.disposed) {
                    resolve(this.makeEmptySlice('xy'));
                    return;
                }
                const slice: SliceData = { data: bufferToTypedArray(buf, this.dataType, nx * ny), width: nx, height: ny };
                this.putXYCache(index, slice);
                this.onSliceReady?.('xy', index);
                resolve(slice);
            });
        });
    }

    private putXYCache(index: number, slice: SliceData): void {
        if (this.xyCache.has(index)) {
            this.xyCache.delete(index);
        }
        this.xyCache.set(index, slice);
        this.dataGeneration++;
        while (this.xyCache.size > this.xyCacheCapacity) {
            const oldest = this.xyCache.keys().next().value;
            if (oldest !== undefined) this.xyCache.delete(oldest);
        }
    }

    // ========================================================================
    // XZ / YZ planes — one background reader for all of them
    // ========================================================================

    private planeBytes(axis: 'xz' | 'yz'): number {
        const [nx, ny, nz] = this.dimensions;
        return (axis === 'xz' ? nx : ny) * nz * this.bpe;
    }

    /**
     * Make sure the plane at `index` and a band of neighbours exist (so nearby
     * scrolling is instant), evicting least-recently-used planes outside the
     * band when over budget, and wake the reader.
     */
    private requestCrossBand(axis: 'xz' | 'yz', index: number): void {
        const [nx, ny, nz] = this.dimensions;
        const extent = axis === 'xz' ? ny : nx;
        if (index < 0 || index >= extent) return;
        this.requestedIndex[axis] = index;

        // Half the budget for the band around the current position, the rest keeps recent planes.
        const capacity = Math.max(1, Math.floor(CROSS_PLANE_BUDGET_BYTES / this.planeBytes(axis)));
        const radius = Math.max(0, Math.floor((capacity / 2 - 1) / 2));
        const planes = this.planes[axis];
        const width = axis === 'xz' ? nx : ny;
        const lo = Math.max(0, index - radius);
        const hi = Math.min(extent - 1, index + radius);
        // Nearest-first, so if capacity is tight the closest neighbours win.
        const wanted = [index];
        for (let d = 1; d <= radius; d++) {
            if (index + d <= hi) wanted.push(index + d);
            if (index - d >= lo) wanted.push(index - d);
        }
        let created = false;
        for (const i of wanted) {
            const existing = planes.get(i);
            if (existing) {
                existing.lastUsed = ++this.useCounter;
                continue;
            }
            planes.set(i, {
                data: allocTyped(this.dataType, width * nz),
                filled: new Uint8Array(nz),
                missing: nz,
                lastUsed: ++this.useCounter,
            });
            created = true;
        }
        // Evict least-recently-used planes outside the band.
        while (planes.size > capacity) {
            let victim = -1;
            let oldest = Infinity;
            for (const [i, p] of planes) {
                if (i >= lo && i <= hi) continue;
                if (p.lastUsed < oldest) { oldest = p.lastUsed; victim = i; }
            }
            if (victim < 0) break;
            planes.delete(victim);
        }
        if (created) this.kickReader();
    }

    /**
     * Load every requested-but-incomplete plane of an axis from the brick cache
     * in one request. While a read is running, newer requests wait; when it
     * finishes, the next read covers whatever is still missing at that point
     * (planes scrolled past in the meantime have been evicted and are skipped).
     */
    private fetchPlanesFromCache(axis: 'xz' | 'yz'): void {
        const worker = this.worker;
        if (this.cacheState !== 'ready' || !worker || this.cacheReadBusy[axis]) return;
        // Current position first, so a tight memory budget still serves what's on screen.
        const current = this.requestedIndex[axis];
        const indices = [...this.planes[axis]].filter(([, p]) => p.missing > 0).map(([i]) => i)
            .sort((a, b) => Math.abs(a - current) - Math.abs(b - current));
        if (indices.length === 0) return;
        this.cacheReadBusy[axis] = true;
        void worker.cache({ type: 'cache-planes', axis, indices }).then((res) => {
            this.cacheReadBusy[axis] = false;
            if (this.disposed) return;
            if (!res.ok || !res.planes) {
                console.warn('Brick cache read failed; falling back to reading the file.', res.ok ? '' : res.error);
                this.cacheState = 'off';
                this.kickReader();
                return;
            }
            const nz = this.dimensions[2];
            for (const { index, buffer } of res.planes) {
                const plane = this.planes[axis].get(index);
                if (!plane || plane.missing === 0) continue;
                plane.data = bufferToTypedArray(buffer, this.dataType, buffer.byteLength / this.bpe);
                plane.filled.fill(1);
                plane.missing = 0;
                this.dataGeneration++;
                if (plane.data.length !== (axis === 'xz' ? this.dimensions[0] : this.dimensions[1]) * nz) {
                    this.planes[axis].delete(index); // shape mismatch: never show a wrong plane
                }
            }
            if (this.planes[axis].get(this.requestedIndex[axis])?.missing === 0) {
                this.onSliceReady?.(axis, this.requestedIndex[axis]);
            }
            this.fetchPlanesFromCache(axis); // anything requested while this read ran
        });
    }

    private kickReader(): void {
        if (this.disposed || this.previewPending) return;
        if (this.cacheState === 'ready') {
            this.fetchPlanesFromCache('xz');
            this.fetchPlanesFromCache('yz');
            return;
        }
        if (this.readerRunning) return;
        void this.runReader();
    }

    /** Does any requested plane still miss a row in [z0, z1)? */
    private planesNeedRange(z0: number, z1: number): boolean {
        for (const axis of ['xz', 'yz'] as const) {
            for (const p of this.planes[axis].values()) {
                if (p.missing === 0) continue;
                for (let z = z0; z < z1; z++) if (!p.filled[z]) return true;
            }
        }
        return false;
    }

    private hasIncompletePlanes(): boolean {
        for (const axis of ['xz', 'yz'] as const) {
            for (const p of this.planes[axis].values()) if (p.missing > 0) return true;
        }
        return false;
    }

    /**
     * Walk the file sequentially in chunks, wrapping around, until the first
     * pass is done and every requested plane is complete. Sequential reads
     * keep disk throughput high; new requests join at the current position.
     */
    private async runReader(): Promise<void> {
        this.readerRunning = true;
        const [nx, ny, nz] = this.dimensions;
        try {
            while (!this.disposed && (this.firstPass || this.hasIncompletePlanes())) {
                if (!this.firstPass && this.cacheState === 'ready') {
                    // Copy finished: remaining planes are much cheaper from bricks.
                    this.readerRunning = false;
                    this.kickReader();
                    return;
                }
                const file = this.file;
                if (!file) return;
                const z0 = this.cursorZ;
                const z1 = Math.min(nz, z0 + this.chunkSlices);
                this.cursorZ = z1 >= nz ? 0 : z1;
                if (!this.firstPass && !this.planesNeedRange(z0, z1)) continue;

                const parts = await this.readSliceParts(file, z0, z1);
                if (this.disposed) return;
                for (const part of parts) this.fillPlanes(part.buffer, part.z0, part.z1);

                const pass = this.firstPass;
                if (pass) {
                    // The first pass runs from z=0, so chunks start on 4-slice groups.
                    const planeVoxels = Math.ceil(nx / LOW_RES_SCALE) * Math.ceil(ny / LOW_RES_SCALE);
                    const chunkBytes = (z1 - z0) * this.sliceBytes;
                    this.scanBacklogBytes += chunkBytes;
                    // Scan worker first, then (with the buffer handed back) the cache worker.
                    pass.scans.push(pass.workers[pass.scans.length % pass.workers.length].send({
                        type: 'chunk', buffer: parts.map(part => part.buffer), dataType: this.dataType, nx, ny, slices: z1 - z0,
                        returnBuffer: this.cacheState === 'building',
                    }).then(async (res) => {
                        const offset = (z0 / LOW_RES_SCALE) * planeVoxels;
                        pass.lowRes.set(res.lowRes, offset);
                        pass.extremes.min.set(res.extremes.min, offset);
                        pass.extremes.max.set(res.extremes.max, offset);
                        if (res.min < pass.min) pass.min = res.min;
                        if (res.max > pass.max) pass.max = res.max;
                        if (res.buffer && this.worker && this.cacheState === 'building') {
                            // A failed write drops the copy in the worker; 'cache-finish' then reports it.
                            await this.worker.cache(
                                { type: 'cache-layer', buffer: res.buffer, slices: z1 - z0, layer: z0 / CACHE_BRICK },
                                [res.buffer],
                            );
                        }
                        this.scanBacklogBytes -= chunkBytes;
                        this.scanBacklogWaiter?.();
                    }));
                    if (performance.now() - this.lastProgressAt > REPAINT_INTERVAL_MS || z1 >= nz) {
                        this.lastProgressAt = performance.now();
                        this.onFillProgress?.(z1 / nz);
                    }
                    if (z1 >= nz) {
                        await this.finishFirstPass(pass);
                    } else {
                        // Let the worker catch up before reading more (see SCAN_BACKLOG_LIMIT_BYTES).
                        while (this.scanBacklogBytes > SCAN_BACKLOG_LIMIT_BYTES && !this.disposed && this.firstPass === pass) {
                            await new Promise<void>((resolve) => { this.scanBacklogWaiter = resolve; });
                            this.scanBacklogWaiter = null;
                        }
                    }
                }
            }
        } catch (err) {
            if (this.disposed) return;
            console.warn('Streaming reader failed:', err);
            this.failFirstPass(err);
        } finally {
            this.readerRunning = false;
        }
    }

    /** The first pass can't complete (read error): stop it and report through whenLoaded(). */
    private failFirstPass(err: unknown): void {
        if (!this.firstPass) return;
        this.firstPass.workers.forEach(w => w.terminate());
        this.firstPass = null;
        this.worker?.terminate();
        this.worker = null;
        this.cacheState = 'off';
        this.scanBacklogWaiter?.();
        this.rejectLoaded(err);
    }

    /** Copy this chunk's rows/columns into every plane that still needs them. */
    private fillPlanes(buf: ArrayBuffer, z0: number, z1: number): void {
        const [nx, ny] = this.dimensions;
        for (const axis of ['xz', 'yz'] as const) {
            let touchedCurrent = false;
            for (const [index, p] of this.planes[axis]) {
                if (p.missing === 0) continue;
                for (let z = z0; z < z1; z++) {
                    if (p.filled[z]) continue;
                    const slice = typedArrayView(buf, this.dataType, (z - z0) * this.sliceBytes, nx * ny);
                    if (axis === 'xz') {
                        p.data.set(slice.subarray(index * nx, (index + 1) * nx), z * nx);
                    } else {
                        const base = z * ny;
                        for (let y = 0; y < ny; y++) p.data[base + y] = slice[index + y * nx];
                    }
                    p.filled[z] = 1;
                    p.missing--;
                    this.dataGeneration++;
                }
                if (index === this.requestedIndex[axis]) touchedCurrent = true;
            }
            const done = this.planes[axis].get(this.requestedIndex[axis])?.missing === 0;
            if (touchedCurrent && (done || performance.now() - this.lastRepaintAt[axis] > REPAINT_INTERVAL_MS)) {
                this.lastRepaintAt[axis] = performance.now();
                this.onSliceReady?.(axis, this.requestedIndex[axis]);
            }
        }
    }

    private async finishFirstPass(pass: NonNullable<StreamingVolumeData['firstPass']>): Promise<void> {
        await Promise.all(pass.scans);
        if (this.disposed || this.firstPass !== pass) return;
        pass.workers.forEach(w => w.terminate());
        const [nx, ny, nz] = this.dimensions;
        const exact = this.metadata.min !== undefined && this.metadata.max !== undefined
            ? { min: this.metadata.min, max: this.metadata.max }
            : { min: pass.min, max: pass.max };
        this.min = exact.min;
        this.max = exact.max;
        this.lowRes = new VolumeData(pass.lowRes, {
            ...this.metadata,
            dimensions: [Math.ceil(nx / LOW_RES_SCALE), Math.ceil(ny / LOW_RES_SCALE), Math.ceil(nz / LOW_RES_SCALE)],
            dataType: 'float32',
            spacing: [this.spacing[0] * LOW_RES_SCALE, this.spacing[1] * LOW_RES_SCALE, this.spacing[2] * LOW_RES_SCALE],
            min: exact.min,
            max: exact.max,
        }, pass.extremes);
        this.firstPass = null;
        this.preview3D = null;
        this.onPreview3D = null;
        this.dataGeneration++;
        this.resolveLoaded();

        if (this.cacheState === 'building' && this.cacheMeta && this.worker) {
            const lowResCopy = packLowRes(pass.lowRes, pass.extremes);
            const meta: CacheMeta = {
                ...this.cacheMeta,
                lowResDims: this.lowRes.dimensions,
                min: exact.min,
                max: exact.max,
                complete: true,
                lastUsed: Date.now(),
            };
            const done = await this.worker.cache({ type: 'cache-finish', meta, lowRes: lowResCopy }, [lowResCopy]);
            if (this.disposed) return;
            if (done.ok) {
                this.cacheState = 'ready';
                console.info(`Brick cache: copy of ${this.cacheMeta.name} complete.`);
                this.kickReader(); // serve any still-incomplete planes from bricks
                return;
            }
            console.warn('Brick cache: copy could not be completed; removing it.', done.error);
            await this.worker.cache({ type: 'cache-abandon' });
        }
        this.cacheState = 'off';
        this.worker?.terminate();
        this.worker = null;
    }

    // ========================================================================
    // Low-res fallback
    // ========================================================================

    /** Get an upscaled low-res slice as fallback */
    private getLowResSlice(axis: ViewAxis, index: number): SliceData {
        const lowRes = this.lowRes;
        if (!lowRes || this.previewPending) return this.makeEmptySlice(axis);
        return upscaleLowResSlice(axis, index, lowRes, this.dimensions);
    }

    /**
     * Check if 3D volume can be downsampled (dimensions > 1 on all axes).
     */
    canEnhance3D(): boolean {
        const [nx, ny, nz] = this.dimensions;
        return nx > 1 && ny > 1 && nz > 1;
    }

    /**
     * Create an anti-aliased downsampled 3D volume by streaming through the file.
     * @param scale Downsample factor (2 = half resolution, 4 = quarter)
     */
    async createDownsampledVolume(scale: number, onProgress?: (progress: number) => void): Promise<VolumeData | null> {
        if (this.disposed) return null;
        const file = this.file;
        if (!file) return null;
        const [nx, ny, nz] = this.dimensions;
        const dstNx = Math.ceil(nx / scale);
        const dstNy = Math.ceil(ny / scale);
        const dstNz = Math.ceil(nz / scale);

        console.log(`Downsampling 3D: Creating ${dstNx}x${dstNy}x${dstNz} volume (scale=${scale})`);

        const enhancedData = new Float32Array(dstNx * dstNy * dstNz);
        const extremes = createExtremes(this.dataType, enhancedData.length);
        const xA = new Int32Array(dstNx);
        const xB = new Int32Array(dstNx);
        const xN = new Int32Array(dstNx);
        for (let dx = 0; dx < dstNx; dx++) {
            const x0 = dx * scale;
            const x1 = Math.min(x0 + scale, nx);
            const count = x1 - x0;
            xA[dx] = x0;
            xB[dx] = count > 1 ? (x1 - 1) : x0;
            xN[dx] = count > 1 ? 2 : 1;
        }
        const yA = new Int32Array(dstNy);
        const yB = new Int32Array(dstNy);
        const yN = new Int32Array(dstNy);
        for (let dy = 0; dy < dstNy; dy++) {
            const y0 = dy * scale;
            const y1 = Math.min(y0 + scale, ny);
            const count = y1 - y0;
            yA[dy] = y0;
            yB[dy] = count > 1 ? (y1 - 1) : y0;
            yN[dy] = count > 1 ? 2 : 1;
        }
        const xySampleCounts = new Int32Array(dstNx * dstNy);
        for (let dy = 0; dy < dstNy; dy++) {
            const row = dy * dstNx;
            for (let dx = 0; dx < dstNx; dx++) {
                xySampleCounts[row + dx] = xN[dx] * yN[dy];
            }
        }

        for (let dz = 0; dz < dstNz; dz++) {
            const z0 = dz * scale;
            const z1 = Math.min(z0 + scale, nz);
            const zCount = z1 - z0;
            const zN = zCount > 1 ? 2 : 1;
            const zFirst = z0;
            const zLast = zCount > 1 ? (z1 - 1) : z0;
            const accum = new Float64Array(dstNx * dstNy);

            for (let sz = 0; sz < zN; sz++) {
                if (this.disposed) return null;
                const z = sz === 0 ? zFirst : zLast;
                const offset = z * this.sliceBytes;
                const buffer = await this.readBytes(file, offset, offset + this.sliceBytes);
                if (this.disposed) return null;
                const srcSlice = bufferToTypedArray(buffer, this.dataType, nx * ny);
                addSliceExtremes(extremes, dz * dstNx * dstNy, srcSlice, nx, ny, scale);

                for (let dy = 0; dy < dstNy; dy++) {
                    const yFirst = yA[dy];
                    const yLast = yB[dy];
                    const yCount = yN[dy];
                    const outRow = dy * dstNx;

                    for (let dx = 0; dx < dstNx; dx++) {
                        const xFirst = xA[dx];
                        const xLast = xB[dx];
                        const xCount = xN[dx];
                        let sum2D = 0;
                        for (let sy = 0; sy < yCount; sy++) {
                            const y = sy === 0 ? yFirst : yLast;
                            const rowOffset = y * nx;
                            sum2D += srcSlice[rowOffset + xFirst];
                            if (xCount > 1) sum2D += srcSlice[rowOffset + xLast];
                        }
                        accum[outRow + dx] += sum2D;
                    }
                }
            }

            const dstZOffset = dz * dstNx * dstNy;
            for (let i = 0; i < accum.length; i++) {
                enhancedData[dstZOffset + i] = accum[i] / (xySampleCounts[i] * zN);
            }

            if (onProgress && dz % Math.max(1, Math.floor(dstNz / 20)) === 0) {
                onProgress(Math.floor((dz + 1) / dstNz * 100));
            }
        }

        if (onProgress) {
            onProgress(100);
        }

        return new VolumeData(
            enhancedData,
            {
                ...this.metadata,
                dimensions: [dstNx, dstNy, dstNz],
                spacing: [
                    this.spacing[0] * scale,
                    this.spacing[1] * scale,
                    this.spacing[2] * scale,
                ],
                dataType: 'float32'
            },
            extremes,
        );
    }
}
