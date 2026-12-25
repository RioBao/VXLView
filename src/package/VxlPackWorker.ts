/**
 * VxlPackWorker — packs a volume into a .vxl file off the main thread and
 * streams the result back in chunks, so neither a volume far larger than
 * memory nor its (up to 3.4x larger) packed form is ever held whole.
 *
 * Messages in:
 *   { type: 'pack', ...PackRequest }   start; replies with 'metadata' right away
 *   { type: 'next' }                   credit for one more chunk (pull-based backpressure)
 *   { type: 'cancel' }
 *
 * Messages out:
 *   { type: 'metadata', totalBytes }   exact size of the file (known before any data is read)
 *   { type: 'progress', stage, pct }
 *   { type: 'chunk', data }            transferred ArrayBuffer, in file order
 *   { type: 'done' } | { type: 'error', message }
 */

import type { VoxelDataType, VoxelTypedArray } from '../types.js';
import { swapBytesInPlace } from '../data/byteOrder.js';
import { bytesPerVoxel, type Dims } from '../formats/vxl.js';
import { firstPyramidScale, packedLevelDims, type PackRequest } from './BrowserVxlPacker.js';
import {
    allocVoxels,
    buildPyramid,
    downsampleLevel,
    memoryLevel,
    planVxl,
    writeVxl,
    type VxlLevelSource,
} from '../formats/vxlWriter.js';

/** Parallel reads per run of slices; one Blob read tops out near 250 MB/s in Chrome. */
const READ_CONCURRENCY = 4;
const PARALLEL_READ_MIN_PART_BYTES = 8 * 1024 * 1024;

let credits = 0;
let creditResolve: (() => void) | null = null;
let cancelled = false;

async function waitForCredit(): Promise<void> {
    if (cancelled) throw new Error('Cancelled');
    if (credits === 0) {
        await new Promise<void>((resolve) => { creditResolve = resolve; });
        if (cancelled) throw new Error('Cancelled');
    }
    credits--;
}

function viewVoxels(buffer: ArrayBuffer, dataType: VoxelDataType): VoxelTypedArray {
    if (dataType === 'uint8') return new Uint8Array(buffer);
    if (dataType === 'uint16') return new Uint16Array(buffer);
    return new Float32Array(buffer);
}

/** Full-resolution level read from a RAW file, a run of slices at a time. */
function fileLevel(file: File, dims: Dims, dataType: VoxelDataType, byteSwap: boolean): VxlLevelSource {
    const bpv = bytesPerVoxel(dataType);
    const sliceBytes = dims[0] * dims[1] * bpv;
    return {
        dims,
        async readSlices(z0, z1) {
            const start = z0 * sliceBytes;
            const length = (z1 - z0) * sliceBytes;
            const parts = Math.max(1, Math.min(READ_CONCURRENCY, Math.floor(length / PARALLEL_READ_MIN_PART_BYTES)));
            const out = allocVoxels(dataType, length / bpv);
            const bytes = new Uint8Array(out.buffer);
            const partBytes = Math.ceil(length / parts / bpv) * bpv;
            await Promise.all(Array.from({ length: parts }, async (_, i) => {
                const from = i * partBytes;
                const to = Math.min(length, from + partBytes);
                if (from >= to) return;
                bytes.set(new Uint8Array(await file.slice(start + from, start + to).arrayBuffer()), from);
            }));
            if (byteSwap) swapBytesInPlace(out.buffer as ArrayBuffer, bpv);
            return out;
        },
    };
}

async function pack(req: PackRequest): Promise<void> {
    const progress = (stage: string, pct: number): void => self.postMessage({ type: 'progress', stage, pct });
    const { dataType, dims, source } = req;

    // The size follows from the dimensions alone, so the upload can be set up before packing starts.
    const { totalBytes } = planVxl(req, packedLevelDims(dims, source.kind));
    self.postMessage({ type: 'metadata', totalBytes });
    await waitForCredit(); // nothing is read until the consumer starts pulling
    credits++;

    const full = source.kind === 'memory'
        ? memoryLevel(viewVoxels(source.data, dataType), dims)
        : fileLevel(source.file, dims, dataType, source.byteSwap);

    progress('Building lower resolutions...', 1);
    const start = source.kind === 'memory'
        ? await downsampleLevel(full, firstPyramidScale('memory'))
        : { data: new Float32Array(source.lowRes), dims: source.lowResDims };
    const lower: VxlLevelSource[] = buildPyramid(start, dataType);

    let lastPct = -1;
    const chunks = writeVxl({
        dataType,
        spacing: req.spacing,
        spacingUnknown: req.spacingUnknown,
        valueMin: req.valueMin,
        valueMax: req.valueMax,
        axes: req.axes,
        levels: [...lower, full],
        onProgress: (written, total) => {
            const pct = Math.min(99, 2 + Math.floor((written / total) * 97));
            if (pct !== lastPct) {
                lastPct = pct;
                progress('Packing volume...', pct);
            }
        },
    });
    for await (const chunk of chunks) {
        await waitForCredit();
        const data = chunk.buffer as ArrayBuffer;
        (self as unknown as Worker).postMessage({ type: 'chunk', data }, [data]);
    }
    progress('Done', 100);
}

self.onmessage = (e: MessageEvent<{ type: string }>): void => {
    const msg = e.data;
    if (msg.type === 'pack') {
        cancelled = false;
        credits = 0;
        creditResolve = null;
        pack(msg as unknown as PackRequest).then(() => {
            self.postMessage({ type: 'done' });
        }).catch((err: unknown) => {
            if (err instanceof Error && err.message === 'Cancelled') return;
            self.postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) });
        });
    } else if (msg.type === 'next' || msg.type === 'cancel') {
        if (msg.type === 'next') credits++;
        else cancelled = true;
        const resolve = creditResolve;
        creditResolve = null;
        resolve?.();
    }
};
