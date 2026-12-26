/**
 * Background work for loading RAW volumes, off the main thread and in
 * parallel with the file reads:
 *
 *   'slice' → 4x4 box-downsample one preview XY slice (for the early 3D preview)
 *   'chunk' → one pass over a run of whole z-slices that computes the chunk's
 *             min/max and its share of the 4x-downsampled 3D volume, with the
 *             lowest and highest voxel of every 4x4x4 block. The run
 *             starts at a z that is a multiple of 4, so each chunk owns whole
 *             4-slice groups and the results can be stacked without overlap.
 *             With `returnBuffer` the chunk is handed back afterwards, so the
 *             caller can pass it on to the worker that writes the brick cache.
 *
 * Brick cache (streaming volumes, see VolumeCache.ts): a copy of the volume in
 * the browser's private storage (OPFS), reorganised into 32³ bricks so any XZ
 * or YZ plane can be read without a pass over the whole file:
 *
 *   'cache-begin'  → create the cache files for a volume (replacing any partial copy)
 *   'cache-layer'  → reorganise one chunk (one 32-slice brick layer) into bricks and write it
 *   'cache-finish' → store the low-res volume + range and mark the copy complete
 *   'cache-attach' → open a complete copy from an earlier session; returns its
 *                    low-res volume and range
 *   'cache-planes' → assemble full-res XZ/YZ planes from bricks
 *   'cache-abandon' → close and delete a copy that couldn't be finished
 *
 * Scanning and cache writing each take about as long as reading the file, so a
 * streaming load runs them in two workers: chunks flow reader → scan → cache.
 *
 * Every average divides by the number of source voxels actually covered, so
 * edges of volumes whose dimensions aren't multiples of 4 are correct.
 */

import type { VoxelDataType } from '../types.js';
import { createExtremes, type Extremes } from './extremes.js';
import { CACHE_BRICK, CACHE_DIR, CACHE_META_VERSION, type CacheMeta } from './brickCacheFormat.js';

export type { CacheMeta };

export interface FillSliceRequest {
    type: 'slice';
    id: number;
    buffer: ArrayBuffer;
    dataType: VoxelDataType;
    nx: number;
    ny: number;
}

export interface FillChunkRequest {
    type: 'chunk';
    id: number;
    /**
     * The chunk's slices. Several buffers (each whole slices, in order) are
     * joined here, so the reader's thread never copies the data.
     */
    buffer: ArrayBuffer | ArrayBuffer[];
    dataType: VoxelDataType;
    nx: number;
    ny: number;
    /** Number of z-slices in this chunk. */
    slices: number;
    /** Hand the chunk's buffer back in the response instead of dropping it. */
    returnBuffer?: boolean;
}

export interface FillResponse {
    id: number;
    /** 4x-downsampled data: one XY plane for 'slice', ceil(slices/4) planes for 'chunk'. */
    lowRes: Float32Array;
    /** Lowest and highest voxel behind each `lowRes` value. */
    extremes: Extremes;
    min: number;
    max: number;
    /** The request's buffer, when it asked for it back. */
    buffer?: ArrayBuffer;
}

export type CacheRequest =
    | { type: 'cache-begin'; id: number; key: string; dims: [number, number, number]; dataType: VoxelDataType }
    /** `layer` is the brick layer (z0 / CACHE_BRICK) the chunk's `slices` whole XY slices belong to. */
    | { type: 'cache-layer'; id: number; buffer: ArrayBuffer; slices: number; layer: number }
    | { type: 'cache-finish'; id: number; meta: CacheMeta; lowRes: ArrayBuffer }
    | { type: 'cache-attach'; id: number; key: string }
    | { type: 'cache-planes'; id: number; axis: 'xz' | 'yz'; indices: number[] }
    | { type: 'cache-abandon'; id: number };

export type CacheResponse =
    | { id: number; ok: true; meta?: CacheMeta; lowRes?: ArrayBuffer; planes?: { index: number; buffer: ArrayBuffer }[] }
    | { id: number; ok: false; error: string };

type VoxelArray = Uint8Array | Uint16Array | Float32Array;

function viewAs(buffer: ArrayBuffer, dataType: VoxelDataType): VoxelArray {
    if (dataType === 'uint8') return new Uint8Array(buffer);
    if (dataType === 'uint16') return new Uint16Array(buffer);
    return new Float32Array(buffer);
}

function joinBuffers(parts: ArrayBuffer[]): ArrayBuffer {
    if (parts.length === 1) return parts[0];
    const out = new Uint8Array(parts.reduce((sum, part) => sum + part.byteLength, 0));
    let pos = 0;
    for (const part of parts) {
        out.set(new Uint8Array(part), pos);
        pos += part.byteLength;
    }
    return out.buffer;
}

function allocAs(dataType: VoxelDataType, length: number): VoxelArray {
    if (dataType === 'uint8') return new Uint8Array(length);
    if (dataType === 'uint16') return new Uint16Array(length);
    return new Float32Array(length);
}

function bytesFor(dataType: VoxelDataType): number {
    return dataType === 'uint8' ? 1 : dataType === 'uint16' ? 2 : 4;
}

// ---- Downsampling + min/max ----

/** Sum each 4x4x4 block of `slices` XY planes into `acc` and its extremes into `lows`/`highs`; returns the overall min/max. */
function accumulate(
    src: VoxelArray, nx: number, ny: number, slices: number,
    acc: Float32Array, { min: lows, max: highs }: Extremes,
): { min: number; max: number } {
    const dnx = Math.ceil(nx / 4);
    const dny = Math.ceil(ny / 4);
    const nx4 = nx & ~3;
    for (let z = 0; z < slices; z++) {
        const planeOut = (z >> 2) * dnx * dny;
        for (let y = 0; y < ny; y++) {
            let o = planeOut + (y >> 2) * dnx;
            let i = (z * ny + y) * nx;
            const end4 = i + nx4;
            const end = i + nx;
            // Four voxels per output cell: one write to `acc` instead of four
            // (measured 1.3-1.9x faster than the per-voxel loop).
            for (; i < end4; i += 4, o++) {
                const a = src[i];
                const b = src[i + 1];
                const c = src[i + 2];
                const d = src[i + 3];
                // Independent compares: pairing them up measured half as fast.
                let lo = lows[o];
                let hi = highs[o];
                if (a < lo) lo = a;
                if (a > hi) hi = a;
                if (b < lo) lo = b;
                if (b > hi) hi = b;
                if (c < lo) lo = c;
                if (c > hi) hi = c;
                if (d < lo) lo = d;
                if (d > hi) hi = d;
                lows[o] = lo;
                highs[o] = hi;
                acc[o] += a + b + c + d;
            }
            if (i < end) {
                // Last partial cell of a row whose width isn't a multiple of 4.
                let sum = 0;
                for (; i < end; i++) {
                    const v = src[i];
                    sum += v;
                    if (v < lows[o]) lows[o] = v;
                    if (v > highs[o]) highs[o] = v;
                }
                acc[o] += sum;
            }
        }
    }
    let min = Infinity;
    let max = -Infinity;
    for (let o = 0; o < acc.length; o++) {
        if (lows[o] < min) min = lows[o];
        if (highs[o] > max) max = highs[o];
    }
    return { min, max };
}

/** Turn block sums into means, dividing by the voxels each block actually covers. */
function normalize(acc: Float32Array, nx: number, ny: number, slices: number): void {
    const dnx = Math.ceil(nx / 4);
    const dny = Math.ceil(ny / 4);
    const dnz = Math.ceil(slices / 4);
    for (let gz = 0; gz < dnz; gz++) {
        const cz = Math.min(4, slices - gz * 4);
        for (let gy = 0; gy < dny; gy++) {
            const cy = Math.min(4, ny - gy * 4);
            const row = (gz * dny + gy) * dnx;
            for (let gx = 0; gx < dnx; gx++) {
                const cx = Math.min(4, nx - gx * 4);
                acc[row + gx] /= cx * cy * cz;
            }
        }
    }
}

// ---- Brick cache (OPFS) ----

/** FileSystemSyncAccessHandle (worker-only API; not in the DOM typings this project uses). */
interface SyncAccessHandle {
    read(buffer: ArrayBufferView, options?: { at?: number }): number;
    write(buffer: ArrayBufferView, options?: { at?: number }): number;
    truncate(size: number): void;
    flush(): void;
    close(): void;
}
type SyncFileHandle = FileSystemFileHandle & { createSyncAccessHandle(): Promise<SyncAccessHandle> };

interface OpenCache {
    key: string;
    dir: FileSystemDirectoryHandle;
    bricks: SyncAccessHandle;
    dims: [number, number, number];
    dataType: VoxelDataType;
    grid: [number, number, number]; // bricks per axis
    brickVoxels: number;
    brickBytes: number;
    layer: VoxelArray | null;       // reusable buffer for one brick layer while writing
}

let cache: OpenCache | null = null;

async function cacheRoot(): Promise<FileSystemDirectoryHandle> {
    const root = await navigator.storage.getDirectory();
    return root.getDirectoryHandle(CACHE_DIR, { create: true });
}

async function openBricks(dir: FileSystemDirectoryHandle): Promise<SyncAccessHandle> {
    const file = await dir.getFileHandle('bricks.bin', { create: true }) as SyncFileHandle;
    return file.createSyncAccessHandle();
}

async function writeFile(dir: FileSystemDirectoryHandle, name: string, data: ArrayBufferView): Promise<void> {
    const file = await dir.getFileHandle(name, { create: true }) as SyncFileHandle;
    const handle = await file.createSyncAccessHandle();
    try {
        handle.truncate(0);
        handle.write(data, { at: 0 });
        handle.flush();
    } finally {
        handle.close();
    }
}

async function readFile(dir: FileSystemDirectoryHandle, name: string): Promise<ArrayBuffer> {
    const file = await dir.getFileHandle(name);
    return (await file.getFile()).arrayBuffer();
}

function describe(key: string, dir: FileSystemDirectoryHandle, bricks: SyncAccessHandle,
    dims: [number, number, number], dataType: VoxelDataType): OpenCache {
    const B = CACHE_BRICK;
    const brickVoxels = B * B * B;
    return {
        key, dir, bricks, dims, dataType,
        grid: [Math.ceil(dims[0] / B), Math.ceil(dims[1] / B), Math.ceil(dims[2] / B)],
        brickVoxels,
        brickBytes: brickVoxels * bytesFor(dataType),
        layer: null,
    };
}

function closeCache(): void {
    try { cache?.bricks.close(); } catch { /* already closed */ }
    cache = null;
}

/** Reorganise one chunk of whole XY slices (one brick layer) into bricks and write it. */
function writeLayer(c: OpenCache, src: VoxelArray, slices: number, layerIndex: number): void {
    const B = CACHE_BRICK;
    const [nx, ny] = c.dims;
    const [nbx, nby] = c.grid;
    const layerVoxels = nbx * nby * c.brickVoxels;
    if (!c.layer) c.layer = allocAs(c.dataType, layerVoxels);
    const layer = c.layer;
    // A short last layer must not keep the previous layer's voxels in its padding.
    if (slices < B) layer.fill(0);
    for (let z = 0; z < slices; z++) {
        for (let y = 0; y < ny; y++) {
            const by = (y / B) | 0;
            const brickRow = by * nbx;
            const inBrick = z * B * B + (y - by * B) * B;
            const rowIn = (z * ny + y) * nx;
            for (let bx = 0; bx < nbx; bx++) {
                const x0 = bx * B;
                const len = Math.min(B, nx - x0);
                const dst = (brickRow + bx) * c.brickVoxels + inBrick;
                const srcStart = rowIn + x0;
                for (let i = 0; i < len; i++) layer[dst + i] = src[srcStart + i];
            }
        }
    }
    c.bricks.write(layer, { at: layerIndex * nbx * nby * c.brickBytes });
}

/** Assemble full-res planes (XZ at y = index, or YZ at x = index) from bricks. */
function readPlanes(c: OpenCache, axis: 'xz' | 'yz', indices: number[]): { index: number; buffer: ArrayBuffer }[] {
    const B = CACHE_BRICK;
    const [nx, ny, nz] = c.dims;
    const [nbx, nby, nbz] = c.grid;
    const width = axis === 'xz' ? nx : ny;
    const planes = new Map<number, VoxelArray>();
    for (const index of indices) planes.set(index, allocAs(c.dataType, width * nz));

    // Planes in the same brick row/column share every brick read.
    const groups = new Map<number, number[]>();
    for (const index of indices) {
        const g = (index / B) | 0;
        if (!groups.has(g)) groups.set(g, []);
        groups.get(g)!.push(index);
    }

    if (axis === 'xz') {
        // Bricks (0..nbx-1, by, bz) are contiguous: one read per bz.
        const run = allocAs(c.dataType, nbx * c.brickVoxels);
        const runBytes = new Uint8Array(run.buffer);
        for (const [by, ys] of groups) {
            for (let bz = 0; bz < nbz; bz++) {
                c.bricks.read(runBytes, { at: ((bz * nby + by) * nbx) * c.brickBytes });
                for (const y of ys) {
                    const plane = planes.get(y)!;
                    const yIn = y - by * B;
                    for (let z = 0; z < B; z++) {
                        const gz = bz * B + z;
                        if (gz >= nz) break;
                        for (let bx = 0; bx < nbx; bx++) {
                            const x0 = bx * B;
                            const len = Math.min(B, nx - x0);
                            const srcStart = bx * c.brickVoxels + z * B * B + yIn * B;
                            const dstStart = gz * nx + x0;
                            for (let i = 0; i < len; i++) plane[dstStart + i] = run[srcStart + i];
                        }
                    }
                }
            }
        }
    } else {
        // Bricks (bx, 0..nby-1, bz) aren't contiguous: one read per brick.
        const brick = allocAs(c.dataType, c.brickVoxels);
        const brickBytes = new Uint8Array(brick.buffer);
        for (const [bx, xs] of groups) {
            for (let bz = 0; bz < nbz; bz++) {
                for (let by = 0; by < nby; by++) {
                    c.bricks.read(brickBytes, { at: ((bz * nby + by) * nbx + bx) * c.brickBytes });
                    const y0 = by * B;
                    const yLen = Math.min(B, ny - y0);
                    for (const x of xs) {
                        const plane = planes.get(x)!;
                        const xIn = x - bx * B;
                        for (let z = 0; z < B; z++) {
                            const gz = bz * B + z;
                            if (gz >= nz) break;
                            const srcBase = z * B * B + xIn;
                            const dstBase = gz * ny + y0;
                            for (let i = 0; i < yLen; i++) plane[dstBase + i] = brick[srcBase + i * B];
                        }
                    }
                }
            }
        }
    }
    return [...planes].map(([index, data]) => ({ index, buffer: data.buffer as ArrayBuffer }));
}

async function handleCache(req: CacheRequest): Promise<CacheResponse> {
    try {
        switch (req.type) {
            case 'cache-begin': {
                closeCache();
                const root = await cacheRoot();
                // Start clean: a partial copy from an interrupted session is never reused.
                await root.removeEntry(req.key, { recursive: true }).catch(() => {});
                const dir = await root.getDirectoryHandle(req.key, { create: true });
                const bricks = await openBricks(dir);
                bricks.truncate(0);
                cache = describe(req.key, dir, bricks, req.dims, req.dataType);
                return { id: req.id, ok: true };
            }
            case 'cache-layer': {
                if (!cache) return { id: req.id, ok: false, error: 'no cache open' };
                try {
                    writeLayer(cache, viewAs(req.buffer, cache.dataType), req.slices, req.layer);
                } catch (err) {
                    // Out of space or storage cleared: drop the partial copy and carry on without it.
                    console.warn('Brick cache write failed; continuing without the cache:', err);
                    const key = cache.key;
                    closeCache();
                    await cacheRoot().then(root => root.removeEntry(key, { recursive: true })).catch(() => {});
                    return { id: req.id, ok: false, error: err instanceof Error ? err.message : String(err) };
                }
                return { id: req.id, ok: true };
            }
            case 'cache-finish': {
                if (!cache) return { id: req.id, ok: false, error: 'no cache open' };
                cache.layer = null;
                cache.bricks.flush();
                await writeFile(cache.dir, 'lowres.bin', new Uint8Array(req.lowRes));
                // Written last: a copy without complete meta is ignored and replaced.
                await writeFile(cache.dir, 'meta.json', new TextEncoder().encode(JSON.stringify(req.meta)));
                return { id: req.id, ok: true };
            }
            case 'cache-attach': {
                closeCache();
                const root = await cacheRoot();
                const dir = await root.getDirectoryHandle(req.key);
                const meta = JSON.parse(new TextDecoder().decode(await readFile(dir, 'meta.json'))) as CacheMeta;
                if (!meta.complete || meta.version !== CACHE_META_VERSION || meta.key !== req.key) {
                    return { id: req.id, ok: false, error: 'cache incomplete or outdated' };
                }
                const lowRes = await readFile(dir, 'lowres.bin');
                const bricks = await openBricks(dir);
                cache = describe(req.key, dir, bricks, meta.dims, meta.dataType);
                meta.lastUsed = Date.now();
                await writeFile(dir, 'meta.json', new TextEncoder().encode(JSON.stringify(meta)));
                return { id: req.id, ok: true, meta, lowRes };
            }
            case 'cache-planes': {
                if (!cache) return { id: req.id, ok: false, error: 'no cache open' };
                return { id: req.id, ok: true, planes: readPlanes(cache, req.axis, req.indices) };
            }
            case 'cache-abandon': {
                const key = cache?.key;
                closeCache();
                if (key) await (await cacheRoot()).removeEntry(key, { recursive: true }).catch(() => {});
                return { id: req.id, ok: true };
            }
        }
    } catch (err) {
        return { id: req.id, ok: false, error: err instanceof Error ? `${err.name}: ${err.message}` : String(err) };
    }
}

// ---- Message loop: strictly in order, so a layer is never written before 'cache-begin' finished ----

let queue: Promise<void> = Promise.resolve();

self.onmessage = (e: MessageEvent<FillSliceRequest | FillChunkRequest | CacheRequest>) => {
    const req = e.data;
    queue = queue.then(async () => {
        const post = (msg: unknown, transfer: Transferable[] = []): void =>
            (self as unknown as Worker).postMessage(msg, transfer);

        if (req.type === 'slice' || req.type === 'chunk') {
            const slices = req.type === 'slice' ? 1 : req.slices;
            const buffer = Array.isArray(req.buffer) ? joinBuffers(req.buffer) : req.buffer;
            const src = viewAs(buffer, req.dataType);
            const lowRes = new Float32Array(Math.ceil(req.nx / 4) * Math.ceil(req.ny / 4) * Math.ceil(slices / 4));
            const extremes = createExtremes(req.dataType, lowRes.length);
            const { min, max } = accumulate(src, req.nx, req.ny, slices, lowRes, extremes);
            normalize(lowRes, req.nx, req.ny, slices);
            const response: FillResponse = { id: req.id, lowRes, extremes, min, max };
            const results = [lowRes.buffer, extremes.min.buffer, extremes.max.buffer];
            if (req.type === 'chunk' && req.returnBuffer) {
                response.buffer = buffer;
                post(response, [...results, buffer]);
            } else {
                post(response, results);
            }
            return;
        }

        const response = await handleCache(req);
        const transfer: Transferable[] = [];
        if (response.ok && response.lowRes) transfer.push(response.lowRes);
        if (response.ok && response.planes) for (const p of response.planes) transfer.push(p.buffer);
        post(response, transfer);
    });
};
