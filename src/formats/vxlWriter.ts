/**
 * VXL writer — shared by the browser pack worker and the CLI packer.
 *
 * Produces the file as a sequence of byte chunks in file order, so it can be
 * streamed straight into a multipart upload or a file without ever holding
 * the whole output. The source is read through VxlLevelSource, which only has
 * to hand out runs of XY slices; it may be an in-memory array or a file far
 * larger than memory.
 *
 * The xz and yz stacks are transposes of the volume. They are built in bands
 * of whole slices that fit the memory budget; each band takes one pass over
 * the level's XY slices. A level that fits the budget needs one pass per
 * axis; a 4 GB volume with a 256 MB budget needs 16.
 */

import type { ViewAxis, VoxelDataType, VoxelTypedArray } from '../types.js';
import { downsample2x } from '../data/downsample.js';
import {
    VXL_AXES,
    bytesPerVoxel,
    encodeVxlPrefix,
    layoutVxl,
    voxelDataTypeToVxlDtype,
    type Dims,
    type VxlContainer,
} from './vxl.js';

/** One resolution level of the volume being written. */
export interface VxlLevelSource {
    dims: Dims;
    /**
     * XY slices [z0, z1) as one array of the file's voxel type, row-major.
     * May return a view; the writer doesn't keep it past the next call.
     */
    readSlices(z0: number, z1: number): VoxelTypedArray | Promise<VoxelTypedArray>;
}

export interface VxlWriteOptions {
    dataType: VoxelDataType;
    spacing: Dims;
    spacingUnknown?: boolean;
    valueMin: number;
    valueMax: number;
    /** Stacks to store: all three for streaming over HTTP, ['xy'] for files that are read whole. */
    axes: readonly ViewAxis[];
    /** Smallest level first; the last one is full resolution. */
    levels: VxlLevelSource[];
    /** Voxel bytes held at once while building xz/yz stacks. Default 256 MB. */
    bandBytes?: number;
    /** XY slices are read from the source in runs of about this size. Default 64 MB. */
    readRunBytes?: number;
    /** Called with bytes written so far and the total. */
    onProgress?: (written: number, total: number) => void;
}

const DEFAULT_BAND_BYTES = 256 * 1024 * 1024;
const DEFAULT_READ_RUN_BYTES = 64 * 1024 * 1024;
/** Output chunks are at most this big. */
const OUTPUT_CHUNK_BYTES = 16 * 1024 * 1024;
/** Pyramids stop at the first level whose smallest dimension is at most this. */
const SMALLEST_LEVEL_DIM = 64;

export function allocVoxels(dataType: VoxelDataType, length: number): VoxelTypedArray {
    if (dataType === 'uint8') return new Uint8Array(length);
    if (dataType === 'uint16') return new Uint16Array(length);
    return new Float32Array(length);
}

/** A level whose voxels are in memory, in RAW (xy stack) order. */
export function memoryLevel(data: VoxelTypedArray, dims: Dims): VxlLevelSource {
    const sliceVoxels = dims[0] * dims[1];
    return { dims, readSlices: (z0, z1) => data.subarray(z0 * sliceVoxels, z1 * sliceVoxels) };
}

/** Header + level table and the exact file size for a set of levels. */
export function planVxl(
    opts: Pick<VxlWriteOptions, 'dataType' | 'spacing' | 'spacingUnknown' | 'valueMin' | 'valueMax' | 'axes'>,
    levelDims: Dims[],
): { container: VxlContainer; totalBytes: number } {
    const { levels, totalBytes } = layoutVxl(levelDims, opts.axes, bytesPerVoxel(opts.dataType));
    const container: VxlContainer = {
        dtype: voxelDataTypeToVxlDtype(opts.dataType),
        dims: levelDims[levelDims.length - 1],
        spacing: opts.spacing,
        spacingUnknown: opts.spacingUnknown,
        valueMin: opts.valueMin,
        valueMax: opts.valueMax,
        levels,
    };
    return { container, totalBytes };
}

/** Write the file as chunks in file order. Each chunk is a fresh buffer the caller may transfer. */
export async function* writeVxl(opts: VxlWriteOptions): AsyncGenerator<Uint8Array> {
    const { dataType, levels } = opts;
    const bpv = bytesPerVoxel(dataType);
    const bandBytes = opts.bandBytes ?? DEFAULT_BAND_BYTES;
    const { container, totalBytes } = planVxl(opts, levels.map(l => l.dims));
    let written = 0;
    const emit = (chunk: Uint8Array): Uint8Array => {
        written += chunk.byteLength;
        opts.onProgress?.(written, totalBytes);
        return chunk;
    };
    /** Copy `voxels` out in chunks of at most OUTPUT_CHUNK_BYTES. */
    function* chunksOf(voxels: VoxelTypedArray): Generator<Uint8Array> {
        const bytes = new Uint8Array(voxels.buffer, voxels.byteOffset, voxels.byteLength);
        for (let pos = 0; pos < bytes.byteLength; pos += OUTPUT_CHUNK_BYTES) {
            yield emit(bytes.slice(pos, Math.min(bytes.byteLength, pos + OUTPUT_CHUNK_BYTES)));
        }
    }

    yield emit(new Uint8Array(encodeVxlPrefix(container)));

    for (const level of levels) {
        const [nx, ny, nz] = level.dims;
        const sliceVoxels = nx * ny;
        const runSlices = Math.max(1, Math.floor((opts.readRunBytes ?? DEFAULT_READ_RUN_BYTES) / (sliceVoxels * bpv)));

        for (const axis of VXL_AXES) {
            if (!opts.axes.includes(axis)) continue;

            if (axis === 'xy') {
                for (let z0 = 0; z0 < nz; z0 += runSlices) {
                    yield* chunksOf(await level.readSlices(z0, Math.min(nz, z0 + runSlices)));
                }
                continue;
            }

            // xz: bands of y, each plane nx × nz. yz: bands of x, each plane ny × nz.
            const extent = axis === 'xz' ? ny : nx;
            const planeVoxels = (axis === 'xz' ? nx : ny) * nz;
            const bandPlanes = Math.max(1, Math.min(extent, Math.floor(bandBytes / (planeVoxels * bpv))));
            const band = allocVoxels(dataType, bandPlanes * planeVoxels);
            for (let p0 = 0; p0 < extent; p0 += bandPlanes) {
                const planes = Math.min(bandPlanes, extent - p0);
                for (let z0 = 0; z0 < nz; z0 += runSlices) {
                    const z1 = Math.min(nz, z0 + runSlices);
                    const src = await level.readSlices(z0, z1);
                    for (let z = z0; z < z1; z++) {
                        const sliceBase = (z - z0) * sliceVoxels;
                        if (axis === 'xz') {
                            for (let p = 0; p < planes; p++) {
                                const row = sliceBase + (p0 + p) * nx;
                                band.set(src.subarray(row, row + nx), p * planeVoxels + z * nx);
                            }
                        } else {
                            for (let y = 0; y < ny; y++) {
                                const row = sliceBase + y * nx + p0;
                                const dst = z * ny + y;
                                for (let p = 0; p < planes; p++) band[p * planeVoxels + dst] = src[row + p];
                            }
                        }
                    }
                }
                yield* chunksOf(band.subarray(0, planes * planeVoxels));
            }
        }
    }
}

// ---- Pyramid ------------------------------------------------------------------

function halve(dims: Dims): Dims {
    return [Math.ceil(dims[0] / 2), Math.ceil(dims[1] / 2), Math.ceil(dims[2] / 2)];
}

/**
 * Dimensions of the levels below full resolution, smallest first. The first
 * level below full is `firstScale` times smaller (2, or 4 when the 2x level
 * wouldn't fit in memory); each further level halves, down to a smallest
 * dimension of at most 64. There is always at least one level.
 */
export function pyramidDims(fullDims: Dims, firstScale: number): Dims[] {
    let cur = fullDims;
    for (let s = firstScale; s > 1; s /= 2) cur = halve(cur);
    const out: Dims[] = [cur];
    while (Math.min(...cur) > SMALLEST_LEVEL_DIM) {
        cur = halve(cur);
        out.unshift(cur);
    }
    return out;
}

/** Convert averaged (float) voxels back to the file's type; integers are rounded. */
function toNative(data: Float32Array, dataType: VoxelDataType): VoxelTypedArray {
    if (dataType === 'float32') return data;
    const out = allocVoxels(dataType, data.length);
    for (let i = 0; i < data.length; i++) out[i] = Math.round(data[i]);
    return out;
}

/**
 * Box-filter the full-resolution level down by `scale` (a power of two) while
 * streaming through it once, `scale` slices at a time.
 */
export async function downsampleLevel(full: VxlLevelSource, scale: number): Promise<{ data: Float32Array; dims: Dims }> {
    const [nx, ny, nz] = full.dims;
    let dims = full.dims;
    for (let s = scale; s > 1; s /= 2) dims = halve(dims);
    const planeVoxels = dims[0] * dims[1];
    const data = new Float32Array(planeVoxels * dims[2]);
    for (let dz = 0; dz < dims[2]; dz++) {
        const z0 = dz * scale;
        const z1 = Math.min(nz, z0 + scale);
        let slab: { data: VoxelTypedArray; dims: Dims } = { data: await full.readSlices(z0, z1), dims: [nx, ny, z1 - z0] };
        for (let s = scale; s > 1; s /= 2) slab = downsample2x(slab.data, slab.dims);
        // A short last slab can halve to one plane early; later passes keep it at one.
        data.set(slab.data.subarray(0, planeVoxels), dz * planeVoxels);
    }
    return { data, dims };
}

/**
 * Build the levels below full resolution, smallest first, as in-memory level
 * sources. `start` is the largest of them (already downsampled from the full
 * volume by `firstScale`); the rest are halved from it.
 */
export function buildPyramid(
    start: { data: Float32Array; dims: Dims },
    dataType: VoxelDataType,
): VxlLevelSource[] {
    const levels: VxlLevelSource[] = [memoryLevel(toNative(start.data, dataType), start.dims)];
    let cur = start;
    while (Math.min(...cur.dims) > SMALLEST_LEVEL_DIM) {
        cur = downsample2x(cur.data, cur.dims);
        levels.unshift(memoryLevel(toNative(cur.data, dataType), cur.dims));
    }
    return levels;
}

/**
 * Largest-first choice of how much smaller the first level below full
 * resolution is: 2x when that level (as float32) fits `maxBytes`, else 4x, 8x...
 */
export function chooseFirstScale(fullDims: Dims, maxBytes: number): number {
    let scale = 2;
    let dims = halve(fullDims);
    while (dims[0] * dims[1] * dims[2] * 4 > maxBytes && Math.min(...dims) > SMALLEST_LEVEL_DIM) {
        scale *= 2;
        dims = halve(dims);
    }
    return scale;
}
