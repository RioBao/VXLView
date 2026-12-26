import type { VoxelDataType, VoxelTypedArray } from '../types.js';

/**
 * Lowest and highest source voxel behind each voxel of a downsampled volume.
 * Averaging fades thin wires and small pores; projecting these instead keeps
 * them visible (MIP uses `max`, MinIP uses `min`).
 */
export interface Extremes {
    min: VoxelTypedArray;
    max: VoxelTypedArray;
}

/** Room for extremes computed elsewhere. Not filled: that would delay the first image of a large file. */
export function allocateExtremes(dataType: VoxelDataType, length: number): Extremes {
    const VoxelArray = { uint8: Uint8Array, uint16: Uint16Array, float32: Float32Array }[dataType];
    return { min: new VoxelArray(length), max: new VoxelArray(length) };
}

/** Extremes of no voxels yet: any voxel added replaces the initial values. */
export function createExtremes(dataType: VoxelDataType, length: number): Extremes {
    const extremes = allocateExtremes(dataType, length);
    extremes.min.fill({ uint8: 255, uint16: 65535, float32: Infinity }[dataType]);
    if (dataType === 'float32') extremes.max.fill(-Infinity);
    return extremes;
}

/** Add one XY slice to the downsampled plane that starts at `offset`. */
export function addSliceExtremes(
    { min, max }: Extremes, offset: number,
    slice: VoxelTypedArray, nx: number, ny: number, scale: number,
): void {
    const width = Math.ceil(nx / scale);
    for (let y = 0, i = 0; y < ny; y++) {
        let o = offset + Math.floor(y / scale) * width;
        for (let x0 = 0; x0 < nx; x0 += scale, o++) {
            const end = i + Math.min(scale, nx - x0);
            let lo = min[o];
            let hi = max[o];
            for (; i < end; i++) {
                const v = slice[i];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            min[o] = lo;
            max[o] = hi;
        }
    }
}

/** Extremes of a volume in memory, yielding regularly so the UI stays responsive. */
export async function volumeExtremes(
    data: VoxelTypedArray, [nx, ny, nz]: [number, number, number], scale: number,
): Promise<Extremes> {
    const dataType = data instanceof Uint8Array ? 'uint8' : data instanceof Uint16Array ? 'uint16' : 'float32';
    const planeVoxels = Math.ceil(nx / scale) * Math.ceil(ny / scale);
    const extremes = createExtremes(dataType, planeVoxels * Math.ceil(nz / scale));
    const slicesPerYield = Math.max(1, Math.floor(16_000_000 / (nx * ny)));
    for (let z = 0; z < nz; z++) {
        addSliceExtremes(extremes, Math.floor(z / scale) * planeVoxels, data.subarray(z * nx * ny, (z + 1) * nx * ny), nx, ny, scale);
        if ((z + 1) % slicesPerYield === 0) await new Promise<void>(resolve => setTimeout(resolve, 0));
    }
    return extremes;
}
