import type { ViewAxis, SliceData } from '../types.js';
import type { VolumeData } from './VolumeData.js';

/**
 * Build an upscaled-from-low-res slice for the given axis/index.
 *
 * Used by NetworkVolumeData (remote streaming) and StreamingVolumeData (file
 * slab streaming) as the fallback shown until high-res data arrives. The output
 * is a fresh Float32Array sized to the full-res slice; the low-res volume is
 * sampled with per-axis nearest-neighbour scaling so non-isotropic downsamples
 * work correctly.
 */
export function upscaleLowResSlice(
    axis: ViewAxis,
    index: number,
    lowRes: VolumeData,
    fullDims: [number, number, number],
): SliceData {
    const [nx, ny, nz] = fullDims;
    const [lnx, lny, lnz] = lowRes.dimensions;
    const lowData = lowRes.data;
    const scaleX = nx / lnx;
    const scaleY = ny / lny;
    const scaleZ = nz / lnz;

    if (axis === 'xy') {
        const sliceData = new Float32Array(nx * ny);
        const lz = Math.min(Math.floor(index / scaleZ), lnz - 1);
        for (let y = 0; y < ny; y++) {
            const ly = Math.min(Math.floor(y / scaleY), lny - 1);
            for (let x = 0; x < nx; x++) {
                const lx = Math.min(Math.floor(x / scaleX), lnx - 1);
                sliceData[x + y * nx] = lowData[lx + ly * lnx + lz * lnx * lny];
            }
        }
        return { data: sliceData, width: nx, height: ny, isLowRes: true };
    }
    if (axis === 'xz') {
        const sliceData = new Float32Array(nx * nz);
        const ly = Math.min(Math.floor(index / scaleY), lny - 1);
        for (let z = 0; z < nz; z++) {
            const lz = Math.min(Math.floor(z / scaleZ), lnz - 1);
            for (let x = 0; x < nx; x++) {
                const lx = Math.min(Math.floor(x / scaleX), lnx - 1);
                sliceData[x + z * nx] = lowData[lx + ly * lnx + lz * lnx * lny];
            }
        }
        return { data: sliceData, width: nx, height: nz, isLowRes: true };
    }
    // yz
    const sliceData = new Float32Array(ny * nz);
    const lx = Math.min(Math.floor(index / scaleX), lnx - 1);
    for (let z = 0; z < nz; z++) {
        const lz = Math.min(Math.floor(z / scaleZ), lnz - 1);
        for (let y = 0; y < ny; y++) {
            const ly = Math.min(Math.floor(y / scaleY), lny - 1);
            sliceData[y + z * ny] = lowData[lx + ly * lnx + lz * lnx * lny];
        }
    }
    return { data: sliceData, width: ny, height: nz, isLowRes: true };
}
