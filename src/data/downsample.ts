/**
 * Volume downsampling helpers — shared by VolumeData, BrowserVxlPacker, and
 * the MIP pyramid generator. One canonical implementation, honest naming.
 *
 * The previous in-tree copies described themselves as "box-filter" or
 * "anti-aliased" but only sampled the 2 corners along each axis (8 of 64
 * voxels for scale=4). For scale=2 that's equivalent to a real box filter;
 * for scale=4 it isn't. This file implements a real 2× box filter and
 * multi-pass for higher integer scales — exact box filter at every step.
 */

/** Voxel arrays the 2x pass can read directly, without widening to Float32 first. */
type VoxelSource = Float32Array | Uint16Array | Uint8Array;

/** Compute one destination z-plane of a 2x box-filter downsample. */
function downsample2xPlane(
    src: VoxelSource,
    dims: [number, number, number],
    dst: Float32Array,
    dz: number,
): void {
    const [nx, ny, nz] = dims;
    const dnx = Math.ceil(nx / 2);
    const dny = Math.ceil(ny / 2);
    const nxny = nx * ny;
    const z0 = dz * 2;
    const z1 = Math.min(z0 + 2, nz);
    const dzOff = dz * dnx * dny;
    for (let dy = 0; dy < dny; dy++) {
        const y0 = dy * 2;
        const y1 = Math.min(y0 + 2, ny);
        const dstRow = dzOff + dy * dnx;
        for (let dx = 0; dx < dnx; dx++) {
            const x0 = dx * 2;
            const x1 = Math.min(x0 + 2, nx);

            let sum = 0;
            let count = 0;
            for (let z = z0; z < z1; z++) {
                const zOff = z * nxny;
                for (let y = y0; y < y1; y++) {
                    const rowOff = zOff + y * nx;
                    for (let x = x0; x < x1; x++) {
                        sum += src[rowOff + x];
                        count++;
                    }
                }
            }
            dst[dstRow + dx] = sum / count;
        }
    }
}

function downsampledDims(dims: [number, number, number]): [number, number, number] {
    return [Math.ceil(dims[0] / 2), Math.ceil(dims[1] / 2), Math.ceil(dims[2] / 2)];
}

/**
 * 2× box-filter downsample. Each destination voxel is the arithmetic mean of
 * the (up to) 2×2×2 source voxels it covers. Edge voxels that fall outside the
 * source volume are excluded from the average (giving correct results on
 * odd-sized inputs).
 */
export function downsample2x(
    src: VoxelSource,
    dims: [number, number, number],
): { data: Float32Array; dims: [number, number, number] } {
    const outDims = downsampledDims(dims);
    const dst = new Float32Array(outDims[0] * outDims[1] * outDims[2]);
    for (let dz = 0; dz < outDims[2]; dz++) downsample2xPlane(src, dims, dst, dz);
    return { data: dst, dims: outDims };
}

/**
 * Same result as downsample2x, but reads uint8/uint16 sources directly and
 * yields to the event loop between groups of planes, so a full-resolution
 * pass over a large volume doesn't freeze the UI. `onProgress` gets 0..100.
 */
export async function downsample2xAsync(
    src: VoxelSource,
    dims: [number, number, number],
    onProgress?: (pct: number) => void,
): Promise<{ data: Float32Array; dims: [number, number, number] }> {
    const outDims = downsampledDims(dims);
    const dst = new Float32Array(outDims[0] * outDims[1] * outDims[2]);
    // ~16M source voxels per group keeps each blocking stretch well under 100 ms.
    const planesPerYield = Math.max(1, Math.floor(16_000_000 / Math.max(1, dims[0] * dims[1] * 2)));
    for (let dz = 0; dz < outDims[2]; dz++) {
        downsample2xPlane(src, dims, dst, dz);
        if ((dz + 1) % planesPerYield === 0 && dz + 1 < outDims[2]) {
            onProgress?.(Math.round(((dz + 1) / outDims[2]) * 100));
            await new Promise<void>(r => setTimeout(r, 0));
        }
    }
    onProgress?.(100);
    return { data: dst, dims: outDims };
}

/**
 * Multi-pass box-filter downsample. `scale` must be a power of two (>= 1).
 * scale=1 returns the input unchanged; scale=2 calls downsample2x once;
 * scale=4 calls it twice (mathematically a real 4× box filter).
 *
 * `onProgress` receives a 0..100 percentage after each 2× pass.
 */
export function downsamplePow2(
    src: Float32Array,
    dims: [number, number, number],
    scale: number,
    onProgress?: (pct: number) => void,
): { data: Float32Array; dims: [number, number, number] } {
    if (!Number.isFinite(scale) || scale < 2) {
        return { data: src, dims };
    }
    const passes = Math.log2(scale);
    if (!Number.isInteger(passes)) {
        throw new Error(`downsamplePow2: scale must be a power of two (got ${scale})`);
    }
    let cur = { data: src, dims };
    for (let i = 0; i < passes; i++) {
        cur = downsample2x(cur.data, cur.dims);
        onProgress?.(Math.round(((i + 1) / passes) * 100));
    }
    return cur;
}
