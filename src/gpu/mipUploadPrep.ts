/**
 * MIP volume upload preparation — CPU-bound work that runs before any GPU upload.
 *
 * For each volume upload we need:
 *   - The fp16 voxel bytes (uploaded as a `r16float` 3D texture)
 *   - A bricked min/max grid in fp16 (uploaded as a `rg16float` 3D texture)
 *
 * Both are computed directly from the volume's native voxel array (uint8,
 * uint16 or float32) inside a Worker. Converting to a full Float32 copy first
 * would cost 4 bytes per voxel on top of the volume itself.
 */

import type { VoxelTypedArray } from '../types.js';

/** Side of each min/max brick used by MIPRenderer's empty-space skip texture. */
export const MIP_BRICK_SIZE = 8;

export interface MipUploadPrep {
    /** r16float voxel bytes (length = nx * ny * nz * 2). */
    f16: Uint16Array;
    /** rg16float brick min/max bytes (length = bgx * bgy * bgz * 2). */
    brickF16: Uint16Array;
    /** Brick grid dimensions [bgx, bgy, bgz]. */
    brickGrid: [number, number, number];
}

// ---- IEEE-754 fp16 conversion -----------------------------------------------

const FP16_BUF = new ArrayBuffer(4);
const FP16_F32 = new Float32Array(FP16_BUF);
const FP16_I32 = new Int32Array(FP16_BUF);

/**
 * Single-value fp32 → fp16 via bit reinterpretation. Handles ±0, subnormals,
 * Inf, NaN, and rounding-overflow into the exponent. ~10× faster than the
 * Math.log2 / Math.pow form used before.
 */
function f32ToF16(value: number): number {
    FP16_F32[0] = value;
    const x = FP16_I32[0];
    const sign = (x >> 16) & 0x8000;
    const xAbs = x & 0x7fffffff;
    const rawExp = (xAbs >> 23) & 0xff;
    if (rawExp === 0xff) {
        return sign | ((xAbs & 0x007fffff) === 0 ? 0x7c00 : 0x7e00);
    }
    if (rawExp === 0) {
        return sign;
    }
    const exponent = rawExp - 112;
    if (exponent <= 0) {
        if (exponent < -10) return sign;
        const m = (xAbs & 0x007fffff) | 0x00800000;
        const shift = 14 - exponent;
        return sign | ((m + (1 << (shift - 1))) >> shift);
    }
    if (exponent > 30) return sign | 0x7c00;
    return sign | ((xAbs - 0x38000000 + 0x1000) >>> 13);
}

/** Convert a voxel array to Uint16Array fp16 bytes (length-matching). */
export function toFloat16(src: VoxelTypedArray): Uint16Array {
    const dst = new Uint16Array(src.length);
    for (let i = 0; i < src.length; i++) {
        dst[i] = f32ToF16(src[i]);
    }
    return dst;
}

// ---- Brick min/max scan ------------------------------------------------------

/**
 * Build a per-brick min/max grid as fp16 pairs (one (min,max) per B³ brick),
 * stored as a flat Uint16Array of length 2 × bgx × bgy × bgz suitable for an
 * `rg16float` 3D texture. Each brick includes the voxels next to it, which
 * blend into samples near its edge, so the range holds for every sample.
 */
function buildBrickMinMaxF16(
    voxels: VoxelTypedArray,
    dims: [number, number, number],
    B: number = MIP_BRICK_SIZE,
): { data: Uint16Array; grid: [number, number, number] } {
    const [nx, ny, nz] = dims;
    const bgx = Math.ceil(nx / B);
    const bgy = Math.ceil(ny / B);
    const bgz = Math.ceil(nz / B);
    const out = new Uint16Array(bgx * bgy * bgz * 2);

    for (let bz = 0; bz < bgz; bz++) {
        const z0 = Math.max(0, bz * B - 1);
        const z1 = Math.min(bz * B + B + 1, nz);
        for (let by = 0; by < bgy; by++) {
            const y0 = Math.max(0, by * B - 1);
            const y1 = Math.min(by * B + B + 1, ny);
            for (let bx = 0; bx < bgx; bx++) {
                const x0 = Math.max(0, bx * B - 1);
                const x1 = Math.min(bx * B + B + 1, nx);
                let bMin = Infinity;
                let bMax = -Infinity;
                for (let z = z0; z < z1; z++) {
                    for (let y = y0; y < y1; y++) {
                        const rowBase = z * nx * ny + y * nx;
                        for (let x = x0; x < x1; x++) {
                            const v = voxels[rowBase + x];
                            if (v < bMin) bMin = v;
                            if (v > bMax) bMax = v;
                        }
                    }
                }
                const idx = (bz * bgy + by) * bgx + bx;
                out[idx * 2]     = f32ToF16(bMin);
                out[idx * 2 + 1] = f32ToF16(bMax);
            }
        }
    }

    return { data: out, grid: [bgx, bgy, bgz] };
}

/**
 * Run both passes (fp16 conversion + brick min/max scan) and return the byte
 * arrays needed by MIPRenderer's GPU upload. Runs in mipUploadWorker.
 */
export function prepMipUpload(voxels: VoxelTypedArray, dims: [number, number, number]): MipUploadPrep {
    const f16 = toFloat16(voxels);
    const brick = buildBrickMinMaxF16(voxels, dims, MIP_BRICK_SIZE);
    return {
        f16,
        brickF16: brick.data,
        brickGrid: brick.grid,
    };
}
