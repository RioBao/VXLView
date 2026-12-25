import type { ViewAxis } from '../types.js';
import type { MaskVolume } from './MaskTypes.js';

const circleKernelCache = new Map<number, Array<[number, number]>>();

function clampClassId(classId: number, maxClassId: number): number {
    if (!Number.isFinite(classId)) return 0;
    const rounded = Math.round(classId);
    if (rounded < 0) return 0;
    if (rounded > maxClassId) return maxClassId;
    return rounded;
}

function getCircleOffsets(radius: number): Array<[number, number]> {
    const r = Math.max(1, Math.floor(radius));
    const cached = circleKernelCache.get(r);
    if (cached) return cached;

    const rr = r * r;
    const offsets: Array<[number, number]> = [];
    for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) {
            if (dx * dx + dy * dy <= rr) {
                offsets.push([dx, dy]);
            }
        }
    }

    circleKernelCache.set(r, offsets);
    return offsets;
}

function axisSliceBounds(axis: ViewAxis, dimensions: [number, number, number]): number {
    switch (axis) {
        case 'xy': return dimensions[2];
        case 'xz': return dimensions[1];
        case 'yz': return dimensions[0];
    }
}

function mapSliceToVoxel(
    axis: ViewAxis,
    sliceIndex: number,
    sliceX: number,
    sliceY: number,
): [number, number, number] {
    switch (axis) {
        case 'xy': return [sliceX, sliceY, sliceIndex];
        case 'xz': return [sliceX, sliceIndex, sliceY];
        case 'yz': return [sliceIndex, sliceX, sliceY];
    }
}

const OTSU_BINS = 256;

/**
 * Otsu threshold of the image values under one brush stamp (the same circle
 * and slices stampBrush2p5D covers): the value that best splits them into a
 * darker and a brighter class: values below it are the lower class.
 * Returns null when the brush covers no contrast to split.
 */
export function localOtsuThreshold(
    dimensions: [number, number, number],
    axis: ViewAxis,
    sliceIndex: number,
    sliceX: number,
    sliceY: number,
    radius: number,
    sliceRadius: number,
    getValue: (x: number, y: number, z: number) => number | null,
): number | null {
    const cx = Math.floor(sliceX);
    const cy = Math.floor(sliceY);
    const offsets = getCircleOffsets(radius);
    const maxSlices = axisSliceBounds(axis, dimensions);
    const clampedSliceRadius = Math.max(0, Math.floor(sliceRadius));
    const [nx, ny, nz] = dimensions;

    const values: number[] = [];
    let min = Infinity;
    let max = -Infinity;
    for (let ds = -clampedSliceRadius; ds <= clampedSliceRadius; ds++) {
        const s = sliceIndex + ds;
        if (s < 0 || s >= maxSlices) continue;
        for (const [dx, dy] of offsets) {
            const [x, y, z] = mapSliceToVoxel(axis, s, cx + dx, cy + dy);
            if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue;
            const v = getValue(x, y, z);
            if (v == null || !Number.isFinite(v)) continue;
            values.push(v);
            if (v < min) min = v;
            if (v > max) max = v;
        }
    }
    if (!(max > min)) return null;
    return otsuThreshold(values, min, max);
}

/** Otsu threshold of `values` (all within [min, max], max > min) on a 256-bin histogram. */
export function otsuThreshold(values: ArrayLike<number>, min: number, max: number): number {
    const histogram = new Float64Array(OTSU_BINS);
    const scale = OTSU_BINS / (max - min);
    for (let i = 0; i < values.length; i++) {
        histogram[Math.min(OTSU_BINS - 1, Math.floor((values[i] - min) * scale))]++;
    }
    let total = 0;
    let totalSum = 0;
    for (let b = 0; b < OTSU_BINS; b++) {
        total += histogram[b];
        totalSum += b * histogram[b];
    }
    // Maximise the between-class variance over split points after bin t.
    let bestT = 0;
    let bestScore = -1;
    let w0 = 0;
    let sum0 = 0;
    for (let t = 0; t < OTSU_BINS - 1; t++) {
        w0 += histogram[t];
        sum0 += t * histogram[t];
        const w1 = total - w0;
        if (w0 === 0 || w1 === 0) continue;
        const diff = sum0 / w0 - (totalSum - sum0) / w1;
        const score = w0 * w1 * diff * diff;
        if (score > bestScore) {
            bestScore = score;
            bestT = t;
        }
    }
    // Lower edge of the first upper-class bin.
    return min + (bestT + 1) / scale;
}

/**
 * Stamp a circular brush into a segmentation mask.
 * Multi-class friendly via classId (binary uses 0/1).
 *
 * @param eraseFromClassId  When set, only voxels currently holding this class ID are
 *                          written (used to restrict the eraser to the active ROI so
 *                          painting with classId=0 doesn't destroy other ROIs).
 * @param include           When set, only voxels it accepts are written (Otsu brush).
 */
export function stampBrush2p5D(
    mask: MaskVolume,
    axis: ViewAxis,
    sliceIndex: number,
    sliceX: number,
    sliceY: number,
    radius: number,
    classId: number,
    sliceRadius = 0,
    eraseFromClassId?: number,
    onVoxelChanged?: (x: number, y: number, z: number, previousClassId: number, nextClassId: number) => void,
    include?: (x: number, y: number, z: number) => boolean,
): number {
    const cx = Math.floor(sliceX);
    const cy = Math.floor(sliceY);
    const offsets = getCircleOffsets(radius);
    const maxSlices = axisSliceBounds(axis, mask.dimensions);
    const clampedSliceRadius = Math.max(0, Math.floor(sliceRadius));
    const nextClassId = clampClassId(classId, mask.maxClassId);

    let changed = 0;
    for (let ds = -clampedSliceRadius; ds <= clampedSliceRadius; ds++) {
        const s = sliceIndex + ds;
        if (s < 0 || s >= maxSlices) continue;
        for (const [dx, dy] of offsets) {
            const [x, y, z] = mapSliceToVoxel(axis, s, cx + dx, cy + dy);
            if (include && !include(x, y, z)) continue;
            const previousClassId = mask.getVoxel(x, y, z);
            if (previousClassId === nextClassId) continue;
            if (eraseFromClassId != null && previousClassId !== eraseFromClassId) continue;
            if (mask.setVoxel(x, y, z, nextClassId)) {
                changed++;
                onVoxelChanged?.(x, y, z, previousClassId, nextClassId);
            }
        }
    }
    return changed;
}
