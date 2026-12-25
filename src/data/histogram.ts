import type { BucketHistogram, VoxelTypedArray } from '../types.js';

/** Number of bars in the histogram display. */
const HISTOGRAM_BINS = 256;

/** Map one voxel value to its display bin (the single source of the binning rule). */
function binOf(value: number, min: number, range: number): number {
    const bin = Math.floor(((value - min) / range) * (HISTOGRAM_BINS - 1));
    return Math.max(0, Math.min(HISTOGRAM_BINS - 1, bin));
}

/**
 * Collapse exact per-value counts of integer data (index = voxel value) into
 * display bins for [min, max]. Same result as binning every voxel, in
 * O(number of distinct values) instead of O(voxels).
 */
function binsFromValueCounts(counts: Uint32Array, min: number, max: number): number[] {
    const bins = new Array<number>(HISTOGRAM_BINS).fill(0);
    const range = max - min;
    if (range <= 0) return bins;
    for (let v = 0; v < counts.length; v++) {
        const n = counts[v];
        if (n !== 0) bins[binOf(v, min, range)] += n;
    }
    return bins;
}

/**
 * Regroup a file-provided bucket histogram (e.g. CERA's 65,536 buckets) into
 * display bins for [min, max]. With that many buckets, each bin's edges are
 * off by at most one bucket width, which is invisible at 256 bins.
 */
export function binsFromBucketHistogram(histogram: BucketHistogram, min: number, max: number): number[] {
    const bins = new Array<number>(HISTOGRAM_BINS).fill(0);
    const range = max - min;
    if (range <= 0) return bins;
    const { counts } = histogram;
    const step = (histogram.max - histogram.min) / (counts.length - 1);
    for (let i = 0; i < counts.length; i++) {
        const n = counts[i];
        if (n !== 0) bins[binOf(histogram.min + i * step, min, range)] += n;
    }
    return bins;
}

/**
 * Exact histogram of a full voxel array, computed in slices that yield to the
 * event loop. Integer data counts values first (one table increment per voxel),
 * which is several times faster than binning each voxel. Returns null if
 * `isStale()` reports the volume was replaced while computing.
 */
export async function computeHistogramBins(
    data: VoxelTypedArray,
    min: number,
    max: number,
    isStale: () => boolean,
): Promise<number[] | null> {
    const range = max - min;
    if (range <= 0) return new Array<number>(HISTOGRAM_BINS).fill(0);
    const yieldToUi = (): Promise<void> => new Promise<void>(r => setTimeout(r, 0));

    if (data instanceof Uint8Array || data instanceof Uint16Array) {
        const counts = new Uint32Array(data instanceof Uint8Array ? 256 : 65536);
        const SLICE = 8_000_000;
        for (let start = 0; start < data.length; start += SLICE) {
            const end = Math.min(start + SLICE, data.length);
            for (let i = start; i < end; i++) counts[data[i]]++;
            if (end < data.length) {
                await yieldToUi();
                if (isStale()) return null;
            }
        }
        return binsFromValueCounts(counts, min, max);
    }

    const bins = new Array<number>(HISTOGRAM_BINS).fill(0);
    const SLICE = 4_000_000;
    for (let start = 0; start < data.length; start += SLICE) {
        const end = Math.min(start + SLICE, data.length);
        for (let i = start; i < end; i++) bins[binOf(data[i], min, range)]++;
        if (end < data.length) {
            await yieldToUi();
            if (isStale()) return null;
        }
    }
    return bins;
}
