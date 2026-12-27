import type { VolumeMetadata, VoxelDataType, VoxelTypedArray, SliceData, ViewAxis } from '../types.js';
import { VolumeData } from './VolumeData.js';
import { upscaleLowResSlice } from './upscaleLowRes.js';
import {
    type VxlContainer,
    type VxlLevel,
    bytesPerVoxel,
    sliceByteRange,
    sliceShape,
    stackBytes,
    vxlDtypeToVoxelDataType,
} from '../formats/vxl.js';

/** Memory for fetched slices (all axes and levels), least recently used evicted first. */
const SLICE_CACHE_BUDGET_BYTES = 384 * 1024 * 1024;
/** Neighbouring slices fetched ahead on each side of the current one, by total size and count. */
const PREFETCH_BYTES_PER_SIDE = 24 * 1024 * 1024;
const MAX_PREFETCH_RADIUS = 8;
/** Prefetch requests in flight at once; the rest of the connection pool stays free for slices on screen. */
const MAX_CONCURRENT_PREFETCH = 3;
/**
 * A full-resolution slice bigger than this is preceded by a coarser one of at
 * most COARSE_SLICE_MAX_BYTES, so something sharper than the preview shows
 * within a fraction of the full download.
 */
const COARSE_SLICE_MIN_FULL_BYTES = 4 * 1024 * 1024;
const COARSE_SLICE_MAX_BYTES = 1024 * 1024;
/**
 * The in-memory preview volume (3D view, slice fallback) is upgraded in two steps,
 * each to the largest level under its limit: one that is there at once, then a sharp one.
 */
const PREVIEW_MAX_BYTES = [3e6, 40e6];
/** Upscaled fallback slices kept for re-renders (each is a full-size Float32Array). */
const MAX_DISPLAY_CACHE_ENTRIES = 32;
/**
 * Low-res upgrades wait this long for the views to request their slices,
 * then run once none of those is in flight: slices on screen get the bandwidth first.
 */
const LOW_RES_UPGRADE_DELAY_MS = 400;
/** Slices that are passed faster than this, while scrolling or gliding to a note, are not requested. */
const SETTLE_MS = 80;
const FETCH_RETRY_DELAYS_MS = [250, 1000, 3000]; // backoff for transient Range failures

function viewVoxels(buffer: ArrayBuffer, dataType: VoxelDataType): VoxelTypedArray {
    if (dataType === 'uint8') return new Uint8Array(buffer);
    if (dataType === 'uint16') return new Uint16Array(buffer);
    return new Float32Array(buffer);
}

/** Resolve after `ms`, or reject with the signal's reason if it aborts first. */
function abortableDelay(ms: number, signal: AbortSignal): Promise<void> {
    return new Promise((resolve, reject) => {
        if (signal.aborted) { reject(signal.reason); return; }
        const onAbort = (): void => { clearTimeout(timer); reject(signal.reason); };
        const timer = setTimeout(() => {
            signal.removeEventListener('abort', onAbort);
            resolve();
        }, ms);
        signal.addEventListener('abort', onAbort, { once: true });
    });
}

interface CachedSlice {
    data: VoxelTypedArray;
    width: number;
    height: number;
}

interface SliceFetch {
    abort: AbortController;
    axis: ViewAxis;
    level: number;
    index: number;
    /** Fetched ahead of the user; cancelled when it falls out of the prefetch window. */
    prefetch: boolean;
}

/**
 * A .vxl volume streamed over HTTP Range requests from static storage.
 *
 * The file stores every resolution level as slice stacks per axis (see
 * formats/vxl.ts), so the slice on screen is one request of exactly its own
 * bytes, whatever the axis. This class keeps:
 *
 *   - a small low-res volume in memory (3D view, and the fallback shown until
 *     a slice arrives). It starts as the file's smallest level, which the
 *     loader gets in its first request, and is upgraded in the background;
 *   - an LRU cache of fetched slices in their native voxel type;
 *   - the fetches in flight: the current slice per axis, plus a window of
 *     neighbours once the user scrolls an axis.
 */
export class NetworkVolumeData {
    readonly isStreaming = true;
    readonly dimensions: [number, number, number];
    readonly dataType: VoxelDataType;
    readonly spacing: [number, number, number];
    readonly metadata: VolumeMetadata;
    readonly min: number;
    readonly max: number;

    /**
     * Changes whenever the content any slice would return may have changed.
     * The renderer re-extracts and re-uploads a slice only when this (or the
     * slice index) differs from what it last drew.
     */
    dataGeneration = 0;

    /** Fired when data for the slice at `index` arrived — ViewerApp re-renders that axis. */
    onSliceReady: ((axis: ViewAxis, index: number) => void) | null = null;
    /** Fired when the in-memory low-res volume was replaced by a finer one. */
    onLowResUpgraded: (() => void) | null = null;

    private readonly container: VxlContainer;
    private readonly baseUrl: string;
    private readonly bpv: number;
    private readonly fullLevel: number;
    private lowRes: VolumeData | null;
    private lowResLevel: number;

    private readonly slices = new Map<string, CachedSlice>();
    private sliceCacheBytes = 0;
    private readonly inFlight = new Map<string, SliceFetch>();
    /** Upscaled fallback slices, so re-renders don't rebuild them. */
    private readonly displayCache = new Map<string, SliceData>();
    /** Slice each axis last asked for; coarse slices repaint through it. */
    private readonly currentIndex: Record<ViewAxis, number> = { xy: -1, xz: -1, yz: -1 };
    private readonly prefetchCenter: Record<ViewAxis, number> = { xy: -1, xz: -1, yz: -1 };

    /** When each axis last moved, and the timer that requests its slice once it stops. */
    private readonly movedAt: Record<ViewAxis, number> = { xy: 0, xz: 0, yz: 0 };
    private readonly settleTimers: Partial<Record<ViewAxis, ReturnType<typeof setTimeout>>> = {};
    private upgradeTimer: ReturnType<typeof setTimeout> | null = null;
    private upgrading = false;
    private readonly globalAbort = new AbortController();
    private disposed = false;

    /**
     * @param lowRes       the level at `lowResLevel`
     * @param lowResLevel  index into container.levels
     */
    constructor(container: VxlContainer, baseUrl: string, lowRes: VolumeData, lowResLevel: number) {
        this.container = container;
        this.baseUrl = baseUrl;
        this.lowRes = lowRes;
        this.lowResLevel = lowResLevel;
        this.fullLevel = container.levels.length - 1;

        this.dimensions = container.dims;
        this.dataType = vxlDtypeToVoxelDataType(container.dtype);
        this.bpv = bytesPerVoxel(this.dataType);
        this.spacing = container.spacing;
        this.min = container.valueMin;
        this.max = container.valueMax;
        this.metadata = {
            dimensions: container.dims,
            dataType: this.dataType,
            spacing: container.spacing,
            spacingUnknown: container.spacingUnknown || undefined,
            min: container.valueMin,
            max: container.valueMax,
        };
        this.upgradeTimer = setTimeout(() => {
            this.upgradeTimer = null;
            this.maybeUpgradeLowRes();
        }, LOW_RES_UPGRADE_DELAY_MS);
    }

    /** The URL this volume was loaded from — used by the share flow to avoid re-uploading. */
    get sourceUrl(): string { return this.baseUrl; }

    // ---- Public API (matches VolumeData / StreamingVolumeData) ---------------

    /** Sync: the full-res slice if cached, else the best coarser data available (flagged isLowRes). */
    getSlice(axis: ViewAxis, index: number): SliceData {
        if (this.disposed) return this.emptySlice(axis);
        const full = this.touch(this.key(this.fullLevel, axis, index));
        if (full) return { data: full.data, width: full.width, height: full.height };

        // A coarser slice fetched for this position beats the in-memory preview.
        for (let level = this.fullLevel - 1; level > this.lowResLevel; level--) {
            const levelIndex = this.levelIndex(level, axis, index);
            const coarse = this.touch(this.key(level, axis, levelIndex));
            if (coarse) return this.upscaledSlice(`${level}:${axis}:${levelIndex}>${index}`, coarse, axis);
        }
        return this.lowResSlice(axis, index);
    }

    /**
     * Slice for drawing only. Like getSlice(), but a coarser stand-in is
     * returned at its own size (with displayWidth/Height) for the GPU to
     * stretch, instead of being upscaled to full size on the CPU.
     */
    getRenderSlice(axis: ViewAxis, index: number): SliceData {
        if (this.disposed) return this.emptySlice(axis);
        const full = this.touch(this.key(this.fullLevel, axis, index));
        if (full) return { data: full.data, width: full.width, height: full.height };

        const { width: displayWidth, height: displayHeight, count } = sliceShape(axis, this.dimensions);
        for (let level = this.fullLevel - 1; level > this.lowResLevel; level--) {
            const coarse = this.touch(this.key(level, axis, this.levelIndex(level, axis, index)));
            if (coarse) {
                return { data: coarse.data, width: coarse.width, height: coarse.height, isLowRes: true, displayWidth, displayHeight };
            }
        }
        const lr = this.lowRes;
        if (!lr) return this.emptySlice(axis);
        const lowCount = sliceShape(axis, lr.dimensions).count;
        const slice = lr.getSlice(axis, Math.min(lowCount - 1, Math.floor((index * lowCount) / count)));
        return { data: slice.data, width: slice.width, height: slice.height, isLowRes: true, displayWidth, displayHeight };
    }

    /**
     * Async: start fetching the slice and return what is available now. When
     * data arrives, onSliceReady fires and the caller re-renders via getSlice.
     */
    getSliceAsync(axis: ViewAxis, index: number): Promise<SliceData> {
        if (this.disposed) return Promise.resolve(this.emptySlice(axis));
        this.requestSlice(axis, index);
        return Promise.resolve(this.getSlice(axis, index));
    }

    /** True when the full-resolution slice is in the cache. */
    isSliceCached(axis: ViewAxis, index: number): boolean {
        return this.slices.has(this.key(this.fullLevel, axis, index));
    }

    /** Return the low-res volume for MIP rendering. */
    getMIPVolume(): VolumeData {
        const lr = this.lowRes;
        if (!lr) throw new Error('NetworkVolumeData has been disposed');
        return lr;
    }

    /**
     * Fetch the neighbours of the current slice, nearest first. Runs once the
     * current slice itself is in, and tops itself up as slices arrive.
     */
    prefetch(axis: ViewAxis, index: number): void {
        if (this.disposed || !this.fullLevelEntry.offsets[axis]) return;
        this.prefetchCenter[axis] = index;
        if (this.settleTimers[axis] !== undefined) return;
        const { width, height, count } = sliceShape(axis, this.dimensions);
        const radius = Math.max(1, Math.min(MAX_PREFETCH_RADIUS,
            Math.floor(PREFETCH_BYTES_PER_SIDE / (width * height * this.bpv))));

        let active = 0;
        for (const [key, fetch] of this.inFlight) {
            if (!fetch.prefetch) continue;
            if (fetch.axis === axis && Math.abs(fetch.index - index) > radius) {
                fetch.abort.abort();
                this.inFlight.delete(key);
            } else {
                active++;
            }
        }
        if (!this.isSliceCached(axis, index)) return; // the slice on screen comes first

        for (let d = 1; d <= radius && active < MAX_CONCURRENT_PREFETCH; d++) {
            for (const neighbour of [index + d, index - d]) {
                if (neighbour < 0 || neighbour >= count || active >= MAX_CONCURRENT_PREFETCH) continue;
                if (this.startFetch(this.fullLevel, axis, neighbour, true)) active++;
            }
        }
    }

    /** Fetch the stored level closest to the requested scale as an in-memory volume. */
    async createDownsampledVolume(
        scale: number,
        onProgress?: (progress: number) => void,
    ): Promise<VolumeData | null> {
        if (this.disposed) return null;
        const targetNx = Math.ceil(this.dimensions[0] / scale);
        let best = -1;
        let bestDiff = Infinity;
        for (let i = 0; i < this.fullLevel; i++) {
            const diff = Math.abs(this.container.levels[i].dims[0] - targetNx);
            if (diff < bestDiff) { bestDiff = diff; best = i; }
        }
        if (best < 0) return null;

        onProgress?.(10);
        try {
            const volume = await this.fetchLevelVolume(best);
            onProgress?.(100);
            return volume;
        } catch (e) {
            if (!this.disposed) console.warn('NetworkVolumeData.createDownsampledVolume failed:', e);
            return null;
        }
    }

    canEnhance3D(): boolean {
        const [nx, ny, nz] = this.dimensions;
        return nx > 1 && ny > 1 && nz > 1 && this.fullLevel > 0;
    }

    /** Exact value when the XY slice at `z` is cached; otherwise from the low-res volume. */
    getValue(x: number, y: number, z: number): number | null {
        const [nx, ny, nz] = this.dimensions;
        if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return null;
        const slice = this.slices.get(this.key(this.fullLevel, 'xy', z));
        if (slice) return slice.data[x + y * nx];
        const lr = this.lowRes;
        if (!lr) return null;
        const [lnx, lny, lnz] = lr.dimensions;
        const lx = Math.min(Math.floor(x / (nx / lnx)), lnx - 1);
        const ly = Math.min(Math.floor(y / (ny / lny)), lny - 1);
        const lz = Math.min(Math.floor(z / (nz / lnz)), lnz - 1);
        return lr.getValue(lx, ly, lz);
    }

    getInfo(): {
        dimensions: [number, number, number];
        dataType: string;
        spacing: [number, number, number];
        range: [number, number];
        totalVoxels: number;
        memorySizeMB: string;
    } {
        const [nx, ny, nz] = this.dimensions;
        const totalVoxels = nx * ny * nz;
        return {
            dimensions: this.dimensions,
            dataType: this.dataType,
            spacing: this.spacing,
            range: [this.min, this.max],
            totalVoxels,
            memorySizeMB: ((totalVoxels * this.bpv) / (1024 * 1024)).toFixed(2),
        };
    }

    isSingleSlice(): boolean { return this.dimensions[2] === 1; }
    isRGB(): boolean { return false; }
    getChannelLabel(_zIndex: number): string | null { return null; }

    dispose(): void {
        this.disposed = true;
        if (this.upgradeTimer !== null) clearTimeout(this.upgradeTimer);
        for (const timer of Object.values(this.settleTimers)) clearTimeout(timer);
        this.globalAbort.abort();
        for (const fetch of this.inFlight.values()) fetch.abort.abort();
        this.inFlight.clear();
        this.slices.clear();
        this.sliceCacheBytes = 0;
        this.displayCache.clear();
        this.onSliceReady = null;
        this.onLowResUpgraded = null;
        this.lowRes = null;
    }

    // ---- Slice fetching ------------------------------------------------------

    private get fullLevelEntry(): VxlLevel {
        return this.container.levels[this.fullLevel];
    }

    private key(level: number, axis: ViewAxis, index: number): string {
        return `${level}:${axis}:${index}`;
    }

    /** Slice index at `level` that covers full-resolution slice `index`. */
    private levelIndex(level: number, axis: ViewAxis, index: number): number {
        const fullCount = sliceShape(axis, this.dimensions).count;
        const count = sliceShape(axis, this.container.levels[level].dims).count;
        return Math.min(count - 1, Math.floor((index * count) / fullCount));
    }

    /** Cache lookup that marks the slice as recently used. */
    private touch(key: string): CachedSlice | undefined {
        const slice = this.slices.get(key);
        if (slice) {
            this.slices.delete(key);
            this.slices.set(key, slice);
        }
        return slice;
    }

    private store(key: string, slice: CachedSlice): void {
        if (!this.slices.has(key)) this.sliceCacheBytes += slice.data.byteLength;
        this.dataGeneration++;
        this.slices.delete(key);
        this.slices.set(key, slice);
        for (const [oldKey, old] of this.slices) {
            if (this.sliceCacheBytes <= SLICE_CACHE_BUDGET_BYTES || oldKey === key) break;
            this.slices.delete(oldKey);
            this.sliceCacheBytes -= old.data.byteLength;
        }
    }

    /**
     * The user is looking at `index`: fetch it (with a quick coarser slice
     * first when the full one is large) and drop fetches for slices this axis
     * has moved away from. onSliceReady fires as data arrives.
     */
    requestSlice(axis: ViewAxis, index: number): void {
        if (this.disposed || this.isSliceCached(axis, index)) return;
        if (index !== this.currentIndex[axis]) {
            const now = performance.now();
            const passing = now - this.movedAt[axis] < SETTLE_MS;
            this.movedAt[axis] = now;
            this.currentIndex[axis] = index;
            clearTimeout(this.settleTimers[axis]);
            this.settleTimers[axis] = passing ? setTimeout(() => {
                this.settleTimers[axis] = undefined;
                this.requestSlice(axis, index);
            }, SETTLE_MS) : undefined;
        }

        // Coarse level: the finest one whose slice is small, if finer than the preview.
        let coarseLevel = -1;
        const fullRange = sliceByteRange(this.fullLevelEntry, axis, index, this.bpv);
        if (fullRange && fullRange.length > COARSE_SLICE_MIN_FULL_BYTES) {
            for (let level = this.fullLevel - 1; level > this.lowResLevel; level--) {
                const { width, height } = sliceShape(axis, this.container.levels[level].dims);
                if (width * height * this.bpv <= COARSE_SLICE_MAX_BYTES) { coarseLevel = level; break; }
            }
        }
        const coarseIndex = coarseLevel >= 0 ? this.levelIndex(coarseLevel, axis, index) : -1;

        for (const [key, fetch] of this.inFlight) {
            if (fetch.axis !== axis || fetch.prefetch) continue;
            const wanted = (fetch.level === this.fullLevel && fetch.index === index)
                || (fetch.level === coarseLevel && fetch.index === coarseIndex);
            if (!wanted) {
                fetch.abort.abort();
                this.inFlight.delete(key);
            }
        }
        if (this.settleTimers[axis] !== undefined) return;
        if (coarseLevel >= 0) this.startFetch(coarseLevel, axis, coarseIndex, false);
        this.startFetch(this.fullLevel, axis, index, false);
    }

    /** Start fetching one slice unless it is cached or already on its way. Returns true if a request was started. */
    private startFetch(level: number, axis: ViewAxis, index: number, prefetch: boolean): boolean {
        const key = this.key(level, axis, index);
        if (this.slices.has(key)) return false;
        const existing = this.inFlight.get(key);
        if (existing) {
            if (!prefetch) existing.prefetch = false; // now on screen: no longer cancellable as prefetch
            return false;
        }
        const entry = this.container.levels[level];
        const range = sliceByteRange(entry, axis, index, this.bpv);
        if (!range) return false; // file doesn't store this axis: low-res only

        const fetch: SliceFetch = { abort: new AbortController(), axis, level, index, prefetch };
        this.inFlight.set(key, fetch);
        const { width, height } = sliceShape(axis, entry.dims);
        this.fetchRange(range.offset, range.length, fetch.abort.signal).then((buffer) => {
            if (this.inFlight.get(key) === fetch) this.inFlight.delete(key);
            if (this.disposed || fetch.abort.signal.aborted) return;
            this.store(key, { data: viewVoxels(buffer, this.dataType), width, height });
            // A coarse slice repaints the full-res position it was fetched for.
            const readyIndex = level === this.fullLevel ? index : this.currentIndex[axis];
            this.onSliceReady?.(axis, readyIndex);
            if (level === this.fullLevel && this.prefetchCenter[axis] >= 0) {
                this.prefetch(axis, this.prefetchCenter[axis]);
            }
            this.maybeUpgradeLowRes();
        }).catch((err: unknown) => {
            if (this.inFlight.get(key) === fetch) this.inFlight.delete(key);
            this.maybeUpgradeLowRes();
            if (!this.disposed && !fetch.abort.signal.aborted) {
                console.warn(`NetworkVolumeData: failed to fetch ${axis} slice ${index} (level ${level}):`, err);
            }
        });
        return true;
    }

    // ---- Low-res volume ------------------------------------------------------

    /** Fetch a whole level (its xy stack). */
    private async fetchLevelVolume(level: number): Promise<VolumeData> {
        const entry = this.container.levels[level];
        const buffer = await this.fetchRange(entry.offsets.xy, stackBytes(entry.dims, this.bpv));
        return NetworkVolumeData.buildLevelVolume(this.container, level, buffer);
    }

    /** Start the next low-res upgrade when no slice the user is looking at is still downloading. */
    private maybeUpgradeLowRes(): void {
        if (this.upgrading || this.upgradeTimer !== null || this.disposed) return;
        for (const fetch of this.inFlight.values()) {
            if (!fetch.prefetch) return;
        }
        const target = this.nextLowResLevel();
        if (target === null) return;
        this.upgrading = true;
        void this.upgradeLowRes(target);
    }

    /** The level to replace the low-res volume with, or null if it is as fine as it gets. */
    private nextLowResLevel(): number | null {
        for (const maxBytes of PREVIEW_MAX_BYTES) {
            for (let level = this.fullLevel - 1; level > this.lowResLevel; level--) {
                if (stackBytes(this.container.levels[level].dims, this.bpv) <= maxBytes) return level;
            }
        }
        return null;
    }

    private async upgradeLowRes(target: number): Promise<void> {
        try {
            const volume = await this.fetchLevelVolume(target);
            if (this.disposed) return;
            this.lowRes = volume;
            this.lowResLevel = target;
            this.displayCache.clear();
            this.dataGeneration++;
            this.onLowResUpgraded?.();
            this.upgrading = false;
            this.maybeUpgradeLowRes();
        } catch (e) {
            if (!this.disposed) console.warn('NetworkVolumeData: low-res upgrade failed (keeping the smaller preview):', e);
        }
    }

    // ---- Fallback slices (upscaled to full-res size for display) -------------

    private cachedDisplay(key: string, build: () => SliceData): SliceData {
        const cached = this.displayCache.get(key);
        if (cached) {
            this.displayCache.delete(key);
            this.displayCache.set(key, cached);
            return cached;
        }
        const slice = build();
        this.displayCache.set(key, slice);
        while (this.displayCache.size > MAX_DISPLAY_CACHE_ENTRIES) {
            const oldest = this.displayCache.keys().next().value;
            if (oldest === undefined) break;
            this.displayCache.delete(oldest);
        }
        return slice;
    }

    private lowResSlice(axis: ViewAxis, index: number): SliceData {
        const lr = this.lowRes;
        if (!lr) return this.emptySlice(axis);
        return this.cachedDisplay(`lr:${axis}:${index}`, () => upscaleLowResSlice(axis, index, lr, this.dimensions));
    }

    /** Nearest-neighbour upscale of a coarser slice to the full-resolution slice size. */
    private upscaledSlice(key: string, coarse: CachedSlice, axis: ViewAxis): SliceData {
        return this.cachedDisplay(key, () => {
            const { width, height } = sliceShape(axis, this.dimensions);
            const out = new Float32Array(width * height);
            const columns = new Int32Array(width);
            for (let x = 0; x < width; x++) {
                columns[x] = Math.min(coarse.width - 1, Math.floor((x * coarse.width) / width));
            }
            for (let y = 0; y < height; y++) {
                const srcRow = Math.min(coarse.height - 1, Math.floor((y * coarse.height) / height)) * coarse.width;
                const dstRow = y * width;
                for (let x = 0; x < width; x++) out[dstRow + x] = coarse.data[srcRow + columns[x]];
            }
            return { data: out, width, height, isLowRes: true };
        });
    }

    private emptySlice(axis: ViewAxis): SliceData {
        const { width, height } = sliceShape(axis, this.dimensions);
        return { data: new Float32Array(width * height), width, height, isLowRes: true };
    }

    // ---- HTTP ----------------------------------------------------------------

    /**
     * HTTP Range request helper.
     * Expects 206 Partial Content; throws on 200 (Range unsupported) or other errors.
     */
    private async fetchRange(start: number, length: number, signal?: AbortSignal): Promise<ArrayBuffer> {
        const end = start + length - 1;
        const combinedSignal = signal
            ? AbortSignal.any([signal, this.globalAbort.signal])
            : this.globalAbort.signal;

        // S3/CDNs return occasional 5xx/429 under load, and networks blip.
        // Retry those with backoff; everything else fails immediately.
        let resp: Response;
        for (let attempt = 0; ; attempt++) {
            try {
                resp = await fetch(this.baseUrl, {
                    headers: { Range: `bytes=${start}-${end}` },
                    signal: combinedSignal,
                });
                const transient = resp.status >= 500 || resp.status === 429;
                if (!transient || attempt >= FETCH_RETRY_DELAYS_MS.length) break;
            } catch (err) {
                if (combinedSignal.aborted || attempt >= FETCH_RETRY_DELAYS_MS.length) throw err;
            }
            await abortableDelay(FETCH_RETRY_DELAYS_MS[attempt], combinedSignal);
        }

        if (resp.status === 200) {
            throw new Error(
                'Server returned 200 (full body) instead of 206 — Range requests are not supported. '
                + 'Enable CORS and Range support on the server (e.g., Azure Blob CORS, S3 bucket policy).',
            );
        }
        if (resp.status !== 206) {
            throw new Error(`Unexpected HTTP ${resp.status} for Range request`);
        }
        return resp.arrayBuffer();
    }

    /** Build a VolumeData from one level's xy stack (also used by VxlLoader). */
    static buildLevelVolume(container: VxlContainer, level: number, xyStack: ArrayBuffer): VolumeData {
        const dims = container.levels[level].dims;
        const count = dims[0] * dims[1] * dims[2];
        const dataType = vxlDtypeToVoxelDataType(container.dtype);
        const native = viewVoxels(xyStack, dataType).subarray(0, count);
        const scale = container.dims.map((n, i) => n / dims[i]);
        return new VolumeData(native, {
            dimensions: dims,
            dataType,
            // Same physical extent as the full volume.
            spacing: [container.spacing[0] * scale[0], container.spacing[1] * scale[1], container.spacing[2] * scale[2]],
            min: container.valueMin,
            max: container.valueMax,
        });
    }
}
