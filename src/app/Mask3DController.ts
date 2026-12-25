import type { MIPRenderer } from '../gpu/MIPRenderer.js';
import type { MaskChangedBox, MaskVolume } from '../segmentation/MaskTypes.js';
import { hexToRgb01, type ROIEntry } from '../segmentation/ROIModel.js';
import type { SegmentationSettings } from '../types.js';

const MASK_3D_SYNC_IDLE_MS = 48;
const MASK_3D_SYNC_DRAG_MS = 140;

interface Mask3DLookupCache {
    srcDims: [number, number, number];
    dstDims: [number, number, number];
    xStart: Int32Array;
    xEnd: Int32Array;
    yStart: Int32Array;
    yEnd: Int32Array;
    zStart: Int32Array;
    zEnd: Int32Array;
    conservative: boolean;
}

export interface Mask3DHost {
    getMipRenderer(): MIPRenderer | null;
    getMaskVolume(): MaskVolume | null;
    getSegmentationSettings(): SegmentationSettings;
    getActiveRoi(): ROIEntry | null;
    getRoiEntries(): ROIEntry[];
    isSegmentationDragging(): boolean;
}

/**
 * Owns the mask 3D upload pipeline: dirty flags, palette, label buffer, lookup
 * cache, and the debounced sync timer. The 2D slice mask buffers stay in
 * ViewerApp because they're consumed synchronously inside renderSlice; this
 * controller is only the 3D side.
 */
export class Mask3DController {
    private maskDirty = true;
    private paletteDirty = true;
    private syncTimer: number | null = null;
    private syncWantsRender = false;
    private lastSyncAt = 0;
    private labelBuffer: Uint8Array | null = null;
    /** Mask and dims the GPU labels were last fully built from; enables region updates. */
    private uploadedFor: { mask: MaskVolume; dims: [number, number, number] } | null = null;
    private lookupCache: Mask3DLookupCache | null = null;
    private scratchBuffer: Uint16Array | null = null;
    private readonly paletteData = new Float32Array(256 * 4);

    constructor(private readonly host: Mask3DHost) {}

    markMaskDirty(): void {
        this.maskDirty = true;
    }

    markPaletteDirty(): void {
        this.paletteDirty = true;
    }

    isDirty(): boolean {
        return this.maskDirty || this.paletteDirty;
    }

    clearTimer(): void {
        if (this.syncTimer != null) {
            clearTimeout(this.syncTimer);
            this.syncTimer = null;
        }
    }

    /** Reset cached 3D upload state (cache + label buffer). */
    reset(): void {
        this.lookupCache = null;
        this.labelBuffer = null;
    }

    /** Drop the pending sync timer + cancel any pending render request. */
    cancelPendingSync(): void {
        this.clearTimer();
        this.syncWantsRender = false;
    }

    applyOverlaySettings(): void {
        const mip = this.host.getMipRenderer();
        if (!mip) return;
        const seg = this.host.getSegmentationSettings();
        const enabled = !!this.host.getMaskVolume() && seg.visible;
        mip.applyLabelOverlay({ enabled, opacity: seg.overlayOpacity });
    }

    /** Build the 256-entry palette used by both the slice renderer and the MIP renderer. */
    buildPalette(): Float32Array {
        const seg = this.host.getSegmentationSettings();
        const active = this.host.getActiveRoi();
        const [defaultR, defaultG, defaultB] = seg.color;
        const out = this.paletteData;

        for (let classId = 0; classId < 256; classId++) {
            const base = classId * 4;
            out[base] = defaultR;
            out[base + 1] = defaultG;
            out[base + 2] = defaultB;
            out[base + 3] = classId === 0 ? 0.0 : 1.0;
        }

        for (const roi of this.host.getRoiEntries()) {
            if (roi.classId < 1 || roi.classId > 255) continue;
            const base = roi.classId * 4;
            const [r, g, b] = hexToRgb01(roi.colorHex);
            out[base] = r;
            out[base + 1] = g;
            out[base + 2] = b;
            let alpha = roi.visible ? 1.0 : 0.0;
            if (seg.showOnlyActive && active && roi.id !== active.id) {
                alpha = 0.0;
            }
            out[base + 3] = alpha;
        }

        return out;
    }

    schedule(options: { immediate?: boolean; render?: boolean } = {}): void {
        const mip = this.host.getMipRenderer();
        if (!mip) return;
        const immediate = options.immediate === true;
        const wantsRender = options.render !== false;
        this.syncWantsRender = this.syncWantsRender || wantsRender;

        if (immediate) {
            this.clearTimer();
            const render = this.syncWantsRender;
            this.syncWantsRender = false;
            this.syncNow(render);
            return;
        }

        if (this.syncTimer != null) {
            return;
        }

        const now = performance.now();
        const minInterval = this.host.isSegmentationDragging() ? MASK_3D_SYNC_DRAG_MS : MASK_3D_SYNC_IDLE_MS;
        const delay = Math.max(0, minInterval - (now - this.lastSyncAt));
        this.syncTimer = window.setTimeout(() => {
            this.syncTimer = null;
            const render = this.syncWantsRender;
            this.syncWantsRender = false;
            this.syncNow(render);
        }, delay);
    }

    syncNow(render: boolean): void {
        const mip = this.host.getMipRenderer();
        if (!mip) return;
        this.lastSyncAt = performance.now();

        const seg = this.host.getSegmentationSettings();
        const maskVolume = this.host.getMaskVolume();
        const targetDims = mip.getVolumeDimensions();

        // Compute the label update for this sync, if any. undefined leaves
        // labels alone; null clears; { data, dims } uploads new labels.
        let labels: { data: Uint8Array; dims: [number, number, number] } | null | undefined = undefined;
        if (this.maskDirty && targetDims) {
            if (!maskVolume) {
                labels = null;
            } else if (!seg.visible) {
                // Overlay hidden — keep current GPU state, defer rebuild.
            } else if (maskVolume.getNonZeroVoxelCount() === 0) {
                maskVolume.consumeChangedBox();
                labels = null;
            } else if (this.updateChangedRegion(maskVolume, targetDims)) {
                this.maskDirty = false;
            } else {
                const data = this.buildUploadData(maskVolume, targetDims);
                labels = data ? { data, dims: targetDims } : null;
                this.uploadedFor = data ? { mask: maskVolume, dims: [...targetDims] } : null;
            }
            if (labels !== undefined) {
                this.maskDirty = false;
                if (labels === null) this.uploadedFor = null;
            }
        }

        mip.applyLabelOverlay({
            enabled: !!maskVolume && seg.visible,
            opacity: seg.overlayOpacity,
            palette: this.paletteDirty ? this.buildPalette() : undefined,
            labels,
        });
        if (this.paletteDirty) {
            this.paletteDirty = false;
        }

        if (render) {
            mip.render();
        }
    }

    /**
     * Rebuild and upload only the part of the 3D labels covering the voxels
     * changed since the last sync. A brush stroke touches a small box, so this
     * avoids rebuilding the whole label volume on every stroke. Returns false
     * when a full rebuild is needed (bulk edits, new mask or 3D resolution).
     */
    private updateChangedRegion(mask: MaskVolume, targetDims: [number, number, number]): boolean {
        const mip = this.host.getMipRenderer();
        const prev = this.uploadedFor;
        const out = this.labelBuffer;
        if (!mip || !prev || !out || prev.mask !== mask
            || prev.dims[0] !== targetDims[0] || prev.dims[1] !== targetDims[1] || prev.dims[2] !== targetDims[2]) {
            mask.consumeChangedBox(); // the full rebuild covers everything
            return false;
        }
        const box = mask.consumeChangedBox();
        if (box === 'all') return false;
        if (box === null) return true;

        const region = targetRegionFor(box, mask.dimensions, targetDims);
        const lookup = this.getLookup(mask.dimensions, targetDims);
        this.buildDenseUploadData(mask, targetDims, lookup, out, region);
        if (!mip.updateLabelRegion(out, targetDims, region.origin, region.size)) {
            this.uploadedFor = null;
            mask.markAllDirty(); // GPU labels were reset elsewhere; rebuild in full next time
            return false;
        }
        return true;
    }

    private getLookup(
        srcDims: [number, number, number],
        dstDims: [number, number, number],
    ): Mask3DLookupCache {
        const cache = this.lookupCache;
        if (cache
            && cache.srcDims[0] === srcDims[0] && cache.srcDims[1] === srcDims[1] && cache.srcDims[2] === srcDims[2]
            && cache.dstDims[0] === dstDims[0] && cache.dstDims[1] === dstDims[1] && cache.dstDims[2] === dstDims[2]) {
            return cache;
        }

        const [sx, sy, sz] = srcDims;
        const [dx, dy, dz] = dstDims;
        const buildAxisRanges = (srcSize: number, dstSize: number): { start: Int32Array; end: Int32Array } => {
            const start = new Int32Array(dstSize);
            const end = new Int32Array(dstSize);
            for (let i = 0; i < dstSize; i++) {
                let from = Math.floor((i * srcSize) / dstSize);
                let to = Math.floor(((i + 1) * srcSize) / dstSize);
                from = Math.max(0, Math.min(srcSize - 1, from));
                to = Math.max(from + 1, Math.min(srcSize, to));
                start[i] = from;
                end[i] = to;
            }
            return { start, end };
        };

        const x = buildAxisRanges(sx, dx);
        const y = buildAxisRanges(sy, dy);
        const z = buildAxisRanges(sz, dz);

        const next: Mask3DLookupCache = {
            srcDims,
            dstDims,
            xStart: x.start,
            xEnd: x.end,
            yStart: y.start,
            yEnd: y.end,
            zStart: z.start,
            zEnd: z.end,
            conservative: dx < sx || dy < sy || dz < sz,
        };
        this.lookupCache = next;
        return next;
    }

    private buildUploadData(mask: MaskVolume, targetDims: [number, number, number]): Uint8Array | null {
        const [dx, dy, dz] = targetDims;
        if (dx <= 0 || dy <= 0 || dz <= 0) return null;

        const count = dx * dy * dz;
        let out = this.labelBuffer;
        if (!out || out.length !== count) {
            out = new Uint8Array(count);
            this.labelBuffer = out;
        }

        const lookup = this.getLookup(mask.dimensions, targetDims);
        // Sparse downsample: iterate voxels of each class once; last-write wins
        // for collisions (acceptable because the texture is only used for overlay).
        if (lookup.conservative && mask.backend === 'sparse') {
            this.buildSparseUploadData(mask, targetDims, out);
            return out;
        }
        // Dense path: for each target voxel either majority-vote (downsample)
        // or corner-sample (upsample / 1:1).
        this.buildDenseUploadData(mask, targetDims, lookup, out, { origin: [0, 0, 0], size: targetDims });
        return out;
    }

    private buildSparseUploadData(
        mask: MaskVolume,
        targetDims: [number, number, number],
        out: Uint8Array,
    ): void {
        const [dx, dy, dz] = targetDims;
        out.fill(0);
        const [sxSize, sySize, szSize] = mask.dimensions;
        const rowStride = dx * dy;
        const maxClassId = Math.min(255, mask.maxClassId);
        for (let classId = 1; classId <= maxClassId; classId++) {
            if (mask.getClassVoxelCount(classId) === 0) continue;
            // Same source→target mapping as the dense lookup ranges (getLookup),
            // so full and region rebuilds agree: t covers [floor(tS/D), floor((t+1)S/D)).
            mask.forEachVoxelOfClass(classId, (sx, sy, sz) => {
                const tx = Math.min(dx - 1, Math.ceil(((sx + 1) * dx) / sxSize) - 1);
                const ty = Math.min(dy - 1, Math.ceil(((sy + 1) * dy) / sySize) - 1);
                const tz = Math.min(dz - 1, Math.ceil(((sz + 1) * dz) / szSize) - 1);
                out[tx + ty * dx + tz * rowStride] = classId;
            });
        }
    }

    /**
     * Fill `out` (the whole target volume) inside `region` only. Each target
     * voxel takes the most common label of the source voxels it covers (one
     * voxel when 1:1 or upsampling). Source data is read one target z-plane
     * at a time with readBox, which is far faster than getVoxel per voxel.
     */
    private buildDenseUploadData(
        mask: MaskVolume,
        targetDims: [number, number, number],
        lookup: Mask3DLookupCache,
        out: Uint8Array,
        region: TargetRegion,
    ): void {
        const [dx, dy] = targetDims;
        const [rx, ry, rz] = region.origin;
        const [rw, rh, rd] = region.size;
        const classCounts = new Uint32Array(256);
        const touchedClasses = new Uint8Array(256);
        let touchedCount = 0;

        // Source x/y range covered by the region (ranges are contiguous and increasing).
        const sx0 = lookup.xStart[rx];
        const sw = lookup.xEnd[rx + rw - 1] - sx0;
        const sy0 = lookup.yStart[ry];
        const sh = lookup.yEnd[ry + rh - 1] - sy0;

        for (let z = rz; z < rz + rd; z++) {
            const sz0 = lookup.zStart[z];
            const sd = lookup.zEnd[z] - sz0;
            const src = this.scratch(sw * sh * sd);
            mask.readBox(sx0, sy0, sz0, sw, sh, sd, src);
            const plane = sw * sh;
            for (let y = ry; y < ry + rh; y++) {
                const yStart = lookup.yStart[y] - sy0;
                const yEnd = lookup.yEnd[y] - sy0;
                let write = rx + y * dx + z * dx * dy;
                for (let x = rx; x < rx + rw; x++, write++) {
                    const xStart = lookup.xStart[x] - sx0;
                    const xEnd = lookup.xEnd[x] - sx0;
                    let bestClass = 0;
                    let bestCount = 0;
                    for (let lz = 0; lz < sd; lz++) {
                        for (let ly = yStart; ly < yEnd; ly++) {
                            const row = lz * plane + ly * sw;
                            for (let lx = xStart; lx < xEnd; lx++) {
                                const classId = src[row + lx];
                                if (classId === 0) continue;
                                const clippedClass = classId > 255 ? 255 : classId;
                                if (classCounts[clippedClass] === 0) {
                                    touchedClasses[touchedCount++] = clippedClass;
                                }
                                const nextCount = classCounts[clippedClass] + 1;
                                classCounts[clippedClass] = nextCount;
                                if (nextCount > bestCount) {
                                    bestCount = nextCount;
                                    bestClass = clippedClass;
                                }
                            }
                        }
                    }
                    out[write] = bestClass;
                    for (let i = 0; i < touchedCount; i++) {
                        classCounts[touchedClasses[i]] = 0;
                    }
                    touchedCount = 0;
                }
            }
        }
    }

    /** Reusable buffer for source slabs (Uint16 holds both mask class types). */
    private scratch(length: number): Uint16Array {
        if (!this.scratchBuffer || this.scratchBuffer.length < length) {
            this.scratchBuffer = new Uint16Array(length);
        }
        return this.scratchBuffer;
    }
}

interface TargetRegion {
    origin: [number, number, number];
    size: [number, number, number];
}

/**
 * Box of 3D-label voxels whose source ranges overlap a changed mask box,
 * padded by one voxel so rounding at range edges is always covered.
 */
function targetRegionFor(
    box: MaskChangedBox,
    srcDims: [number, number, number],
    dstDims: [number, number, number],
): TargetRegion {
    const axis = (s0: number, s1: number, src: number, dst: number): [number, number] => {
        const t0 = Math.max(0, Math.floor((s0 * dst) / src) - 1);
        const t1 = Math.min(dst - 1, Math.ceil(((s1 + 1) * dst) / src));
        return [t0, t1 - t0 + 1];
    };
    const [x0, w] = axis(box.x0, box.x1, srcDims[0], dstDims[0]);
    const [y0, h] = axis(box.y0, box.y1, srcDims[1], dstDims[1]);
    const [z0, d] = axis(box.z0, box.z1, srcDims[2], dstDims[2]);
    return { origin: [x0, y0, z0], size: [w, h, d] };
}
