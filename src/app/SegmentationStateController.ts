import type { ROIEntry } from '../segmentation/ROIModel.js';
import type { MaskTypedArray, SegmentationSettings, ViewAxis } from '../types.js';

interface RoiLike {
    id: string;
    classId: number;
    colorHex: string;
}

export function getActiveSegmentationModeTool(seg: SegmentationSettings): SegmentationSettings['activeTool'] {
    if (seg.tool === 'brush') return 'brush';
    if (seg.tool === 'threshold') return 'threshold';
    return 'region-grow';
}

export interface ApplySegmentationStatePatchOptions {
    prev: SegmentationSettings;
    patch: Partial<SegmentationSettings>;
    volumeRange: { min: number; max: number } | null;
    segmentationDragging: boolean;
    findRoiById: (id: string | null) => RoiLike | null;
    findRoiByClassId: (classId: number) => RoiLike | null;
    rgb01ToHex: (color: [number, number, number]) => string;
    resetThresholdPreviewCaches: () => void;
    scheduleSliceRender: () => void;
    commitSegmentationState: (next: SegmentationSettings) => void;
    updateToolRows: (activeTool: SegmentationSettings['activeTool']) => void;
    updateToolButtons: (activeTool: SegmentationSettings['activeTool']) => void;
    refreshActionButtons: () => void;
    refreshThresholdPreviewButtons: () => void;
    updateSegmentationPanelVisibility: () => void;
    updateInteractionCursor: () => void;
    mark3DPaletteDirty: () => void;
    schedule3DMaskSync: (options?: { immediate?: boolean; render?: boolean }) => void;
    refreshSegmentationOverlayUI: () => void;
}

export function applySegmentationStatePatch(options: ApplySegmentationStatePatchOptions): void {
    const prev = options.prev;
    const patch = options.patch;
    const next: SegmentationSettings = {
        ...prev,
        ...patch,
    };

    if (patch.activeTool !== undefined) {
        switch (patch.activeTool) {
            case 'brush':
                next.tool = 'brush';
                break;
            case 'threshold':
                next.tool = 'threshold';
                break;
            case 'region-grow':
                next.tool = 'region-grow';
                break;
            default:
                break;
        }
    }

    if (patch.activeROIId !== undefined) {
        const roi = options.findRoiById(patch.activeROIId);
        if (roi) {
            next.activeROIId = roi.id;
            next.activeClassId = roi.classId;
            if (patch.color === undefined) {
                next.color = [
                    parseInt(roi.colorHex.slice(1, 3), 16) / 255,
                    parseInt(roi.colorHex.slice(3, 5), 16) / 255,
                    parseInt(roi.colorHex.slice(5, 7), 16) / 255,
                ];
            }
        } else {
            next.activeROIId = null;
        }
    }

    if (patch.activeClassId !== undefined && patch.activeROIId === undefined) {
        const roi = options.findRoiByClassId(next.activeClassId);
        if (roi) {
            next.activeROIId = roi.id;
            if (patch.color === undefined) {
                next.color = [
                    parseInt(roi.colorHex.slice(1, 3), 16) / 255,
                    parseInt(roi.colorHex.slice(3, 5), 16) / 255,
                    parseInt(roi.colorHex.slice(5, 7), 16) / 255,
                ];
            }
        }
    }

    if (patch.color !== undefined && next.activeROIId) {
        const active = options.findRoiById(next.activeROIId);
        if (active) {
            active.colorHex = options.rgb01ToHex(patch.color);
        }
    }

    next.overlayOpacity = Math.max(0, Math.min(1, next.overlayOpacity));
    next.brushRadius = Math.max(1, Math.min(64, Math.round(next.brushRadius)));
    next.activeClassId = Math.max(1, Math.min(255, Math.round(next.activeClassId)));
    next.thresholdMin = Number.isFinite(next.thresholdMin) ? next.thresholdMin : 0;
    next.thresholdMax = Number.isFinite(next.thresholdMax) ? next.thresholdMax : 0;
    next.regionGrowTolerance = Number.isFinite(next.regionGrowTolerance) ? Math.max(0, next.regionGrowTolerance) : 0;
    next.regionGrowSliceRadius = Math.max(0, Math.round(next.regionGrowSliceRadius));
    if (options.volumeRange) {
        const lo = Math.min(options.volumeRange.min, options.volumeRange.max);
        const hi = Math.max(options.volumeRange.min, options.volumeRange.max);
        next.thresholdMin = Math.max(lo, Math.min(hi, next.thresholdMin));
        next.thresholdMax = Math.max(lo, Math.min(hi, next.thresholdMax));
    }
    if (patch.activeTool !== undefined) {
        next.activeTool = patch.activeTool;
    } else if (patch.tool !== undefined || patch.paintValue !== undefined) {
        next.activeTool = getActiveSegmentationModeTool(next);
    }

    const thresholdPreviewNeedsInvalidation =
        prev.activeTool === 'threshold' || next.activeTool === 'threshold'
            ? (prev.activeTool !== next.activeTool
                || prev.activeROIId !== next.activeROIId
                || patch.thresholdMin !== undefined
                || patch.thresholdMax !== undefined)
            : false;
    if (thresholdPreviewNeedsInvalidation) {
        options.resetThresholdPreviewCaches();
        options.scheduleSliceRender();
    }

    options.commitSegmentationState(next);
    if (patch.tool !== undefined || patch.paintValue !== undefined || patch.activeTool !== undefined) {
        options.updateToolRows(next.activeTool);
        options.updateToolButtons(next.activeTool);
        options.refreshActionButtons();
        options.refreshThresholdPreviewButtons();
    }
    if (patch.isPinned !== undefined) {
        options.updateSegmentationPanelVisibility();
    }
    if (patch.tool !== undefined || patch.paintValue !== undefined || patch.activeTool !== undefined) {
        options.updateInteractionCursor();
    }
    if (patch.showOnlyActive !== undefined || patch.visible !== undefined || patch.activeROIId !== undefined) {
        options.scheduleSliceRender();
    }
    if (patch.showOnlyActive !== undefined
        || patch.visible !== undefined
        || patch.overlayOpacity !== undefined
        || patch.activeROIId !== undefined
        || patch.color !== undefined) {
        options.mark3DPaletteDirty();
        options.schedule3DMaskSync({ immediate: !options.segmentationDragging, render: true });
    }
    options.refreshSegmentationOverlayUI();
}

export interface ResetRoiEntriesOptions {
    statsRefreshTimer: number | null;
    setStatsRefreshTimer: (next: number | null) => void;
    setStatsRefreshQueued: (next: boolean) => void;
    setLastStatsRefreshAt: (next: number) => void;
    invalidateActiveRoiStats: () => void;
    resetRoiRegistry: () => void;
    clearRoiList: () => void;
    updateActiveRoiStatsDisplay: (stats: { voxels: number; volume: number; mean: number; std: number } | null) => void;
    mark3DPaletteDirty: () => void;
    schedule3DMaskSync: (options?: { immediate?: boolean; render?: boolean }) => void;
}

export function resetRoiEntries(options: ResetRoiEntriesOptions): void {
    if (options.statsRefreshTimer != null) {
        clearTimeout(options.statsRefreshTimer);
        options.setStatsRefreshTimer(null);
    }
    options.setStatsRefreshQueued(false);
    options.setLastStatsRefreshAt(0);
    options.invalidateActiveRoiStats();
    options.resetRoiRegistry();
    options.clearRoiList();
    options.updateActiveRoiStatsDisplay(null);
    options.mark3DPaletteDirty();
    options.schedule3DMaskSync({ render: false });
}

export function addRoiEntry(options: {
    makeActive?: boolean;
    addRoiToRegistry: (maxClassId: number) => ROIEntry | null;
    setActiveRoi: (roiId: string) => void;
    refreshSegmentationOverlayUI: () => void;
    mark3DPaletteDirty: () => void;
    schedule3DMaskSync: (options?: { immediate?: boolean; render?: boolean }) => void;
}): ROIEntry | null {
    const roi = options.addRoiToRegistry(255);
    if (!roi) {
        console.warn('ROI limit reached: uint8 labelmap supports up to 255 classes.');
        return null;
    }

    if (options.makeActive !== false) {
        options.setActiveRoi(roi.id);
    } else {
        options.refreshSegmentationOverlayUI();
    }
    options.mark3DPaletteDirty();
    options.schedule3DMaskSync({ render: true });
    return roi;
}

export function ensureActiveRoiExists(options: {
    roiEntries: ROIEntry[];
    getActiveRoi: () => ROIEntry | null;
    addRoiEntry: (makeActive?: boolean) => ROIEntry | null;
    setActiveRoi: (roiId: string) => void;
}): void {
    if (options.roiEntries.length === 0) {
        options.addRoiEntry(true);
        return;
    }
    const active = options.getActiveRoi();
    if (!active) {
        options.setActiveRoi(options.roiEntries[0].id);
    }
}

export function setActiveRoi(options: {
    roiId: string;
    findRoiById: (id: string | null) => ROIEntry | null;
    invalidateActiveRoiStats: () => void;
    setSegmentationState: (patch: Partial<SegmentationSettings>) => void;
    scheduleActiveRoiStatsRefresh: (options?: { force?: boolean }) => void;
    colorHexToRgb01: (hex: string) => [number, number, number];
}): void {
    const roi = options.findRoiById(options.roiId);
    if (!roi) return;
    options.invalidateActiveRoiStats();
    options.setSegmentationState({
        activeROIId: roi.id,
        activeClassId: roi.classId,
        color: options.colorHexToRgb01(roi.colorHex),
    });
    options.scheduleActiveRoiStatsRefresh({ force: true });
}

export function resetThresholdPreviewCaches(options: {
    setIndices: (next: Record<ViewAxis, Uint32Array | null>) => void;
    setBuffers: (next: Record<ViewAxis, MaskTypedArray | null>) => void;
}): void {
    options.setIndices({ xy: null, xz: null, yz: null });
    options.setBuffers({ xy: null, xz: null, yz: null });
}
