import { createPaintStrokeOp } from '../segmentation/ops/PaintStrokeOp.js';
import type { SegmentationOp } from '../segmentation/OpsQueue.js';
import type { MaskTypedArray, SegmentationSettings, ViewAxis } from '../types.js';

interface SliceHit {
    sliceIndex: number;
    sliceX: number;
    sliceY: number;
}

interface ActiveRoiRef {
    id: string;
    classId: number;
}

interface SliceDataLike {
    width: number;
    height: number;
    data: Float32Array | ArrayLike<number>;
}

interface VolumeLike {
    getSlice(axis: ViewAxis, sliceIndex: number): SliceDataLike;
}

interface ThresholdWorkerMask {
    bits: Uint8Array;
    oneCount: number;
}

interface ThresholdWorker {
    runThresholdSliceBits(options: {
        width: number;
        height: number;
        values: Float32Array;
        min: number;
        max: number;
    }): Promise<ThresholdWorkerMask>;
    runThresholdSlice(options: {
        width: number;
        height: number;
        values: Float32Array;
        min: number;
        max: number;
    }): Promise<Uint32Array>;
}

export function getEffectiveBrushPaintValue(
    paintValue: 0 | 1,
    modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean },
): 0 | 1 {
    if (modifiers?.shiftKey) return 0;
    if (modifiers?.ctrlKey || modifiers?.metaKey) return 1;
    return paintValue;
}

export function shouldUseBrushTool(options: {
    maskVolumePresent: boolean;
    segmentationMode: boolean;
    segmentation: SegmentationSettings;
    hasActiveRoi: boolean;
    modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean };
}): boolean {
    const paintValue = getEffectiveBrushPaintValue(options.segmentation.paintValue, options.modifiers);
    return options.maskVolumePresent
        && options.segmentationMode
        && options.segmentation.enabled
        && options.segmentation.tool === 'brush'
        && (paintValue === 0 || options.hasActiveRoi);
}

export function shouldUseRegionGrowTool(options: {
    maskVolumePresent: boolean;
    segmentationMode: boolean;
    segmentation: SegmentationSettings;
    hasActiveRoi: boolean;
    modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean };
}): boolean {
    const paintValue = getEffectiveBrushPaintValue(options.segmentation.paintValue, options.modifiers);
    const canErase = paintValue === 0;
    const canPaint = paintValue === 1 && options.hasActiveRoi;
    return options.maskVolumePresent
        && options.segmentationMode
        && options.segmentation.enabled
        && options.segmentation.tool === 'region-grow'
        && (canErase || canPaint);
}

export function computeThresholdPreviewIndices(options: {
    volume: VolumeLike | null;
    axis: ViewAxis;
    sliceIndex: number;
    thresholdMin: number;
    thresholdMax: number;
}): Uint32Array {
    const volume = options.volume;
    if (!volume) return new Uint32Array(0);
    const slice = volume.getSlice(options.axis, options.sliceIndex);
    const values = slice.data;
    const tMin = Math.min(options.thresholdMin, options.thresholdMax);
    const tMax = Math.max(options.thresholdMin, options.thresholdMax);
    const tmp = new Uint32Array(values.length);
    let count = 0;
    for (let i = 0; i < values.length; i++) {
        const v = values[i];
        if (v >= tMin && v <= tMax) tmp[count++] = i;
    }
    return count > 0 ? tmp.subarray(0, count) : new Uint32Array(0);
}

export function applyThresholdPreviewToMaskSlice(options: {
    segmentation: SegmentationSettings;
    activeRoiClassId: number | null;
    axis: ViewAxis;
    sliceIndex: number;
    maskSlice: MaskTypedArray | null;
    thresholdPreviewSliceIndices: Record<ViewAxis, number>;
    thresholdPreviewIndices: Record<ViewAxis, Uint32Array | null>;
    thresholdPreviewBuffers: Record<ViewAxis, MaskTypedArray | null>;
    computeIndices: (axis: ViewAxis, sliceIndex: number) => Uint32Array;
}): MaskTypedArray | null {
    const seg = options.segmentation;
    const maskSlice = options.maskSlice;
    if (seg.activeTool !== 'threshold' || !maskSlice || options.activeRoiClassId == null) return maskSlice;

    if (options.thresholdPreviewSliceIndices[options.axis] !== options.sliceIndex || !options.thresholdPreviewIndices[options.axis]) {
        options.thresholdPreviewSliceIndices[options.axis] = options.sliceIndex;
        options.thresholdPreviewIndices[options.axis] = options.computeIndices(options.axis, options.sliceIndex);
        options.thresholdPreviewBuffers[options.axis] = null;
    }
    const indices = options.thresholdPreviewIndices[options.axis]!;
    if (indices.length === 0) return maskSlice;

    const ctor = maskSlice instanceof Uint16Array ? Uint16Array : Uint8Array;
    let out = options.thresholdPreviewBuffers[options.axis];
    if (!out || out.length !== maskSlice.length || out.constructor !== ctor) {
        out = new ctor(maskSlice.length) as MaskTypedArray;
        options.thresholdPreviewBuffers[options.axis] = out;
    }
    out.set(maskSlice);
    const classId = Math.max(1, Math.min(255, options.activeRoiClassId));
    for (let i = 0; i < indices.length; i++) {
        const idx = indices[i];
        if (idx < out.length) out[idx] = classId;
    }
    return out;
}

export function refreshThresholdPreviewButtons(options: {
    button: HTMLButtonElement | null;
    segmentation: SegmentationSettings;
    hasActiveRoi: boolean;
    roiCount: number;
    segmentationWorkerBusy: boolean;
}): void {
    if (!options.button) return;
    const seg = options.segmentation;
    const isThreshold = seg.activeTool === 'threshold';
    const eraseMode = seg.paintValue === 0;
    const hasApplicableTarget = eraseMode || options.hasActiveRoi || options.roiCount > 0;
    options.button.disabled = !(isThreshold && !options.segmentationWorkerBusy && hasApplicableTarget);
}

export async function applyThresholdToMask(options: {
    segmentationWorkerBusy: boolean;
    volume: VolumeLike | null;
    segmentation: SegmentationSettings;
    currentSlices: Record<ViewAxis, number>;
    axes: ViewAxis[];
    bulkNoUndoSliceLimit: number;
    ensureActiveRoiExists: () => void;
    getActiveRoi: () => ActiveRoiRef | null;
    setSegmentationWorkerBusy: (busy: boolean) => void;
    refreshThresholdPreviewButtons: () => void;
    setActiveRoiBusy: (roiId: string | null, busy: boolean) => void;
    getSliceIndicesWithRadius: (axis: ViewAxis, centerSlice: number, radius: number) => number[];
    clearSegmentationUndoOps: () => void;
    getThresholdWorkerPool: () => ThresholdWorker[];
    applySelectionBitsToClass: (axis: ViewAxis, sliceIndex: number, width: number, bits: Uint8Array, classId: number, eraseFromClassId?: number) => number;
    applySelectionIndicesToClass: (
        axis: ViewAxis,
        sliceIndex: number,
        width: number,
        height: number,
        selectedIndices: Uint32Array,
        classId: number,
        eraseFromClassId?: number,
    ) => number;
    invalidateActiveRoiStats: () => void;
    scheduleSliceRender: () => void;
    scheduleActiveRoiStatsRefresh: (options?: { force?: boolean }) => void;
    updatePixelInfo: () => void;
    schedule3DMaskSync: (options?: { immediate?: boolean; render?: boolean }) => void;
    onProgress?: (progress: { completed: number; total: number }) => void;
}): Promise<void> {
    if (options.segmentationWorkerBusy || !options.volume) return;
    const seg = options.segmentation;
    const eraseMode = seg.paintValue === 0;
    if (!eraseMode) options.ensureActiveRoiExists();
    const active = options.getActiveRoi();
    if (!eraseMode && !active) return;
    const classId = eraseMode ? 0 : active!.classId;
    // When erasing with an active ROI, restrict the eraser to that ROI's voxels.
    const eraseFromClassId = (eraseMode && active) ? active.classId : undefined;

    options.setSegmentationWorkerBusy(true);
    options.refreshThresholdPreviewButtons();
    if (active && !eraseMode) options.setActiveRoiBusy(active.id, true);
    try {
        let changedTotal = 0;
        const plans = options.axes.map(axis => ({
            axis,
            targetSlices: options.getSliceIndicesWithRadius(axis, options.currentSlices[axis], seg.regionGrowSliceRadius),
        }));
        const tasks: Array<{ axis: ViewAxis; sliceIndex: number }> = [];
        for (const plan of plans) {
            for (const sliceIndex of plan.targetSlices) {
                tasks.push({ axis: plan.axis, sliceIndex });
            }
        }
        const totalTargetSlices = tasks.length;
        options.onProgress?.({ completed: 0, total: Math.max(1, totalTargetSlices) });
        const disableUndoHistory = totalTargetSlices > options.bulkNoUndoSliceLimit;
        const thresholdMin = Math.min(seg.thresholdMin, seg.thresholdMax);
        const thresholdMax = Math.max(seg.thresholdMin, seg.thresholdMax);
        if (disableUndoHistory) {
            console.warn(
                `[Threshold] Applying across ${totalTargetSlices} slices on all axes; `
                + 'using direct-write mode and clearing undo history to avoid excessive memory use.',
            );
            options.clearSegmentationUndoOps();
        }

        const workers = options.getThresholdWorkerPool();
        const volume = options.volume;
        let nextTask = 0;
        let completedTasks = 0;

        const runWorker = async (worker: ThresholdWorker): Promise<void> => {
            while (true) {
                const taskIndex = nextTask++;
                if (taskIndex >= tasks.length) return;
                const task = tasks[taskIndex];
                const slice = volume.getSlice(task.axis, task.sliceIndex);
                const values = slice.data instanceof Float32Array ? slice.data : new Float32Array(slice.data);

                if (disableUndoHistory) {
                    const mask = await worker.runThresholdSliceBits({
                        width: slice.width,
                        height: slice.height,
                        values,
                        min: thresholdMin,
                        max: thresholdMax,
                    });
                    if (mask.oneCount > 0) {
                        changedTotal += options.applySelectionBitsToClass(
                            task.axis,
                            task.sliceIndex,
                            slice.width,
                            mask.bits,
                            classId,
                            eraseFromClassId,
                        );
                    }
                    completedTasks++;
                    options.onProgress?.({ completed: completedTasks, total: Math.max(1, totalTargetSlices) });
                    continue;
                }

                const selected = await worker.runThresholdSlice({
                    width: slice.width,
                    height: slice.height,
                    values,
                    min: thresholdMin,
                    max: thresholdMax,
                });
                if (selected.length > 0) {
                    changedTotal += options.applySelectionIndicesToClass(
                        task.axis,
                        task.sliceIndex,
                        slice.width,
                        slice.height,
                        selected,
                        classId,
                        eraseFromClassId,
                    );
                }
                completedTasks++;
                options.onProgress?.({ completed: completedTasks, total: Math.max(1, totalTargetSlices) });
            }
        };

        await Promise.all(workers.map(worker => runWorker(worker)));
        options.onProgress?.({ completed: Math.max(completedTasks, totalTargetSlices), total: Math.max(1, totalTargetSlices) });

        if (changedTotal > 0) {
            options.invalidateActiveRoiStats();
            options.scheduleSliceRender();
            options.scheduleActiveRoiStatsRefresh({ force: true });
            options.updatePixelInfo();
            options.schedule3DMaskSync({ immediate: true, render: true });
        }
    } catch (error) {
        console.error('Threshold apply failed:', error);
    } finally {
        options.setSegmentationWorkerBusy(false);
        if (active && !eraseMode) options.setActiveRoiBusy(active.id, false);
        options.refreshThresholdPreviewButtons();
    }
}

export function paintBrushAtClient(options: {
    axis: ViewAxis;
    clientX: number;
    clientY: number;
    modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean };
    segmentation: SegmentationSettings;
    segmentationDragging: boolean;
    activePaintStrokeId: number | null;
    getSliceHitFromClient: (axis: ViewAxis, clientX: number, clientY: number) => SliceHit | null;
    getActiveRoi: () => ActiveRoiRef | null;
    /** Image value at a voxel, for the Otsu brush modes. */
    getVoxelValue?: (x: number, y: number, z: number) => number | null;
    applyVoxelChangeToActiveRoiStats: (
        x: number,
        y: number,
        z: number,
        previousClassId: number,
        nextClassId: number,
    ) => void;
    applySegmentationOp: (op: SegmentationOp) => number;
    scheduleAxisRender: (axis: ViewAxis) => void;
    updatePixelInfo: () => void;
    scheduleActiveRoiStatsRefresh: (options?: { force?: boolean }) => void;
    schedule3DMaskSync: (options?: { immediate?: boolean; render?: boolean }) => void;
}): number {
    const hit = options.getSliceHitFromClient(options.axis, options.clientX, options.clientY);
    if (!hit) return 0;
    const seg = options.segmentation;
    const active = options.getActiveRoi();
    const dragging = options.segmentationDragging;
    const paintValue = getEffectiveBrushPaintValue(seg.paintValue, options.modifiers);
    if (paintValue !== 0 && !active) return 0;
    const classId = paintValue === 0 ? 0 : active!.classId;
    // When erasing with an active ROI, restrict the eraser to that ROI's voxels
    // so it doesn't destroy voxels belonging to other ROIs.
    const eraseFromClassId = (paintValue === 0 && active) ? active.classId : undefined;
    const mergeKey = options.activePaintStrokeId != null ? `paint-stroke:${options.activePaintStrokeId}` : undefined;
    const op = createPaintStrokeOp({
        axis: options.axis,
        sliceIndex: hit.sliceIndex,
        sliceX: hit.sliceX,
        sliceY: hit.sliceY,
        radius: seg.brushRadius,
        classId,
        sliceRadius: seg.regionGrowSliceRadius,
        eraseFromClassId,
        mergeKey,
        otsu: seg.brushMode === 'full' || !options.getVoxelValue ? undefined : {
            range: seg.brushMode === 'otsu-lower' ? 'lower' : 'upper',
            getValue: options.getVoxelValue,
        },
        // Keep the ROI stats current voxel by voxel, also while dragging, so
        // finishing a stroke never needs a rescan of the whole volume.
        onVoxelChanged: (x, y, z, previousClassId, nextClassId) => {
            options.applyVoxelChangeToActiveRoiStats(x, y, z, previousClassId, nextClassId);
        },
    });
    const changed = options.applySegmentationOp(op);
    if (changed > 0) {
        options.scheduleAxisRender(options.axis);
        if (!dragging) {
            options.updatePixelInfo();
            options.scheduleActiveRoiStatsRefresh();
            options.schedule3DMaskSync({ render: true });
        }
    }
    return changed;
}

export async function runRegionGrowToolAtClient(options: {
    axis: ViewAxis;
    clientX: number;
    clientY: number;
    modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean };
    segmentationWorkerBusy: boolean;
    volume: VolumeLike | null;
    segmentation: SegmentationSettings;
    getSliceHitFromClient: (axis: ViewAxis, clientX: number, clientY: number) => SliceHit | null;
    getActiveRoi: () => ActiveRoiRef | null;
    setSegmentationWorkerBusy: (busy: boolean) => void;
    setActiveRoiBusy: (roiId: string | null, busy: boolean) => void;
    getSliceIndicesWithRadius: (axis: ViewAxis, centerSlice: number, radius: number) => number[];
    runRegionGrowSlice: (task: { width: number; height: number; values: Float32Array; seedIndex: number; tolerance: number }) => Promise<Uint32Array>;
    applySelectionIndicesToClass: (
        axis: ViewAxis,
        sliceIndex: number,
        width: number,
        height: number,
        selectedIndices: Uint32Array,
        classId: number,
        eraseFromClassId?: number,
    ) => number;
    invalidateActiveRoiStats: () => void;
    scheduleAxisRender: (axis: ViewAxis) => void;
    scheduleActiveRoiStatsRefresh: (options?: { force?: boolean }) => void;
    updatePixelInfo: () => void;
    schedule3DMaskSync: (options?: { immediate?: boolean; render?: boolean }) => void;
    onProgress?: (progress: { completed: number; total: number }) => void;
}): Promise<void> {
    if (options.segmentationWorkerBusy || !options.volume) return;
    const hit = options.getSliceHitFromClient(options.axis, options.clientX, options.clientY);
    if (!hit) return;
    const active = options.getActiveRoi();
    const paintValue = getEffectiveBrushPaintValue(options.segmentation.paintValue, options.modifiers);
    const eraseMode = paintValue === 0;
    if (!eraseMode && !active) return;
    const classId = eraseMode ? 0 : active!.classId;
    // When erasing with an active ROI, restrict the eraser to that ROI's voxels.
    const eraseFromClassId = (eraseMode && active) ? active.classId : undefined;

    options.setSegmentationWorkerBusy(true);
    if (active && !eraseMode) {
        options.setActiveRoiBusy(active.id, true);
    }
    let changedTotal = 0;
    let targetSliceCount = 0;
    try {
        const targetSlices = options.getSliceIndicesWithRadius(options.axis, hit.sliceIndex, options.segmentation.regionGrowSliceRadius);
        targetSliceCount = targetSlices.length;
        options.onProgress?.({ completed: 0, total: Math.max(1, targetSliceCount) });
        let processedSlices = 0;
        for (const sliceIndex of targetSlices) {
            const slice = options.volume.getSlice(options.axis, sliceIndex);
            const values = slice.data instanceof Float32Array ? slice.data : new Float32Array(slice.data);
            const sx = Math.max(0, Math.min(slice.width - 1, Math.floor(hit.sliceX)));
            const sy = Math.max(0, Math.min(slice.height - 1, Math.floor(hit.sliceY)));
            const seedIndex = sy * slice.width + sx;
            const selected = await options.runRegionGrowSlice({
                width: slice.width,
                height: slice.height,
                values,
                seedIndex,
                tolerance: Math.max(0, options.segmentation.regionGrowTolerance),
            });
            changedTotal += options.applySelectionIndicesToClass(
                options.axis,
                sliceIndex,
                slice.width,
                slice.height,
                selected,
                classId,
                eraseFromClassId,
            );
            processedSlices++;
            options.onProgress?.({ completed: processedSlices, total: Math.max(1, targetSliceCount) });
        }
        if (changedTotal > 0) {
            options.invalidateActiveRoiStats();
            options.scheduleAxisRender(options.axis);
            options.scheduleActiveRoiStatsRefresh({ force: true });
            options.updatePixelInfo();
            options.schedule3DMaskSync({ immediate: true, render: true });
        }
    } catch (error) {
        console.error('Region grow tool failed:', error);
    } finally {
        options.setSegmentationWorkerBusy(false);
        if (active && !eraseMode) {
            options.setActiveRoiBusy(active.id, false);
        }
    }
}
