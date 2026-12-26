import { createGraphics } from '../gpu/graphics.js';
import type { SliceRenderer } from '../gpu/SliceRenderer.js';
import { RENDER_MODE, type MIPRenderer } from '../gpu/MIPRenderer.js';
import { materialLevels } from '../data/materialLevels.js';
import { setVoxelSize } from '../data/voxelSize.js';
import { UIState } from './UIState.js';
import { FilePicker, groupFiles, type GroupResult } from './FilePicker.js';
import { OverlayDockManager } from './OverlayDockManager.js';
import { Mask3DController } from './Mask3DController.js';
import { HistogramController } from './HistogramController.js';
import { RenderScheduler } from './RenderScheduler.js';
import { showStartupError } from './StartupErrorPage.js';
import { LoadingOverlay } from './LoadingOverlay.js';
import { OverlayPanelStateController, type OverlayPanelState } from './OverlayPanelStateController.js';
import { bindThreeDOverlayInteraction, bindTopOverlayInteraction } from './OverlayInteractionController.js';
import {
    initSegmentationSidebarControls,
    updateSegmentationActionButtonsDom,
    updateSegmentationToolButtonsDom,
    updateSegmentationToolRowsDom,
} from './SegmentationSidebarController.js';
import { BrushCursor } from './BrushCursor.js';
import { initSliceInteractionControls, type SliceInteractionHost } from './SliceInteractionController.js';
import { SegmentationFeature } from './SegmentationFeature.js';
import { NotesFeature } from './NotesFeature.js';
import { PackageFeature } from './PackageFeature.js';
import { ViewSnapshotTransition, lerpNumber, shortestAngleDeltaRad } from './ViewSnapshotTransition.js';
import type { InspectionNote, ViewSnapshot } from '../inspection/InspectionTypes.js';
import { loadVolume } from '../loaders/VolumeLoader.js';
import { loadVxlFromUrl } from '../loaders/VxlLoader.js';
import { VolumeData } from '../data/VolumeData.js';
import { StreamingVolumeData } from '../data/StreamingVolumeData.js';
import { NetworkVolumeData } from '../data/NetworkVolumeData.js';
import { VolumeStore, isVolumeFullyLoaded, type ViewerVolume } from '../data/VolumeStore.js';
import { AppMode, type MaskTypedArray, type SegmentationSettings, type ViewAxis } from '../types.js';
import type { MaskVolume } from '../segmentation/MaskTypes.js';
import type { ROIEntry } from '../segmentation/ROIModel.js';
import { SegmentationWorkerClient } from '../segmentation/SegmentationWorkerClient.js';
import { ROIRegistry } from '../segmentation/ROIRegistry.js';
import { SegmentationStore } from '../segmentation/SegmentationStore.js';
import { BrickCacheSettings } from './BrickCacheSettings.js';

const DEG = Math.PI / 180;
const AXES: ViewAxis[] = ['xy', 'xz', 'yz'];
const BRICK_SIZE = 8;
const MAX_SAFE_3D_UPLOAD_BYTES = 384 * 1024 * 1024; // 384 MB conservative budget
const THRESHOLD_AUTO_SAMPLE_CAP = 65_536;
const THRESHOLD_AUTO_HISTOGRAM_BINS = 256;
const NOTE_GOTO_ANIMATION_MS = 320;

interface OtsuThresholdStats {
    min: number;
    max: number;
    binaryThreshold: number;
    lowerThreshold: number;
    upperThreshold: number;
}

function computeOtsuThresholdStats(
    values: Float32Array,
    sampleCap: number,
    histogramBinsRaw: number,
): OtsuThresholdStats | null {
    if (values.length === 0) return null;
    const sampleCount = Math.max(1, Math.min(values.length, sampleCap));
    const sample = new Float32Array(sampleCount);
    let min = Infinity;
    let max = -Infinity;
    if (values.length <= sampleCount) {
        for (let i = 0; i < sampleCount; i++) {
            const value = values[i];
            sample[i] = value;
            if (value < min) min = value;
            if (value > max) max = value;
        }
    } else {
        const scale = (values.length - 1) / Math.max(1, sampleCount - 1);
        for (let i = 0; i < sampleCount; i++) {
            const value = values[Math.floor(i * scale)];
            sample[i] = value;
            if (value < min) min = value;
            if (value > max) max = value;
        }
    }
    if (!(max > min) || !Number.isFinite(min) || !Number.isFinite(max)) {
        return null;
    }

    const histogramBins = Math.max(16, Math.floor(histogramBinsRaw));
    const histogram = new Float64Array(histogramBins);
    const range = max - min;
    const scale = (histogramBins - 1) / range;
    for (let i = 0; i < sample.length; i++) {
        const value = sample[i];
        const bin = Math.max(0, Math.min(histogramBins - 1, Math.floor((value - min) * scale)));
        histogram[bin] += 1;
    }
    const total = sample.length;

    // Binary Otsu threshold.
    let bestBinaryScore = -Infinity;
    let bestBinaryThreshold = 0;
    let prefixWeight = 0;
    let prefixMean = 0;
    let totalMean = 0;
    for (let i = 0; i < histogramBins; i++) {
        totalMean += i * histogram[i];
    }
    for (let t = 0; t < histogramBins - 1; t++) {
        const count = histogram[t];
        prefixWeight += count;
        prefixMean += t * count;
        const suffixWeight = total - prefixWeight;
        if (prefixWeight <= 0 || suffixWeight <= 0) continue;
        const mean0 = prefixMean / prefixWeight;
        const mean1 = (totalMean - prefixMean) / suffixWeight;
        const score = prefixWeight * suffixWeight * (mean0 - mean1) * (mean0 - mean1);
        if (score > bestBinaryScore) {
            bestBinaryScore = score;
            bestBinaryThreshold = t;
        }
    }

    // Multi-Otsu (3 classes) thresholds.
    const omega = new Float64Array(histogramBins);
    const mu = new Float64Array(histogramBins);
    let omegaAcc = 0;
    let muAcc = 0;
    for (let i = 0; i < histogramBins; i++) {
        const p = histogram[i] / total;
        omegaAcc += p;
        muAcc += p * i;
        omega[i] = omegaAcc;
        mu[i] = muAcc;
    }
    const muTotal = mu[histogramBins - 1];
    const eps = 1e-8;
    let bestMultiScore = -Infinity;
    let bestT1 = -1;
    let bestT2 = -1;
    for (let t1 = 0; t1 < histogramBins - 2; t1++) {
        const w0 = omega[t1];
        if (w0 <= eps) continue;
        const m0 = mu[t1] / w0;
        for (let t2 = t1 + 1; t2 < histogramBins - 1; t2++) {
            const w1 = omega[t2] - omega[t1];
            const w2 = 1 - omega[t2];
            if (w1 <= eps || w2 <= eps) continue;
            const m1 = (mu[t2] - mu[t1]) / w1;
            const m2 = (muTotal - mu[t2]) / w2;
            const score = w0 * (m0 - muTotal) * (m0 - muTotal)
                + w1 * (m1 - muTotal) * (m1 - muTotal)
                + w2 * (m2 - muTotal) * (m2 - muTotal);
            if (score > bestMultiScore) {
                bestMultiScore = score;
                bestT1 = t1;
                bestT2 = t2;
            }
        }
    }

    if (bestT1 < 0 || bestT2 <= bestT1) {
        const span = Math.max(1, Math.floor(histogramBins / 6));
        bestT1 = Math.max(0, bestBinaryThreshold - span);
        bestT2 = Math.min(histogramBins - 1, bestBinaryThreshold + span);
        if (bestT2 <= bestT1) bestT2 = Math.min(histogramBins - 1, bestT1 + 1);
    }

    const thresholdFromBin = (bin: number): number => min + ((bin + 1) / histogramBins) * range;
    const lowerThreshold = thresholdFromBin(bestT1);
    const upperThreshold = thresholdFromBin(bestT2);
    return {
        min,
        max,
        binaryThreshold: thresholdFromBin(bestBinaryThreshold),
        lowerThreshold: Math.min(lowerThreshold, upperThreshold),
        upperThreshold: Math.max(lowerThreshold, upperThreshold),
    };
}

function formatNumeric(value: number, digits = 2): string {
    if (!Number.isFinite(value)) return '-';
    return value.toLocaleString(undefined, {
        minimumFractionDigits: 0,
        maximumFractionDigits: digits,
    });
}

function rgb01ToHex(color: [number, number, number]): string {
    const toHex = (v: number) => Math.round(Math.max(0, Math.min(1, v)) * 255).toString(16).padStart(2, '0');
    return `#${toHex(color[0])}${toHex(color[1])}${toHex(color[2])}`;
}

function clampIndex(value: number, max: number): number {
    if (!Number.isFinite(value)) return 0;
    return Math.max(0, Math.min(max, Math.floor(value)));
}

function getNormalizedTravel(from: number, to: number, size: number): number {
    const denom = Math.max(1, size - 1);
    return Math.max(0, Math.min(1, Math.abs(to - from) / denom));
}

/** Credit and license are in public/samples/LICENSE.txt. */
const SAMPLE_SCAN = 'samples/desert-iguana.nii.gz';
/** Tours of the samples, in the format of Export Notes. */
const SAMPLE_TOUR = 'samples/desert-iguana-tour.json';
const BATTERY_TOUR = 'samples/battery-18650-tour.json';
/** A second sample, streamed from here. Too large for the repository; without a URL its button is hidden. */
const BATTERY_SCAN_URL = import.meta.env.VITE_BATTERY_SCAN_URL as string | undefined;

function formatRulerDistance(dist: number, unit: string): string {
    if (dist >= 100) return `${Math.round(dist)} ${unit}`;
    if (dist >= 10) return `${dist.toFixed(1)} ${unit}`;
    return `${dist.toFixed(2)} ${unit}`;
}

function formatBytes(bytes: number): string {
    if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let size = bytes;
    let unitIndex = 0;
    while (size >= 1024 && unitIndex < units.length - 1) {
        size /= 1024;
        unitIndex++;
    }
    const digits = size >= 100 || unitIndex === 0 ? 0 : size >= 10 ? 1 : 2;
    return `${size.toFixed(digits)} ${units[unitIndex]}`;
}

function bytesPerVoxel(dataType: string): number {
    switch (dataType.toLowerCase()) {
        case 'uint8':
        case 'int8':
            return 1;
        case 'uint16':
        case 'int16':
            return 2;
        case 'uint32':
        case 'int32':
        case 'float32':
            return 4;
        case 'float64':
            return 8;
        default:
            return 1;
    }
}

function estimateVolumeBytes(dimensions: [number, number, number], dataType: string): number {
    const [nx, ny, nz] = dimensions;
    return nx * ny * nz * bytesPerVoxel(dataType);
}

/**
 * Top-level application orchestrator.
 * Manages renderers, user interaction, histogram, and crosshairs.
 */
export class ViewerApp {
    private maxTextureDimension3D = 0;
    private uiState = new UIState();
    private filePicker: FilePicker | null = null;
    private volumeStore = new VolumeStore();
    /** Tracks the volume that started a 3D resolution change; used to detect stale async results. */
    private resolution3DVolumeToken: object | null = null;
    /** AbortController for all persistent window/document event listeners. */
    private readonly globalAbort = new AbortController();
    private segmentationStore = new SegmentationStore(512);
    private roiRegistry = new ROIRegistry();
    private maskSliceBuffers: Record<ViewAxis, MaskTypedArray | null> = { xy: null, xz: null, yz: null };
    private maskDisplaySliceBuffers: Record<ViewAxis, MaskTypedArray | null> = { xy: null, xz: null, yz: null };
    private lastRenderedMaskSlice: Record<ViewAxis, number> = { xy: -1, xz: -1, yz: -1 };
    /** The mask buffer each slice renderer currently holds on the GPU (null: none). */
    private uploadedMaskSlices: Record<ViewAxis, MaskTypedArray | null> = { xy: null, xz: null, yz: null };
    /** What each slice renderer currently holds on the GPU; see renderSlice(). */
    private drawnSlices: Record<ViewAxis, {
        volume: ViewerVolume;
        index: number;
        generation: number;
        isLowRes: boolean;
        fullResFraction?: number;
    } | null> = { xy: null, xz: null, yz: null };
    /** Phase 0: XY active fetch starts unlocked. XZ unlocks when XY is sharp. YZ unlocks on user interaction. */
    private axisActiveUnlocked: Record<ViewAxis, boolean> = { xy: true, xz: false, yz: false };
    /** Prefetch suppressed until post-startup phase or user interaction (avoids XZ/YZ prefetch storm). */
    private axisPrefetchUnlocked: Record<ViewAxis, boolean> = { xy: false, xz: false, yz: false };
    private segmentationFeature: SegmentationFeature | null = null;
    private notesFeature: NotesFeature | null = null;
    private packageFeature: PackageFeature | null = null;
    private exportPackageBtn: HTMLElement | null = null;
    private sharePackageBtn: HTMLElement | null = null;
    private readonly mask3D: Mask3DController = new Mask3DController({
        getMipRenderer: () => this.mipRenderer,
        getMaskVolume: () => this.maskVolume,
        getSegmentationSettings: () => this.uiState.state.segmentation,
        getActiveRoi: () => this.getActiveRoi(),
        getRoiEntries: () => this.roiEntries,
        isSegmentationDragging: () => this.segmentationDragging,
    });
    private readonly histogram: HistogramController = new HistogramController(
        {
            getVolume: () => this.volume,
            getSliceRenderers: () => this.sliceRenderers,
            getMipRenderer: () => this.mipRenderer,
            scheduleRender: () => this.scheduleRender(),
        },
        this.globalAbort.signal,
    );
    private segmentationWorker = new SegmentationWorkerClient();
    private thresholdGuideCacheKey: string | null = null;
    private thresholdGuideCacheValue: OtsuThresholdStats | null = null;
    private actionShortcutOverride: 0 | 1 | null = null;
    private activePaintStrokeId: number | null = null;
    private nextPaintStrokeId = 1;
    private readonly viewSnapshotTransition = new ViewSnapshotTransition();
    // Snapshot of notes + ROIs at the last load/export/share; differs once the user adds work.
    private savedWorkFingerprint = '';

    // Incremented on every new load so late callbacks from a previous file are dropped.
    private volumeLoadGeneration = 0;
    private loadAbort: AbortController | null = null;

    // Renderers
    private sliceRenderers: Record<ViewAxis, SliceRenderer | null> = { xy: null, xz: null, yz: null };
    private sliceCanvases: Record<ViewAxis, HTMLCanvasElement | null> = { xy: null, xz: null, yz: null };
    private mipRenderer: MIPRenderer | null = null;

    // Crosshair state (volume voxel coords)
    private crosshairPos = { x: 0, y: 0, z: 0 };
    private crosshairsEnabled = false;
    /** The slice at which the 3D view is cut open. */
    private clipAxis: ViewAxis | null = null;
    /** The entry of drawnSlices whose content is on the cut face. */
    private clippedSlice: object | null = null;

    // Ruler measurement
    private rulerMode = false;
    private rulerDrawing = false;
    private rulerDragAxis: ViewAxis | null = null;
    private rulerMeasurements: Record<ViewAxis, { start: { x: number; y: number }; end: { x: number; y: number } } | null> = { xy: null, xz: null, yz: null };
    /** Whether each ruler overlay canvas currently has anything drawn on it. */
    private rulerOverlayDrawn: Record<ViewAxis, boolean> = { xy: false, xz: false, yz: false };
    private measurementCanvases: Record<ViewAxis, HTMLCanvasElement | null> = { xy: null, xz: null, yz: null };
    private rulerBtn: HTMLElement | null = null;

    // ROI selection
    private roiDragging = false;
    private roiAxis: ViewAxis | null = null;
    private roiStartCSS = { x: 0, y: 0 };
    private roiEndCSS = { x: 0, y: 0 };
    private roiOverlay: HTMLDivElement | null = null;

    // View maximize
    private maximizedView: string | null = null;

    // Active 2D view for keyboard slice navigation
    private activeAxis: ViewAxis = 'xy';

    // 2D drag state
    private slice2DDragging = false;
    private slice2DDidMove = false;
    private slice2DLastX = 0;
    private slice2DLastY = 0;
    private slice2DStartX = 0;
    private slice2DStartY = 0;
    private slice2DDragAxis: ViewAxis | null = null;
    private segmentationDragging = false;
    private segmentationDragAxis: ViewAxis | null = null;
    private viewRotationQuarter = 0; // 0..3, clockwise 90deg steps for all views

    private readonly renderScheduler: RenderScheduler = new RenderScheduler({
        renderAll: () => this.renderAll(),
        renderSlices: () => this.renderSlices(),
        renderSlice: (axis) => this.renderSlice(axis),
    });
    private loadingOverlay!: LoadingOverlay;
    /** ?vxl= load kicked off at the top of initialize() so network RTTs overlap GPU/UI init. */
    private pendingVxlLoad: { url: string; promise: Promise<NetworkVolumeData> } | null = null;
    /** Volume to find the material levels in when Isosurface or Sum projection is first shown; null once done. */
    private levelsSource: VolumeData | null = null;
    private overlayPanelState = new OverlayPanelStateController();
    private threeDControlsTimer: number | null = null;
    private zoomDockOpen = false;

    // DOM references
    private dropZoneEl!: HTMLElement;
    private canvas3D!: HTMLCanvasElement;
    private fileNameEl!: HTMLElement;
    private imageInfoEl!: HTMLElement;
    private zoomLevelEl!: HTMLElement;
    private placeholder!: HTMLElement;
    private ct3DView!: HTMLElement;
    private imageWrapper!: HTMLElement;
    private sliceIndicators!: Record<ViewAxis, HTMLElement>;
    private histogramCanvas!: HTMLCanvasElement;
    private pixelInfoEl!: HTMLElement;
    private pixelInfoGroup!: HTMLElement;
    private viewportContainers!: Record<string, HTMLElement>;
    private topOverlay: HTMLElement | null = null;
    private toolDock: HTMLElement | null = null;
    private toolDockGrip: HTMLElement | null = null;
    private zoomDockGroup: HTMLElement | null = null;
    private zoomDockBtn: HTMLButtonElement | null = null;
    private zoomDockFlyout: HTMLElement | null = null;
    private dockLogoBtn: HTMLElement | null = null;
    private aboutPopover: HTMLElement | null = null;
    private brickCacheSettings: BrickCacheSettings | null = null;
    private histogramOverlay: HTMLElement | null = null;
    private histogramGrip: HTMLElement | null = null;
    private histogramToggleBtn: HTMLElement | null = null;
    private histogramPinBtn: HTMLElement | null = null;
    private footerInfoPanel: HTMLElement | null = null;
    private footerInfoGrid: HTMLElement | null = null;
    private voxelSizeForm: HTMLElement | null = null;
    private segmentationOverlay: HTMLElement | null = null;
    private segmentationGrip: HTMLElement | null = null;
    private segmentationPinBtn: HTMLElement | null = null;
    private segmentationAddRoiBtn: HTMLElement | null = null;
    private segRoiList: HTMLElement | null = null;
    private segToolPalette: HTMLElement | null = null;
    private segModeBtn: HTMLElement | null = null;
    private toolModePanel: HTMLElement | null = null;
    private toolModeSegmentation: HTMLElement | null = null;
    private sliceControls: HTMLElement | null = null;
    private sliceGrip: HTMLElement | null = null;
    private viewport3DControls: HTMLElement | null = null;
    private viewport3DChip: HTMLElement | null = null;
    private viewport3DPanel: HTMLElement | null = null;
    private resolutionChipText: HTMLElement | null = null;
    private segRoiImportInput: HTMLInputElement | null = null;
    private segPackageImportInput: HTMLInputElement | null = null;
    private notesOverlay: HTMLElement | null = null;
    private notesGrip: HTMLElement | null = null;
    private notesModeBtn: HTMLElement | null = null;
    private overlayDock: OverlayDockManager | null = null;
    private brushCursor: BrushCursor | null = null;

    private get maskVolume(): MaskVolume | null {
        return this.segmentationStore.maskVolume;
    }

    private get roiEntries(): ROIEntry[] {
        return this.roiRegistry.entries;
    }

    private get volume(): VolumeData | StreamingVolumeData | NetworkVolumeData | null {
        return this.volumeStore.volume;
    }

    private set volume(next: VolumeData | StreamingVolumeData | NetworkVolumeData | null) {
        this.volumeStore.volume = next;
        if (next !== null) this.clearRulerMeasurements();
    }

    private get current3DResolution(): 'low' | 'mid' | 'full' {
        return this.volumeStore.current3DResolution;
    }

    private set current3DResolution(next: 'low' | 'mid' | 'full') {
        this.volumeStore.current3DResolution = next;
    }

    private get overlayState(): Readonly<OverlayPanelState> {
        return this.overlayPanelState.state;
    }

    private addManagedEventListener<K extends keyof GlobalEventHandlersEventMap>(
        target: EventTarget | null | undefined,
        type: K,
        listener: (event: GlobalEventHandlersEventMap[K]) => void,
        options?: boolean | AddEventListenerOptions,
    ): void;
    private addManagedEventListener<K extends keyof DocumentEventMap>(
        target: Document | null | undefined,
        type: K,
        listener: (event: DocumentEventMap[K]) => void,
        options?: boolean | AddEventListenerOptions,
    ): void;
    private addManagedEventListener(
        target: EventTarget | null | undefined,
        type: string,
        listener: EventListenerOrEventListenerObject,
        options?: boolean | AddEventListenerOptions,
    ): void;
    private addManagedEventListener(
        target: EventTarget | null | undefined,
        type: string,
        listener: EventListenerOrEventListenerObject,
        options: boolean | AddEventListenerOptions = {},
    ): void {
        if (!target) return;
        if (typeof options === 'boolean') {
            target.addEventListener(type, listener, { capture: options, signal: this.globalAbort.signal });
            return;
        }
        target.addEventListener(type, listener, { ...options, signal: this.globalAbort.signal });
    }

    private getSegmentationFeature(): SegmentationFeature {
        if (this.segmentationFeature) return this.segmentationFeature;
        this.segmentationFeature = new SegmentationFeature({
            getSegmentationState: () => this.uiState.state.segmentation,
            getVolume: () => this.volume,
            getMaskVolume: () => this.maskVolume,
            getRoiEntries: () => this.roiEntries,
            getActiveRoi: () => this.getActiveRoi(),
            getSegRoiList: () => this.segRoiList,
            getSegmentationPinBtn: () => this.segmentationPinBtn,
            getSliceRenderer: (axis) => this.sliceRenderers[axis],
            getSliceCanvas: (axis) => this.sliceCanvases[axis],
            getSliceIndex: (axis) => this.uiState.state.slices[axis],
            getViewportContainer: (axis) => this.viewportContainers[axis] ?? null,
            getDisplayWindowRange: () => this.histogram.getDisplayWindow(),
            getFileName: () => this.uiState.state.fileName,
            getDisplayFileName: () => this.fileNameEl?.textContent ?? this.uiState.state.fileName,
            findRoiById: (id) => this.findRoiById(id),
            removeRoiById: (id) => this.roiRegistry.removeById(id),
            addRoiWithClassId: (classId, options) => this.roiRegistry.addWithClassId(classId, options),
            addRoiToRegistry: (maxClassId) => this.roiRegistry.add(maxClassId),
            findRoiByClassId: (classId) => this.roiRegistry.findByClassId(classId),
            resetRoiRegistry: () => this.roiRegistry.reset(),
            getSegmentationStore: () => this.segmentationStore,
            getSegmentationWorker: () => this.segmentationWorker,
            ensureMaskVolumeForCurrentVolume: () => this.ensureMaskVolumeForCurrentVolume(),
            resetMaskSliceCaches: () => this.resetMaskRuntime(),
            rgb01ToHex: (color) => rgb01ToHex(color),
            commitSegmentationState: (next) => this.uiState.update({ segmentation: next }),
            applySegmentationNumericInputConfig: (seg, thresholdMinInput, thresholdMaxInput, toleranceInput) =>
                this.applySegmentationNumericInputConfig(seg, thresholdMinInput, thresholdMaxInput, toleranceInput),
            syncThresholdRangeUI: (seg) => this.syncThresholdRangeUI(seg),
            updateSegmentationToolRows: (activeTool) => this.updateSegmentationToolRows(activeTool),
            updateSegmentationToolButtons: (activeTool) => this.updateSegmentationToolButtons(activeTool),
            updateSegmentationPanelVisibility: () => this.updateSegmentationPanelVisibility(),
            updateInteractionCursor: () => this.updateInteractionCursor(),
            refreshSegmentationActionButtons: () => this.refreshSegmentationActionButtons(),
            scheduleSliceRender: () => this.scheduleSliceRender(),
            scheduleAxisRender: (axis) => this.scheduleAxisRender(axis),
            updatePixelInfo: () => this.updatePixelInfo(),
            mark3DPaletteDirty: () => this.mask3D.markPaletteDirty(),
            mark3DMaskDirty: () => this.mask3D.markMaskDirty(),
            schedule3DMaskSync: (options) => this.mask3D.schedule(options),
            isSegmentationDragging: () => this.segmentationDragging,
            getActivePaintStrokeId: () => this.activePaintStrokeId,
            isSegmentationMode: () => this.isSegmentationMode(),
            maxSlice: (axis) => this.maxSlice(axis),
            formatNumeric: (value, digits) => formatNumeric(value, digits),
        });
        return this.segmentationFeature;
    }

    private getNotesFeature(): NotesFeature {
        if (this.notesFeature) return this.notesFeature;
        this.notesFeature = new NotesFeature({
            getVolume: () => this.volume,
            getSliceRenderer: (axis) => this.sliceRenderers[axis],
            getSliceCanvas: (axis) => this.sliceCanvases[axis],
            getSliceIndex: (axis) => this.uiState.state.slices[axis],
            projectTo3DView: (point) => this.mipRenderer?.project(point) ?? null,
            captureViewSnapshot: () => this.captureViewSnapshot(),
            applyViewSnapshot: (state, options) => {
                // Note navigation is explicit user interaction — unlock all phases for all axes
                for (const axis of AXES) {
                    this.axisActiveUnlocked[axis] = true;
                    this.axisPrefetchUnlocked[axis] = true;
                }
                this.applyViewSnapshot(state, options);
            },
            getRoiEntries: () => this.roiEntries,
            getDisplayFileName: () => this.fileNameEl?.textContent ?? this.uiState.state.fileName,
            scheduleSliceRender: () => this.scheduleSliceRender(),
            scheduleRender: () => this.scheduleRender(),
            updateInteractionCursor: () => this.updateInteractionCursor(),
            buildSegmentationPayload: () => this.getSegmentationFeature().buildSegmentationPayload(),
            importSegmentationFromPayload: (payload) => this.getSegmentationFeature().importSegmentationPackageFromPayload(payload),
        });
        return this.notesFeature;
    }

    private getPackageFeature(): PackageFeature {
        if (this.packageFeature) return this.packageFeature;
        this.packageFeature = new PackageFeature({
            getDropZoneEl: () => this.dropZoneEl,
            resetForNewVolume: () => this.resetForNewVolume(),
            setUiLoading: (loading) => this.uiState.setLoading(loading),
            setUiFileLoaded: (name) => this.uiState.setFileLoaded(name),
            showLoadingOverlay: (message) => this.loadingOverlay.showLoading(message),
            updateLoadingOverlay: (message) => this.loadingOverlay.update(message),
            hideLoadingOverlay: () => this.loadingOverlay.hide(),
            showErrorOverlay: (message) => this.loadingOverlay.showError(message),
            showWarningOverlay: (title, message) => this.loadingOverlay.showWarning(title, message),
            setFileNameText: (text) => {
                this.fileNameEl.textContent = text;
            },
            setImageInfoText: (text) => {
                this.imageInfoEl.textContent = text;
            },
            refreshFooterInfoDetails: () => this.refreshFooterInfoDetails(),
            getCurrentVolume: () => this.volume,
            replaceCurrentVolume: (volume, options) => this.volumeStore.replaceVolume(volume, options),
            normalizeNavigationForVolume: (volume) => this.normalizeNavigationForVolume(volume),
            wireStreamingCallbacks: (volume) => this.wireStreamingCallbacks(volume),
            configureSegmentationForVolume: (volume) => {
                this.setSegmentationState({
                    thresholdMin: volume.min,
                    thresholdMax: volume.max,
                    regionGrowTolerance: this.computeAutoRegionGrowTolerance(volume.min, volume.max),
                });
            },
            displayVolume: () => this.displayVolume(),
            applyViewSnapshot: (snapshot) => this.applyViewSnapshot(snapshot),
            captureViewSnapshot: () => this.captureViewSnapshot(),
            getAllNotes: () => this.getNotesFeature().getAllNotes(),
            importNotesFromManifest: (notes) => this.getNotesFeature().importNotesFromManifest(notes),
            beginImportedNotesGuidedReview: (delayMs) => this.getNotesFeature().beginInitialGuidedReview(delayMs),
            ensureMaskVolumeForCurrentVolume: () => this.ensureMaskVolumeForCurrentVolume(),
            getRoiEntries: () => this.roiEntries,
            findRoiById: (id) => this.findRoiById(id),
            addRoiWithClassId: (classId, options) => this.roiRegistry.addWithClassId(classId, options),
            getSegmentationStore: () => this.segmentationStore,
            resetMaskSliceCaches: () => this.resetMaskRuntime(),
            mark3DMaskDirty: () => this.mask3D.markMaskDirty(),
            mark3DPaletteDirty: () => this.mask3D.markPaletteDirty(),
            schedule3DMaskSync: (options) => this.mask3D.schedule(options),
            scheduleSliceRender: () => this.scheduleSliceRender(),
            renderRoiList: () => this.getSegmentationFeature().renderRoiList(),
            refreshExportPackageBtnState: () => this.updateExportPackageBtnState(),
            getFileNameForExport: () => this.uiState.state.fileName,
            markWorkSaved: () => this.markWorkSaved(),
        });
        return this.packageFeature;
    }

    async initialize(): Promise<void> {
        // Start the remote ?vxl= fetch immediately so its round-trips overlap
        // WebGPU adapter/device creation and UI setup. Manifest/zip loads go
        // through PackageFeature and are started at the end of initialize().
        const queryParams = new URLSearchParams(window.location.search);
        const eagerVxlUrl = !queryParams.get('manifest') && !queryParams.get('zip')
            ? queryParams.get('vxl')
            : null;
        if (eagerVxlUrl) {
            this.pendingVxlLoad = {
                url: eagerVxlUrl,
                promise: loadVxlFromUrl(eagerVxlUrl, (stage, pct) => {
                    const pctText = pct !== undefined ? ` ${pct}%` : '';
                    // No-op until loadFromUrl() shows the overlay.
                    this.loadingOverlay?.update(`${stage}${pctText}`);
                }),
            };
            // Error is surfaced when loadFromUrl() awaits the promise.
            this.pendingVxlLoad.promise.catch(() => {});
        }

        // Grab DOM references
        this.dropZoneEl = document.getElementById('dropZone') as HTMLElement;
        this.canvas3D = document.getElementById('canvas3D') as HTMLCanvasElement;
        this.fileNameEl = document.getElementById('fileName') as HTMLElement;
        this.imageInfoEl = document.getElementById('imageInfo') as HTMLElement;
        this.zoomLevelEl = document.getElementById('zoomLevel') as HTMLElement;
        this.placeholder = document.getElementById('placeholder') as HTMLElement;
        this.ct3DView = document.getElementById('ct3DView') as HTMLElement;
        this.imageWrapper = document.getElementById('imageWrapper') as HTMLElement;
        this.loadingOverlay = new LoadingOverlay(this.imageWrapper);
        this.histogramCanvas = document.getElementById('histogramCanvas') as HTMLCanvasElement;
        this.pixelInfoEl = document.getElementById('pixelInfo') as HTMLElement;
        this.pixelInfoGroup = document.getElementById('pixelInfoGroup') as HTMLElement;
        this.topOverlay = document.getElementById('topOverlay');
        this.toolDock = document.getElementById('toolDock');
        this.toolDockGrip = document.getElementById('toolDockGrip');
        this.zoomDockGroup = document.getElementById('zoomDockGroup');
        this.zoomDockBtn = document.getElementById('zoomDockBtn') as HTMLButtonElement | null;
        this.zoomDockFlyout = document.getElementById('zoomDockFlyout');
        this.dockLogoBtn = document.getElementById('dockLogoBtn');
        this.measurementCanvases.xy = document.getElementById('measureXY') as HTMLCanvasElement | null;
        this.measurementCanvases.xz = document.getElementById('measureXZ') as HTMLCanvasElement | null;
        this.measurementCanvases.yz = document.getElementById('measureYZ') as HTMLCanvasElement | null;
        this.rulerBtn = document.getElementById('rulerBtn');
        this.aboutPopover = document.getElementById('aboutPopover');
        this.histogramOverlay = document.getElementById('histogramOverlay');
        this.histogramGrip = document.getElementById('histogramGrip');
        this.histogramToggleBtn = document.getElementById('histogramToggleBtn');
        this.histogramPinBtn = document.getElementById('histogramPinBtn');
        this.footerInfoPanel = document.getElementById('footerInfoPanel');
        this.footerInfoGrid = document.getElementById('footerInfoGrid');
        this.voxelSizeForm = document.getElementById('voxelSizeForm');
        this.segmentationOverlay = document.getElementById('segmentationOverlay');
        this.segmentationGrip = document.getElementById('segmentationGrip');
        this.segmentationPinBtn = document.getElementById('segmentationPinBtn');
        this.segmentationAddRoiBtn = document.getElementById('segmentationAddRoiBtn');
        this.segRoiList = document.getElementById('segRoiList');
        this.segToolPalette = document.getElementById('segToolPalette');
        this.segModeBtn = document.getElementById('segModeBtn');
        this.toolModePanel = document.getElementById('toolModePanel');
        this.toolModeSegmentation = document.getElementById('toolModeSegmentation');
        this.sliceControls = document.getElementById('sliceControls');
        this.sliceGrip = document.getElementById('sliceGrip');
        this.viewport3DControls = document.getElementById('viewport3DControls');
        this.viewport3DChip = document.getElementById('viewport3DChip');
        this.viewport3DPanel = document.getElementById('viewport3DPanel');
        this.resolutionChipText = document.getElementById('resolutionChipText');
        this.segRoiImportInput = document.getElementById('segRoiImportInput') as HTMLInputElement | null;
        this.segPackageImportInput = document.getElementById('segPackageImportInput') as HTMLInputElement | null;
        this.notesOverlay = document.getElementById('notesOverlay');
        this.notesGrip = document.getElementById('notesGrip');
        this.notesModeBtn = document.getElementById('notesModeBtn');

        this.sliceCanvases.xy = document.getElementById('canvasXY') as HTMLCanvasElement;
        this.sliceCanvases.xz = document.getElementById('canvasXZ') as HTMLCanvasElement;
        this.sliceCanvases.yz = document.getElementById('canvasYZ') as HTMLCanvasElement;

        this.sliceIndicators = {
            xy: document.getElementById('sliceIndicatorXY') as HTMLElement,
            xz: document.getElementById('sliceIndicatorXZ') as HTMLElement,
            yz: document.getElementById('sliceIndicatorYZ') as HTMLElement,
        };

        this.viewportContainers = {
            xy: this.sliceCanvases.xy!.closest('.viewport-container') as HTMLElement,
            xz: this.sliceCanvases.xz!.closest('.viewport-container') as HTMLElement,
            yz: this.sliceCanvases.yz!.closest('.viewport-container') as HTMLElement,
            '3d': this.canvas3D.closest('.viewport-container') as HTMLElement,
        };

        const fileInput = document.getElementById('fileInput') as HTMLInputElement;
        const dropZone = this.dropZoneEl;

        // Initialize graphics
        try {
            // Renderers silently stop drawing once the device is gone; tell the user.
            const graphics = await createGraphics((message) => {
                this.loadingOverlay.showWarning(
                    'Graphics device lost',
                    `The GPU stopped responding (${message}). This can happen with very large `
                    + 'volumes or after a driver reset. Reload the page to continue; unsaved '
                    + 'segmentation and notes will be lost, so export them first if you can.',
                );
            });
            this.maxTextureDimension3D = graphics.maxTextureDimension3D;

            for (const axis of AXES) {
                this.sliceRenderers[axis] = graphics.createSliceRenderer(this.sliceCanvases[axis]!);
            }
            this.mipRenderer = graphics.createMIPRenderer(this.canvas3D);
            this.mipRenderer.onDraw = () => this.notesFeature?.drawMarkers3D();
            this.uiState.update({ gpuAvailable: true });

            this.ct3DView.style.display = 'grid';
            // The start card stays until something is opened.
            this.placeholder.hidden = ['manifest', 'zip', 'vxl'].some(key => queryParams.has(key));
            this.uiState.on('loading', ({ loading }) => { this.placeholder.hidden = loading || !!this.volume; });
            this.uiState.on('fileloaded', () => { this.placeholder.hidden = true; });
            this.mipRenderer.clear();
        } catch (err) {
            console.error('Graphics initialization failed:', err);
            this.uiState.update({ gpuAvailable: false });
            showStartupError(err);
            return;
        }

        // File picker
        this.filePicker = new FilePicker(fileInput, dropZone, (result) => this.handleFiles(result));

        document.getElementById('startOpenBtn')?.addEventListener('click', () => this.filePicker?.open());
        document.getElementById('sampleBtn')?.addEventListener('click', () => {
            void this.openWithTour(SAMPLE_TOUR, () => this.openSample());
        });
        if (BATTERY_SCAN_URL) {
            const button = document.getElementById('batterySampleBtn')!;
            button.hidden = document.getElementById('batteryCredit')!.hidden = false;
            button.addEventListener('click', () => {
                void this.openWithTour(BATTERY_TOUR, () => this.loadFromUrl(BATTERY_SCAN_URL));
            });
        }

        // Controls
        this.initControls();
        this.init2DControls();
        this.init3DControls();
        this.initSidebarControls();
        this.histogram.bind(this.histogramCanvas);
        this.bindOverlayUI();
        this.initResizeObservers();
        this.updateToolModePanel();
        this.updateToolModePanelSide();
        // Every load path ends in setFileLoaded, after package notes/ROIs are imported.
        this.uiState.on('fileloaded', () => this.markWorkSaved());
        this.markWorkSaved();
        window.addEventListener('beforeunload', (e) => {
            // Notes and ROIs live only in memory; closing the tab would lose them silently.
            if (this.workFingerprint() !== this.savedWorkFingerprint) {
                e.preventDefault();
                return;
            }
            this.segmentationWorker.dispose();
        }, { signal: this.globalAbort.signal });

        // Export package button
        this.exportPackageBtn = document.getElementById('exportPackageBtn');
        if (this.exportPackageBtn) {
            this.exportPackageBtn.addEventListener('click', () => void this.getPackageFeature().handleExportPackage(), {
                signal: this.globalAbort.signal,
            });
        }

        // Share package button
        this.sharePackageBtn = document.getElementById('sharePackageBtn');
        if (this.sharePackageBtn) {
            this.sharePackageBtn.addEventListener('click', () => void this.getPackageFeature().handleSharePackage(), {
                signal: this.globalAbort.signal,
            });
        }

        // Auto-load from URL query parameters (manifest > zip > vxl).
        // The vxl case awaits the fetch already started at the top of initialize().
        const manifestParam = queryParams.get('manifest');
        const zipParam = queryParams.get('zip');
        if (manifestParam) {
            void this.getPackageFeature().loadFromManifest(manifestParam);
        } else if (zipParam) {
            void this.getPackageFeature().loadFromPackageZip(zipParam);
        } else if (eagerVxlUrl) {
            this.loadFromUrl(eagerVxlUrl);
        }
    }

    /** Tear down all persistent event listeners and owned resources. */
    dispose(): void {
        this.cancelViewSnapshotAnimation();
        this.globalAbort.abort();
        this.packageFeature?.dispose();
        this.packageFeature = null;
        this.segmentationFeature?.dispose();
        this.segmentationFeature = null;
        this.segmentationWorker.dispose();
        this.segmentationStore.clearMask();
        this.volumeStore.clear({ disposeStreaming: true, resetResolution: true });
    }

    // ================================================================
    // Rendering
    // ================================================================

    private renderAll(): void {
        if (!this.volume) {
            this.mipRenderer?.clear();
            return;
        }
        for (const axis of AXES) {
            this.renderSlice(axis);
        }
        if (this.mipRenderer) {
            this.mask3D.applyOverlaySettings();
            const seg = this.uiState.state.segmentation;
            if (this.mask3D.isDirty() && seg.visible) {
                this.mask3D.schedule({ render: false });
            }
            this.mipRenderer.render();
        }
    }

    private renderSlices(): void {
        if (!this.volume) return;
        for (const axis of AXES) {
            this.renderSlice(axis);
        }
    }

    private renderSlice(axis: ViewAxis): void {
        const renderer = this.sliceRenderers[axis];
        const volume = this.volume;
        if (!renderer || !volume) return;

        const index = this.getClampedSliceIndex(axis, this.uiState.state.slices[axis], volume.dimensions);

        // Extract and upload the slice only when its content can have changed.
        // Zoom, pan, window and crosshair are uniforms: those frames cost no
        // per-pixel CPU work and no upload.
        let drawn = this.drawnSlices[axis];
        if (!drawn || drawn.volume !== volume || drawn.index !== index || drawn.generation !== volume.dataGeneration) {
            const slice = volume.getRenderSlice(axis, index);
            renderer.updateSlice(slice);
            // A slice of another volume or size invalidates the uploaded mask.
            if (drawn?.volume !== volume) this.uploadedMaskSlices[axis] = null;
            drawn = {
                volume,
                index,
                generation: volume.dataGeneration,
                isLowRes: !!slice.isLowRes,
                fullResFraction: slice.fullResFraction,
            };
            this.drawnSlices[axis] = drawn;

            const indicator = document.getElementById(`lowres${axis.toUpperCase()}`) as HTMLElement | null;
            if (indicator) {
                indicator.classList.toggle('visible', drawn.isLowRes);
                if (drawn.isLowRes) {
                    const fraction = drawn.fullResFraction;
                    // Floor so it never reads 100% while rows are still missing.
                    indicator.textContent = fraction === undefined
                        ? 'LOW-RES'
                        : `LOW-RES · ${Math.floor(fraction * 100)}% full res`;
                }
            }
        }

        const seg = this.uiState.state.segmentation;
        renderer.maskOverlayEnabled = !!this.maskVolume && seg.visible;
        renderer.maskOverlayOpacity = seg.overlayOpacity;
        renderer.maskOverlayColor = seg.color;
        if (this.maskVolume) {
            renderer.setMaskPalette(this.mask3D.buildPalette());
        }

        let maskSliceData: MaskTypedArray | null = null;
        let maskRefreshed = false;
        if (this.maskVolume) {
            const needsUpdate = this.maskVolume.consumeSliceDirty(axis, index)
                || this.lastRenderedMaskSlice[axis] !== index;
            if (needsUpdate) {
                maskRefreshed = true;
                const maskSlice = this.maskVolume.getSlice(axis, index, this.maskSliceBuffers[axis] ?? undefined);
                this.maskSliceBuffers[axis] = maskSlice.data;
                this.lastRenderedMaskSlice[axis] = index;
            }
            // Always apply previews on top of cached buffer
            maskSliceData = this.filterMaskSliceForDisplay(axis, this.maskSliceBuffers[axis]!);
            maskSliceData = this.getSegmentationFeature().applyThresholdPreviewToMaskSlice(axis, index, maskSliceData);
        }

        // The mask is uploaded when its slice buffer was refreshed, or when a
        // filter/preview produced a derived buffer (those can change every frame).
        const maskBase = this.maskVolume ? this.maskSliceBuffers[axis] : null;
        if (maskRefreshed || maskSliceData !== maskBase || this.uploadedMaskSlices[axis] !== maskSliceData) {
            renderer.updateMask(maskSliceData);
            this.uploadedMaskSlices[axis] = maskSliceData;
        }
        renderer.render();
        this.drawRulerOnView(axis);
        this.notesFeature?.drawMarkersForAxis(axis, index);
        if (axis === this.clipAxis) this.updateClip(axis, drawn);

        // If streaming and got a low-res fallback, request full-res async (only for phases that are unlocked)
        if (drawn.isLowRes && volume.isStreaming && this.axisActiveUnlocked[axis]) {
            volume.requestSlice(axis, index);
            // onSliceReady callback will trigger re-render when data arrives
        }

        // Trigger prefetch for nearby slices (only for axes the user has interacted with)
        if (this.axisPrefetchUnlocked[axis]) {
            volume.prefetch(axis, index);
        }
    }

    private filterMaskSliceForDisplay(axis: ViewAxis, maskSlice: MaskTypedArray): MaskTypedArray {
        const seg = this.uiState.state.segmentation;
        const active = this.getActiveRoi();
        const requiresFilter = seg.showOnlyActive && !!active;
        if (!requiresFilter) {
            return maskSlice;
        }

        const allowedClassId = active.classId;

        const ctor = maskSlice instanceof Uint16Array ? Uint16Array : Uint8Array;
        let out = this.maskDisplaySliceBuffers[axis];
        if (!out || out.length !== maskSlice.length || out.constructor !== ctor) {
            out = new ctor(maskSlice.length) as MaskTypedArray;
            this.maskDisplaySliceBuffers[axis] = out;
        }

        for (let i = 0; i < maskSlice.length; i++) {
            const classId = maskSlice[i];
            out[i] = classId === allowedClassId ? classId : 0;
        }
        return out;
    }

    /** Reset all per-volume mask slice caches and 3D upload state. */
    private resetMaskRuntime(): void {
        this.maskSliceBuffers = { xy: null, xz: null, yz: null };
        this.maskDisplaySliceBuffers = { xy: null, xz: null, yz: null };
        this.lastRenderedMaskSlice = { xy: -1, xz: -1, yz: -1 };
        this.uploadedMaskSlices = { xy: null, xz: null, yz: null };
        this.mask3D.reset();
    }

    private updateToolModePanel(): void {
        if (!this.toolModePanel) return;
        const mode = this.uiState.state.appMode;
        const hasVolume = !!this.volume;
        const showSegToolPalette = hasVolume && mode === AppMode.Segmentation;
        const showToolModePanel = showSegToolPalette;
        this.toolModePanel.classList.toggle('open', showToolModePanel);
        this.toolModePanel.setAttribute('aria-hidden', showToolModePanel ? 'false' : 'true');
        if (this.toolDock) {
            this.toolDock.classList.toggle('seg-tools-open', showSegToolPalette);
        }
        if (this.segToolPalette) {
            this.segToolPalette.classList.toggle('open', showSegToolPalette);
            this.segToolPalette.setAttribute('aria-hidden', showSegToolPalette ? 'false' : 'true');
        }
        if (this.toolModeSegmentation) {
            this.toolModeSegmentation.classList.toggle('active', showToolModePanel);
        }
        this.updateToolModePanelSide();
    }

    private updateToolModePanelSide(): void {
        if (!this.toolDock || !this.toolModePanel) return;
        const containerRect = this.dropZoneEl.getBoundingClientRect();
        const dockRect = this.toolDock.getBoundingClientRect();
        const panelWidth = this.toolModePanel.classList.contains('open')
            ? Math.max(220, this.toolModePanel.getBoundingClientRect().width || 268)
            : 0;
        const segPaletteExtra = (this.segToolPalette && this.segToolPalette.classList.contains('open'))
            ? Math.max(48, this.segToolPalette.getBoundingClientRect().width || 48) + 20
            : 0;
        const requiredWidth = panelWidth + segPaletteExtra;
        const leftInContainer = dockRect.left - containerRect.left;
        const rightSpace = containerRect.width - (leftInContainer + dockRect.width) - 8;
        const leftSpace = leftInContainer - 8;
        const placeLeft = rightSpace < requiredWidth && leftSpace > rightSpace;
        this.toolDock.classList.toggle('tool-dock-right', placeLeft);
    }

    private scheduleRender(): void {
        this.renderScheduler.scheduleRender();
    }

    private scheduleSliceRender(): void {
        this.renderScheduler.scheduleSliceRender();
    }

    private scheduleAxisRender(axis: ViewAxis): void {
        this.renderScheduler.scheduleAxisRender(axis);
    }

    // ================================================================
    // App mode + segmentation state
    // ================================================================

    private isSegmentationMode(): boolean {
        return this.uiState.state.appMode === AppMode.Segmentation;
    }

    private isMeasuringMode(): boolean {
        return this.uiState.state.appMode === AppMode.Measuring;
    }

    private isNotesMode(): boolean {
        return this.uiState.state.appMode === AppMode.Notes;
    }

    private findRoiById(id: string | null): ROIEntry | null {
        return this.roiRegistry.findById(id);
    }

    private getActiveRoi(): ROIEntry | null {
        return this.findRoiById(this.uiState.state.segmentation.activeROIId);
    }

    private computeAutoRegionGrowTolerance(min: number, max: number): number {
        const lo = Math.min(min, max);
        const hi = Math.max(min, max);
        const range = hi - lo;
        if (!Number.isFinite(range) || range <= 0) return 0;
        const scaled = range * 0.05;
        const minTol = Math.max(1e-6, range * 1e-4);
        return Math.min(64, Math.max(minTol, scaled));
    }

    private getSegmentationInputRange(seg: SegmentationSettings): { min: number; max: number; range: number } {
        const sourceMin = this.volume ? this.volume.min : Math.min(seg.thresholdMin, seg.thresholdMax);
        const sourceMax = this.volume ? this.volume.max : Math.max(seg.thresholdMin, seg.thresholdMax);
        const min = Number.isFinite(sourceMin) ? sourceMin : 0;
        const max = Number.isFinite(sourceMax) ? sourceMax : min;
        const lo = Math.min(min, max);
        const hi = Math.max(min, max);
        return {
            min: lo,
            max: hi,
            range: Math.max(0, hi - lo),
        };
    }

    private getSegmentationNumberStep(range: number): number {
        if (!Number.isFinite(range) || range <= 0) return 0.01;
        const rough = range / 1000;
        const exponent = Math.floor(Math.log10(Math.max(rough, 1e-6)));
        const step = 10 ** exponent;
        return Math.max(1e-6, Math.min(1000, step));
    }

    private formatSegmentationInputValue(value: number, step: number): string {
        if (!Number.isFinite(value)) return '0';
        if (!Number.isFinite(step) || step <= 0) return String(value);
        const decimals = step >= 1 ? 0 : Math.min(6, Math.ceil(-Math.log10(step)));
        return value.toFixed(decimals);
    }

    private applySegmentationNumericInputConfig(
        seg: SegmentationSettings,
        thresholdMinInput: HTMLInputElement | null,
        thresholdMaxInput: HTMLInputElement | null,
        toleranceInput: HTMLInputElement | null,
    ): void {
        const rangeInfo = this.getSegmentationInputRange(seg);
        const thresholdStep = this.getSegmentationNumberStep(rangeInfo.range);
        const toleranceStep = this.getSegmentationNumberStep(rangeInfo.range);
        const toleranceDefault = this.computeAutoRegionGrowTolerance(rangeInfo.min, rangeInfo.max);

        if (thresholdMinInput) {
            thresholdMinInput.min = this.formatSegmentationInputValue(rangeInfo.min, thresholdStep);
            thresholdMinInput.max = this.formatSegmentationInputValue(rangeInfo.max, thresholdStep);
            thresholdMinInput.step = this.formatSegmentationInputValue(thresholdStep, thresholdStep);
            thresholdMinInput.value = this.formatSegmentationInputValue(seg.thresholdMin, thresholdStep);
        }
        if (thresholdMaxInput) {
            thresholdMaxInput.min = this.formatSegmentationInputValue(rangeInfo.min, thresholdStep);
            thresholdMaxInput.max = this.formatSegmentationInputValue(rangeInfo.max, thresholdStep);
            thresholdMaxInput.step = this.formatSegmentationInputValue(thresholdStep, thresholdStep);
            thresholdMaxInput.value = this.formatSegmentationInputValue(seg.thresholdMax, thresholdStep);
        }
        if (toleranceInput) {
            toleranceInput.min = '0';
            toleranceInput.step = this.formatSegmentationInputValue(toleranceStep, toleranceStep);
            toleranceInput.value = this.formatSegmentationInputValue(seg.regionGrowTolerance, toleranceStep);
            toleranceInput.placeholder = this.formatSegmentationInputValue(toleranceDefault, toleranceStep);
        }
    }

    private getThresholdGuideForActiveSlice(): OtsuThresholdStats | null {
        if (!this.volume) return null;
        const axis = this.activeAxis;
        const sliceIndex = this.uiState.state.slices[axis];
        const volumeKey = `${this.uiState.state.fileName}|${this.volume.dimensions.join('x')}|${this.volume.dataType}`;
        const cacheKey = `${volumeKey}|${axis}|${sliceIndex}`;
        if (cacheKey === this.thresholdGuideCacheKey) {
            return this.thresholdGuideCacheValue;
        }
        const slice = this.volume.getSlice(axis, sliceIndex);
        const values = slice.data instanceof Float32Array ? slice.data : new Float32Array(slice.data);
        const stats = computeOtsuThresholdStats(values, THRESHOLD_AUTO_SAMPLE_CAP, THRESHOLD_AUTO_HISTOGRAM_BINS);
        this.thresholdGuideCacheKey = cacheKey;
        this.thresholdGuideCacheValue = stats;
        return stats;
    }

    private syncThresholdRangeUI(seg: SegmentationSettings): void {
        const minSlider = document.getElementById('segThresholdRangeMin') as HTMLInputElement | null;
        const maxSlider = document.getElementById('segThresholdRangeMax') as HTMLInputElement | null;
        const selection = document.getElementById('segThresholdRangeSelection') as HTMLDivElement | null;
        const markerOtsu2 = document.getElementById('segThresholdMarkerOtsu2') as HTMLDivElement | null;
        const markerOtsu3A = document.getElementById('segThresholdMarkerOtsu3A') as HTMLDivElement | null;
        const markerOtsu3B = document.getElementById('segThresholdMarkerOtsu3B') as HTMLDivElement | null;
        if (!minSlider || !maxSlider || !selection || !markerOtsu2 || !markerOtsu3A || !markerOtsu3B) {
            return;
        }

        const rangeInfo = this.getSegmentationInputRange(seg);
        const step = this.getSegmentationNumberStep(rangeInfo.range);
        const lo = rangeInfo.min;
        const hi = rangeInfo.max;
        const safeRange = Math.max(1e-6, hi - lo);

        minSlider.min = this.formatSegmentationInputValue(lo, step);
        minSlider.max = this.formatSegmentationInputValue(hi, step);
        minSlider.step = this.formatSegmentationInputValue(step, step);
        minSlider.value = this.formatSegmentationInputValue(seg.thresholdMin, step);

        maxSlider.min = this.formatSegmentationInputValue(lo, step);
        maxSlider.max = this.formatSegmentationInputValue(hi, step);
        maxSlider.step = this.formatSegmentationInputValue(step, step);
        maxSlider.value = this.formatSegmentationInputValue(seg.thresholdMax, step);

        const curMin = Math.min(seg.thresholdMin, seg.thresholdMax);
        const curMax = Math.max(seg.thresholdMin, seg.thresholdMax);
        const leftPct = ((curMin - lo) / safeRange) * 100;
        const widthPct = ((curMax - curMin) / safeRange) * 100;
        selection.style.left = `${Math.max(0, Math.min(100, leftPct))}%`;
        selection.style.width = `${Math.max(0, Math.min(100, widthPct))}%`;

        // The Otsu guide scans the slice: only worth it while the panel showing it is open.
        const stats = this.shouldKeepSegmentationPanelOpen() ? this.getThresholdGuideForActiveSlice() : null;
        if (!stats) {
            markerOtsu2.style.display = 'none';
            markerOtsu3A.style.display = 'none';
            markerOtsu3B.style.display = 'none';
            return;
        }

        const marker2Pct = ((stats.binaryThreshold - lo) / safeRange) * 100;
        const marker3APct = ((stats.lowerThreshold - lo) / safeRange) * 100;
        const marker3BPct = ((stats.upperThreshold - lo) / safeRange) * 100;
        markerOtsu2.style.display = '';
        markerOtsu3A.style.display = '';
        markerOtsu3B.style.display = '';
        markerOtsu2.style.left = `${Math.max(0, Math.min(100, marker2Pct))}%`;
        markerOtsu3A.style.left = `${Math.max(0, Math.min(100, marker3APct))}%`;
        markerOtsu3B.style.left = `${Math.max(0, Math.min(100, marker3BPct))}%`;
    }

    private onThresholdSliderInput(changed: 'min' | 'max'): void {
        const minSlider = document.getElementById('segThresholdRangeMin') as HTMLInputElement | null;
        const maxSlider = document.getElementById('segThresholdRangeMax') as HTMLInputElement | null;
        if (!minSlider || !maxSlider) return;
        const step = Math.max(1e-6, parseFloat(minSlider.step) || 1e-6);
        const lo = parseFloat(minSlider.min);
        const hi = parseFloat(minSlider.max);
        const clampedLo = Number.isFinite(lo) ? lo : -Infinity;
        const clampedHi = Number.isFinite(hi) ? hi : Infinity;
        let minValue = parseFloat(minSlider.value);
        let maxValue = parseFloat(maxSlider.value);
        if (!Number.isFinite(minValue)) minValue = 0;
        if (!Number.isFinite(maxValue)) maxValue = minValue;

        if (changed === 'min' && minValue > maxValue - step) {
            maxValue = minValue + step;
        } else if (changed === 'max' && maxValue < minValue + step) {
            minValue = maxValue - step;
        }

        minValue = Math.max(clampedLo, Math.min(clampedHi, minValue));
        maxValue = Math.max(clampedLo, Math.min(clampedHi, maxValue));

        if (maxValue - minValue < step) {
            if (changed === 'min') {
                maxValue = Math.min(clampedHi, minValue + step);
                minValue = Math.max(clampedLo, maxValue - step);
            } else {
                minValue = Math.max(clampedLo, maxValue - step);
                maxValue = Math.min(clampedHi, minValue + step);
            }
        }

        minSlider.value = String(minValue);
        maxSlider.value = String(maxValue);
        this.setSegmentationState({
            thresholdMin: Math.min(minValue, maxValue),
            thresholdMax: Math.max(minValue, maxValue),
        });
    }

    private setAppMode(mode: AppMode): void {
        const current = this.uiState.state.appMode;
        if (current === mode) return;

        // Block mode switch if notes editor is open
        if (this.notesFeature?.isEditorOpen() && mode !== AppMode.Notes) return;
        // Segmentation tools read voxel data; wait until a progressive load finishes.
        if (mode === AppMode.Segmentation && this.volume && !isVolumeFullyLoaded(this.volume)) return;

        if (current === AppMode.Measuring && mode !== AppMode.Measuring) {
            this.roiDragging = false;
            this.removeRoiOverlay();
        }

        if (current === AppMode.Segmentation && mode !== AppMode.Segmentation) {
            this.segmentationDragging = false;
            this.segmentationDragAxis = null;
            this.activePaintStrokeId = null;
        }

        if (current === AppMode.Notes && mode !== AppMode.Notes) {
            // Close notes panel when exiting notes mode (unless pinned)
            this.notesFeature?.closePanel();
        }

        this.uiState.update({ appMode: mode });

        if (mode === AppMode.Segmentation) {
            this.ensureMaskVolumeForCurrentVolume();
            if (!this.uiState.state.segmentation.enabled) {
                this.setSegmentationState({ enabled: true });
            }
            this.getSegmentationFeature().ensureActiveRoiExists();
        }

        if (mode === AppMode.Notes) {
            if (this.rulerMode) {
                this.toggleRulerMode();
            }
            this.getNotesFeature().openPanel();
        }

        this.syncModeButtons();
        this.updateSegmentationPanelVisibility();
        this.updateInteractionCursor();
        this.refreshFooterInfoDetails();
        this.getSegmentationFeature().scheduleActiveRoiStatsRefresh({ force: true });
        this.scheduleSliceRender();
        this.mask3D.markPaletteDirty();
        this.mask3D.schedule({ immediate: true, render: true });
    }

    private toggleSegmentationMode(): void {
        this.setAppMode(this.isSegmentationMode() ? AppMode.Viewing : AppMode.Segmentation);
    }

    private toggleNotesMode(): void {
        if (!this.volume && !this.isNotesMode()) return;
        this.setAppMode(this.isNotesMode() ? AppMode.Viewing : AppMode.Notes);
    }

    private syncModeButtons(): void {
        const mode = this.uiState.state.appMode;
        const roiBtn = document.getElementById('roiBtn');
        if (roiBtn) {
            roiBtn.classList.toggle('active', mode === AppMode.Measuring);
        }
        if (this.segModeBtn) {
            this.segModeBtn.classList.toggle('active', mode === AppMode.Segmentation);
        }
        if (this.notesModeBtn) {
            this.notesModeBtn.classList.toggle('active', mode === AppMode.Notes);
        }
        this.updateToolModePanel();
    }

    private updateSegmentationPanelVisibility(): void {
        const shouldShow = this.shouldKeepSegmentationPanelOpen();
        if (this.segmentationOverlay) {
            this.segmentationOverlay.classList.toggle('open', shouldShow);
            this.segmentationOverlay.setAttribute('aria-hidden', shouldShow ? 'false' : 'true');
            if (shouldShow) {
                this.overlayDock?.clamp('segmentation');
            }
        }
        this.getSegmentationFeature().refreshSegmentationOverlayUI();
    }

    private shouldKeepSegmentationPanelOpen(): boolean {
        const seg = this.uiState.state.segmentation;
        return this.isSegmentationMode() || seg.isPinned;
    }

    private updateInteractionCursor(): void {
        this.brushCursor?.refresh();
        this.applyInteractionCursor();
    }

    private applyInteractionCursor(): void {
        const notesPlacementArmed = this.isNotesMode() && (this.notesFeature?.isAddPlacementArmed() ?? false);
        const useCrosshair = this.rulerMode || this.isSegmentationMode() || this.isMeasuringMode();
        const cursor = this.brushCursor?.isShowing
            ? 'none'
            : notesPlacementArmed ? 'copy' : (useCrosshair ? 'crosshair' : '');
        for (const axis of AXES) {
            const canvas = this.sliceCanvases[axis];
            if (canvas) {
                canvas.style.cursor = cursor;
            }
        }
    }

    private setSegmentationState(patch: Partial<SegmentationSettings>): void {
        this.getSegmentationFeature().setSegmentationState(patch);
    }

    // ================================================================
    // Volume display setup
    // ================================================================

    private ensureMaskVolumeForCurrentVolume(): void {
        const volume = this.volume;
        if (!volume) {
            this.segmentationStore.clearMask();
            this.resetMaskRuntime();
            this.getSegmentationFeature().invalidateActiveRoiStats();
            this.mask3D.markMaskDirty();
            this.mask3D.schedule({ immediate: true, render: true });
            return;
        }

        const recreated = this.segmentationStore.ensureMaskVolume(volume.dimensions, {
            preferredBackend: 'auto',
            classDataType: 'uint8',
        });
        if (recreated) {
            this.resetMaskRuntime();
            this.getSegmentationFeature().invalidateActiveRoiStats();
            this.mask3D.markMaskDirty();
            this.mask3D.schedule({ render: false });
        }
    }

    private displayVolume(options: { preserveNavigation?: boolean } = {}): void {
        const volume = this.volume;
        if (!volume) return;

        this.ensureMaskVolumeForCurrentVolume();

        const [nx, ny, nz] = volume.dimensions;

        if (!options.preserveNavigation) {
            // Set window to full data range
            this.histogram.resetForVolume(volume);

            // Navigate to center slices
            const centerSlices = {
                xy: Math.floor(nz / 2),
                xz: Math.floor(ny / 2),
                yz: Math.floor(nx / 2),
            };
            this.uiState.update({ slices: centerSlices });

            // Set crosshair to center
            this.crosshairPos = {
                x: Math.floor(nx / 2),
                y: Math.floor(ny / 2),
                z: Math.floor(nz / 2),
            };
        }
        this.normalizeNavigationForVolume(volume);

        // 3D and the histogram need every voxel; a progressive load runs them on completion.
        if (isVolumeFullyLoaded(volume)) {
            this.prepare3DAndHistogram(volume, { resetCamera: !options.preserveNavigation });
        } else {
            this.set3DStatusText('Loading…');
            // A histogram from the file describes the full data already: show it now.
            const mip = volume.getMIPVolume();
            if (mip.metadata.histogram) {
                this.histogram.computeHistogram(mip).then(() => {
                    if (this.volume !== volume) return;
                    this.histogram.draw();
                    this.histogram.updateHandlePositions();
                });
            }
        }

        // Show floating controls once a volume is loaded
        const sliceControls = document.getElementById('sliceControls');
        if (sliceControls) sliceControls.classList.add('visible');
        const quality3D = document.getElementById('quality3DGroup');
        if (quality3D) quality3D.style.display = 'block';
        this.updateSegmentationPanelVisibility();
        this.syncModeButtons();
        this.updateInteractionCursor();

        // Sync zoom/pan/crosshair to renderers
        this.syncZoomPan();
        this.updateCrosshairs();
        this.updateSliceIndicators();
        this.updatePixelInfo();

        // Update 3D resolution dropdown options
        this.update3DResolutionOptions();
        this.update3DStatusChip();
        this.refreshFooterInfoDetails();
        this.mask3D.markPaletteDirty();
        this.mask3D.schedule({ render: false });

        this.renderAll();
    }

    /** Upload the volume (or a downsampled copy) to the 3D renderer and compute the histogram. */
    private prepare3DAndHistogram(volume: ViewerVolume, options: { resetCamera: boolean }): void {
        // Upload volume to 3D renderer
        // Streaming volumes: upload the 4x downsampled MIP volume ("low")
        // Standard volumes: only upload full when dimensions and memory budget are safe.
        const mipVolume = volume.getMIPVolume();
        this.levelsSource = mipVolume;
        if (this.mipRenderer) {
            this.sync3DControls();
            // Returns true when the upload was kicked off (memory/limits check passed).
            // The actual fp16 + brick scan + GPU upload runs in a Worker and finishes async.
            const uploadOrDisable = (vol: VolumeData, resolution: 'low' | 'mid' | 'full'): boolean => {
                if (!this.mipRenderer || this.volume !== volume) return false;
                if (!this.canUploadVolumeTo3D(vol)) {
                    this.mipRenderer.unloadVolume();
                    this.mipRenderer.clear();
                    this.set3DStatusText('3D disabled: volume too large for GPU memory');
                    this.mask3D.markMaskDirty();
                    return false;
                }
                this.set3DStatusText('Preparing 3D…');
                this.mipRenderer.uploadVolumeAsync(vol).then((applied) => {
                    if (!applied || !this.mipRenderer || this.volume !== volume) return;
                    this.current3DResolution = resolution;
                    // The status chip reads the dropdown, so keep it in sync with what was uploaded.
                    const select = document.getElementById('resolution3DSelect') as HTMLSelectElement | null;
                    if (select) select.value = resolution;
                    this.update3DResolutionIndicator(vol);
                    this.set3DStatusText('');
                    this.mask3D.markMaskDirty();
                    this.mask3D.markPaletteDirty();
                    this.mask3D.schedule({ immediate: true, render: false });
                    this.mipRenderer.render();
                }).catch((error) => {
                    console.error('3D upload failed:', error);
                    if (this.mipRenderer && this.volume === volume) {
                        this.mipRenderer.unloadVolume();
                        this.mipRenderer.clear();
                        this.set3DStatusText('3D upload failed');
                        this.mask3D.markMaskDirty();
                    }
                });
                return true;
            };

            const uploadedInitial = !volume.isStreaming && this.canUploadVolumeTo3D(mipVolume)
                ? uploadOrDisable(mipVolume, 'full')
                : false;

            if (!uploadedInitial) {
                this.current3DResolution = 'low';

                // A progressive load already built the 4x volume while reading the file.
                const prebuilt = volume instanceof VolumeData ? volume.takePrebuiltLowRes() : null;
                if (volume.isStreaming) {
                    uploadOrDisable(mipVolume, 'low');
                } else if (prebuilt) {
                    this.volumeStore.cache3DVolume('low', prebuilt);
                    uploadOrDisable(prebuilt, 'low');
                } else if (mipVolume.canEnhance3D()) {
                    this.set3DStatusText('0%');
                    mipVolume.createDownsampledVolume(4, (pct) => {
                        this.set3DStatusText(`${pct}%`);
                    }).then((downsampled) => {
                        if (!downsampled || this.volume !== volume) {
                            return;
                        }
                        this.volumeStore.cache3DVolume('low', downsampled);
                        const ok = uploadOrDisable(downsampled, 'low');
                        if (ok && this.mipRenderer) {
                            this.mipRenderer.render();
                        }
                    }).catch((error) => {
                        console.error('Failed generating low-res 3D volume:', error);
                        this.set3DStatusText('3D preparation failed');
                    });
                } else {
                    uploadOrDisable(mipVolume, 'low');
                }
            }
            if (options.resetCamera) {
                this.mipRenderer.resetCamera();
            }
        }

        // Compute histogram (from MIP volume, which is always in-memory)
        this.histogram.computeHistogram(mipVolume).then(() => {
            if (this.volume !== volume) return;
            this.histogram.draw();
            this.histogram.updateHandlePositions();
        });
    }

    private estimate3DUploadBytesForDims(nx: number, ny: number, nz: number): number {
        const voxels = nx * ny * nz;
        const texelBytes = 2; // MIP volume is uploaded as r16float
        const volumeBytes = voxels * texelBytes;
        const brickCount = Math.ceil(nx / BRICK_SIZE) * Math.ceil(ny / BRICK_SIZE) * Math.ceil(nz / BRICK_SIZE);
        const brickBytes = brickCount * 4; // rg16float
        // Small safety factor for driver-side allocation overhead.
        return Math.ceil((volumeBytes + brickBytes) * 1.15);
    }

    private canUploadDimsTo3D(nx: number, ny: number, nz: number): boolean {
        const maxDim3D = this.maxTextureDimension3D;
        if (nx > maxDim3D || ny > maxDim3D || nz > maxDim3D) return false;
        return this.estimate3DUploadBytesForDims(nx, ny, nz) <= MAX_SAFE_3D_UPLOAD_BYTES;
    }

    private canUploadVolumeTo3D(vol: VolumeData): boolean {
        const [nx, ny, nz] = vol.dimensions;
        return this.canUploadDimsTo3D(nx, ny, nz);
    }

    private set3DStatusText(text: string): void {
        const status = document.getElementById('resolution3DStatus');
        if (status) status.textContent = text;
    }

    /**
     * Update which 3D resolution options are enabled based on volume type and GPU limits.
     * Also updates option labels to show actual dimensions.
     */
    private update3DResolutionOptions(): void {
        const select = document.getElementById('resolution3DSelect') as HTMLSelectElement | null;
        if (!select) return;

        const volume = this.volume;
        if (!volume) return;

        const lowOption = select.querySelector('option[value="low"]') as HTMLOptionElement | null;
        const midOption = select.querySelector('option[value="mid"]') as HTMLOptionElement | null;
        const fullOption = select.querySelector('option[value="full"]') as HTMLOptionElement | null;
        if (!lowOption || !midOption || !fullOption) return;

        const [nx, ny, nz] = volume.dimensions;
        const maxDim3D = this.maxTextureDimension3D;

        // Low (4x downsample)
        const lowNx = Math.ceil(nx / 4);
        const lowNy = Math.ceil(ny / 4);
        const lowNz = Math.ceil(nz / 4);
        lowOption.textContent = `Low (${lowNx}x${lowNy}x${lowNz})`;
        const canLow = this.canUploadDimsTo3D(lowNx, lowNy, lowNz);
        lowOption.disabled = !canLow;

        // Mid (2x downsample)
        const midNx = Math.ceil(nx / 2);
        const midNy = Math.ceil(ny / 2);
        const midNz = Math.ceil(nz / 2);
        const canMid = volume.canEnhance3D() &&
            midNx <= maxDim3D && midNy <= maxDim3D && midNz <= maxDim3D &&
            this.canUploadDimsTo3D(midNx, midNy, midNz);
        midOption.textContent = `Mid (${midNx}x${midNy}x${midNz})`;
        midOption.disabled = !canMid;

        // Full
        const canFull = !volume.isStreaming &&
            nx <= maxDim3D && ny <= maxDim3D && nz <= maxDim3D &&
            this.canUploadDimsTo3D(nx, ny, nz);
        fullOption.textContent = `Full (${nx}x${ny}x${nz})`;
        fullOption.disabled = !canFull;

        // If current selection is now disabled, fall back
        if ((this.current3DResolution === 'mid' && midOption.disabled) ||
            (this.current3DResolution === 'full' && fullOption.disabled)) {
            this.current3DResolution = 'low';
        }
        if (lowOption.disabled && !midOption.disabled) {
            this.current3DResolution = 'mid';
        } else if (lowOption.disabled && midOption.disabled && !fullOption.disabled) {
            this.current3DResolution = 'full';
        }
        select.value = this.current3DResolution;
        const row = document.getElementById('resolution3DRow');
        if (row) row.hidden = [lowOption, midOption, fullOption].filter(option => !option.disabled).length < 2;
        if (lowOption.disabled && midOption.disabled && fullOption.disabled) {
            this.set3DStatusText('3D disabled: memory budget exceeded');
        } else if (document.getElementById('resolution3DStatus')?.textContent === '3D disabled: memory budget exceeded') {
            this.set3DStatusText('');
        }
        this.update3DStatusChip();
    }

    /**
     * Refresh 3D resolution/status controls after a resolution change.
     */
    private update3DResolutionIndicator(_vol: VolumeData): void {
        this.update3DStatusChip();
    }

    /**
     * Switch 3D resolution mode (low/mid/full).
     * Preserves the user's current window/level settings.
     */
    private async set3DResolution(value: 'low' | 'mid' | 'full'): Promise<void> {
        if (!this.volume || !this.mipRenderer || !isVolumeFullyLoaded(this.volume)) return;

        // Token used to detect if the volume changed while awaiting async work.
        const volumeToken = this.volume;
        this.resolution3DVolumeToken = volumeToken;

        const select = document.getElementById('resolution3DSelect') as HTMLSelectElement | null;
        const status = document.getElementById('resolution3DStatus');

        // Save current window/level so uploadVolume doesn't clobber it
        const savedMin = this.mipRenderer.displayMin;
        const savedMax = this.mipRenderer.displayMax;

        /** Returns false if the volume changed during an async gap; the caller should abort. */
        const isStale = (): boolean => {
            return this.resolution3DVolumeToken !== volumeToken || this.volume !== volumeToken;
        };

        const uploadAndRender = async (vol: VolumeData): Promise<boolean> => {
            if (isStale()) return false;
            if (!this.canUploadVolumeTo3D(vol)) {
                this.set3DStatusText('Volume too large for GPU memory');
                return false;
            }
            let applied: boolean;
            try {
                applied = await this.mipRenderer!.uploadVolumeAsync(vol);
            } catch (error) {
                console.error('3D upload failed while changing resolution:', error);
                this.mipRenderer!.unloadVolume();
                this.mipRenderer!.clear();
                this.set3DStatusText('3D upload failed');
                this.mask3D.markMaskDirty();
                return false;
            }
            if (!applied || isStale()) return false;
            this.mask3D.markMaskDirty();
            this.mask3D.markPaletteDirty();
            this.mask3D.syncNow(false);
            // Restore user's window/level
            this.mipRenderer!.displayMin = savedMin;
            this.mipRenderer!.displayMax = savedMax;
            this.mipRenderer!.render();
            // Update 3D resolution indicator
            this.update3DResolutionIndicator(vol);
            return true;
        };

        const clearStatus = () => {
            if (status) status.textContent = '';
        };

        const revertSelect = () => {
            if (select) {
                select.disabled = false;
                select.value = this.current3DResolution;
            }
            clearStatus();
            this.update3DStatusChip();
        };

        try {
            if (value === 'low') {
                if (this.volume.isStreaming) {
                    // Streaming: getMIPVolume() is the 4x downsampled lowRes
                    if (!await uploadAndRender(this.volume.getMIPVolume())) {
                        revertSelect();
                        return;
                    }
                } else {
                    // Standard: generate 4x downsample on demand
                    const cached = this.volumeStore.getCached3DVolume('low');
                    if (cached) {
                        if (!await uploadAndRender(cached)) {
                            revertSelect();
                            return;
                        }
                    } else {
                        if (select) select.disabled = true;
                        if (status) status.textContent = '0%';
                        const lowVol = await (this.volume as VolumeData).createDownsampledVolume(4, (pct) => {
                            if (!isStale() && status) status.textContent = `${pct}%`;
                        });
                        if (isStale()) { revertSelect(); return; }
                        if (select) select.disabled = false;
                        clearStatus();
                        if (lowVol) {
                            this.volumeStore.cache3DVolume('low', lowVol);
                            if (!await uploadAndRender(lowVol)) {
                                revertSelect();
                                return;
                            }
                        } else {
                            revertSelect();
                            return;
                        }
                    }
                }
                this.current3DResolution = 'low';

            } else if (value === 'mid') {
                const cached = this.volumeStore.getCached3DVolume('mid');
                if (cached) {
                    if (!await uploadAndRender(cached)) {
                        revertSelect();
                        return;
                    }
                } else {
                    if (!this.volume.canEnhance3D()) {
                        revertSelect();
                        return;
                    }
                    if (select) select.disabled = true;
                    if (status) status.textContent = '0%';
                    const midVol = await this.volume.createDownsampledVolume(2, (pct) => {
                        if (!isStale() && status) status.textContent = `${pct}%`;
                    });
                    if (isStale()) { revertSelect(); return; }
                    if (select) select.disabled = false;
                    clearStatus();
                    if (midVol) {
                        this.volumeStore.cache3DVolume('mid', midVol);
                        if (!await uploadAndRender(midVol)) {
                            revertSelect();
                            return;
                        }
                    } else {
                        revertSelect();
                        return;
                    }
                }
                this.current3DResolution = 'mid';

            } else if (value === 'full') {
                if (this.volume.isStreaming) {
                    revertSelect();
                    return;
                }
                if (!await uploadAndRender(this.volume as VolumeData)) {
                    revertSelect();
                    return;
                }
                this.current3DResolution = 'full';
            }
            this.update3DStatusChip();
        } catch (error) {
            console.error('Failed to set 3D resolution:', error);
            revertSelect();
        }
    }

    private updateSliceIndicators(): void {
        if (!this.volume) return;
        const [nx, ny, nz] = this.volume.dimensions;
        const s = this.uiState.state.slices;

        this.sliceIndicators.xy.textContent = `XY: ${s.xy + 1}/${nz}`;
        this.sliceIndicators.xz.textContent = `XZ: ${s.xz + 1}/${ny}`;
        this.sliceIndicators.yz.textContent = `YZ: ${s.yz + 1}/${nx}`;
        this.syncThresholdRangeUI(this.uiState.state.segmentation);
    }

    private maxSlice(axis: ViewAxis): number {
        if (!this.volume) return 0;
        const [nx, ny, nz] = this.volume.dimensions;
        switch (axis) {
            case 'xy': return nz - 1;
            case 'xz': return ny - 1;
            case 'yz': return nx - 1;
        }
    }

    private getClampedSliceIndex(
        axis: ViewAxis,
        index: number,
        dims: [number, number, number],
    ): number {
        const [nx, ny, nz] = dims;
        const max = axis === 'xy' ? (nz - 1) : axis === 'xz' ? (ny - 1) : (nx - 1);
        return clampIndex(index, max);
    }

    private normalizeNavigationForVolume(volume: ViewerVolume): void {
        const [nx, ny, nz] = volume.dimensions;
        const current = this.uiState.state.slices;
        const next = {
            xy: clampIndex(current.xy, nz - 1),
            xz: clampIndex(current.xz, ny - 1),
            yz: clampIndex(current.yz, nx - 1),
        };
        if (next.xy !== current.xy || next.xz !== current.xz || next.yz !== current.yz) {
            this.uiState.update({ slices: next });
        }

        this.crosshairPos = {
            x: clampIndex(this.crosshairPos.x, nx - 1),
            y: clampIndex(this.crosshairPos.y, ny - 1),
            z: clampIndex(this.crosshairPos.z, nz - 1),
        };
    }

    private createDefaultSegmentationState(previous: SegmentationSettings = this.uiState.state.segmentation): SegmentationSettings {
        return {
            ...previous,
            enabled: false,
            visible: true,
            overlayOpacity: 0.4,
            color: [1.0, 0.0, 0.0],
            activeROIId: null,
            activeTool: 'brush',
            showOnlyActive: false,
            aiPreviewMask: null,
            isPinned: previous.isPinned,
            activeClassId: 1,
            tool: 'brush',
            brushRadius: 8,
            brushMode: previous.brushMode,
            paintValue: 1,
            thresholdMin: 0,
            thresholdMax: 0,
            regionGrowTolerance: 25,
            regionGrowSliceRadius: 1,
        };
    }

    /**
     * Cheap summary of the user's in-memory work: every note's content plus each
     * ROI's name and voxel count. Compared against the snapshot taken at the last
     * load/export/share to decide whether closing the tab would lose anything.
     */
    private workFingerprint(): string {
        const notes = this.notesFeature ? JSON.stringify(this.notesFeature.getAllNotes()) : '[]';
        const mask = this.segmentationStore.maskVolume;
        const rois = this.roiRegistry.entries
            .map(roi => `${roi.id}:${roi.name}:${mask?.getClassVoxelCount(roi.classId) ?? 0}`)
            .join('|');
        return `${notes}#${rois}`;
    }

    private markWorkSaved(): void {
        this.savedWorkFingerprint = this.workFingerprint();
    }

    private resetForNewVolume(): void {
        // Invalidate any in-flight load from the previous file.
        this.volumeLoadGeneration++;
        this.loadAbort?.abort();
        this.loadAbort = null;
        this.cancelViewSnapshotAnimation();
        this.mask3D.cancelPendingSync();
        this.resolution3DVolumeToken = null;
        this.levelsSource = null;
        this.volumeStore.clear({ disposeStreaming: true, resetResolution: true });
        this.drawnSlices = { xy: null, xz: null, yz: null }; // releases the previous volume
        this.segmentationStore.clearMask();
        this.resetMaskRuntime();
        this.axisActiveUnlocked = { xy: true, xz: false, yz: false };
        this.axisPrefetchUnlocked = { xy: false, xz: false, yz: false };
        this.mask3D.markMaskDirty();
        this.mask3D.markPaletteDirty();
        this.segmentationDragging = false;
        this.segmentationDragAxis = null;
        this.activePaintStrokeId = null;
        this.thresholdGuideCacheKey = null;
        this.thresholdGuideCacheValue = null;
        this.packageFeature?.resetRuntimeState();
        this.getSegmentationFeature().resetRuntimeState();
        this.notesFeature?.resetRuntimeState();
        this.getSegmentationFeature().resetRoiEntries();
        this.crosshairPos = { x: 0, y: 0, z: 0 };
        this.setClip(null);
        this.uiState.update({
            appMode: AppMode.Viewing,
            slices: { xy: 0, xz: 0, yz: 0 },
            segmentation: this.createDefaultSegmentationState(),
        });
        this.updateSegmentationToolRows('brush');
        this.updateSegmentationToolButtons('brush');
        this.syncModeButtons();
        this.updateSegmentationPanelVisibility();
        this.updateInteractionCursor();
        this.mask3D.schedule({ immediate: true, render: true });
        // Previous notes/ROIs are gone; a failed load must not leave a stale baseline.
        this.markWorkSaved();
    }

    // ================================================================
    // File handling
    // ================================================================

    /** Load a .vxl volume from a remote URL (HTTP Range streaming) */
    private async loadFromUrl(url: string): Promise<void> {
        const name = url.split('/').pop() ?? url;

        // Reuse the fetch initialize() may have already started for this URL.
        const pending = this.pendingVxlLoad;
        this.pendingVxlLoad = null;

        this.resetForNewVolume();
        const loadGeneration = this.volumeLoadGeneration;

        this.uiState.setLoading(true);
        this.loadingOverlay.showLoading('Connecting...');

        try {
            const volume = await (pending && pending.url === url
                ? pending.promise
                : loadVxlFromUrl(url, (stage, pct) => {
                    const pctText = pct !== undefined ? ` ${pct}%` : '';
                    this.loadingOverlay.update(`${stage}${pctText}`);
                }));

            // Another volume was opened while this one was connecting — discard it.
            if (loadGeneration !== this.volumeLoadGeneration) {
                volume.dispose();
                return;
            }

            this.volumeStore.replaceVolume(volume, {
                disposePreviousStreaming: false,
                reset3DCache: false,
                resetResolution: false,
            });
            this.normalizeNavigationForVolume(volume);

            this.wireStreamingCallbacks(volume);

            const info = volume.getInfo();
            console.log('Remote volume loaded:', info);

            this.fileNameEl.textContent = name + ' (Remote)';
            const [w, h, d] = info.dimensions;
            this.imageInfoEl.textContent =
                `${w}x${h}x${d} ${info.dataType} ${info.memorySizeMB}MB (Remote)`;
            this.refreshFooterInfoDetails();

            this.setSegmentationState({
                thresholdMin: volume.min,
                thresholdMax: volume.max,
                regionGrowTolerance: this.computeAutoRegionGrowTolerance(volume.min, volume.max),
            });
            this.displayVolume();
            this.uiState.setFileLoaded(name);
            this.updateExportPackageBtnState();
        } catch (err) {
            if (loadGeneration !== this.volumeLoadGeneration) return;
            console.error('Failed to load remote volume:', err);
            const msg = err instanceof Error ? err.message : String(err);
            this.imageInfoEl.textContent = `Error: ${msg}`;
            this.fileNameEl.textContent = name;
            this.refreshFooterInfoDetails();
            this.loadingOverlay.showError(msg);
            this.uiState.setLoading(false);
            return;
        }
        this.uiState.setLoading(false);
        this.loadingOverlay.hide();
    }

    /** Enable/disable the export and share buttons based on current volume type. */
    private updateExportPackageBtnState(): void {
        const pkg = this.getPackageFeature();
        // Packaging a volume that is still filling would ship missing slices.
        const ready = !this.volume || isVolumeFullyLoaded(this.volume);
        const canExport = ready && pkg.canExportCurrentVolume(this.volume);
        const canShare = ready && pkg.canShareCurrentVolume(this.volume);
        if (this.exportPackageBtn) {
            (this.exportPackageBtn as HTMLButtonElement).disabled = !canExport;
        }
        if (this.sharePackageBtn) {
            this.sharePackageBtn.style.display = pkg.isShareConfigured() ? '' : 'none';
            (this.sharePackageBtn as HTMLButtonElement).disabled = !canShare;
        }
    }

    /** Download the sample scan and open it like a local file. */
    private async openSample(): Promise<void> {
        this.uiState.setLoading(true);
        this.loadingOverlay.showLoading('Downloading sample scan...');
        const loadGeneration = this.volumeLoadGeneration;
        let file: File;
        try {
            const response = await fetch(`${import.meta.env.BASE_URL}${SAMPLE_SCAN}`);
            if (!response.ok) throw new Error(`The sample scan could not be downloaded (HTTP ${response.status}).`);
            file = new File([await response.blob()], SAMPLE_SCAN.split('/').pop()!);
        } catch (err) {
            if (loadGeneration !== this.volumeLoadGeneration) return;
            this.uiState.setLoading(false);
            this.loadingOverlay.showError(err instanceof Error ? err.message : String(err));
            return;
        }
        // Another file was opened during the download.
        if (loadGeneration !== this.volumeLoadGeneration) return;
        await this.handleFiles(groupFiles([file]));
    }

    /** Open a sample scan and start its tour. The scan also opens if the tour can't be loaded. */
    private async openWithTour(tourFile: string, open: () => Promise<void>): Promise<void> {
        const tour = fetch(`${import.meta.env.BASE_URL}${tourFile}`)
            .then(response => response.json() as Promise<{ notes: InspectionNote[] }>)
            .catch((err) => { console.warn('The tour of the sample could not be loaded:', err); return null; });
        const previous = this.volume;
        await open();
        const sample = this.volume;
        const loadedTour = await tour;
        // The scan may have failed to open, or another one was opened since.
        if (!loadedTour || !sample || sample === previous || this.volume !== sample) return;
        this.setAppMode(AppMode.Notes);
        this.getNotesFeature().startTour(loadedTour.notes);
        this.markWorkSaved();
    }

    private async handleFiles({ groups, warnings }: GroupResult): Promise<void> {
        for (const warning of warnings) console.warn(`[FilePicker] ${warning}`);
        if (groups.length === 0) {
            this.loadingOverlay.showWarning(
                'Nothing to open',
                warnings.length > 0 ? warnings.join(' ') : 'No supported files were selected.',
            );
            return;
        }
        if (
            this.workFingerprint() !== this.savedWorkFingerprint
            && !window.confirm('Opening a new file will discard your unsaved notes and ROIs. Continue?')
        ) {
            return;
        }

        const group = groups[0];
        const name = group.name;

        if (group.type === 'package') {
            await this.getPackageFeature().loadFromPackageZip(group.files[0]);
            return;
        }

        this.resetForNewVolume();
        const loadGeneration = this.volumeLoadGeneration;
        const loadAbort = new AbortController();
        this.loadAbort = loadAbort;

        this.uiState.setLoading(true);
        this.loadingOverlay.showLoading('Loading...');

        try {
            const volume = await loadVolume(
                group,
                (stage, pct) => {
                    const pctText = pct !== undefined ? ` ${pct}%` : '';
                    this.loadingOverlay.update(`${stage}${pctText}`);
                },
                loadAbort.signal,
            );

            // Another file was opened while this one was loading — discard it.
            if (loadGeneration !== this.volumeLoadGeneration) {
                if (volume.isStreaming) volume.dispose();
                return;
            }

            this.volumeStore.replaceVolume(volume, {
                disposePreviousStreaming: false,
                reset3DCache: false,
                resetResolution: false,
            });
            this.normalizeNavigationForVolume(volume);

            // Wire streaming callbacks if applicable
            if (volume.isStreaming) {
                this.wireStreamingCallbacks(volume);
            }

            const info = volume.getInfo();
            console.log('Volume loaded:', info);

            const suffix = volume.isStreaming ? ' (Streaming)' : '';
            this.fileNameEl.textContent = name + suffix;
            const [w, h, d] = info.dimensions;
            this.imageInfoEl.textContent =
                `${w}x${h}x${d} ${info.dataType} ${info.memorySizeMB}MB${suffix}`;
            this.refreshFooterInfoDetails();

            this.setSegmentationState({
                thresholdMin: volume.min,
                thresholdMax: volume.max,
                regionGrowTolerance: this.computeAutoRegionGrowTolerance(volume.min, volume.max),
            });
            this.displayVolume();
            this.uiState.setFileLoaded(name);
            this.updateExportPackageBtnState();
            if ((volume instanceof VolumeData || volume instanceof StreamingVolumeData) && !volume.isLoadComplete) {
                this.followProgressiveLoad(volume, loadGeneration);
            }
        } catch (err) {
            if (loadGeneration !== this.volumeLoadGeneration) return;
            console.error('Failed to load volume:', err);
            const msg = err instanceof Error ? err.message : String(err);
            this.imageInfoEl.textContent = `Error: ${msg}`;
            this.fileNameEl.textContent = name;
            this.refreshFooterInfoDetails();
            this.loadingOverlay.showError(msg);
            this.uiState.setLoading(false);
            return;
        }
        this.uiState.setLoading(false);
        this.loadingOverlay.hide();
    }

    /**
     * A progressively loaded volume is on screen but still filling (in-memory
     * RAW), or still making its first pass (streaming RAW): re-render as chunks
     * land, then switch to the exact value range and unlock 3D, the histogram,
     * segmentation and export once the data is complete.
     */
    private followProgressiveLoad(volume: VolumeData | StreamingVolumeData, loadGeneration: number): void {
        const isCurrent = (): boolean => loadGeneration === this.volumeLoadGeneration && this.volume === volume;
        const estimatedWindow = this.histogram.getDisplayWindow();

        // Early 3D: show the coarse preview volume as soon as it's built. The
        // final low-res upload replaces it when the load completes.
        let preview3DShown = false;
        const showPreview3D = (preview: VolumeData): void => {
            const mip = this.mipRenderer;
            if (!mip || !isCurrent() || volume.isLoadComplete || !this.canUploadVolumeTo3D(preview)) return;
            mip.resetCamera();
            mip.uploadVolumeAsync(preview).then((applied) => {
                if (!applied || !isCurrent() || volume.isLoadComplete) return;
                preview3DShown = true;
                this.levelsSource = preview;
                this.sync3DControls();
                mip.render();
            }).catch((err) => console.warn('3D preview upload failed (final 3D will still load):', err));
        };
        volume.onPreview3D = showPreview3D;
        if (volume.preview3D) showPreview3D(volume.preview3D);
        if (volume instanceof StreamingVolumeData) {
            // Shown after one slice read: XZ/YZ are blank until the preview slices arrive.
            volume.onPreviewReady = () => {
                if (isCurrent()) this.scheduleSliceRender();
            };
        }

        volume.onFillProgress = (fraction) => {
            if (!isCurrent()) return;
            this.set3DStatusText(`Loading ${Math.round(fraction * 100)}%`);
            this.scheduleSliceRender();
        };
        volume.whenLoaded().then(() => {
            volume.onFillProgress = null;
            if (!isCurrent()) return;
            // Keep a window the user already adjusted; otherwise use the exact range.
            const window = this.histogram.getDisplayWindow();
            if (window.min === estimatedWindow.min && window.max === estimatedWindow.max) {
                this.histogram.resetForVolume(volume);
            }
            this.setSegmentationState({
                thresholdMin: volume.min,
                thresholdMax: volume.max,
                regionGrowTolerance: this.computeAutoRegionGrowTolerance(volume.min, volume.max),
            });
            this.set3DStatusText('');
            // Keep the camera if the user has been looking at (and maybe rotating) the preview.
            this.prepare3DAndHistogram(volume, { resetCamera: !preview3DShown });
            this.update3DResolutionOptions();
            this.update3DStatusChip();
            this.refreshFooterInfoDetails();
            this.updateExportPackageBtnState();
            this.updatePixelInfo();
            this.scheduleSliceRender();
        }, (err: unknown) => {
            volume.onFillProgress = null;
            volume.onPreview3D = null;
            if (!isCurrent() || (err instanceof DOMException && err.name === 'AbortError')) return;
            console.error('Progressive volume load failed:', err);
            const msg = err instanceof Error ? err.message : String(err);
            this.set3DStatusText('');
            this.loadingOverlay.showError(`Loading stopped partway through the file: ${msg}`);
        });
    }

    /** Connect onSliceReady callback to re-render the affected axis (StreamingVolumeData or NetworkVolumeData) */
    private wireStreamingCallbacks(streaming: StreamingVolumeData | NetworkVolumeData): void {
        // Every view fetches its full-resolution slice right away: one slice is one
        // read (local) or one request of its own size (remote). Neighbours of a
        // remote slice are only prefetched once the user works in that view.
        const remote = streaming instanceof NetworkVolumeData;
        for (const axis of AXES) {
            this.axisActiveUnlocked[axis] = true;
            if (!remote) this.axisPrefetchUnlocked[axis] = true;
        }

        streaming.onSliceReady = (axis, index) => {
            // Only re-render if this slice is still the currently displayed one
            if (this.volume !== streaming) return;
            const currentIndex = this.uiState.state.slices[axis];
            if (currentIndex !== index) return;

            // Batch via rAF: many rapid onSliceReady fires collapse into 1 render
            this.scheduleAxisRender(axis);
        };

        if (streaming instanceof NetworkVolumeData) {
            // A remote volume starts on the file's smallest level and swaps in a
            // finer low-res volumes shortly after: refresh 3D, histogram and fallbacks.
            streaming.onLowResUpgraded = () => {
                if (this.volume !== streaming) return;
                const lowRes = streaming.getMIPVolume();
                if (this.levelsSource) this.levelsSource = lowRes;
                const mip = this.mipRenderer;
                if (mip && this.current3DResolution === 'low' && this.canUploadVolumeTo3D(lowRes)) {
                    mip.uploadVolumeAsync(lowRes).then((applied) => {
                        if (!applied || this.volume !== streaming) return;
                        // The upload resets the 3D window to the data range; keep the user's.
                        const window = this.histogram.getDisplayWindow();
                        mip.setWindow(window.min, window.max);
                        // An initial upload this one overtook never clears its "Preparing 3D" text.
                        this.set3DStatusText('');
                        this.update3DResolutionIndicator(lowRes);
                        this.mask3D.markMaskDirty();
                        this.mask3D.markPaletteDirty();
                        this.mask3D.schedule({ immediate: true, render: false });
                        mip.render();
                    }).catch((err) => console.warn('3D upload of the upgraded low-res volume failed:', err));
                }
                this.histogram.computeHistogram(lowRes).then(() => {
                    if (this.volume !== streaming) return;
                    this.histogram.draw();
                    this.histogram.updateHandlePositions();
                });
                this.scheduleSliceRender();
            };
        }
    }

    // ================================================================
    // 2D viewport interactions (pan, zoom, scroll, crosshair, maximize)
    // ================================================================

    private getActionShortcutOverrideFromModifiers(modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean }): 0 | 1 | null {
        if (modifiers?.shiftKey) return 0;
        if (modifiers?.ctrlKey || modifiers?.metaKey) return 1;
        return null;
    }

    private updateActionShortcutOverride(modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean }): void {
        const next = this.getActionShortcutOverrideFromModifiers(modifiers);
        if (next === this.actionShortcutOverride) return;
        this.actionShortcutOverride = next;
        this.refreshSegmentationActionButtons();
    }

    private init2DControls(): void {
        const app = this;
        const host: SliceInteractionHost = {
            get volume() { return app.volume; },
            set volume(next) { app.volume = next as VolumeData | StreamingVolumeData | NetworkVolumeData | null; },
            uiState: app.uiState,
            globalAbort: app.globalAbort,
            get activeAxis() { return app.activeAxis; },
            set activeAxis(next) { app.activeAxis = next; },
            sliceCanvases: app.sliceCanvases,
            sliceRenderers: app.sliceRenderers,
            viewportContainers: app.viewportContainers,
            get rulerMode() { return app.rulerMode; },
            set rulerMode(next) { app.rulerMode = next; },
            get rulerDrawing() { return app.rulerDrawing; },
            set rulerDrawing(next) { app.rulerDrawing = next; },
            get rulerDragAxis() { return app.rulerDragAxis; },
            set rulerDragAxis(next) { app.rulerDragAxis = next; },
            rulerMeasurements: app.rulerMeasurements,
            get roiDragging() { return app.roiDragging; },
            set roiDragging(next) { app.roiDragging = next; },
            get roiAxis() { return app.roiAxis; },
            set roiAxis(next) { app.roiAxis = next; },
            get roiStartCSS() { return app.roiStartCSS; },
            set roiStartCSS(next) { app.roiStartCSS = next; },
            get roiEndCSS() { return app.roiEndCSS; },
            set roiEndCSS(next) { app.roiEndCSS = next; },
            get segmentationDragging() { return app.segmentationDragging; },
            set segmentationDragging(next) { app.segmentationDragging = next; },
            get segmentationDragAxis() { return app.segmentationDragAxis; },
            set segmentationDragAxis(next) { app.segmentationDragAxis = next; },
            get activePaintStrokeId() { return app.activePaintStrokeId; },
            set activePaintStrokeId(next) { app.activePaintStrokeId = next; },
            get nextPaintStrokeId() { return app.nextPaintStrokeId; },
            set nextPaintStrokeId(next) { app.nextPaintStrokeId = next; },
            get slice2DDragging() { return app.slice2DDragging; },
            set slice2DDragging(next) { app.slice2DDragging = next; },
            get slice2DDidMove() { return app.slice2DDidMove; },
            set slice2DDidMove(next) { app.slice2DDidMove = next; },
            get slice2DLastX() { return app.slice2DLastX; },
            set slice2DLastX(next) { app.slice2DLastX = next; },
            get slice2DLastY() { return app.slice2DLastY; },
            set slice2DLastY(next) { app.slice2DLastY = next; },
            get slice2DStartX() { return app.slice2DStartX; },
            set slice2DStartX(next) { app.slice2DStartX = next; },
            get slice2DStartY() { return app.slice2DStartY; },
            set slice2DStartY(next) { app.slice2DStartY = next; },
            get slice2DDragAxis() { return app.slice2DDragAxis; },
            set slice2DDragAxis(next) { app.slice2DDragAxis = next; },
            get crosshairsEnabled() { return app.crosshairsEnabled; },
            set crosshairsEnabled(next) { app.crosshairsEnabled = next; },
            updateActionShortcutOverride: (event) => app.updateActionShortcutOverride(event),
            syncThresholdRangeUI: (seg) => app.syncThresholdRangeUI(seg),
            drawRulerOnView: (axis) => app.drawRulerOnView(axis),
            isMeasuringMode: () => app.isMeasuringMode(),
            createRoiOverlay: (axis) => app.createRoiOverlay(axis),
            shouldUseBrushTool: (event) => app.getSegmentationFeature().shouldUseBrushTool(event),
            paintBrushAtClient: (axis, clientX, clientY, modifiers) => app.getSegmentationFeature().paintBrushAtClient(axis, clientX, clientY, modifiers),
            shouldUseRegionGrowTool: (event) => app.getSegmentationFeature().shouldUseRegionGrowTool(event),
            runRegionGrowToolAtClient: (axis, clientX, clientY, modifiers) => app.getSegmentationFeature().runRegionGrowToolAtClient(axis, clientX, clientY, modifiers),
            setZoom: (nextZoom) => app.setZoom(nextZoom),
            maxSlice: (axis) => app.maxSlice(axis),
            updateCrosshairSliceAxis: (axis, index) => app.updateCrosshairSliceAxis(axis, index),
            renderSlice: (axis) => app.renderSlice(axis),
            updateSliceIndicators: () => app.updateSliceIndicators(),
            updatePixelInfo: () => app.updatePixelInfo(),
            toggleMaximize: (axis) => app.toggleMaximize(axis),
            updateRoiOverlay: () => app.updateRoiOverlay(),
            scheduleSliceRender: () => app.scheduleSliceRender(),
            setCrosshairFromClick: (axis, canvasX, canvasY) => app.setCrosshairFromClick(axis, canvasX, canvasY),
            applyRoiSelection: (axis) => app.applyRoiSelection(axis),
            removeRoiOverlay: () => app.removeRoiOverlay(),
            setRoiMode: (on) => app.setRoiMode(on),
            scheduleActiveRoiStatsRefresh: (options) => app.getSegmentationFeature().scheduleActiveRoiStatsRefresh(options),
            schedule3DMaskSync: (options) => app.mask3D.schedule(options),
            isNotesMode: () => app.isNotesMode(),
            handleNotesClick: (axis, canvasX, canvasY) => app.getNotesFeature().handleSliceClick(axis, canvasX, canvasY),
            isNotesEditorOpen: () => app.notesFeature?.isEditorOpen() ?? false,
            markAxisInteracted: (axis) => {
                app.axisActiveUnlocked[axis] = true;
                app.axisPrefetchUnlocked[axis] = true;
            },
        };
        initSliceInteractionControls(host);

        this.brushCursor = new BrushCursor({
            sliceCanvases: this.sliceCanvases,
            sliceRenderers: this.sliceRenderers,
            viewportContainers: this.viewportContainers,
            shouldUseBrushTool: (modifiers) => this.getSegmentationFeature().shouldUseBrushTool(modifiers),
            getBrushPaintValue: (modifiers) => this.getSegmentationFeature().getEffectiveBrushPaintValue(modifiers),
            getBrushRadius: () => this.uiState.state.segmentation.brushRadius,
            onVisibilityChange: () => this.applyInteractionCursor(),
        }, this.globalAbort.signal);
    }

    // ================================================================
    // Crosshair system
    // ================================================================

    private toggleCrosshairs(): void {
        this.crosshairsEnabled = !this.crosshairsEnabled;
        this.uiState.update({ crosshairsEnabled: this.crosshairsEnabled });

        // Toggle crosshair button active state
        const btn = document.getElementById('crosshairBtn');
        if (btn) {
            btn.classList.toggle('active', this.crosshairsEnabled);
        }

        // Show/hide pixel info
        if (this.pixelInfoGroup) {
            this.pixelInfoGroup.style.display = this.crosshairsEnabled ? 'inline-flex' : 'none';
        }

        this.updateCrosshairs();
        this.renderSlices();
    }

    private setCrosshairFromClick(axis: ViewAxis, canvasX: number, canvasY: number): void {
        const renderer = this.sliceRenderers[axis];
        if (!renderer || !this.volume) return;

        const [px, py] = renderer.canvasToSlice(canvasX, canvasY);
        const [nx, ny, nz] = this.volume.dimensions;

        // Map slice pixel coords to volume coords based on axis
        switch (axis) {
            case 'xy':
                this.crosshairPos.x = Math.max(0, Math.min(nx - 1, Math.floor(px)));
                this.crosshairPos.y = Math.max(0, Math.min(ny - 1, Math.floor(py)));
                this.crosshairPos.z = this.uiState.state.slices.xy;
                break;
            case 'xz':
                this.crosshairPos.x = Math.max(0, Math.min(nx - 1, Math.floor(px)));
                this.crosshairPos.z = Math.max(0, Math.min(nz - 1, Math.floor(py)));
                this.crosshairPos.y = this.uiState.state.slices.xz;
                break;
            case 'yz':
                this.crosshairPos.y = Math.max(0, Math.min(ny - 1, Math.floor(px)));
                this.crosshairPos.z = Math.max(0, Math.min(nz - 1, Math.floor(py)));
                this.crosshairPos.x = this.uiState.state.slices.yz;
                break;
        }

        // Update slice indices from crosshair position
        this.uiState.update({
            slices: {
                xy: this.crosshairPos.z,
                xz: this.crosshairPos.y,
                yz: this.crosshairPos.x,
            },
        });

        this.updateCrosshairs();
        this.updateSliceIndicators();
        this.updatePixelInfo();
        this.renderAll();
    }

    /** When a slice index changes via scroll, update the corresponding crosshair axis */
    private updateCrosshairSliceAxis(axis: ViewAxis, index: number): void {
        switch (axis) {
            case 'xy': this.crosshairPos.z = index; break;
            case 'xz': this.crosshairPos.y = index; break;
            case 'yz': this.crosshairPos.x = index; break;
        }
    }

    /** Push crosshair coords to all slice renderers */
    private updateCrosshairs(): void {
        const { x, y, z } = this.crosshairPos;
        const enabled = this.crosshairsEnabled;

        const rXY = this.sliceRenderers.xy;
        if (rXY) {
            rXY.crosshairX = x + 0.5;
            rXY.crosshairY = y + 0.5;
            rXY.crosshairEnabled = enabled;
        }

        const rXZ = this.sliceRenderers.xz;
        if (rXZ) {
            rXZ.crosshairX = x + 0.5;
            rXZ.crosshairY = z + 0.5;
            rXZ.crosshairEnabled = enabled;
        }

        const rYZ = this.sliceRenderers.yz;
        if (rYZ) {
            rYZ.crosshairX = y + 0.5;
            rYZ.crosshairY = z + 0.5;
            rYZ.crosshairEnabled = enabled;
        }
    }

    /** Capture the current viewer state for a note or bookmark */
    captureViewSnapshot(): ViewSnapshot {
        const mip = this.mipRenderer;
        return {
            slices: {
                xy: this.uiState.state.slices.xy,
                xz: this.uiState.state.slices.xz,
                yz: this.uiState.state.slices.yz,
            },
            crosshairPos: { ...this.crosshairPos },
            crosshairsEnabled: this.crosshairsEnabled,
            zoom: this.uiState.state.zoom,
            pan: {
                xy: { x: this.sliceRenderers.xy?.panX ?? 0, y: this.sliceRenderers.xy?.panY ?? 0 },
                xz: { x: this.sliceRenderers.xz?.panX ?? 0, y: this.sliceRenderers.xz?.panY ?? 0 },
                yz: { x: this.sliceRenderers.yz?.panX ?? 0, y: this.sliceRenderers.yz?.panY ?? 0 },
            },
            viewRotationQuarter: this.viewRotationQuarter,
            windowMin: this.histogram.getDisplayWindow().min,
            windowMax: this.histogram.getDisplayWindow().max,
            maximizedView: this.maximizedView,
            mip: {
                azimuth: mip?.azimuth ?? 30 * DEG,
                elevation: mip?.elevation ?? 20 * DEG,
                roll: mip?.roll ?? 0,
                distance: mip?.distance ?? 0.75,
                pan: { x: mip?.panX ?? 0, y: mip?.panY ?? 0 },
                gamma: mip?.getGamma() ?? 1.0,
                renderMode: mip?.getRenderMode() ?? 0,
                surfaceLevel: this.levelsSource ? undefined : mip?.surfaceLevel,
                clip: this.clipAxis ?? undefined,
            },
        };
    }

    /** Restore viewer state from a previously captured snapshot */
    applyViewSnapshot(
        state: ViewSnapshot,
        options: { animate?: boolean; durationMs?: number; restoreLayout?: boolean } = {},
    ): void {
        if (!this.volume) return;
        const restoreLayout = options.restoreLayout !== false;
        if (options.animate === true) {
            this.animateToViewSnapshot(state, {
                durationMs: options.durationMs,
                restoreLayout,
            });
            return;
        }
        this.cancelViewSnapshotAnimation();
        this.applyViewSnapshotImmediate(state, { restoreLayout });
    }

    private applyViewSnapshotImmediate(
        state: ViewSnapshot,
        options: { restoreLayout?: boolean } = {},
    ): void {
        if (!this.volume) return;
        const restoreLayout = options.restoreLayout !== false;

        // Slices
        for (const axis of AXES) {
            const next = this.getClampedSliceIndex(axis, state.slices[axis], this.volume.dimensions);
            this.uiState.setSlice(axis, next);
        }

        // Crosshair position
        this.crosshairPos = { ...state.crosshairPos };
        if (this.crosshairsEnabled !== state.crosshairsEnabled) {
            this.toggleCrosshairs();
        }

        // Zoom
        const zoom = Math.max(0.1, Math.min(10.0, state.zoom));
        this.uiState.setZoom(zoom);
        this.zoomLevelEl.textContent = `${Math.round(zoom * 100)}%`;

        // Pan
        for (const axis of AXES) {
            const renderer = this.sliceRenderers[axis];
            if (renderer) {
                renderer.panX = state.pan[axis].x;
                renderer.panY = state.pan[axis].y;
            }
        }
        this.syncZoomPan();

        // Window/level
        this.histogram.applyWindow(state.windowMin, state.windowMax);

        // View rotation: reset to 0 then rotate to target
        while (this.viewRotationQuarter !== 0) {
            this.rotateAllViews90();
        }
        const targetRotation = ((state.viewRotationQuarter % 4) + 4) % 4;
        for (let i = 0; i < targetRotation; i++) {
            this.rotateAllViews90();
        }

        // Maximized view (optional)
        if (restoreLayout) {
            if (this.maximizedView && this.maximizedView !== state.maximizedView) {
                this.toggleMaximize(this.maximizedView);
            }
            if (state.maximizedView && !this.maximizedView) {
                this.toggleMaximize(state.maximizedView);
            }
        }

        // MIP camera
        if (this.mipRenderer) {
            this.mipRenderer.setTurntable(state.mip.azimuth, state.mip.elevation, state.mip.roll);
            this.mipRenderer.distance = state.mip.distance;
            if (state.mip.pan) {
                this.mipRenderer.panX = state.mip.pan.x;
                this.mipRenderer.panY = state.mip.pan.y;
            }
            this.mipRenderer.gamma = state.mip.gamma;
            this.apply3DView(state.mip);
        }

        this.updateCrosshairs();
        this.updateSliceIndicators();
        this.updatePixelInfo();
        this.scheduleRender();
    }

    /** Show a saved 3D view. Views saved before Isosurface existed have no level for it. */
    private apply3DView({ renderMode, surfaceLevel, clip }: ViewSnapshot['mip']): void {
        if (!this.mipRenderer) return;
        this.setClip(clip ?? null);
        this.mipRenderer.setRenderMode(renderMode);
        if (surfaceLevel !== undefined) {
            this.findMaterialLevels();
            this.mipRenderer.surfaceLevel = surfaceLevel;
        }
        this.sync3DControls();
    }

    private cancelViewSnapshotAnimation(): void {
        this.viewSnapshotTransition.cancel();
    }

    private animateToViewSnapshot(
        state: ViewSnapshot,
        options: { durationMs?: number; restoreLayout?: boolean } = {},
    ): void {
        if (!this.volume) return;
        const baseDurationMs = options.durationMs ?? NOTE_GOTO_ANIMATION_MS;
        const restoreLayout = options.restoreLayout !== false;
        const start = this.captureViewSnapshot();
        const dims = this.volume.dimensions;

        const targetSlices: Record<ViewAxis, number> = {
            xy: this.getClampedSliceIndex('xy', state.slices.xy, dims),
            xz: this.getClampedSliceIndex('xz', state.slices.xz, dims),
            yz: this.getClampedSliceIndex('yz', state.slices.yz, dims),
        };
        const targetCrosshair = {
            x: clampIndex(state.crosshairPos.x, dims[0] - 1),
            y: clampIndex(state.crosshairPos.y, dims[1] - 1),
            z: clampIndex(state.crosshairPos.z, dims[2] - 1),
        };
        const targetZoom = Math.max(0.1, Math.min(10.0, state.zoom));
        const azimuthDelta = shortestAngleDeltaRad(start.mip.azimuth, state.mip.azimuth);
        const elevationDelta = shortestAngleDeltaRad(start.mip.elevation, state.mip.elevation);
        const startRoll = start.mip.roll ?? 0;
        const rollDelta = state.mip.roll === undefined ? 0 : shortestAngleDeltaRad(startRoll, state.mip.roll);
        const durationMs = this.getViewSnapshotDurationMs(baseDurationMs, start, targetSlices, targetCrosshair, dims)
            // Leave time to follow a large turn in 3D.
            + baseDurationMs * Math.max(Math.abs(azimuthDelta), Math.abs(elevationDelta), Math.abs(rollDelta));
        const startPan = start.mip.pan ?? { x: 0, y: 0 };
        const targetPan = state.mip.pan ?? startPan;
        // Between two isosurfaces the iso value glides too.
        const startLevel = start.mip.renderMode === state.mip.renderMode ? start.mip.surfaceLevel : undefined;
        const targetLevel = state.mip.surfaceLevel;

        this.apply3DView(state.mip);

        this.viewSnapshotTransition.run({
            durationMs,
            shouldContinue: () => !!this.volume,
            onFrame: (eased) => {
            for (const axis of AXES) {
                const nextSlice = Math.round(lerpNumber(start.slices[axis], targetSlices[axis], eased));
                if (this.uiState.state.slices[axis] !== nextSlice) {
                    this.uiState.setSlice(axis, nextSlice);
                }
            }

            this.crosshairPos = {
                x: Math.round(lerpNumber(start.crosshairPos.x, targetCrosshair.x, eased)),
                y: Math.round(lerpNumber(start.crosshairPos.y, targetCrosshair.y, eased)),
                z: Math.round(lerpNumber(start.crosshairPos.z, targetCrosshair.z, eased)),
            };

            const zoom = lerpNumber(start.zoom, targetZoom, eased);
            this.uiState.setZoom(zoom);
            this.zoomLevelEl.textContent = `${Math.round(zoom * 100)}%`;

            for (const axis of AXES) {
                const renderer = this.sliceRenderers[axis];
                if (!renderer) continue;
                renderer.panX = lerpNumber(start.pan[axis].x, state.pan[axis].x, eased);
                renderer.panY = lerpNumber(start.pan[axis].y, state.pan[axis].y, eased);
              }
              this.syncZoomPan();

              this.histogram.setDisplayWindowRange(
                  lerpNumber(start.windowMin, state.windowMin, eased),
                  lerpNumber(start.windowMax, state.windowMax, eased),
                  { syncHistogramUi: false, scheduleRender: false },
              );

              if (this.mipRenderer) {
                  this.mipRenderer.setTurntable(
                      start.mip.azimuth + azimuthDelta * eased,
                      start.mip.elevation + elevationDelta * eased,
                      startRoll + rollDelta * eased,
                  );
                  this.mipRenderer.distance = lerpNumber(start.mip.distance, state.mip.distance, eased);
                this.mipRenderer.panX = lerpNumber(startPan.x, targetPan.x, eased);
                this.mipRenderer.panY = lerpNumber(startPan.y, targetPan.y, eased);
                if (startLevel !== undefined && targetLevel !== undefined) {
                    this.mipRenderer.surfaceLevel = lerpNumber(startLevel, targetLevel, eased);
                }
                this.mipRenderer.gamma = lerpNumber(start.mip.gamma, state.mip.gamma, eased);
            }

            this.updateCrosshairs();
            this.updateSliceIndicators();
            this.updatePixelInfo();
            this.scheduleRender();
            },
            onComplete: () => {
                this.applyViewSnapshotImmediate(state, { restoreLayout });
            },
        });
    }

    private getViewSnapshotDurationMs(
        baseDurationMs: number,
        start: ViewSnapshot,
        targetSlices: Record<ViewAxis, number>,
        targetCrosshair: { x: number; y: number; z: number },
        dims: [number, number, number],
    ): number {
        const sliceTravel = Math.max(
            getNormalizedTravel(start.slices.xy, targetSlices.xy, dims[2]),
            getNormalizedTravel(start.slices.xz, targetSlices.xz, dims[1]),
            getNormalizedTravel(start.slices.yz, targetSlices.yz, dims[0]),
        );
        const crosshairTravel = Math.max(
            getNormalizedTravel(start.crosshairPos.x, targetCrosshair.x, dims[0]),
            getNormalizedTravel(start.crosshairPos.y, targetCrosshair.y, dims[1]),
            getNormalizedTravel(start.crosshairPos.z, targetCrosshair.z, dims[2]),
        );
        const travelFactor = Math.max(sliceTravel, crosshairTravel);
        const scale = 1 + travelFactor * 0.5;
        return Math.round(baseDurationMs * scale);
    }

    private updatePixelInfo(): void {
        if (!this.volume || !this.pixelInfoEl) return;
        const { x, y, z } = this.crosshairPos;
        const val = this.volume.getValue(x, y, z);
        const maskVal = this.maskVolume ? this.maskVolume.getVoxel(x, y, z) : 0;
        const intVal = val == null ? '-' : Math.round(val).toString();
        this.pixelInfoEl.textContent = `X: ${x}, Y: ${y}, Z: ${z} = ${intVal} | Mask: ${maskVal}`;
    }

    // ================================================================
    // ROI selection
    // ================================================================

    private setRoiMode(on: boolean): void {
        if (on && this.rulerMode) {
            this.toggleRulerMode();
        }
        this.setAppMode(on ? AppMode.Measuring : AppMode.Viewing);

        if (!on) {
            this.roiDragging = false;
            this.removeRoiOverlay();
        }
    }

    private toggleRoiMode(): void {
        this.setRoiMode(!this.isMeasuringMode());
    }

    private createRoiOverlay(axis: ViewAxis): void {
        this.removeRoiOverlay();
        const overlay = document.createElement('div');
        overlay.className = 'roi-overlay';
        this.viewportContainers[axis].appendChild(overlay);
        this.roiOverlay = overlay;
    }

    private updateRoiOverlay(): void {
        if (!this.roiOverlay) return;
        const x1 = Math.min(this.roiStartCSS.x, this.roiEndCSS.x);
        const y1 = Math.min(this.roiStartCSS.y, this.roiEndCSS.y);
        const x2 = Math.max(this.roiStartCSS.x, this.roiEndCSS.x);
        const y2 = Math.max(this.roiStartCSS.y, this.roiEndCSS.y);

        this.roiOverlay.style.left = `${x1}px`;
        this.roiOverlay.style.top = `${y1}px`;
        this.roiOverlay.style.width = `${x2 - x1}px`;
        this.roiOverlay.style.height = `${y2 - y1}px`;
    }

    private removeRoiOverlay(): void {
        this.roiOverlay?.remove();
        this.roiOverlay = null;
    }

    private applyRoiSelection(axis: ViewAxis): void {
        const renderer = this.sliceRenderers[axis];
        if (!renderer || !this.volume) return;

        const canvas = this.sliceCanvases[axis]!;
        const dpr = canvas.width / canvas.clientWidth;

        // Convert CSS corners to canvas backing pixels, then to slice pixels
        const [sx1, sy1] = renderer.canvasToSlice(this.roiStartCSS.x * dpr, this.roiStartCSS.y * dpr);
        const [sx2, sy2] = renderer.canvasToSlice(this.roiEndCSS.x * dpr, this.roiEndCSS.y * dpr);

        const [sw, sh] = renderer.getSliceDimensions();
        const minSX = Math.max(0, Math.min(Math.floor(Math.min(sx1, sx2)), sw - 1));
        const maxSX = Math.max(0, Math.min(Math.floor(Math.max(sx1, sx2)), sw - 1));
        const minSY = Math.max(0, Math.min(Math.floor(Math.min(sy1, sy2)), sh - 1));
        const maxSY = Math.max(0, Math.min(Math.floor(Math.max(sy1, sy2)), sh - 1));

        if (maxSX <= minSX || maxSY <= minSY) return;

        // Get the current slice data and compute min/max in region
        const sliceIndex = this.uiState.state.slices[axis];
        const slice = this.volume.getSlice(axis, sliceIndex);
        const data = slice.data;
        const w = slice.width;

        let roiMin = Infinity;
        let roiMax = -Infinity;
        for (let py = minSY; py <= maxSY; py++) {
            for (let px = minSX; px <= maxSX; px++) {
                const val = data[py * w + px];
                if (val < roiMin) roiMin = val;
                if (val > roiMax) roiMax = val;
            }
        }

        if (roiMin >= roiMax) return;

        this.histogram.applyWindow(roiMin, roiMax);
    }

    // ================================================================
    // Zoom / Pan
    // ================================================================

    private setZoom(zoom: number): void {
        zoom = Math.max(0.1, Math.min(10.0, zoom));
        this.uiState.setZoom(zoom);
        this.syncZoomPan();
        this.scheduleSliceRender();
        this.zoomLevelEl.textContent = `${Math.round(zoom * 100)}%`;
    }

    /** Push current zoom to all slice renderers */
    private syncZoomPan(): void {
        const zoom = this.uiState.state.zoom;
        for (const axis of AXES) {
            const r = this.sliceRenderers[axis];
            if (r) r.zoom = zoom;
        }
    }

    // ================================================================
    // Histogram
    // ================================================================


    // ================================================================
    // Ruler measurement tool
    // ================================================================

    private toggleRulerMode(): void {
        const next = !this.rulerMode;
        if (next && this.isMeasuringMode()) {
            this.setRoiMode(false);
        }
        this.rulerMode = next;
        this.rulerBtn?.classList.toggle('active', this.rulerMode);
        if (!this.rulerMode) {
            this.clearRulerMeasurements();
        }
        this.updateInteractionCursor();
    }

    private clearRulerMeasurements(): void {
        for (const axis of AXES) {
            this.rulerMeasurements[axis] = null;
            const mc = this.measurementCanvases[axis];
            if (mc && this.rulerOverlayDrawn[axis]) mc.getContext('2d')?.clearRect(0, 0, mc.width, mc.height);
            this.rulerOverlayDrawn[axis] = false;
        }
    }

    private drawRulerOnView(axis: ViewAxis): void {
        const overlay = this.measurementCanvases[axis];
        const renderer = this.sliceRenderers[axis];
        const gpuCanvas = this.sliceCanvases[axis];
        if (!overlay || !renderer || !gpuCanvas) return;

        // Nothing to draw and nothing to erase: leave the overlay alone. Creating
        // its 2D context costs tens of ms per canvas, and this runs on the way to
        // the first image of every volume.
        const m = this.rulerMeasurements[axis];
        if (!m && !this.rulerOverlayDrawn[axis]) return;

        if (overlay.width !== gpuCanvas.width || overlay.height !== gpuCanvas.height) {
            overlay.width = gpuCanvas.width;
            overlay.height = gpuCanvas.height;
        }

        const ctx = overlay.getContext('2d');
        if (!ctx) return;
        ctx.clearRect(0, 0, overlay.width, overlay.height);
        this.rulerOverlayDrawn[axis] = !!m;
        if (!m) return;

        const [sx, sy] = renderer.sliceToCanvas(m.start.x, m.start.y);
        const [ex, ey] = renderer.sliceToCanvas(m.end.x, m.end.y);
        const dpr = gpuCanvas.width / (gpuCanvas.clientWidth || 1);

        // Line
        ctx.strokeStyle = '#62d5ff';
        ctx.lineWidth = 2 * dpr;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(ex, ey);
        ctx.stroke();

        // Endpoints
        ctx.fillStyle = '#62d5ff';
        for (const [px, py] of [[sx, sy], [ex, ey]] as [number, number][]) {
            ctx.beginPath();
            ctx.arc(px, py, 4 * dpr, 0, Math.PI * 2);
            ctx.fill();
        }

        // Label
        const dist = this.computeRulerDistance(axis, m.start, m.end);
        if (dist < 0.001) return;
        const label = formatRulerDistance(dist, this.volume?.metadata.spacingUnknown ? 'voxels' : 'mm');
        const fontSize = Math.round(12 * dpr);
        ctx.font = `600 ${fontSize}px 'Manrope','Segoe UI',sans-serif`;
        const tw = ctx.measureText(label).width;
        const padX = 7 * dpr, padY = 4 * dpr;
        const boxW = tw + padX * 2;
        const boxH = fontSize + padY * 2;
        const mx = (sx + ex) / 2;
        const my = (sy + ey) / 2;
        const lx = mx - boxW / 2;
        const ly = my - 10 * dpr;

        ctx.fillStyle = 'rgba(10,13,19,0.82)';
        ctx.strokeStyle = 'rgba(98,213,255,0.68)';
        ctx.lineWidth = dpr;
        ctx.beginPath();
        ctx.roundRect(lx, ly - boxH, boxW, boxH, 4 * dpr);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#d7f4ff';
        ctx.fillText(label, lx + padX, ly - padY);
    }

    private computeRulerDistance(axis: ViewAxis, start: { x: number; y: number }, end: { x: number; y: number }): number {
        const [sx, sy, sz] = this.volume?.spacing ?? [1, 1, 1];
        const dx = end.x - start.x;
        const dy = end.y - start.y;
        if (axis === 'xy') return Math.hypot(dx * sx, dy * sy);
        if (axis === 'xz') return Math.hypot(dx * sx, dy * sz);
        return Math.hypot(dx * sy, dy * sz);
    }

    // ================================================================
    // View maximize (double-click)
    // ================================================================

    private toggleMaximize(viewId: string): void {
        if (this.maximizedView === viewId) {
            // Restore
            this.ct3DView.classList.remove('maximized');
            for (const el of Object.values(this.viewportContainers)) {
                el.classList.remove('hidden-viewport', 'maximized-viewport');
            }
            this.maximizedView = null;
        } else {
            // Maximize
            this.ct3DView.classList.add('maximized');
            for (const [id, el] of Object.entries(this.viewportContainers)) {
                if (id === viewId) {
                    el.classList.remove('hidden-viewport');
                    el.classList.add('maximized-viewport');
                } else {
                    el.classList.add('hidden-viewport');
                    el.classList.remove('maximized-viewport');
                }
            }
            this.maximizedView = viewId;
        }
    }

    // ================================================================
    // 3D mouse controls
    // ================================================================

    private init3DControls(): void {
        const canvas = this.canvas3D;
        let dragging = false;
        let lastX = 0;
        let lastY = 0;

        // Disable browser context menu/aux-click behavior inside 3D viewport.
        this.addManagedEventListener(canvas, 'contextmenu', (e) => e.preventDefault());
        this.addManagedEventListener(canvas, 'auxclick', (e) => {
            if (e.button !== 0) e.preventDefault();
        });

        // Hold the mouse wheel (middle button) and drag up/down to zoom.
        let wheelZoomLastY: number | null = null;

        canvas.addEventListener('mousedown', (e) => {
            if (e.button !== 0) {
                // Ignore other presses to avoid browser rocker gestures (left+right)
                // and middle-click autoscroll; the middle button zooms instead.
                e.preventDefault();
                if (e.button === 1 && this.mipRenderer && this.volume && !dragging) {
                    wheelZoomLastY = e.clientY;
                }
                return;
            }
            if (!this.mipRenderer || !this.volume || wheelZoomLastY !== null) return;
            dragging = true;
            lastX = e.clientX;
            lastY = e.clientY;
            canvas.style.cursor = 'grabbing';
        });

        const endWheelZoom = (): void => {
            if (wheelZoomLastY === null) return;
            wheelZoomLastY = null;
        };

        window.addEventListener('mousemove', (e) => {
            if (wheelZoomLastY !== null && this.mipRenderer) {
                if (!(e.buttons & 4)) {
                    endWheelZoom(); // released outside the window
                    return;
                }
                // Drag down to zoom in, up to zoom out (as in Dragonfly); 20 px moves as far as one wheel notch.
                const dy = e.clientY - wheelZoomLastY;
                wheelZoomLastY = e.clientY;
                this.mipRenderer.distance = Math.max(0.3, Math.min(5.0, this.mipRenderer.distance + dy * 0.005));
                this.mipRenderer.render();
                return;
            }
            if (!dragging || !this.mipRenderer) return;
            const mip = this.mipRenderer;

            let dx = e.clientX - lastX;
            let dy = e.clientY - lastY;
            const prevX = lastX;
            const prevY = lastY;
            lastX = e.clientX;
            lastY = e.clientY;

            // Dragonfly-style controls: left+right (or Shift) pans, E spins
            // around the view axis, D/Q keep only the horizontal/vertical part.
            if ((e.buttons & 2) || e.shiftKey) {
                const height = Math.max(1, canvas.clientHeight);
                mip.panX -= dx / (height * mip.distance);
                mip.panY -= dy / (height * mip.distance);
            } else if (heldKeys.has('e')) {
                const rect = canvas.getBoundingClientRect();
                const cx = rect.left + rect.width / 2;
                const cy = rect.top + rect.height / 2;
                let angle = Math.atan2(e.clientY - cy, e.clientX - cx) - Math.atan2(prevY - cy, prevX - cx);
                if (angle > Math.PI) angle -= 2 * Math.PI;
                if (angle < -Math.PI) angle += 2 * Math.PI;
                mip.orientation.spin(angle);
            } else {
                if (heldKeys.has('d')) dy = 0;
                if (heldKeys.has('q')) dx = 0;
                // Trackball: the volume follows the mouse in screen space;
                // dragging across the whole view turns it half a turn.
                mip.orientation.track(
                    dx / Math.max(1, canvas.clientWidth) * Math.PI,
                    dy / Math.max(1, canvas.clientHeight) * Math.PI,
                );
            }

            mip.render();
        }, { signal: this.globalAbort.signal });

        // Constraint keys only matter while held during a drag.
        const heldKeys = new Set<string>();
        const trackKey = (e: KeyboardEvent, down: boolean): void => {
            const key = e.key.toLowerCase();
            if (key !== 'd' && key !== 'q' && key !== 'e') return;
            if (down) heldKeys.add(key);
            else heldKeys.delete(key);
        };
        window.addEventListener('keydown', (e) => trackKey(e, true), { signal: this.globalAbort.signal });
        window.addEventListener('keyup', (e) => trackKey(e, false), { signal: this.globalAbort.signal });
        window.addEventListener('blur', () => heldKeys.clear(), { signal: this.globalAbort.signal });

        window.addEventListener('mouseup', (e) => {
            if (e.button === 1) {
                endWheelZoom();
                return;
            }
            // Releasing the right button of a left+right pan keeps rotating.
            if (dragging && e.button === 0) {
                dragging = false;
                canvas.style.cursor = 'grab';
            }
        }, { signal: this.globalAbort.signal });

        canvas.addEventListener('wheel', (e) => {
            if (!this.mipRenderer || !this.volume) return;
            e.preventDefault();

            const delta = e.deltaY > 0 ? -0.1 : 0.1;
            this.mipRenderer.distance = Math.max(0.3, Math.min(5.0,
                this.mipRenderer.distance + delta));

            this.mipRenderer.render();
        }, { passive: false });

        // Double-click: maximize 3D view
        canvas.addEventListener('dblclick', () => {
            this.toggleMaximize('3d');
        });
    }

    // ================================================================
    // Sidebar controls
    // ================================================================

    private updateSegmentationToolRows(activeTool: SegmentationSettings['activeTool']): void {
        updateSegmentationToolRowsDom(activeTool);
    }

    private updateSegmentationToolButtons(activeTool: SegmentationSettings['activeTool']): void {
        updateSegmentationToolButtonsDom(activeTool);
    }

    private refreshSegmentationActionButtons(): void {
        const basePaintValue = this.uiState.state.segmentation.paintValue;
        const paintValue = this.actionShortcutOverride ?? basePaintValue;
        updateSegmentationActionButtonsDom(paintValue);
    }

    private initSidebarControls(): void {
        // 3D Resolution select
        const resolutionSelect = document.getElementById('resolution3DSelect') as HTMLSelectElement | null;
        if (resolutionSelect) {
            this.addManagedEventListener(resolutionSelect, 'change', async () => {
                await this.set3DResolution(resolutionSelect.value as 'low' | 'mid' | 'full');
                this.update3DStatusChip();
            });
        }

        // What the 3D view shows, and the one setting of that view
        const viewSelect = document.getElementById('renderModeSelect') as HTMLSelectElement | null;
        if (viewSelect) {
            this.addManagedEventListener(viewSelect, 'change', () => {
                this.mipRenderer?.setRenderMode(Number(viewSelect.value));
                this.sync3DControls();
                this.mipRenderer?.render();
            });
        }
        const slider = document.getElementById('view3DSlider') as HTMLInputElement | null;
        if (slider) {
            this.addManagedEventListener(slider, 'input', () => {
                const mip = this.mipRenderer;
                if (!mip) return;
                if (mip.getRenderMode() === RENDER_MODE.Isosurface) mip.surfaceLevel = Number(slider.value);
                else mip.gamma = 2 ** -Number(slider.value);
                this.sync3DControls();
                mip.render();
            });
        }

        const clipSelect = document.getElementById('clip3DSelect') as HTMLSelectElement | null;
        if (clipSelect) {
            this.addManagedEventListener(clipSelect, 'change', () => {
                this.setClip((clipSelect.value || null) as ViewAxis | null);
                this.mipRenderer?.render();
            });
        }

        // Zoom buttons
        const zoomInBtn = document.getElementById('zoomInBtn');
        const zoomOutBtn = document.getElementById('zoomOutBtn');
        if (this.zoomDockBtn) {
            this.addManagedEventListener(this.zoomDockBtn, 'click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.setZoomDockOpen(!this.zoomDockOpen);
            });
        }
        this.addManagedEventListener(zoomInBtn, 'click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            this.setZoom(this.uiState.state.zoom + 0.2);
        });
        this.addManagedEventListener(zoomOutBtn, 'click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            this.setZoom(this.uiState.state.zoom - 0.2);
        });

        // Ruler button
        if (this.rulerBtn) {
            this.rulerBtn.removeAttribute('disabled');
            this.addManagedEventListener(this.rulerBtn, 'click', () => this.toggleRulerMode());
        }

        // Crosshair button
        const crosshairBtn = document.getElementById('crosshairBtn');
        if (crosshairBtn) {
            crosshairBtn.removeAttribute('disabled');
            this.addManagedEventListener(crosshairBtn, 'click', () => this.toggleCrosshairs());
        }

        // ROI button
        const roiBtn = document.getElementById('roiBtn');
        if (roiBtn) {
            roiBtn.removeAttribute('disabled');
            this.addManagedEventListener(roiBtn, 'click', () => this.toggleRoiMode());
        }
        if (this.segModeBtn) {
            this.segModeBtn.removeAttribute('disabled');
            this.addManagedEventListener(this.segModeBtn, 'click', () => this.toggleSegmentationMode());
        }
        if (this.notesModeBtn) {
            this.notesModeBtn.removeAttribute('disabled');
            this.addManagedEventListener(this.notesModeBtn, 'click', () => this.toggleNotesMode());
        }
        // Initialize notes feature now that DOM is ready
        this.getNotesFeature().renderNoteList();
        this.syncModeButtons();

        // Segmentation controls
        initSegmentationSidebarControls({
            bindEvent: (target, type, listener) => this.addManagedEventListener(target, type, listener),
            getSegmentationState: () => this.uiState.state.segmentation,
            hasVolume: () => !!this.volume,
            applySegmentationNumericInputConfig: (seg, thresholdMinInput, thresholdMaxInput, toleranceInput) =>
                this.applySegmentationNumericInputConfig(seg, thresholdMinInput, thresholdMaxInput, toleranceInput),
            syncThresholdRangeUI: (seg) => this.syncThresholdRangeUI(seg),
            updateToolRows: (activeTool) => this.updateSegmentationToolRows(activeTool),
            updateToolButtons: (activeTool) => this.updateSegmentationToolButtons(activeTool),
            refreshActionButtons: () => this.refreshSegmentationActionButtons(),
            updateSegmentationPanelVisibility: () => this.updateSegmentationPanelVisibility(),
            setSegmentationState: (patch) => this.setSegmentationState(patch),
            scheduleSliceRender: () => this.scheduleSliceRender(),
            exportActiveRoi: () => this.getSegmentationFeature().exportActiveRoi(),
            exportSegmentationPackage: () => this.getSegmentationFeature().exportSegmentationPackage(),
            importRoiFromFile: (file) => this.getSegmentationFeature().importRoiFromFile(file),
            importSegmentationPackageFromFile: (file) => this.getSegmentationFeature().importSegmentationPackageFromFile(file),
            onThresholdSliderInput: (changed) => this.onThresholdSliderInput(changed),
            getMaxSlice: (axis) => this.maxSlice(axis),
            applyThresholdToMask: () => this.getSegmentationFeature().applyThresholdToMask(),
            segRoiImportInput: this.segRoiImportInput,
            segPackageImportInput: this.segPackageImportInput,
            onThresholdApplyBtnResolved: () => {},
        });
        this.getSegmentationFeature().refreshThresholdPreviewButtons();
    }

    // ================================================================
    // Floating overlays (dock/panels)
    // ================================================================

    private bindOverlayUI(): void {
        if (this.dockLogoBtn) {
            this.addManagedEventListener(this.dockLogoBtn, 'click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.toggleAboutPopover();
            });
        }

        if (this.aboutPopover) {
            this.addManagedEventListener(this.aboutPopover, 'mousedown', (e) => e.stopPropagation());
            this.brickCacheSettings = new BrickCacheSettings(this.globalAbort.signal);
        }

        if (this.imageInfoEl) {
            this.imageInfoEl.classList.add('info-trigger');
            this.imageInfoEl.setAttribute('tabindex', '0');
            this.imageInfoEl.setAttribute('role', 'button');
            this.imageInfoEl.setAttribute('aria-haspopup', 'dialog');
            this.imageInfoEl.setAttribute('aria-expanded', 'false');
            this.imageInfoEl.setAttribute('title', 'Show technical details');
            this.addManagedEventListener(this.imageInfoEl, 'mousedown', (e) => e.stopPropagation());
            this.addManagedEventListener(this.imageInfoEl, 'click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.toggleFooterInfoPanel();
            });
            this.addManagedEventListener(this.imageInfoEl, 'keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    this.toggleFooterInfoPanel();
                }
            });
        }

        if (this.footerInfoPanel) {
            this.addManagedEventListener(this.footerInfoPanel, 'mousedown', (e) => e.stopPropagation());
        }
        if (this.voxelSizeForm) {
            this.addManagedEventListener(this.voxelSizeForm, 'submit', (e) => {
                e.preventDefault();
                const mm = Number((document.getElementById('voxelSizeInput') as HTMLInputElement).value);
                if (!this.volume || !(mm > 0)) return;
                setVoxelSize(this.volume, mm);
                this.refreshFooterInfoDetails();
                this.getSegmentationFeature().scheduleActiveRoiStatsRefresh({ force: true });
                this.scheduleSliceRender(); // ruler labels
            });
        }

        if (this.histogramToggleBtn) {
            this.addManagedEventListener(this.histogramToggleBtn, 'click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.toggleHistogramOverlay();
            });
        }

        if (this.histogramPinBtn) {
            this.addManagedEventListener(this.histogramPinBtn, 'click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.toggleHistogramPin();
            });
        }

        if (this.histogramOverlay) {
            this.addManagedEventListener(this.histogramOverlay, 'mousedown', (e) => e.stopPropagation());
        }
        if (this.segmentationOverlay) {
            this.addManagedEventListener(this.segmentationOverlay, 'mousedown', (e) => e.stopPropagation());
        }
        if (this.segToolPalette) {
            this.addManagedEventListener(this.segToolPalette, 'mousedown', (e) => e.stopPropagation());
        }
        if (this.zoomDockFlyout) {
            this.addManagedEventListener(this.zoomDockFlyout, 'mousedown', (e) => e.stopPropagation());
        }
        if (this.segmentationPinBtn) {
            this.addManagedEventListener(this.segmentationPinBtn, 'click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.setSegmentationState({ isPinned: !this.uiState.state.segmentation.isPinned });
            });
        }
        if (this.segmentationAddRoiBtn) {
            this.addManagedEventListener(this.segmentationAddRoiBtn, 'click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.getSegmentationFeature().addRoiEntry(true);
                this.scheduleSliceRender();
            });
        }
        if (this.sliceControls) {
            this.addManagedEventListener(this.sliceControls, 'mousedown', (e) => e.stopPropagation());
        }

        if (this.viewport3DChip) {
            this.addManagedEventListener(this.viewport3DChip, 'mousedown', (e) => e.stopPropagation());
            this.addManagedEventListener(this.viewport3DChip, 'click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.toggle3DPanel();
            });
        }

        if (this.viewport3DPanel) {
            this.addManagedEventListener(this.viewport3DPanel, 'mousedown', (e) => e.stopPropagation());
        }

        this.addManagedEventListener(document, 'mousedown', (e) => {
            const target = e.target as Node | null;
            if (!target) return;

            if (this.overlayState.aboutOpen &&
                this.aboutPopover &&
                !this.aboutPopover.contains(target) &&
                this.dockLogoBtn &&
                !this.dockLogoBtn.contains(target)) {
                this.setAboutOpen(false);
            }

            if (this.overlayState.histogramOpen &&
                !this.overlayState.histogramPinned &&
                this.histogramOverlay &&
                !this.histogramOverlay.contains(target) &&
                this.histogramToggleBtn &&
                !this.histogramToggleBtn.contains(target)) {
                this.setHistogramOpen(false);
            }

            if (this.overlayState.threeDPanelOpen &&
                this.viewport3DControls &&
                !this.viewport3DControls.contains(target)) {
                this.set3DPanelOpen(false);
            }

            if (this.overlayState.footerInfoOpen &&
                this.footerInfoPanel &&
                !this.footerInfoPanel.contains(target) &&
                this.imageInfoEl &&
                !this.imageInfoEl.contains(target)) {
                this.setFooterInfoOpen(false);
            }

            if (this.zoomDockOpen &&
                this.zoomDockGroup &&
                !this.zoomDockGroup.contains(target)) {
                this.setZoomDockOpen(false);
            }
        });

        this.addManagedEventListener(window, 'resize', () => {
            if (this.overlayState.aboutOpen) {
                this.positionAboutPopover();
            }
            if (this.overlayState.histogramOpen) {
                this.histogram.refresh();
            }
            this.overlayDock?.clampAll();
            this.updateToolModePanelSide();
            this.update3DStatusChip();
            if (this.overlayState.footerInfoOpen) {
                this.refreshFooterInfoDetails();
            }
        });

        this.bindTopOverlayBehavior();
        this.bind3DOverlayBehavior();
        this.overlayDock = new OverlayDockManager(this.globalAbort.signal);
        this.overlayDock.register({
            id: 'toolDock',
            clampOnInit: true,
            config: {
                panel: this.toolDock,
                grip: this.toolDockGrip,
                storageKeyPrefix: 'viewerV2.toolDock',
                defaultLeft: 16,
                defaultTop: 80,
                minLeft: 8,
                minTop: 56,
                fallbackWidth: 0,
                fallbackHeight: 0,
                onPositionApplied: () => {
                    this.updateToolModePanelSide();
                    if (this.overlayState.aboutOpen) {
                        this.positionAboutPopover();
                    }
                },
            },
        });
        this.overlayDock.register({
            id: 'histogram',
            config: {
                panel: this.histogramOverlay,
                grip: this.histogramGrip,
                storageKeyPrefix: 'viewerV2.histogram',
                defaultLeft: 0,
                defaultTop: 80,
                minLeft: 8,
                minTop: 56,
                fallbackWidth: 260,
                fallbackHeight: 170,
                setRightAuto: true,
            },
        });
        this.overlayDock.register({
            id: 'segmentation',
            config: {
                panel: this.segmentationOverlay,
                grip: this.segmentationGrip,
                storageKeyPrefix: 'viewerV2.segmentation',
                defaultLeft: 0,
                defaultTop: 268,
                minLeft: 8,
                minTop: 56,
                fallbackWidth: 320,
                fallbackHeight: 420,
                setRightAuto: true,
            },
        });
        this.overlayDock.register({
            id: 'notes',
            config: {
                panel: this.notesOverlay,
                grip: this.notesGrip,
                storageKeyPrefix: 'viewerV2.notes',
                defaultLeft: 0,
                defaultTop: 468,
                minLeft: 8,
                minTop: 56,
                fallbackWidth: 280,
                fallbackHeight: 380,
                setRightAuto: true,
            },
        });
        this.overlayDock.register({
            id: 'slice',
            config: {
                panel: this.sliceControls,
                grip: this.sliceGrip,
                storageKeyPrefix: 'viewerV2.sliceOverlay',
                defaultLeft: 16,
                defaultTop: 16,
                minLeft: 8,
                minTop: 8,
                fallbackWidth: 260,
                fallbackHeight: 34,
                setRightAuto: true,
                setBottomAuto: true,
            },
        });
        this.setAboutOpen(false);
        this.setHistogramOpen(false);
        this.set3DPanelOpen(false);
        this.setFooterInfoOpen(false);
        this.setZoomDockOpen(false);
        this.updateSegmentationPanelVisibility();
        this.update3DStatusChip();
    }

    private bindTopOverlayBehavior(): void {
        bindTopOverlayInteraction({
            topOverlay: this.topOverlay,
            signal: this.globalAbort.signal,
        });
    }

    private bind3DOverlayBehavior(): void {
        bindThreeDOverlayInteraction({
            canvas3D: this.canvas3D,
            viewport3DControls: this.viewport3DControls,
            isPanelOpen: () => this.overlayState.threeDPanelOpen,
            setControlsActive: (active) => this.set3DControlsActive(active),
            scheduleControlsFade: () => this.schedule3DControlsFade(),
            signal: this.globalAbort.signal,
        });
    }

    private set3DControlsActive(active: boolean): void {
        if (!this.viewport3DControls) return;
        this.viewport3DControls.classList.toggle('active', !!active);
    }

    private schedule3DControlsFade(): void {
        if (this.threeDControlsTimer != null) {
            clearTimeout(this.threeDControlsTimer);
        }
        this.threeDControlsTimer = window.setTimeout(() => {
            if (!this.overlayState.threeDPanelOpen) {
                this.set3DControlsActive(false);
            }
        }, 2000);
    }

    private set3DPanelOpen(open: boolean): void {
        this.overlayPanelState.setThreeDPanelOpen(open);

        if (this.viewport3DControls) {
            this.viewport3DControls.classList.toggle('expanded', this.overlayState.threeDPanelOpen);
        }
        if (this.viewport3DPanel) {
            this.viewport3DPanel.setAttribute('aria-hidden', this.overlayState.threeDPanelOpen ? 'false' : 'true');
        }

        this.set3DControlsActive(true);
        if (!this.overlayState.threeDPanelOpen) {
            this.schedule3DControlsFade();
        }
    }

    private toggle3DPanel(forceOpen: boolean | null = null): void {
        const next = this.overlayPanelState.toggleThreeDPanelOpen(forceOpen);
        this.set3DPanelOpen(next);
    }

    private setAboutOpen(open: boolean): void {
        this.overlayPanelState.setAboutOpen(open);

        if (this.aboutPopover) {
            this.aboutPopover.classList.toggle('open', this.overlayState.aboutOpen);
            this.aboutPopover.setAttribute('aria-hidden', this.overlayState.aboutOpen ? 'false' : 'true');
        }
        if (this.dockLogoBtn) {
            this.dockLogoBtn.classList.toggle('active', this.overlayState.aboutOpen);
        }
        if (this.overlayState.aboutOpen) {
            this.positionAboutPopover();
        }
    }

    private toggleAboutPopover(forceOpen: boolean | null = null): void {
        const next = this.overlayPanelState.toggleAboutOpen(forceOpen);
        this.setAboutOpen(next);
        if (next) void this.brickCacheSettings?.refresh();
    }

    private setZoomDockOpen(open: boolean): void {
        this.zoomDockOpen = open;
        if (this.zoomDockFlyout) {
            this.zoomDockFlyout.classList.toggle('open', open);
            this.zoomDockFlyout.setAttribute('aria-hidden', open ? 'false' : 'true');
        }
        if (this.zoomDockBtn) {
            this.zoomDockBtn.classList.toggle('active', open);
            this.zoomDockBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
        }
    }

    private setFooterInfoOpen(open: boolean): void {
        this.overlayPanelState.setFooterInfoOpen(open);

        if (this.footerInfoPanel) {
            this.footerInfoPanel.classList.toggle('open', this.overlayState.footerInfoOpen);
            this.footerInfoPanel.setAttribute('aria-hidden', this.overlayState.footerInfoOpen ? 'false' : 'true');
        }
        if (this.imageInfoEl) {
            this.imageInfoEl.classList.toggle('active', this.overlayState.footerInfoOpen);
            this.imageInfoEl.setAttribute('aria-expanded', this.overlayState.footerInfoOpen ? 'true' : 'false');
        }
        if (this.overlayState.footerInfoOpen) {
            this.refreshFooterInfoDetails();
        }
    }

    private toggleFooterInfoPanel(forceOpen: boolean | null = null): void {
        const next = this.overlayPanelState.toggleFooterInfoOpen(forceOpen);
        this.setFooterInfoOpen(next);
    }

    private refreshFooterInfoDetails(): void {
        if (!this.footerInfoGrid) return;
        const volume = this.volume;
        if (!volume) {
            if (this.voxelSizeForm) this.voxelSizeForm.hidden = true;
            this.footerInfoGrid.innerHTML = '<span class="footer-info-label">Status</span><span class="footer-info-value">No volume loaded</span>';
            return;
        }

        const info = volume.getInfo();
        const [nx, ny, nz] = info.dimensions;
        const [sx, sy, sz] = info.spacing;
        const mode = this.uiState.state.appMode;
        const modeLabel = mode === AppMode.Segmentation
            ? 'Segmentation'
            : mode === AppMode.Measuring
                ? 'Measuring'
                : 'Viewing';
        const streamingLabel = volume.isStreaming ? 'Yes' : 'No';
        const memoryLabel = `${info.memorySizeMB} MB`;
        const bytesLabel = formatBytes(estimateVolumeBytes(info.dimensions, info.dataType));
        const voxelCount = nx * ny * nz;
        const { spacingUnknown } = volume.metadata;
        const spacingLabel = spacingUnknown
            ? 'Unknown (measuring in voxels)'
            : `${[sx, sy, sz].map(v => formatNumeric(v, v < 0.1 ? 5 : 3)).join(' x ')} mm`;
        // Offered only when the file had no voxel size; stays, so a typo can be corrected.
        if (this.voxelSizeForm) this.voxelSizeForm.hidden = spacingUnknown === undefined;

        this.footerInfoGrid.innerHTML = `
            <span class="footer-info-label">Dimensions</span><span class="footer-info-value">${nx} x ${ny} x ${nz}</span>
            <span class="footer-info-label">Voxel Count</span><span class="footer-info-value">${formatNumeric(voxelCount, 0)}</span>
            <span class="footer-info-label">Spacing</span><span class="footer-info-value">${spacingLabel}</span>
            <span class="footer-info-label">Type</span><span class="footer-info-value">${info.dataType}</span>
            <span class="footer-info-label">Memory</span><span class="footer-info-value">${memoryLabel} (${bytesLabel})</span>
            <span class="footer-info-label">Intensity</span><span class="footer-info-value">${formatNumeric(volume.min, 2)} to ${formatNumeric(volume.max, 2)}</span>
            <span class="footer-info-label">Streaming</span><span class="footer-info-value">${streamingLabel}</span>
            <span class="footer-info-label">Mode</span><span class="footer-info-value">${modeLabel}</span>
        `;
    }


    private positionAboutPopover(): void {
        if (!this.aboutPopover || !this.toolDock) return;

        const containerRect = this.dropZoneEl.getBoundingClientRect();
        const dockRect = this.toolDock.getBoundingClientRect();
        const panelWidth = this.aboutPopover.offsetWidth || 320;
        const panelHeight = this.aboutPopover.offsetHeight || 164;
        const gap = 10;

        let left = (dockRect.right - containerRect.left) + gap;
        let top = dockRect.top - containerRect.top;

        const minLeft = 8;
        const maxLeft = Math.max(8, containerRect.width - panelWidth - 8);
        const minTop = 8;
        const maxTop = Math.max(8, containerRect.height - panelHeight - 8);

        if (left > maxLeft) {
            left = (dockRect.left - containerRect.left) - panelWidth - gap;
        }

        const clampedLeft = Math.max(minLeft, Math.min(maxLeft, left));
        const clampedTop = Math.max(minTop, Math.min(maxTop, top));

        this.aboutPopover.style.left = `${Math.round(clampedLeft)}px`;
        this.aboutPopover.style.top = `${Math.round(clampedTop)}px`;
        this.aboutPopover.style.right = 'auto';
    }

    private setHistogramOpen(open: boolean): void {
        this.overlayPanelState.setHistogramOpen(open);

        if (this.histogramOverlay) {
            this.histogramOverlay.classList.toggle('open', this.overlayState.histogramOpen);
            this.histogramOverlay.setAttribute('aria-hidden', this.overlayState.histogramOpen ? 'false' : 'true');
        }
        if (this.histogramToggleBtn) {
            this.histogramToggleBtn.classList.toggle('active', this.overlayState.histogramOpen);
        }

        this.updateHistogramPinUI();

        if (this.overlayState.histogramOpen) {
            this.overlayDock?.clamp('histogram');
            this.histogram.refresh();
        }
    }

    private toggleHistogramOverlay(forceOpen: boolean | null = null): void {
        const next = this.overlayPanelState.toggleHistogramOpen(forceOpen);
        this.setHistogramOpen(next);
    }

    private toggleHistogramPin(): void {
        const wasOpen = this.overlayState.histogramOpen;
        this.overlayPanelState.toggleHistogramPin();
        if (!wasOpen && this.overlayState.histogramOpen) {
            this.setHistogramOpen(true);
        }
        this.updateHistogramPinUI();
    }

    private updateHistogramPinUI(): void {
        if (!this.histogramPinBtn) return;
        this.histogramPinBtn.classList.toggle('active', this.overlayState.histogramPinned);
        this.histogramPinBtn.setAttribute('title', this.overlayState.histogramPinned ? 'Unpin histogram' : 'Pin histogram');
    }

    private closeTransientOverlays(): boolean {
        let closed = false;

        if (this.overlayState.aboutOpen) {
            this.setAboutOpen(false);
            closed = true;
        }
        if (this.overlayState.histogramOpen && !this.overlayState.histogramPinned) {
            this.setHistogramOpen(false);
            closed = true;
        }
        if (this.overlayState.threeDPanelOpen) {
            this.set3DPanelOpen(false);
            closed = true;
        }
        if (this.overlayState.footerInfoOpen) {
            this.setFooterInfoOpen(false);
            closed = true;
        }

        return closed;
    }

    /** Cut the 3D view open at the current slice of an axis, or not at all. */
    private setClip(axis: ViewAxis | null): void {
        this.clipAxis = axis;
        (document.getElementById('clip3DSelect') as HTMLSelectElement).value = axis ?? '';
        this.clippedSlice = null;
        const drawn = axis && this.drawnSlices[axis];
        if (axis && drawn) this.updateClip(axis, drawn);
        else if (this.mipRenderer) this.mipRenderer.clip = null;
    }

    /** Move the cut to the slice on screen, and show that slice on it. */
    private updateClip(axis: ViewAxis, drawn: { volume: ViewerVolume; index: number }): void {
        if (!this.mipRenderer || this.clippedSlice === drawn) return;
        this.clippedSlice = drawn;
        const across = axis === 'yz' ? 0 : axis === 'xz' ? 1 : 2;
        this.mipRenderer.clip = { axis: across, position: (drawn.index + 0.5) / drawn.volume.dimensions[across] };
        this.mipRenderer.setClipSlice(drawn.volume.getRenderSlice(axis, drawn.index));
        this.mipRenderer.render();
    }

    private findMaterialLevels(): void {
        if (!this.mipRenderer || !this.levelsSource) return;
        this.mipRenderer.levels = materialLevels(this.levelsSource);
        this.mipRenderer.surfaceLevel = this.mipRenderer.levels.surface;
        this.levelsSource = null;
    }

    /** Show the current 3D view in its menu and slider: the iso value for Isosurface, brightness for the others. */
    private sync3DControls(): void {
        const mip = this.mipRenderer;
        const viewSelect = document.getElementById('renderModeSelect') as HTMLSelectElement | null;
        const slider = document.getElementById('view3DSlider') as HTMLInputElement | null;
        const label = document.getElementById('view3DSliderLabel');
        const valueText = document.getElementById('view3DSliderValue');
        if (!mip || !viewSelect || !slider || !label || !valueText) return;

        const surface = mip.getRenderMode() === RENDER_MODE.Isosurface;
        if (surface || mip.getRenderMode() === RENDER_MODE.Sum) this.findMaterialLevels();
        viewSelect.value = String(mip.getRenderMode());
        slider.min = String(surface ? this.volume?.min ?? 0 : -3);
        slider.max = String(surface ? this.volume?.max ?? 1 : 3);
        slider.value = String(surface ? mip.surfaceLevel : -Math.log2(mip.gamma));
        label.textContent = surface ? 'Iso value' : 'Brightness';
        valueText.textContent = formatNumeric(Number(Number(slider.value).toPrecision(3)));
        this.update3DStatusChip();
    }

    private update3DStatusChip(): void {
        if (!this.resolutionChipText || !this.volume) return;

        let label = '--';
        let dimsText = '--';
        const select = document.getElementById('resolution3DSelect') as HTMLSelectElement | null;
        if (select) {
            const selected = select.options[select.selectedIndex];
            if (selected) {
                const text = (selected.textContent || '').trim();
                const match = text.match(/^([^(]+)\(([^)]+)\)$/);
                if (match) {
                    label = match[1].trim();
                    dimsText = match[2].trim();
                } else if (text) {
                    label = text;
                }
            }
        }

        if (dimsText === '--' && this.volume) {
            const [nx, ny, nz] = this.volume.dimensions;
            dimsText = `${nx}x${ny}x${nz}`;
        }

        const view = document.querySelector('#renderModeSelect option:checked')?.textContent ?? '3D';
        this.resolutionChipText.textContent = `${view} · ${label} ${dimsText}`;
        if (this.viewport3DChip) {
            const lowOrMid = label.toLowerCase() === 'low' || label.toLowerCase() === 'mid';
            this.viewport3DChip.classList.toggle('alert', lowOrMid);
        }
    }

    // ================================================================
    // Header controls + keyboard
    // ================================================================

    private initControls(): void {
        const openBtn = document.getElementById('openBtn')!;
        const resetBtn = document.getElementById('resetBtn')!;
        const rotateBtn = document.getElementById('rotateBtn');
        const fullscreenBtn = document.getElementById('fullscreenBtn')!;

        this.addManagedEventListener(openBtn, 'click', () => this.filePicker?.open());
        this.addManagedEventListener(resetBtn, 'click', () => this.resetView());
        this.addManagedEventListener(rotateBtn, 'click', () => this.rotateAllViews90());
        this.addManagedEventListener(fullscreenBtn, 'click', () => this.toggleFullscreen());

        this.addManagedEventListener(document, 'keydown', (e) => {
            this.updateActionShortcutOverride(e);
            const tag = (e.target as HTMLElement).tagName;
            if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
            const keyLower = e.key.toLowerCase();
            const accel = e.ctrlKey || e.metaKey;
            if (accel && this.isSegmentationMode() && keyLower === 'z') {
                e.preventDefault();
                if (e.shiftKey) {
                    this.getSegmentationFeature().redoSegmentationEdit();
                } else {
                    this.getSegmentationFeature().undoSegmentationEdit();
                }
                return;
            }
            if (accel && this.isSegmentationMode() && keyLower === 'y') {
                e.preventDefault();
                this.getSegmentationFeature().redoSegmentationEdit();
                return;
            }

            switch (e.key) {
                case 'o':
                    if (!e.ctrlKey && !e.metaKey) { e.preventDefault(); this.filePicker?.open(); }
                    break;
                case 'r':
                    if (!e.ctrlKey && !e.metaKey) { e.preventDefault(); this.resetView(); }
                    break;
                case 'f':
                    if (!e.ctrlKey && !e.metaKey) { e.preventDefault(); this.toggleFullscreen(); }
                    break;
                case 't':
                    if (!e.ctrlKey && !e.metaKey) { e.preventDefault(); this.rotateAllViews90(); }
                    break;
                case 'c':
                    if (!e.ctrlKey && !e.metaKey) { e.preventDefault(); this.toggleCrosshairs(); }
                    break;
                case 'h':
                    if (!e.ctrlKey && !e.metaKey) { e.preventDefault(); this.toggleHistogramOverlay(); }
                    break;
                case 's':
                    if (!e.ctrlKey && !e.metaKey && !this.notesFeature?.isEditorOpen()) {
                        e.preventDefault();
                        this.toggleSegmentationMode();
                    }
                    break;
                case 'n':
                    if (!e.ctrlKey && !e.metaKey && this.volume && !this.notesFeature?.isEditorOpen()) {
                        e.preventDefault();
                        this.toggleNotesMode();
                    }
                    break;
                case 'm':
                    if (!e.ctrlKey && !e.metaKey && this.volume) { e.preventDefault(); this.toggleRulerMode(); }
                    break;
                case 'w':
                    if (!e.ctrlKey && !e.metaKey && this.volume) { e.preventDefault(); this.toggleRoiMode(); }
                    break;
                case '+':
                case '=':
                    e.preventDefault();
                    this.setZoom(this.uiState.state.zoom + 0.2);
                    break;
                case '-':
                    e.preventDefault();
                    this.setZoom(this.uiState.state.zoom - 0.2);
                    break;
                case 'ArrowLeft':
                    if (this.volume) {
                        e.preventDefault();
                        this.navigateSlice(this.activeAxis, -1);
                    }
                    break;
                case 'ArrowRight':
                    if (this.volume) {
                        e.preventDefault();
                        this.navigateSlice(this.activeAxis, 1);
                    }
                    break;
                case 'ArrowUp':
                    if (this.volume) {
                        e.preventDefault();
                        this.navigateSlice(this.activeAxis, -10);
                    }
                    break;
                case 'ArrowDown':
                    if (this.volume) {
                        e.preventDefault();
                        this.navigateSlice(this.activeAxis, 10);
                    }
                    break;
                case 'Home':
                    if (this.volume) {
                        e.preventDefault();
                        this.navigateSliceAbsolute(this.activeAxis, 0);
                    }
                    break;
                case 'End':
                    if (this.volume) {
                        e.preventDefault();
                        this.navigateSliceAbsolute(this.activeAxis, this.maxSlice(this.activeAxis));
                    }
                    break;
                case 'Escape':
                    {
                        let handled = false;
                        if (this.closeTransientOverlays()) {
                            handled = true;
                        }
                        if (this.isMeasuringMode()) {
                            this.setRoiMode(false);
                            handled = true;
                        } else if (this.isSegmentationMode()) {
                            this.setAppMode(AppMode.Viewing);
                            handled = true;
                        } else if (this.isNotesMode() && !this.notesFeature?.isEditorOpen()) {
                            this.setAppMode(AppMode.Viewing);
                            handled = true;
                        } else if (this.maximizedView) {
                            this.toggleMaximize(this.maximizedView);
                            handled = true;
                        }
                        if (handled) {
                            e.preventDefault();
                        }
                    }
                    break;
            }
        });
        this.addManagedEventListener(document, 'keyup', (e) => {
            this.updateActionShortcutOverride(e);
        });
        this.addManagedEventListener(window, 'blur', () => {
            this.updateActionShortcutOverride();
        });
        this.addManagedEventListener(document, 'visibilitychange', () => {
            if (document.visibilityState !== 'visible') {
                this.updateActionShortcutOverride();
            }
        });
    }

    private navigateSlice(axis: ViewAxis, delta: number): void {
        this.axisActiveUnlocked[axis] = true;
        this.axisPrefetchUnlocked[axis] = true;
        const current = this.uiState.state.slices[axis];
        const next = Math.max(0, Math.min(this.maxSlice(axis), current + delta));
        if (next !== current) {
            this.uiState.setSlice(axis, next);
            this.updateCrosshairSliceAxis(axis, next);
            this.renderSlice(axis);
            this.updateSliceIndicators();
            this.updatePixelInfo();
        }
    }

    private navigateSliceAbsolute(axis: ViewAxis, index: number): void {
        this.axisActiveUnlocked[axis] = true;
        this.axisPrefetchUnlocked[axis] = true;
        const clamped = Math.max(0, Math.min(this.maxSlice(axis), index));
        this.uiState.setSlice(axis, clamped);
        this.updateCrosshairSliceAxis(axis, clamped);
        this.renderSlice(axis);
        this.updateSliceIndicators();
        this.updatePixelInfo();
    }

    // ================================================================
    // Reset
    // ================================================================

    private resetView(): void {
        if (this.volume) {
            const [nx, ny, nz] = this.volume.dimensions;

            // Reset zoom/pan
            this.uiState.update({
                zoom: 1.0,
                panX: 0,
                panY: 0,
                slices: {
                    xy: Math.floor(nz / 2),
                    xz: Math.floor(ny / 2),
                    yz: Math.floor(nx / 2),
                },
            });

            // Reset pan on renderers
            for (const axis of AXES) {
                const r = this.sliceRenderers[axis];
                if (r) {
                    r.panX = 0;
                    r.panY = 0;
                    r.zoom = 1.0;
                    r.setRotationQuarter(0);
                }
            }
            this.viewRotationQuarter = 0;

            // Reset crosshair
            this.crosshairPos = {
                x: Math.floor(nx / 2),
                y: Math.floor(ny / 2),
                z: Math.floor(nz / 2),
            };

            // Reset window
            this.histogram.resetForVolume(this.volume);

            // Reset 3D
            if (this.mipRenderer) {
                this.mipRenderer.resetCamera();
                this.mipRenderer.gamma = 1.0;
                this.setClip(null);
                this.mipRenderer.setRenderMode(RENDER_MODE.MIP);
                this.levelsSource = this.volume.getMIPVolume();
                this.sync3DControls();
            }

            // Reset histogram
            this.histogram.draw();
            this.histogram.updateHandlePositions();
            this.histogram.updateLabels();

            // Un-maximize
            if (this.maximizedView) {
                this.toggleMaximize(this.maximizedView);
            }

            this.updateCrosshairs();
            this.updateSliceIndicators();
            this.updatePixelInfo();
            this.renderAll();
        } else {
            this.uiState.update({
                zoom: 1.0,
                panX: 0,
                panY: 0,
                slices: { xy: 0, xz: 0, yz: 0 },
            });
        }
        this.zoomLevelEl.textContent = '100%';
    }

    private toggleFullscreen(): void {
        if (!document.fullscreenElement) {
            document.documentElement.requestFullscreen();
        } else {
            document.exitFullscreen();
        }
    }

    private rotateAllViews90(): void {
        this.viewRotationQuarter = (this.viewRotationQuarter + 1) % 4;

        for (const axis of AXES) {
            this.sliceRenderers[axis]?.setRotationQuarter(this.viewRotationQuarter);
        }

        if (this.mipRenderer) {
            this.mipRenderer.roll += 90 * DEG;
        }

        this.renderAll();
    }

    // ================================================================
    // Resize
    // ================================================================

    private initResizeObservers(): void {
        const containers = document.querySelectorAll('.viewport-container');
        const observer = new ResizeObserver((entries) => {
            for (const entry of entries) {
                const canvas = entry.target.querySelector('canvas');
                if (canvas) {
                    const { width, height } = entry.contentRect;
                    if (canvas === this.canvas3D) {
                        // 3D canvas: use DPR up to 2x, max 2048px, square aspect
                        const dpr = Math.min(window.devicePixelRatio || 1, 2);
                        const size = Math.min(width, height);
                        const targetSize = Math.max(1, Math.min(Math.floor(size * dpr), 2048));
                        this.mipRenderer?.resize(targetSize);
                    } else {
                        const dpr = window.devicePixelRatio || 1;
                        canvas.width = Math.max(1, Math.floor(width * dpr));
                        canvas.height = Math.max(1, Math.floor(height * dpr));
                    }
                }
            }
            this.renderAll();
            this.notesFeature?.drawMarkers3D();
        });

        for (const container of containers) {
            observer.observe(container);
        }

    }
}
