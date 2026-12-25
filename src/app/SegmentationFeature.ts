import { hexToRgb01, type ROIEntry } from '../segmentation/ROIModel.js';
import type { BinaryMaskRLEJson } from '../segmentation/MaskPersistence.js';
import type { SegmentationStore, SegmentationTilesSnapshot } from '../segmentation/SegmentationStore.js';
import type { MaskVolume } from '../segmentation/MaskTypes.js';
import { SegmentationWorkerClient } from '../segmentation/SegmentationWorkerClient.js';
import type { SegmentationOp } from '../segmentation/OpsQueue.js';
import { createApplySliceSelectionOp } from '../segmentation/ops/ApplySliceSelectionOp.js';
import { SliceRenderer } from '../gpu/SliceRenderer.js';
import type { MaskTypedArray, SegmentationSettings, ViewAxis } from '../types.js';
import type { VolumeData } from '../data/VolumeData.js';
import type { StreamingVolumeData } from '../data/StreamingVolumeData.js';
import type { NetworkVolumeData } from '../data/NetworkVolumeData.js';
import {
    applyThresholdPreviewToMaskSlice as applyThresholdPreviewToMaskSliceController,
    applyThresholdToMask as applyThresholdToMaskController,
    computeThresholdPreviewIndices as computeThresholdPreviewIndicesController,
    getEffectiveBrushPaintValue as getEffectiveBrushPaintValueController,
    paintBrushAtClient as paintBrushAtClientController,
    refreshThresholdPreviewButtons as refreshThresholdPreviewButtonsController,
    runRegionGrowToolAtClient as runRegionGrowToolAtClientController,
    shouldUseBrushTool as shouldUseBrushToolController,
    shouldUseRegionGrowTool as shouldUseRegionGrowToolController,
} from './SegmentationEditController.js';
import {
    addRoiEntry as addRoiEntryController,
    applySegmentationStatePatch as applySegmentationStatePatchController,
    ensureActiveRoiExists as ensureActiveRoiExistsController,
    setActiveRoi as setActiveRoiController,
} from './SegmentationStateController.js';

const ACTIVE_ROI_STATS_DEBOUNCE_MS = 220;
const ACTIVE_ROI_STATS_CHUNK_TARGET_VOXELS = 1_200_000;
const AXES: ViewAxis[] = ['xy', 'xz', 'yz'];
const THRESHOLD_BULK_NO_UNDO_SLICE_LIMIT = 96;
const THRESHOLD_POOL_MIN_WORKERS = 2;
const THRESHOLD_POOL_MAX_WORKERS = 4;

interface SliceHit {
    renderer: SliceRenderer;
    sliceIndex: number;
    sliceX: number;
    sliceY: number;
}

interface RoiMaskPayload {
    format: 'viewer-roi-mask-v1';
    name: string;
    colorHex?: string;
    classId: number;
    dimensions: [number, number, number];
    spacing: [number, number, number];
    voxelCount: number;
    mask: BinaryMaskRLEJson;
}

interface SegmentationRoiMeta {
    id: string;
    classId: number;
    name: string;
    colorHex: string;
    visible: boolean;
    locked: boolean;
}

interface SegmentationPackagePayload {
    format: 'viewer-segmentation-package-v1';
    dimensions: [number, number, number];
    spacing: [number, number, number];
    classDataType: 'uint8' | 'uint16';
    chunkSize: number;
    tiles: SegmentationTilesSnapshot['tiles'];
    rois: SegmentationRoiMeta[];
}

interface ActiveRoiStatsAccumulator {
    roiId: string;
    classId: number;
    voxels: number;
    sampleCount: number;
    sum: number;
    sumSq: number;
}

export interface SegmentationFeatureHost {
    getSegmentationState: () => SegmentationSettings;
    getVolume: () => VolumeData | StreamingVolumeData | NetworkVolumeData | null;
    getMaskVolume: () => MaskVolume | null;
    getRoiEntries: () => ROIEntry[];
    getActiveRoi: () => ROIEntry | null;
    getSegRoiList: () => HTMLElement | null;
    getSegmentationPinBtn: () => HTMLElement | null;
    getSliceRenderer: (axis: ViewAxis) => SliceRenderer | null;
    getSliceCanvas: (axis: ViewAxis) => HTMLCanvasElement | null;
    getSliceIndex: (axis: ViewAxis) => number;
    getViewportContainer: (axis: ViewAxis) => HTMLElement | null;
    getDisplayWindowRange: () => { min: number; max: number };
    getFileName: () => string;
    getDisplayFileName: () => string;
    findRoiById: (id: string | null) => ROIEntry | null;
    removeRoiById: (id: string) => void;
    addRoiWithClassId: (
        classId: number,
        options?: {
            id?: string;
            name?: string;
            colorHex?: string;
            visible?: boolean;
            locked?: boolean;
        },
    ) => ROIEntry | null;
    addRoiToRegistry: (maxClassId: number) => ROIEntry | null;
    findRoiByClassId: (classId: number) => ROIEntry | null;
    resetRoiRegistry: () => void;
    getSegmentationStore: () => SegmentationStore;
    getSegmentationWorker: () => SegmentationWorkerClient;
    ensureMaskVolumeForCurrentVolume: () => void;
    resetMaskSliceCaches: () => void;
    rgb01ToHex: (color: [number, number, number]) => string;
    commitSegmentationState: (next: SegmentationSettings) => void;
    applySegmentationNumericInputConfig: (
        seg: SegmentationSettings,
        thresholdMinInput: HTMLInputElement | null,
        thresholdMaxInput: HTMLInputElement | null,
        toleranceInput: HTMLInputElement | null,
    ) => void;
    syncThresholdRangeUI: (seg: SegmentationSettings) => void;
    updateSegmentationToolRows: (activeTool: SegmentationSettings['activeTool']) => void;
    updateSegmentationToolButtons: (activeTool: SegmentationSettings['activeTool']) => void;
    updateSegmentationPanelVisibility: () => void;
    updateInteractionCursor: () => void;
    refreshSegmentationActionButtons: () => void;
    scheduleSliceRender: () => void;
    scheduleAxisRender: (axis: ViewAxis) => void;
    updatePixelInfo: () => void;
    mark3DPaletteDirty: () => void;
    mark3DMaskDirty: () => void;
    schedule3DMaskSync: (options?: { immediate?: boolean; render?: boolean }) => void;
    isSegmentationDragging: () => boolean;
    getActivePaintStrokeId: () => number | null;
    isSegmentationMode: () => boolean;
    maxSlice: (axis: ViewAxis) => number;
    formatNumeric: (value: number, digits?: number) => string;
}

export class SegmentationFeature {
    private statsRefreshTimer: number | null = null;
    private statsRefreshQueued = false;
    private lastStatsRefreshAt = 0;
    private activeRoiStats: ActiveRoiStatsAccumulator | null = null;
    private activeRoiStatsDirty = true;
    private activeRoiStatsRebuilding = false;
    private activeRoiStatsRebuildToken = 0;
    private activeRoiStatsRebuildTimer: number | null = null;
    private thresholdPreviewIndices: Record<ViewAxis, Uint32Array | null> = { xy: null, xz: null, yz: null };
    private thresholdPreviewBuffers: Record<ViewAxis, MaskTypedArray | null> = { xy: null, xz: null, yz: null };
    private thresholdPreviewSliceIndices: Record<ViewAxis, number> = { xy: -1, xz: -1, yz: -1 };
    private segmentationWorkerBusy = false;
    private thresholdWorkerPool: SegmentationWorkerClient[] | null = null;
    private toolProgressToken = 0;
    private toolProgressHideTimer: number | null = null;

    constructor(private readonly host: SegmentationFeatureHost) {}

    dispose(): void {
        this.clearToolProgressHideTimer();
        if (this.statsRefreshTimer != null) {
            clearTimeout(this.statsRefreshTimer);
            this.statsRefreshTimer = null;
        }
        if (this.activeRoiStatsRebuildTimer != null) {
            clearTimeout(this.activeRoiStatsRebuildTimer);
            this.activeRoiStatsRebuildTimer = null;
        }
        this.disposeThresholdWorkerPool();
        this.renderToolProgressHidden();
    }

    setActiveRoiStatsDirty(dirty: boolean): void {
        this.activeRoiStatsDirty = dirty;
    }

    resetRoiEntries(): void {
        if (this.statsRefreshTimer != null) {
            clearTimeout(this.statsRefreshTimer);
            this.statsRefreshTimer = null;
        }
        this.statsRefreshQueued = false;
        this.lastStatsRefreshAt = 0;
        this.invalidateActiveRoiStats();
        this.host.resetRoiRegistry();
        const segRoiList = this.host.getSegRoiList();
        if (segRoiList) segRoiList.innerHTML = '';
        this.updateActiveRoiStatsDisplay(null);
        this.host.mark3DPaletteDirty();
        this.host.schedule3DMaskSync({ render: false });
    }

    addRoiEntry(makeActive = true): ROIEntry | null {
        return addRoiEntryController({
            makeActive,
            addRoiToRegistry: (maxClassId) => this.host.addRoiToRegistry(maxClassId),
            setActiveRoi: (roiId) => this.setActiveRoi(roiId),
            refreshSegmentationOverlayUI: () => this.refreshSegmentationOverlayUI(),
            mark3DPaletteDirty: () => this.host.mark3DPaletteDirty(),
            schedule3DMaskSync: (options) => this.host.schedule3DMaskSync(options),
        });
    }

    ensureActiveRoiExists(): void {
        ensureActiveRoiExistsController({
            roiEntries: this.host.getRoiEntries(),
            getActiveRoi: () => this.getActiveRoi(),
            addRoiEntry: (makeActive) => this.addRoiEntry(makeActive),
            setActiveRoi: (roiId) => this.setActiveRoi(roiId),
        });
    }

    setActiveRoi(roiId: string): void {
        setActiveRoiController({
            roiId,
            findRoiById: (id) => this.host.findRoiById(id),
            invalidateActiveRoiStats: () => this.invalidateActiveRoiStats(),
            setSegmentationState: (patch) => this.setSegmentationState(patch),
            scheduleActiveRoiStatsRefresh: (options) => this.scheduleActiveRoiStatsRefresh(options),
            colorHexToRgb01: (hex) => hexToRgb01(hex),
        });
    }

    setSegmentationState(patch: Partial<SegmentationSettings>): void {
        const volume = this.host.getVolume();
        const volumeRange = volume ? { min: volume.min, max: volume.max } : null;
        applySegmentationStatePatchController({
            prev: this.host.getSegmentationState(),
            patch,
            volumeRange,
            segmentationDragging: this.host.isSegmentationDragging(),
            findRoiById: (id) => this.host.findRoiById(id),
            findRoiByClassId: (classId) => this.host.findRoiByClassId(classId),
            rgb01ToHex: (color) => this.host.rgb01ToHex(color),
            resetThresholdPreviewCaches: () => this.resetThresholdPreviewCaches(),
            scheduleSliceRender: () => this.host.scheduleSliceRender(),
            commitSegmentationState: (next) => this.host.commitSegmentationState(next),
            updateToolRows: (activeTool) => this.host.updateSegmentationToolRows(activeTool),
            updateToolButtons: (activeTool) => this.host.updateSegmentationToolButtons(activeTool),
            refreshActionButtons: () => this.host.refreshSegmentationActionButtons(),
            refreshThresholdPreviewButtons: () => this.refreshThresholdPreviewButtons(),
            updateSegmentationPanelVisibility: () => this.host.updateSegmentationPanelVisibility(),
            updateInteractionCursor: () => this.host.updateInteractionCursor(),
            mark3DPaletteDirty: () => this.host.mark3DPaletteDirty(),
            schedule3DMaskSync: (options) => this.host.schedule3DMaskSync(options),
            refreshSegmentationOverlayUI: () => this.refreshSegmentationOverlayUI(),
        });
    }

    invalidateActiveRoiStats(): void {
        this.cancelActiveRoiStatsRebuild();
        this.activeRoiStats = null;
        this.activeRoiStatsDirty = true;
    }

    applyVoxelChangeToActiveRoiStats(
        x: number,
        y: number,
        z: number,
        previousClassId: number,
        nextClassId: number,
    ): void {
        if (previousClassId === nextClassId) return;
        const volume = this.host.getVolume();
        if (!volume || this.activeRoiStatsDirty || !this.activeRoiStats) return;
        const active = this.getActiveRoi();
        if (!active) {
            this.invalidateActiveRoiStats();
            return;
        }
        if (this.activeRoiStats.roiId !== active.id || this.activeRoiStats.classId !== active.classId) {
            this.invalidateActiveRoiStats();
            return;
        }
        if (previousClassId !== active.classId && nextClassId !== active.classId) return;

        const value = volume.getValue(x, y, z);
        if (previousClassId === active.classId) {
            this.activeRoiStats.voxels = Math.max(0, this.activeRoiStats.voxels - 1);
            if (value != null) {
                this.activeRoiStats.sampleCount = Math.max(0, this.activeRoiStats.sampleCount - 1);
                this.activeRoiStats.sum -= value;
                this.activeRoiStats.sumSq -= value * value;
            }
        }
        if (nextClassId === active.classId) {
            this.activeRoiStats.voxels += 1;
            if (value != null) {
                this.activeRoiStats.sampleCount += 1;
                this.activeRoiStats.sum += value;
                this.activeRoiStats.sumSq += value * value;
            }
        }
    }

    scheduleActiveRoiStatsRefresh(options: { force?: boolean } = {}): void {
        const force = options.force === true;

        if (this.host.isSegmentationDragging() && !force) {
            this.statsRefreshQueued = true;
            return;
        }
        this.statsRefreshQueued = false;

        if (this.statsRefreshTimer != null) {
            if (!force) {
                return;
            }
            clearTimeout(this.statsRefreshTimer);
            this.statsRefreshTimer = null;
        }

        const elapsed = performance.now() - this.lastStatsRefreshAt;
        const delay = force ? 0 : Math.max(0, ACTIVE_ROI_STATS_DEBOUNCE_MS - elapsed);
        this.statsRefreshTimer = window.setTimeout(() => {
            this.statsRefreshTimer = null;
            this.lastStatsRefreshAt = performance.now();
            this.refreshActiveRoiStatsNow();
            if (this.statsRefreshQueued && !this.host.isSegmentationDragging()) {
                this.scheduleActiveRoiStatsRefresh();
            }
        }, delay);
    }

    refreshSegmentationOverlayUI(): void {
        const seg = this.host.getSegmentationState();
        const segVisibleToggle = document.getElementById('segVisibleToggle') as HTMLInputElement | null;
        const showOnlyActiveToggle = document.getElementById('segShowOnlyActiveToggle') as HTMLInputElement | null;
        const opacitySlider = document.getElementById('segOpacitySlider') as HTMLInputElement | null;
        const opacityValue = document.getElementById('segOpacityValue');
        const segBrushSize = document.getElementById('segBrushSize') as HTMLInputElement | null;
        const segBrushSizeValue = document.getElementById('segBrushSizeValue');
        const segThresholdMin = document.getElementById('segThresholdMin') as HTMLInputElement | null;
        const segThresholdMax = document.getElementById('segThresholdMax') as HTMLInputElement | null;
        const segThresholdRangeMin = document.getElementById('segThresholdRangeMin') as HTMLInputElement | null;
        const segThresholdRangeMax = document.getElementById('segThresholdRangeMax') as HTMLInputElement | null;
        const segGrowTolerance = document.getElementById('segGrowTolerance') as HTMLInputElement | null;
        const segSliceRadius = document.getElementById('segSliceRadius') as HTMLInputElement | null;
        const exportBtn = document.getElementById('segExportRoiBtn') as HTMLButtonElement | null;
        const importBtn = document.getElementById('segImportRoiBtn') as HTMLButtonElement | null;
        const exportSegBtn = document.getElementById('segExportSegBtn') as HTMLButtonElement | null;
        const importSegBtn = document.getElementById('segImportSegBtn') as HTMLButtonElement | null;
        const activeNameEl = document.getElementById('segActiveName');
        const activeClassEl = document.getElementById('segActiveClass');
        const activeEmptyEl = document.getElementById('segActiveEmpty');
        const active = this.getActiveRoi();
        const volume = this.host.getVolume();
        const maskVolume = this.host.getMaskVolume();

        if (segVisibleToggle) segVisibleToggle.checked = seg.visible;
        if (showOnlyActiveToggle) showOnlyActiveToggle.checked = seg.showOnlyActive;
        if (opacitySlider) opacitySlider.value = seg.overlayOpacity.toFixed(2);
        if (opacityValue) opacityValue.textContent = seg.overlayOpacity.toFixed(2);
        if (segBrushSize) segBrushSize.value = String(seg.brushRadius);
        if (segBrushSizeValue) segBrushSizeValue.textContent = String(seg.brushRadius);
        this.host.applySegmentationNumericInputConfig(seg, segThresholdMin, segThresholdMax, segGrowTolerance);
        this.host.syncThresholdRangeUI(seg);
        if (segSliceRadius) segSliceRadius.value = String(seg.regionGrowSliceRadius);
        const autoThresholdDisabled = !volume;
        if (segThresholdRangeMin) segThresholdRangeMin.disabled = autoThresholdDisabled;
        if (segThresholdRangeMax) segThresholdRangeMax.disabled = autoThresholdDisabled;
        const pinBtn = this.host.getSegmentationPinBtn();
        if (pinBtn) {
            pinBtn.classList.toggle('active', seg.isPinned);
        }
        this.host.updateSegmentationToolRows(seg.activeTool);
        this.host.updateSegmentationToolButtons(seg.activeTool);
        this.host.refreshSegmentationActionButtons();
        this.refreshThresholdPreviewButtons();
        if (exportBtn) exportBtn.disabled = !active;
        if (importBtn) importBtn.disabled = !volume;
        if (exportSegBtn) exportSegBtn.disabled = !volume || !maskVolume;
        if (importSegBtn) importSegBtn.disabled = !volume;

        if (activeNameEl) activeNameEl.textContent = active ? active.name : 'No ROI selected';
        if (activeClassEl) activeClassEl.textContent = active ? `Class ${active.classId}` : 'Class -';
        if (activeEmptyEl) {
            activeEmptyEl.textContent = active
                ? 'No segmentation data yet.'
                : 'Select an ROI to inspect stats.';
        }
        if (!active) {
            this.updateActiveRoiStatsDisplay(null);
        }

        this.renderRoiList();
    }

    renderRoiList(): void {
        const segRoiList = this.host.getSegRoiList();
        if (!segRoiList) return;
        segRoiList.innerHTML = '';
        const activeId = this.host.getSegmentationState().activeROIId;
        const roiEntries = this.host.getRoiEntries();

        if (roiEntries.length === 0) {
            const empty = document.createElement('div');
            empty.className = 'seg-roi-empty';
            empty.textContent = 'No ROIs yet';
            segRoiList.appendChild(empty);
            return;
        }

        for (const roi of roiEntries) {
            const row = document.createElement('div');
            row.className = 'seg-roi-row';
            if (roi.id === activeId) row.classList.add('active');
            row.title = `Class ${roi.classId}`;
            row.addEventListener('click', () => this.setActiveRoi(roi.id));

            const colorInput = document.createElement('input');
            colorInput.type = 'color';
            colorInput.className = 'seg-roi-color';
            colorInput.value = roi.colorHex;
            colorInput.addEventListener('click', (e) => e.stopPropagation());
            colorInput.addEventListener('input', () => {
                roi.colorHex = colorInput.value;
                if (this.host.getSegmentationState().activeROIId === roi.id) {
                    this.setSegmentationState({ color: hexToRgb01(roi.colorHex) });
                } else {
                    this.refreshSegmentationOverlayUI();
                }
                this.host.scheduleSliceRender();
                this.host.mark3DPaletteDirty();
                this.host.schedule3DMaskSync({ render: true });
            });

            const nameLabel = document.createElement('span');
            nameLabel.className = 'seg-roi-name';
            nameLabel.textContent = roi.name;
            nameLabel.title = 'Click to rename ROI';

            const nameWrap = document.createElement('div');
            nameWrap.className = 'seg-roi-name-wrap';

            const nameInput = document.createElement('input');
            nameInput.type = 'text';
            nameInput.className = 'seg-roi-name-input';
            nameInput.value = roi.name;
            nameInput.hidden = true;
            let nameClickTimer: number | null = null;

            let editingName = false;
            const beginInlineRename = (): void => {
                if (editingName) return;
                editingName = true;
                nameInput.value = roi.name;
                nameLabel.hidden = true;
                nameInput.hidden = false;
                nameInput.focus();
                nameInput.select();
            };

            const finishInlineRename = (commit: boolean): void => {
                if (!editingName) return;
                editingName = false;
                if (commit) {
                    const trimmed = nameInput.value.trim();
                    roi.name = trimmed || `ROI ${roi.classId}`;
                }
                nameInput.value = roi.name;
                nameLabel.textContent = roi.name;
                nameInput.hidden = true;
                nameLabel.hidden = false;
                if (this.host.getSegmentationState().activeROIId === roi.id) {
                    const activeNameEl = document.getElementById('segActiveName');
                    if (activeNameEl) activeNameEl.textContent = roi.name;
                }
            };

            nameLabel.addEventListener('click', (e) => {
                e.stopPropagation();
                if (editingName) return;
                if (nameClickTimer != null) {
                    clearTimeout(nameClickTimer);
                }
                nameClickTimer = window.setTimeout(() => {
                    nameClickTimer = null;
                    if (this.host.getSegmentationState().activeROIId !== roi.id) {
                        this.setActiveRoi(roi.id);
                    }
                }, 220);
            });
            nameLabel.addEventListener('dblclick', (e) => {
                e.stopPropagation();
                if (nameClickTimer != null) {
                    clearTimeout(nameClickTimer);
                    nameClickTimer = null;
                }
                beginInlineRename();
            });
            nameInput.addEventListener('click', (e) => e.stopPropagation());
            nameInput.addEventListener('mousedown', (e) => e.stopPropagation());
            nameInput.addEventListener('keydown', (e) => {
                e.stopPropagation();
                if (e.key === 'Enter') {
                    e.preventDefault();
                    finishInlineRename(true);
                    return;
                }
                if (e.key === 'Escape') {
                    e.preventDefault();
                    finishInlineRename(false);
                }
            });
            nameInput.addEventListener('blur', () => finishInlineRename(true));
            nameWrap.append(nameLabel, nameInput);

            const visibilityBtn = document.createElement('button');
            visibilityBtn.type = 'button';
            visibilityBtn.className = `seg-roi-visibility${roi.visible ? '' : ' off'}`;
            visibilityBtn.title = roi.visible ? 'Hide ROI' : 'Show ROI';
            visibilityBtn.setAttribute('aria-label', roi.visible ? 'Hide ROI' : 'Show ROI');
            visibilityBtn.innerHTML = this.getRoiVisibilityIconSvg(roi.visible);
            visibilityBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                roi.visible = !roi.visible;
                this.refreshSegmentationOverlayUI();
                this.host.scheduleSliceRender();
                this.host.mark3DPaletteDirty();
                this.host.schedule3DMaskSync({ render: true });
            });

            const actionCell = document.createElement('div');
            actionCell.className = 'seg-roi-action-cell';

            const actionStrip = document.createElement('div');
            actionStrip.className = 'seg-roi-inline-actions';
            actionStrip.hidden = true;
            actionStrip.addEventListener('click', (e) => e.stopPropagation());

            const duplicateBtn = document.createElement('button');
            duplicateBtn.type = 'button';
            duplicateBtn.className = 'seg-roi-inline-btn';
            duplicateBtn.title = 'Duplicate ROI';
            duplicateBtn.setAttribute('aria-label', 'Duplicate ROI');
            duplicateBtn.innerHTML = this.getRoiDuplicateIconSvg();
            duplicateBtn.addEventListener('click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.duplicateRoiById(roi.id);
                setActionsOpen(false);
            });

            const deleteBtn = document.createElement('button');
            deleteBtn.type = 'button';
            deleteBtn.className = 'seg-roi-inline-btn danger';
            deleteBtn.title = 'Delete ROI';
            deleteBtn.setAttribute('aria-label', 'Delete ROI');
            deleteBtn.innerHTML = this.getRoiDeleteIconSvg();
            deleteBtn.addEventListener('click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                this.deleteRoiById(roi.id);
                setActionsOpen(false);
            });

            actionStrip.append(duplicateBtn, deleteBtn);

            const menuToggle = document.createElement('button');
            menuToggle.type = 'button';
            menuToggle.className = 'seg-roi-menu-toggle';
            menuToggle.textContent = '...';
            menuToggle.title = 'Row actions';
            menuToggle.setAttribute('aria-label', 'ROI actions');
            menuToggle.setAttribute('aria-expanded', 'false');
            menuToggle.addEventListener('click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                setActionsOpen(actionStrip.hidden);
            });

            const setActionsOpen = (open: boolean): void => {
                actionStrip.hidden = !open;
                visibilityBtn.hidden = open;
                menuToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
            };

            actionCell.append(visibilityBtn, actionStrip);
            row.append(colorInput, nameWrap, actionCell, menuToggle);
            segRoiList.appendChild(row);
        }
    }

    deleteRoiById(roiId: string): void {
        const roi = this.host.findRoiById(roiId);
        if (!roi) return;
        if (!window.confirm(`Delete "${roi.name}"?`)) return;

        this.invalidateActiveRoiStats();
        const wasActive = this.host.getSegmentationState().activeROIId === roi.id;
        let changed = 0;
        if (this.host.getMaskVolume()) {
            changed = this.host.getSegmentationStore().remapClass(roi.classId, 0);
            this.host.getSegmentationStore().clearOps();
        }

        this.host.removeRoiById(roi.id);
        const roiEntries = this.host.getRoiEntries();
        if (wasActive) {
            const nextActive = roiEntries[0] ?? null;
            if (nextActive) {
                this.setActiveRoi(nextActive.id);
            } else {
                this.setSegmentationState({
                    activeROIId: null,
                    activeClassId: 1,
                });
                this.updateActiveRoiStatsDisplay(null);
            }
        } else {
            this.refreshSegmentationOverlayUI();
            this.scheduleActiveRoiStatsRefresh({ force: true });
        }

        this.host.scheduleSliceRender();
        this.host.updatePixelInfo();
        this.host.mark3DPaletteDirty();
        if (changed > 0) {
            this.host.mark3DMaskDirty();
        }
        this.host.schedule3DMaskSync({ immediate: true, render: true });
    }

    duplicateRoiById(sourceRoiId: string): void {
        const source = this.host.findRoiById(sourceRoiId);
        if (!source) return;
        const duplicate = this.addRoiEntry(false);
        if (!duplicate) return;

        duplicate.name = `${source.name} Copy`;
        duplicate.colorHex = source.colorHex;

        let changed = 0;
        if (this.host.getMaskVolume()) {
            const bits = this.host.getSegmentationStore().buildClassMaskBits(source.classId);
            if (bits) {
                changed = this.host.getSegmentationStore().importClassFromBuffer(duplicate.classId, bits);
                this.host.getSegmentationStore().clearOps();
            }
        }

        this.invalidateActiveRoiStats();
        this.setActiveRoi(duplicate.id);
        this.refreshSegmentationOverlayUI();
        this.host.scheduleSliceRender();
        this.scheduleActiveRoiStatsRefresh({ force: true });
        this.host.mark3DPaletteDirty();
        if (changed > 0) {
            this.host.mark3DMaskDirty();
        }
        this.host.schedule3DMaskSync({ immediate: true, render: true });
    }

    async exportActiveRoi(): Promise<void> {
        const active = this.host.getActiveRoi();
        if (!active) return;
        await this.exportRoiById(active.id);
    }

    async importRoiFromFile(file: File): Promise<void> {
        if (!this.host.getVolume()) {
            window.alert('Load a volume before importing ROI masks.');
            return;
        }
        this.host.ensureMaskVolumeForCurrentVolume();
        if (!this.host.getMaskVolume()) return;

        let parsed: unknown;
        try {
            parsed = JSON.parse(await file.text());
        } catch (error) {
            console.error('Failed parsing ROI JSON:', error);
            window.alert('Selected file is not valid JSON.');
            return;
        }
        if (!this.isRoiMaskPayload(parsed)) {
            window.alert('Unsupported ROI file format.');
            return;
        }
        const payload = parsed;
        const mask = this.host.getMaskVolume();
        if (!mask) return;
        const [nx, ny, nz] = mask.dimensions;
        const [px, py, pz] = payload.dimensions;
        if (nx !== px || ny !== py || nz !== pz) {
            window.alert(`ROI dimensions do not match current volume (${nx}x${ny}x${nz}).`);
            return;
        }

        const roi = this.addRoiEntry(false);
        if (!roi) {
            window.alert('Unable to create ROI. Label class limit may be reached.');
            return;
        }
        roi.name = payload.name.trim() || roi.name;
        const normalizedColor = this.normalizeHexColor(payload.colorHex);
        if (normalizedColor) {
            roi.colorHex = normalizedColor;
        }
        this.setActiveRoiBusy(roi.id, true);

        try {
            const runs = Uint32Array.from(payload.mask.runs.map((n) => Math.max(0, Math.floor(n))));
            const decoded = await this.host.getSegmentationWorker().decodeBinaryMaskRLE({
                totalVoxels: payload.mask.totalVoxels,
                startsWith: payload.mask.startsWith,
                runs,
            });
            const changed = this.host.getSegmentationStore().importClassFromBuffer(roi.classId, decoded.bits);
            this.host.getSegmentationStore().clearOps();
            this.setActiveRoi(roi.id);
            this.invalidateActiveRoiStats();
            this.host.scheduleSliceRender();
            this.scheduleActiveRoiStatsRefresh({ force: true });
            this.host.updatePixelInfo();
            this.refreshSegmentationOverlayUI();
            if (changed > 0) {
                this.host.mark3DMaskDirty();
            }
            this.host.mark3DPaletteDirty();
            this.host.schedule3DMaskSync({ immediate: true, render: true });
        } catch (error) {
            console.error('Failed to import ROI:', error);
            this.host.removeRoiById(roi.id);
            this.refreshSegmentationOverlayUI();
            window.alert('Failed to import ROI mask.');
        } finally {
            this.setActiveRoiBusy(roi.id, false);
        }
    }

    exportSegmentationPackage(): void {
        const payload = this.buildSegmentationPayload();
        if (!payload) return;
        const stem = this.sanitizeFileStem(this.host.getDisplayFileName() || 'segmentation', 'segmentation');
        this.downloadJson(payload, `${stem}_segmentation`);
    }

    async importSegmentationPackageFromFile(file: File): Promise<void> {
        const volume = this.host.getVolume();
        if (!volume) {
            window.alert('Load a volume before importing segmentation packages.');
            return;
        }
        let parsed: unknown;
        try {
            parsed = JSON.parse(await file.text());
        } catch (error) {
            console.error('Failed parsing segmentation package JSON:', error);
            window.alert('Selected file is not valid JSON.');
            return;
        }
        if (!this.isSegmentationPackagePayload(parsed)) {
            window.alert('Unsupported segmentation package format.');
            return;
        }
        this.importSegmentationPackagePayload(parsed, { showUserAlerts: true, sourceLabel: 'file' });
    }

    /** Build a segmentation package payload object (without downloading) */
    buildSegmentationPayload(): SegmentationPackagePayload | null {
        const volume = this.host.getVolume();
        const mask = this.host.getMaskVolume();
        if (!volume || !mask) return null;
        const snapshot = this.host.getSegmentationStore().serializeLabelTiles(64);
        if (!snapshot) return null;
        return {
            format: 'viewer-segmentation-package-v1',
            dimensions: snapshot.dimensions,
            spacing: volume.spacing,
            classDataType: snapshot.classDataType,
            chunkSize: snapshot.chunkSize,
            tiles: snapshot.tiles,
            rois: this.host.getRoiEntries().map((roi) => ({
                id: roi.id,
                classId: roi.classId,
                name: roi.name,
                colorHex: roi.colorHex,
                visible: roi.visible,
                locked: roi.locked,
            })),
        };
    }

    /** Import segmentation from a pre-parsed payload (used by inspection package import) */
    async importSegmentationPackageFromPayload(payload: unknown): Promise<void> {
        this.importSegmentationPackagePayload(payload, { showUserAlerts: false, sourceLabel: 'inspection package' });
    }

    private importSegmentationPackagePayload(
        payload: unknown,
        options: { showUserAlerts: boolean; sourceLabel: string },
    ): boolean {
        const volume = this.host.getVolume();
        if (!volume) {
            if (options.showUserAlerts) {
                window.alert('Load a volume before importing segmentation packages.');
            }
            return false;
        }
        if (!this.isSegmentationPackagePayload(payload)) return false;

        const [vx, vy, vz] = volume.dimensions;
        const [px, py, pz] = payload.dimensions;
        if (vx !== px || vy !== py || vz !== pz) {
            if (options.showUserAlerts) {
                window.alert(`Package dimensions do not match current volume (${vx}x${vy}x${vz}).`);
            } else {
                console.warn(`Segmentation dimensions mismatch: package ${px}x${py}x${pz} vs volume ${vx}x${vy}x${vz}`);
            }
            return false;
        }

        const recreated = this.host.getSegmentationStore().ensureMaskVolume(volume.dimensions, {
            preferredBackend: 'auto',
            classDataType: payload.classDataType,
        });
        if (recreated) {
            this.host.resetMaskSliceCaches();
            this.invalidateActiveRoiStats();
        }

        try {
            const snapshot: SegmentationTilesSnapshot = {
                format: 'viewer-segmentation-tiles-v1',
                dimensions: payload.dimensions,
                classDataType: payload.classDataType,
                chunkSize: payload.chunkSize,
                tiles: payload.tiles,
            };
            this.host.getSegmentationStore().restoreLabelTiles(snapshot, { clearFirst: true });
        } catch (error) {
            if (options.showUserAlerts) {
                console.error('Failed restoring segmentation tiles:', error);
                window.alert('Failed to restore segmentation tiles from file.');
            } else {
                console.error(`Failed restoring segmentation tiles from ${options.sourceLabel}:`, error);
            }
            return false;
        }

        this.rebuildRoisFromPayload(payload);
        this.finalizeSegmentationImportAfterPayload();
        return true;
    }

    private rebuildRoisFromPayload(payload: SegmentationPackagePayload): void {
        this.resetRoiEntries();
        const roiCandidates = payload.rois.filter((roi) =>
            roi
            && typeof roi.id === 'string'
            && typeof roi.classId === 'number'
            && Number.isFinite(roi.classId)
            && roi.classId > 0,
        );
        const sortedRois = [...roiCandidates].sort((a, b) => a.classId - b.classId);
        for (const roi of sortedRois) {
            const color = this.normalizeHexColor(roi.colorHex);
            this.host.addRoiWithClassId(Math.floor(roi.classId), {
                id: roi.id,
                name: typeof roi.name === 'string' ? roi.name : undefined,
                colorHex: color ?? undefined,
                visible: typeof roi.visible === 'boolean' ? roi.visible : undefined,
                locked: typeof roi.locked === 'boolean' ? roi.locked : undefined,
            });
        }
        if (this.host.getRoiEntries().length === 0) {
            const usedClassIds = this.host.getSegmentationStore().collectUsedClassIds();
            for (const classId of usedClassIds) {
                this.host.addRoiWithClassId(classId);
            }
        }
        if (this.host.getRoiEntries().length > 0) {
            this.setActiveRoi(this.host.getRoiEntries()[0].id);
        } else {
            this.setSegmentationState({ activeROIId: null, activeClassId: 1 });
        }
    }

    private finalizeSegmentationImportAfterPayload(): void {
        this.host.scheduleSliceRender();
        this.scheduleActiveRoiStatsRefresh({ force: true });
        this.host.updatePixelInfo();
        this.refreshSegmentationOverlayUI();
        this.host.mark3DMaskDirty();
        this.host.mark3DPaletteDirty();
        this.host.schedule3DMaskSync({ immediate: true, render: true });
    }

    resetThresholdPreviewCaches(): void {
        this.thresholdPreviewSliceIndices = { xy: -1, xz: -1, yz: -1 };
        this.thresholdPreviewIndices = { xy: null, xz: null, yz: null };
        this.thresholdPreviewBuffers = { xy: null, xz: null, yz: null };
    }

    resetRuntimeState(): void {
        this.clearToolProgressHideTimer();
        this.segmentationWorkerBusy = false;
        this.resetThresholdPreviewCaches();
        this.renderToolProgressHidden();
    }

    shouldUseBrushTool(modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean }): boolean {
        return shouldUseBrushToolController({
            maskVolumePresent: !!this.host.getMaskVolume(),
            segmentationMode: this.host.isSegmentationMode(),
            segmentation: this.host.getSegmentationState(),
            hasActiveRoi: !!this.host.getActiveRoi(),
            modifiers,
        });
    }

    getEffectiveBrushPaintValue(modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean }): 0 | 1 {
        return getEffectiveBrushPaintValueController(this.host.getSegmentationState().paintValue, modifiers);
    }

    shouldUseRegionGrowTool(modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean }): boolean {
        return shouldUseRegionGrowToolController({
            maskVolumePresent: !!this.host.getMaskVolume(),
            segmentationMode: this.host.isSegmentationMode(),
            segmentation: this.host.getSegmentationState(),
            hasActiveRoi: !!this.host.getActiveRoi(),
            modifiers,
        });
    }

    private beginToolProgress(label: string, indeterminate = true): number {
        this.clearToolProgressHideTimer();
        const token = ++this.toolProgressToken;
        this.renderToolProgress({
            visible: true,
            label,
            completed: 0,
            total: 0,
            indeterminate,
        });
        return token;
    }

    private updateToolProgress(token: number, options: { label: string; completed: number; total: number }): void {
        if (token !== this.toolProgressToken) return;
        this.clearToolProgressHideTimer();
        const safeTotal = Math.max(1, options.total);
        const safeCompleted = Math.max(0, Math.min(safeTotal, options.completed));
        this.renderToolProgress({
            visible: true,
            label: `${options.label} ${safeCompleted}/${safeTotal}`,
            completed: safeCompleted,
            total: safeTotal,
            indeterminate: false,
        });
    }

    private endToolProgress(token: number): void {
        if (token !== this.toolProgressToken) return;
        this.clearToolProgressHideTimer();
        this.toolProgressHideTimer = window.setTimeout(() => {
            if (token !== this.toolProgressToken) return;
            this.toolProgressHideTimer = null;
            this.renderToolProgressHidden();
        }, 850);
    }

    private clearToolProgressHideTimer(): void {
        if (this.toolProgressHideTimer == null) return;
        clearTimeout(this.toolProgressHideTimer);
        this.toolProgressHideTimer = null;
    }

    private renderToolProgressHidden(): void {
        this.renderToolProgress({
            visible: false,
            label: '',
            completed: 0,
            total: 0,
            indeterminate: false,
        });
    }

    private renderToolProgress(options: {
        visible: boolean;
        label: string;
        completed: number;
        total: number;
        indeterminate: boolean;
    }): void {
        const row = document.getElementById('segToolProgressRow') as HTMLDivElement | null;
        const labelEl = document.getElementById('segToolProgressLabel');
        const pctEl = document.getElementById('segToolProgressPct');
        const fillEl = document.getElementById('segToolProgressFill') as HTMLDivElement | null;
        const trackEl = row?.querySelector('.seg-tool-progress-track') as HTMLDivElement | null;
        if (!row || !labelEl || !pctEl || !fillEl || !trackEl) return;

        row.hidden = !options.visible;
        row.classList.toggle('indeterminate', options.indeterminate);
        if (!options.visible) return;

        labelEl.textContent = options.label;
        if (options.indeterminate) {
            pctEl.textContent = '...';
            fillEl.style.width = '40%';
            trackEl.setAttribute('aria-valuenow', '0');
            return;
        }

        if (options.total <= 0) {
            pctEl.textContent = '';
            fillEl.style.width = '0%';
            trackEl.setAttribute('aria-valuenow', '0');
            return;
        }

        const pct = Math.round((options.completed / options.total) * 100);
        pctEl.textContent = `${pct}%`;
        fillEl.style.width = `${Math.max(0, Math.min(100, pct))}%`;
        trackEl.setAttribute('aria-valuenow', String(Math.max(0, Math.min(100, pct))));
    }

    applyThresholdPreviewToMaskSlice(
        axis: ViewAxis,
        sliceIndex: number,
        maskSlice: MaskTypedArray | null,
    ): MaskTypedArray | null {
        const active = this.host.getActiveRoi();
        return applyThresholdPreviewToMaskSliceController({
            segmentation: this.host.getSegmentationState(),
            activeRoiClassId: active?.classId ?? null,
            axis,
            sliceIndex,
            maskSlice,
            thresholdPreviewSliceIndices: this.thresholdPreviewSliceIndices,
            thresholdPreviewIndices: this.thresholdPreviewIndices,
            thresholdPreviewBuffers: this.thresholdPreviewBuffers,
            computeIndices: (previewAxis, previewSliceIndex) => this.computeThresholdPreviewIndices(previewAxis, previewSliceIndex),
        });
    }

    refreshThresholdPreviewButtons(): void {
        const button = document.getElementById('segThresholdApplyBtn') as HTMLButtonElement | null;
        refreshThresholdPreviewButtonsController({
            button,
            segmentation: this.host.getSegmentationState(),
            hasActiveRoi: !!this.host.getActiveRoi(),
            roiCount: this.host.getRoiEntries().length,
            segmentationWorkerBusy: this.segmentationWorkerBusy,
        });
    }

    async applyThresholdToMask(): Promise<void> {
        const progressToken = this.beginToolProgress('Threshold working', true);
        try {
            await applyThresholdToMaskController({
                segmentationWorkerBusy: this.segmentationWorkerBusy,
                volume: this.host.getVolume(),
                segmentation: this.host.getSegmentationState(),
                currentSlices: {
                    xy: this.host.getSliceIndex('xy'),
                    xz: this.host.getSliceIndex('xz'),
                    yz: this.host.getSliceIndex('yz'),
                },
                axes: AXES,
                bulkNoUndoSliceLimit: THRESHOLD_BULK_NO_UNDO_SLICE_LIMIT,
                ensureActiveRoiExists: () => this.ensureActiveRoiExists(),
                getActiveRoi: () => this.host.getActiveRoi(),
                setSegmentationWorkerBusy: (busy) => {
                    this.segmentationWorkerBusy = busy;
                },
                refreshThresholdPreviewButtons: () => this.refreshThresholdPreviewButtons(),
                setActiveRoiBusy: (roiId, busy) => this.setActiveRoiBusy(roiId, busy),
                getSliceIndicesWithRadius: (axis, centerSlice, radius) => this.getSliceIndicesWithRadius(axis, centerSlice, radius),
                clearSegmentationUndoOps: () => this.host.getSegmentationStore().clearOps(),
                getThresholdWorkerPool: () => this.getThresholdWorkerPool(),
                applySelectionBitsToClass: (axis, sliceIndex, width, bits, classId, eraseFromClassId) => this.applySelectionBitsToClass(axis, sliceIndex, width, bits, classId, eraseFromClassId),
                applySelectionIndicesToClass: (axis, sliceIndex, width, height, selectedIndices, classId, eraseFromClassId) =>
                    this.applySelectionIndicesToClass(axis, sliceIndex, width, height, selectedIndices, classId, eraseFromClassId),
                invalidateActiveRoiStats: () => this.invalidateActiveRoiStats(),
                scheduleSliceRender: () => this.host.scheduleSliceRender(),
                scheduleActiveRoiStatsRefresh: (options) => this.scheduleActiveRoiStatsRefresh(options),
                updatePixelInfo: () => this.host.updatePixelInfo(),
                schedule3DMaskSync: (options) => this.host.schedule3DMaskSync(options),
                onProgress: ({ completed, total }) => {
                    this.updateToolProgress(progressToken, {
                        label: 'Threshold working',
                        completed,
                        total,
                    });
                },
            });
        } finally {
            this.endToolProgress(progressToken);
        }
    }

    paintBrushAtClient(
        axis: ViewAxis,
        clientX: number,
        clientY: number,
        modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean },
    ): number {
        return paintBrushAtClientController({
            axis,
            clientX,
            clientY,
            modifiers,
            segmentation: this.host.getSegmentationState(),
            segmentationDragging: this.host.isSegmentationDragging(),
            activePaintStrokeId: this.host.getActivePaintStrokeId(),
            getSliceHitFromClient: (hitAxis, hitClientX, hitClientY) => this.getSliceHitFromClient(hitAxis, hitClientX, hitClientY),
            getActiveRoi: () => this.host.getActiveRoi(),
            getVoxelValue: (x, y, z) => this.host.getVolume()?.getValue(x, y, z) ?? null,
            applyVoxelChangeToActiveRoiStats: (x, y, z, previousClassId, nextClassId) =>
                this.applyVoxelChangeToActiveRoiStats(x, y, z, previousClassId, nextClassId),
            applySegmentationOp: (op) => this.applySegmentationOp(op),
            scheduleAxisRender: (renderAxis) => this.host.scheduleAxisRender(renderAxis),
            updatePixelInfo: () => this.host.updatePixelInfo(),
            scheduleActiveRoiStatsRefresh: (options) => this.scheduleActiveRoiStatsRefresh(options),
            schedule3DMaskSync: (options) => this.host.schedule3DMaskSync(options),
        });
    }

    async runRegionGrowToolAtClient(
        axis: ViewAxis,
        clientX: number,
        clientY: number,
        modifiers?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean },
    ): Promise<void> {
        const progressToken = this.beginToolProgress('Grow working', true);
        try {
            await runRegionGrowToolAtClientController({
                axis,
                clientX,
                clientY,
                modifiers,
                segmentationWorkerBusy: this.segmentationWorkerBusy,
                volume: this.host.getVolume(),
                segmentation: this.host.getSegmentationState(),
                getSliceHitFromClient: (hitAxis, hitClientX, hitClientY) => this.getSliceHitFromClient(hitAxis, hitClientX, hitClientY),
                getActiveRoi: () => this.host.getActiveRoi(),
                setSegmentationWorkerBusy: (busy) => {
                    this.segmentationWorkerBusy = busy;
                },
                setActiveRoiBusy: (roiId, busy) => this.setActiveRoiBusy(roiId, busy),
                getSliceIndicesWithRadius: (growAxis, centerSlice, radius) => this.getSliceIndicesWithRadius(growAxis, centerSlice, radius),
                runRegionGrowSlice: (task) => this.runRegionGrowSlice(task),
                applySelectionIndicesToClass: (applyAxis, sliceIndex, width, height, selectedIndices, classId, eraseFromClassId) =>
                    this.applySelectionIndicesToClass(applyAxis, sliceIndex, width, height, selectedIndices, classId, eraseFromClassId),
                invalidateActiveRoiStats: () => this.invalidateActiveRoiStats(),
                scheduleSliceRender: () => this.host.scheduleSliceRender(),
                scheduleActiveRoiStatsRefresh: (options) => this.scheduleActiveRoiStatsRefresh(options),
                updatePixelInfo: () => this.host.updatePixelInfo(),
                schedule3DMaskSync: (options) => this.host.schedule3DMaskSync(options),
                onProgress: ({ completed, total }) => {
                    this.updateToolProgress(progressToken, {
                        label: 'Grow working',
                        completed,
                        total,
                    });
                },
            });
        } finally {
            this.endToolProgress(progressToken);
        }
    }

    undoSegmentationEdit(): void {
        if (!this.host.getSegmentationStore().canUndo()) return;
        const changed = this.host.getSegmentationStore().undo();
        if (changed <= 0) return;
        this.invalidateActiveRoiStats();
        this.host.mark3DMaskDirty();
        this.host.scheduleSliceRender();
        this.scheduleActiveRoiStatsRefresh({ force: true });
        this.host.updatePixelInfo();
        this.host.schedule3DMaskSync({ immediate: true, render: true });
    }

    redoSegmentationEdit(): void {
        if (!this.host.getSegmentationStore().canRedo()) return;
        const changed = this.host.getSegmentationStore().redo();
        if (changed <= 0) return;
        this.invalidateActiveRoiStats();
        this.host.mark3DMaskDirty();
        this.host.scheduleSliceRender();
        this.scheduleActiveRoiStatsRefresh({ force: true });
        this.host.updatePixelInfo();
        this.host.schedule3DMaskSync({ immediate: true, render: true });
    }

    private computeThresholdPreviewIndices(axis: ViewAxis, sliceIndex: number): Uint32Array {
        const seg = this.host.getSegmentationState();
        return computeThresholdPreviewIndicesController({
            volume: this.host.getVolume(),
            axis,
            sliceIndex,
            thresholdMin: seg.thresholdMin,
            thresholdMax: seg.thresholdMax,
        });
    }

    private getSliceHitFromClient(axis: ViewAxis, clientX: number, clientY: number): SliceHit | null {
        const renderer = this.host.getSliceRenderer(axis);
        const canvas = this.host.getSliceCanvas(axis);
        if (!renderer || !canvas) return null;
        const rect = canvas.getBoundingClientRect();
        const dpr = canvas.width / canvas.clientWidth;
        const canvasX = (clientX - rect.left) * dpr;
        const canvasY = (clientY - rect.top) * dpr;
        const [sliceX, sliceY] = renderer.canvasToSlice(canvasX, canvasY);
        if (sliceX < 0 || sliceY < 0) return null;
        return {
            renderer,
            sliceIndex: this.host.getSliceIndex(axis),
            sliceX,
            sliceY,
        };
    }

    private applySegmentationOp(op: SegmentationOp): number {
        const changed = this.host.getSegmentationStore().applyOp(op);
        if (changed > 0) {
            this.host.mark3DMaskDirty();
        }
        return changed;
    }

    setActiveRoiBusy(roiId: string | null, busy: boolean): void {
        const roi = this.host.findRoiById(roiId);
        if (!roi || roi.aiBusy === busy) return;
        roi.aiBusy = busy;
        this.refreshSegmentationOverlayUI();
    }

    private applySelectionIndicesToClass(
        axis: ViewAxis,
        sliceIndex: number,
        width: number,
        height: number,
        selectedIndices: Uint32Array,
        classId: number,
        eraseFromClassId?: number,
    ): number {
        const op = createApplySliceSelectionOp({
            axis,
            sliceIndex,
            width,
            height,
            selectedIndices,
            classId,
            eraseFromClassId,
        });
        return this.applySegmentationOp(op);
    }

    private applySelectionBitsToClass(
        axis: ViewAxis,
        sliceIndex: number,
        width: number,
        bits: Uint8Array,
        classId: number,
        eraseFromClassId?: number,
    ): number {
        const changed = this.host.getSegmentationStore().applySliceBits(axis, sliceIndex, width, bits, classId, eraseFromClassId);
        if (changed > 0) {
            this.host.mark3DMaskDirty();
        }
        return changed;
    }

    private getSliceIndicesWithRadius(axis: ViewAxis, centerSlice: number, radius: number): number[] {
        const clampedRadius = Math.max(0, Math.floor(radius));
        const minSlice = Math.max(0, centerSlice - clampedRadius);
        const maxSlice = Math.min(this.host.maxSlice(axis), centerSlice + clampedRadius);
        const slices: number[] = [];
        for (let slice = minSlice; slice <= maxSlice; slice++) {
            slices.push(slice);
        }
        return slices;
    }

    private runRegionGrowSlice(task: {
        width: number;
        height: number;
        values: Float32Array;
        seedIndex: number;
        tolerance: number;
    }): Promise<Uint32Array> {
        return this.host.getSegmentationWorker().runRegionGrowSlice(task);
    }

    private getThresholdWorkerPoolSize(): number {
        const hardwareConcurrency = typeof navigator !== 'undefined' && Number.isFinite(navigator.hardwareConcurrency)
            ? navigator.hardwareConcurrency
            : THRESHOLD_POOL_MIN_WORKERS;
        const target = Math.max(1, Math.floor(hardwareConcurrency / 2));
        return Math.max(THRESHOLD_POOL_MIN_WORKERS, Math.min(THRESHOLD_POOL_MAX_WORKERS, target));
    }

    private getThresholdWorkerPool(): SegmentationWorkerClient[] {
        if (this.thresholdWorkerPool) return this.thresholdWorkerPool;
        const poolSize = this.getThresholdWorkerPoolSize();
        const pool: SegmentationWorkerClient[] = [this.host.getSegmentationWorker()];
        for (let i = 1; i < poolSize; i++) {
            pool.push(new SegmentationWorkerClient());
        }
        this.thresholdWorkerPool = pool;
        return pool;
    }

    private disposeThresholdWorkerPool(): void {
        if (!this.thresholdWorkerPool) return;
        const rootWorker = this.host.getSegmentationWorker();
        for (const worker of this.thresholdWorkerPool) {
            if (worker !== rootWorker) worker.dispose();
        }
        this.thresholdWorkerPool = null;
    }

    private sanitizeFileStem(value: string, fallback: string): string {
        const normalized = value.trim().replace(/[^a-zA-Z0-9._-]+/g, '_').replace(/^_+|_+$/g, '');
        return normalized || fallback;
    }

    private downloadJson(payload: unknown, stem: string): void {
        const blob = new Blob([JSON.stringify(payload)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement('a');
        anchor.href = url;
        anchor.download = `${stem}.json`;
        document.body.appendChild(anchor);
        anchor.click();
        anchor.remove();
        setTimeout(() => URL.revokeObjectURL(url), 0);
    }

    private normalizeHexColor(value: unknown): string | null {
        if (typeof value !== 'string') return null;
        const trimmed = value.trim();
        const match = /^#?([0-9a-fA-F]{6})$/.exec(trimmed);
        if (!match) return null;
        return `#${match[1].toLowerCase()}`;
    }

    private isRoiMaskPayload(value: unknown): value is RoiMaskPayload {
        if (!value || typeof value !== 'object') return false;
        const payload = value as Partial<RoiMaskPayload>;
        const dims = payload.dimensions;
        const spacing = payload.spacing;
        const mask = payload.mask as Partial<BinaryMaskRLEJson> | undefined;
        return payload.format === 'viewer-roi-mask-v1'
            && typeof payload.name === 'string'
            && Array.isArray(dims) && dims.length === 3
            && Array.isArray(spacing) && spacing.length === 3
            && !!mask
            && mask.encoding === 'binary-rle-v1'
            && typeof mask.totalVoxels === 'number'
            && typeof mask.oneCount === 'number'
            && (mask.startsWith === 0 || mask.startsWith === 1)
            && Array.isArray(mask.runs);
    }

    private isSegmentationPackagePayload(value: unknown): value is SegmentationPackagePayload {
        if (!value || typeof value !== 'object') return false;
        const payload = value as Partial<SegmentationPackagePayload>;
        return payload.format === 'viewer-segmentation-package-v1'
            && Array.isArray(payload.dimensions) && payload.dimensions.length === 3
            && Array.isArray(payload.spacing) && payload.spacing.length === 3
            && (payload.classDataType === 'uint8' || payload.classDataType === 'uint16')
            && typeof payload.chunkSize === 'number'
            && Array.isArray(payload.tiles)
            && Array.isArray(payload.rois);
    }

    private async exportRoiById(roiId: string): Promise<void> {
        const roi = this.host.findRoiById(roiId);
        const mask = this.host.getMaskVolume();
        const volume = this.host.getVolume();
        if (!roi || !mask || !volume) return;

        const bits = this.host.getSegmentationStore().buildClassMaskBits(roi.classId);
        if (!bits) return;

        this.setActiveRoiBusy(roi.id, true);
        try {
            const encodedMask = await this.host.getSegmentationWorker().encodeBinaryMaskRLE({ bits });
            const payload: RoiMaskPayload = {
                format: 'viewer-roi-mask-v1',
                name: roi.name,
                colorHex: roi.colorHex,
                classId: roi.classId,
                dimensions: mask.dimensions,
                spacing: volume.spacing,
                voxelCount: encodedMask.oneCount,
                mask: {
                    encoding: 'binary-rle-v1',
                    totalVoxels: encodedMask.totalVoxels,
                    oneCount: encodedMask.oneCount,
                    startsWith: encodedMask.startsWith,
                    runs: Array.from(encodedMask.runs),
                },
            };
            this.downloadJson(payload, this.sanitizeFileStem(roi.name, `roi_${roi.classId}`));
        } catch (error) {
            console.error('Failed to export ROI:', error);
            window.alert('Failed to export ROI mask.');
        } finally {
            this.setActiveRoiBusy(roi.id, false);
        }
    }

    private cancelActiveRoiStatsRebuild(): void {
        this.activeRoiStatsRebuildToken++;
        this.activeRoiStatsRebuilding = false;
        if (this.activeRoiStatsRebuildTimer != null) {
            clearTimeout(this.activeRoiStatsRebuildTimer);
            this.activeRoiStatsRebuildTimer = null;
        }
    }

    private getActiveRoi(): ROIEntry | null {
        return this.host.getActiveRoi();
    }

    private startActiveRoiStatsRebuild(active: ROIEntry): void {
        const mask = this.host.getMaskVolume();
        const volume = this.host.getVolume();
        if (!mask || !volume) {
            this.invalidateActiveRoiStats();
            this.updateActiveRoiStatsDisplay(null);
            return;
        }

        this.cancelActiveRoiStatsRebuild();

        const classVoxelCount = mask.getClassVoxelCount(active.classId);
        if (classVoxelCount === 0) {
            const empty: ActiveRoiStatsAccumulator = {
                roiId: active.id,
                classId: active.classId,
                voxels: 0,
                sampleCount: 0,
                sum: 0,
                sumSq: 0,
            };
            this.activeRoiStatsRebuilding = false;
            this.activeRoiStats = empty;
            this.activeRoiStatsDirty = false;
            this.applyActiveRoiStatsDisplay(empty);
            return;
        }

        if (mask.backend === 'sparse') {
            const acc: ActiveRoiStatsAccumulator = {
                roiId: active.id,
                classId: active.classId,
                voxels: 0,
                sampleCount: 0,
                sum: 0,
                sumSq: 0,
            };
            this.host.getSegmentationStore().forEachVoxelOfClass(acc.classId, (x, y, z) => {
                acc.voxels++;
                const value = volume.getValue(x, y, z);
                if (value == null) return;
                acc.sampleCount++;
                acc.sum += value;
                acc.sumSq += value * value;
            });
            this.activeRoiStatsRebuilding = false;
            this.activeRoiStats = acc;
            this.activeRoiStatsDirty = false;
            this.applyActiveRoiStatsDisplay(acc);
            return;
        }

        const token = ++this.activeRoiStatsRebuildToken;
        this.activeRoiStatsRebuilding = true;

        const [nx, ny, nz] = mask.dimensions;
        const voxelsPerSlice = Math.max(1, nx * ny);
        const slicesPerChunk = Math.max(1, Math.floor(ACTIVE_ROI_STATS_CHUNK_TARGET_VOXELS / voxelsPerSlice));
        const acc: ActiveRoiStatsAccumulator = {
            roiId: active.id,
            classId: active.classId,
            voxels: 0,
            sampleCount: 0,
            sum: 0,
            sumSq: 0,
        };
        let zCursor = 0;

        const processChunk = () => {
            if (token !== this.activeRoiStatsRebuildToken) return;

            const endZ = Math.min(nz, zCursor + slicesPerChunk);
            for (let z = zCursor; z < endZ; z++) {
                for (let y = 0; y < ny; y++) {
                    for (let x = 0; x < nx; x++) {
                        if (mask.getVoxel(x, y, z) !== acc.classId) continue;
                        acc.voxels++;
                        const value = volume.getValue(x, y, z);
                        if (value == null) continue;
                        acc.sampleCount++;
                        acc.sum += value;
                        acc.sumSq += value * value;
                    }
                }
            }
            zCursor = endZ;
            this.applyActiveRoiStatsDisplay(acc);

            if (zCursor < nz) {
                this.activeRoiStatsRebuildTimer = window.setTimeout(processChunk, 0);
                return;
            }

            if (token !== this.activeRoiStatsRebuildToken) return;
            this.activeRoiStatsRebuildTimer = null;
            this.activeRoiStatsRebuilding = false;
            this.activeRoiStats = acc;
            this.activeRoiStatsDirty = false;
            this.applyActiveRoiStatsDisplay(acc);
        };

        processChunk();
    }

    private refreshActiveRoiStatsNow(): void {
        const active = this.getActiveRoi();
        if (!active || !this.host.getMaskVolume() || !this.host.getVolume()) {
            this.invalidateActiveRoiStats();
            this.updateActiveRoiStatsDisplay(null);
            return;
        }

        if (!this.activeRoiStatsDirty
            && this.activeRoiStats
            && this.activeRoiStats.roiId === active.id
            && this.activeRoiStats.classId === active.classId) {
            this.applyActiveRoiStatsDisplay(this.activeRoiStats);
            return;
        }

        if (this.activeRoiStatsRebuilding) {
            return;
        }

        this.startActiveRoiStatsRebuild(active);
    }

    private applyActiveRoiStatsDisplay(acc: ActiveRoiStatsAccumulator | null): void {
        const volume = this.host.getVolume();
        if (!acc || !volume) {
            this.updateActiveRoiStatsDisplay(null);
            return;
        }
        const mean = acc.sampleCount > 0 ? acc.sum / acc.sampleCount : 0;
        const variance = acc.sampleCount > 0 ? Math.max(0, acc.sumSq / acc.sampleCount - mean * mean) : 0;
        const voxelVolume = volume.spacing[0] * volume.spacing[1] * volume.spacing[2];
        this.updateActiveRoiStatsDisplay({
            voxels: acc.voxels,
            volume: acc.voxels * voxelVolume,
            mean,
            std: Math.sqrt(variance),
        });
    }

    private updateActiveRoiStatsDisplay(stats: { voxels: number; volume: number; mean: number; std: number } | null): void {
        const statsGridEl = document.getElementById('segActiveStats') as HTMLElement | null;
        const statsEmptyEl = document.getElementById('segActiveEmpty') as HTMLElement | null;
        const voxelsEl = document.getElementById('segStatsVoxels');
        const volumeEl = document.getElementById('segStatsVolume');
        const meanEl = document.getElementById('segStatsMean');
        const stdEl = document.getElementById('segStatsStd');
        if (!voxelsEl || !volumeEl || !meanEl || !stdEl || !statsGridEl || !statsEmptyEl) return;

        const hasStats = !!stats && stats.voxels > 0;
        statsGridEl.style.display = hasStats ? 'grid' : 'none';
        statsEmptyEl.style.display = hasStats ? 'none' : 'block';

        if (!hasStats || !stats) {
            voxelsEl.textContent = '-';
            volumeEl.textContent = '-';
            meanEl.textContent = '-';
            stdEl.textContent = '-';
            return;
        }

        voxelsEl.textContent = this.host.formatNumeric(stats.voxels, 0);
        volumeEl.textContent = this.host.getVolume()?.metadata.spacingUnknown
            ? 'Unknown voxel size'
            : `${this.host.formatNumeric(stats.volume, 3)} mm³`;
        meanEl.textContent = this.host.formatNumeric(stats.mean, 2);
        stdEl.textContent = this.host.formatNumeric(stats.std, 2);
    }

    private getRoiVisibilityIconSvg(visible: boolean): string {
        return visible
            ? '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6z"></path><circle cx="12" cy="12" r="3"></circle></svg>'
            : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 12s3.5-6 10-6c2.1 0 3.9.6 5.4 1.4"></path><path d="M22 12s-3.5 6-10 6c-2.1 0-3.9-.6-5.4-1.4"></path><path d="M3 3l18 18"></path></svg>';
    }

    private getRoiDuplicateIconSvg(): string {
        return '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="10" height="10" rx="2"></rect><rect x="5" y="5" width="10" height="10" rx="2"></rect></svg>';
    }

    private getRoiDeleteIconSvg(): string {
        return '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16"></path><path d="M9 3h6"></path><path d="M8 7v12"></path><path d="M16 7v12"></path><path d="M6 7l1 14h10l1-14"></path></svg>';
    }
}
