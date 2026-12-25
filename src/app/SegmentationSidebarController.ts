import type { BrushMode, SegmentationSettings, ViewAxis } from '../types.js';

const SEG_AXES: ViewAxis[] = ['xy', 'xz', 'yz'];

export function updateSegmentationToolRowsDom(activeTool: SegmentationSettings['activeTool']): void {
    const actionRow = document.getElementById('segActionRow');
    const brushRow = document.getElementById('segBrushRow');
    const thresholdRow = document.getElementById('segThresholdRow');
    const growRow = document.getElementById('segGrowRow');
    if (actionRow) actionRow.style.display = '';
    if (brushRow) brushRow.style.display = activeTool === 'brush' ? '' : 'none';
    if (thresholdRow) thresholdRow.style.display = activeTool === 'threshold' ? '' : 'none';
    if (growRow) growRow.style.display = activeTool === 'region-grow' ? '' : 'none';
}

export function updateSegmentationToolButtonsDom(activeTool: SegmentationSettings['activeTool']): void {
    const brushBtn = document.getElementById('segToolBrushBtn');
    const thresholdBtn = document.getElementById('segToolThresholdBtn');
    const growBtn = document.getElementById('segToolGrowBtn');
    if (brushBtn) brushBtn.classList.toggle('active', activeTool === 'brush');
    if (thresholdBtn) thresholdBtn.classList.toggle('active', activeTool === 'threshold');
    if (growBtn) growBtn.classList.toggle('active', activeTool === 'region-grow');
}

export function updateSegmentationActionButtonsDom(paintValue: 0 | 1): void {
    const drawBtn = document.getElementById('segBrushDrawBtn');
    const eraseBtn = document.getElementById('segBrushEraseBtn');
    if (drawBtn) drawBtn.classList.toggle('active', paintValue === 1);
    if (eraseBtn) eraseBtn.classList.toggle('active', paintValue === 0);
}

function updateBrushModeButtonsDom(mode: BrushMode): void {
    for (const btn of document.querySelectorAll<HTMLButtonElement>('#segBrushModeButtons [data-brush-mode]')) {
        btn.classList.toggle('active', btn.dataset.brushMode === mode);
    }
}

export interface SegmentationSidebarControllerOptions {
    bindEvent: (
        target: EventTarget | null | undefined,
        type: string,
        listener: EventListenerOrEventListenerObject,
    ) => void;
    getSegmentationState: () => SegmentationSettings;
    hasVolume: () => boolean;
    applySegmentationNumericInputConfig: (
        seg: SegmentationSettings,
        thresholdMinInput: HTMLInputElement | null,
        thresholdMaxInput: HTMLInputElement | null,
        toleranceInput: HTMLInputElement | null,
    ) => void;
    syncThresholdRangeUI: (seg: SegmentationSettings) => void;
    updateToolRows: (activeTool: SegmentationSettings['activeTool']) => void;
    updateToolButtons: (activeTool: SegmentationSettings['activeTool']) => void;
    refreshActionButtons: () => void;
    updateSegmentationPanelVisibility: () => void;
    setSegmentationState: (patch: Partial<SegmentationSettings>) => void;
    scheduleSliceRender: () => void;
    exportActiveRoi: () => Promise<void>;
    exportSegmentationPackage: () => void;
    importRoiFromFile: (file: File) => Promise<void>;
    importSegmentationPackageFromFile: (file: File) => Promise<void>;
    onThresholdSliderInput: (changed: 'min' | 'max') => void;
    getMaxSlice: (axis: ViewAxis) => number;
    applyThresholdToMask: () => Promise<void>;
    segRoiImportInput: HTMLInputElement | null;
    segPackageImportInput: HTMLInputElement | null;
    onThresholdApplyBtnResolved: (button: HTMLButtonElement | null) => void;
}

export function initSegmentationSidebarControls(options: SegmentationSidebarControllerOptions): void {
    const segVisibleToggle = document.getElementById('segVisibleToggle') as HTMLInputElement | null;
    const segOpacitySlider = document.getElementById('segOpacitySlider') as HTMLInputElement | null;
    const segOpacityValue = document.getElementById('segOpacityValue');
    const segToolBrushBtn = document.getElementById('segToolBrushBtn') as HTMLButtonElement | null;
    const segToolThresholdBtn = document.getElementById('segToolThresholdBtn') as HTMLButtonElement | null;
    const segToolGrowBtn = document.getElementById('segToolGrowBtn') as HTMLButtonElement | null;
    const segBrushDrawBtn = document.getElementById('segBrushDrawBtn') as HTMLButtonElement | null;
    const segBrushEraseBtn = document.getElementById('segBrushEraseBtn') as HTMLButtonElement | null;
    const segBrushSize = document.getElementById('segBrushSize') as HTMLInputElement | null;
    const segBrushSizeValue = document.getElementById('segBrushSizeValue');
    const segThresholdMin = document.getElementById('segThresholdMin') as HTMLInputElement | null;
    const segThresholdMax = document.getElementById('segThresholdMax') as HTMLInputElement | null;
    const segThresholdRangeMin = document.getElementById('segThresholdRangeMin') as HTMLInputElement | null;
    const segThresholdRangeMax = document.getElementById('segThresholdRangeMax') as HTMLInputElement | null;
    const segGrowTolerance = document.getElementById('segGrowTolerance') as HTMLInputElement | null;
    const segSliceRadius = document.getElementById('segSliceRadius') as HTMLInputElement | null;
    const segShowOnlyActiveToggle = document.getElementById('segShowOnlyActiveToggle') as HTMLInputElement | null;
    const segExportRoiBtn = document.getElementById('segExportRoiBtn') as HTMLButtonElement | null;
    const segImportRoiBtn = document.getElementById('segImportRoiBtn') as HTMLButtonElement | null;
    const segExportSegBtn = document.getElementById('segExportSegBtn') as HTMLButtonElement | null;
    const segImportSegBtn = document.getElementById('segImportSegBtn') as HTMLButtonElement | null;
    const segSliceRadiusMaxBtn = document.getElementById('segSliceRadiusMaxBtn') as HTMLButtonElement | null;
    const segThresholdApplyBtn = document.getElementById('segThresholdApplyBtn') as HTMLButtonElement | null;

    const seg = options.getSegmentationState();
    if (segVisibleToggle) segVisibleToggle.checked = seg.visible;
    if (segOpacitySlider) segOpacitySlider.value = seg.overlayOpacity.toFixed(2);
    if (segOpacityValue) segOpacityValue.textContent = seg.overlayOpacity.toFixed(2);
    if (segBrushSize) segBrushSize.value = String(seg.brushRadius);
    if (segBrushSizeValue) segBrushSizeValue.textContent = String(seg.brushRadius);
    updateBrushModeButtonsDom(seg.brushMode);
    options.applySegmentationNumericInputConfig(seg, segThresholdMin, segThresholdMax, segGrowTolerance);
    options.syncThresholdRangeUI(seg);
    if (segSliceRadius) segSliceRadius.value = String(seg.regionGrowSliceRadius);
    const autoThresholdDisabled = !options.hasVolume();
    if (segThresholdRangeMin) segThresholdRangeMin.disabled = autoThresholdDisabled;
    if (segThresholdRangeMax) segThresholdRangeMax.disabled = autoThresholdDisabled;
    if (segShowOnlyActiveToggle) segShowOnlyActiveToggle.checked = seg.showOnlyActive;
    options.updateToolRows(seg.activeTool);
    options.updateToolButtons(seg.activeTool);
    options.refreshActionButtons();
    options.updateSegmentationPanelVisibility();
    options.onThresholdApplyBtnResolved(segThresholdApplyBtn);

    if (segVisibleToggle) {
        options.bindEvent(segVisibleToggle, 'change', () => {
            options.setSegmentationState({ visible: segVisibleToggle.checked });
            options.scheduleSliceRender();
        });
    }
    if (segOpacitySlider) {
        options.bindEvent(segOpacitySlider, 'input', () => {
            const value = Math.max(0, Math.min(1, parseFloat(segOpacitySlider.value)));
            options.setSegmentationState({ overlayOpacity: value });
            if (segOpacityValue) segOpacityValue.textContent = value.toFixed(2);
            options.scheduleSliceRender();
        });
    }
    if (segShowOnlyActiveToggle) {
        options.bindEvent(segShowOnlyActiveToggle, 'change', () => {
            options.setSegmentationState({ showOnlyActive: segShowOnlyActiveToggle.checked });
        });
    }
    if (segExportRoiBtn) {
        options.bindEvent(segExportRoiBtn, 'click', () => {
            void options.exportActiveRoi();
        });
    }
    if (segImportRoiBtn) {
        options.bindEvent(segImportRoiBtn, 'click', () => {
            if (!options.segRoiImportInput) return;
            options.segRoiImportInput.value = '';
            options.segRoiImportInput.click();
        });
    }
    if (segExportSegBtn) {
        options.bindEvent(segExportSegBtn, 'click', () => {
            options.exportSegmentationPackage();
        });
    }
    if (segImportSegBtn) {
        options.bindEvent(segImportSegBtn, 'click', () => {
            if (!options.segPackageImportInput) return;
            options.segPackageImportInput.value = '';
            options.segPackageImportInput.click();
        });
    }
    if (options.segRoiImportInput) {
        options.bindEvent(options.segRoiImportInput, 'change', () => {
            const file = options.segRoiImportInput?.files?.[0];
            if (!file) return;
            void options.importRoiFromFile(file);
        });
    }
    if (options.segPackageImportInput) {
        options.bindEvent(options.segPackageImportInput, 'change', () => {
            const file = options.segPackageImportInput?.files?.[0];
            if (!file) return;
            void options.importSegmentationPackageFromFile(file);
        });
    }
    if (segToolBrushBtn) {
        options.bindEvent(segToolBrushBtn, 'click', () => {
            options.setSegmentationState({ activeTool: 'brush' });
        });
    }
    if (segToolThresholdBtn) {
        options.bindEvent(segToolThresholdBtn, 'click', () => {
            options.setSegmentationState({ activeTool: 'threshold' });
        });
    }
    if (segToolGrowBtn) {
        options.bindEvent(segToolGrowBtn, 'click', () => {
            options.setSegmentationState({ activeTool: 'region-grow' });
        });
    }
    if (segBrushDrawBtn) {
        options.bindEvent(segBrushDrawBtn, 'click', () => {
            options.setSegmentationState({ paintValue: 1 });
        });
    }
    if (segBrushEraseBtn) {
        options.bindEvent(segBrushEraseBtn, 'click', () => {
            options.setSegmentationState({ paintValue: 0 });
        });
    }
    for (const btn of document.querySelectorAll<HTMLButtonElement>('#segBrushModeButtons [data-brush-mode]')) {
        options.bindEvent(btn, 'click', () => {
            const brushMode = btn.dataset.brushMode as BrushMode;
            options.setSegmentationState({ brushMode });
            updateBrushModeButtonsDom(brushMode);
        });
    }
    if (segBrushSize) {
        options.bindEvent(segBrushSize, 'input', () => {
            const radius = Math.max(1, Math.min(64, parseInt(segBrushSize.value, 10) || 1));
            options.setSegmentationState({ brushRadius: radius });
            if (segBrushSizeValue) segBrushSizeValue.textContent = String(radius);
        });
    }
    if (segThresholdMin) {
        options.bindEvent(segThresholdMin, 'change', () => {
            options.setSegmentationState({ thresholdMin: parseFloat(segThresholdMin.value) || 0 });
        });
    }
    if (segThresholdMax) {
        options.bindEvent(segThresholdMax, 'change', () => {
            options.setSegmentationState({ thresholdMax: parseFloat(segThresholdMax.value) || 0 });
        });
    }
    if (segThresholdRangeMin) {
        options.bindEvent(segThresholdRangeMin, 'input', () => {
            options.onThresholdSliderInput('min');
        });
    }
    if (segThresholdRangeMax) {
        options.bindEvent(segThresholdRangeMax, 'input', () => {
            options.onThresholdSliderInput('max');
        });
    }
    if (segGrowTolerance) {
        options.bindEvent(segGrowTolerance, 'change', () => {
            options.setSegmentationState({ regionGrowTolerance: parseFloat(segGrowTolerance.value) || 0 });
        });
    }
    if (segSliceRadius) {
        const updateSliceRadius = () => {
            options.setSegmentationState({ regionGrowSliceRadius: parseInt(segSliceRadius.value, 10) || 0 });
        };
        options.bindEvent(segSliceRadius, 'input', updateSliceRadius);
        options.bindEvent(segSliceRadius, 'change', updateSliceRadius);
    }
    if (segSliceRadiusMaxBtn) {
        options.bindEvent(segSliceRadiusMaxBtn, 'click', () => {
            const maxRadius = Math.max(...SEG_AXES.map(a => options.getMaxSlice(a)));
            options.setSegmentationState({ regionGrowSliceRadius: maxRadius });
            if (segSliceRadius) segSliceRadius.value = String(maxRadius);
        });
    }
    if (segThresholdApplyBtn) {
        options.bindEvent(segThresholdApplyBtn, 'click', () => {
            void options.applyThresholdToMask();
        });
    }
}
