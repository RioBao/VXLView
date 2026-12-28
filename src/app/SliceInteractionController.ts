import type { SliceRenderer } from '../gpu/SliceRenderer.js';
import type { SegmentationSettings, ViewAxis } from '../types.js';
import { bindTouchGestures } from './TouchGestures.js';

const AXES: ViewAxis[] = ['xy', 'xz', 'yz'];

type BrushModifiers = { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean };

interface UIStateLike {
    state: {
        segmentation: SegmentationSettings;
        zoom: number;
        slices: Record<ViewAxis, number>;
    };
    setSlice: (axis: ViewAxis, index: number) => void;
    update: (patch: Record<string, unknown>) => void;
}

interface RulerMeasurement {
    start: { x: number; y: number };
    end: { x: number; y: number };
}

export interface SliceInteractionHost {
    volume: unknown | null;
    uiState: UIStateLike;
    globalAbort: AbortController;
    activeAxis: ViewAxis;
    sliceCanvases: Record<ViewAxis, HTMLCanvasElement | null>;
    sliceRenderers: Record<ViewAxis, SliceRenderer | null>;
    viewportContainers: Record<ViewAxis, HTMLElement>;
    rulerMode: boolean;
    rulerDrawing: boolean;
    rulerDragAxis: ViewAxis | null;
    rulerMeasurements: Record<ViewAxis, RulerMeasurement | null>;
    roiMode: boolean;
    roiDragging: boolean;
    roiAxis: ViewAxis | null;
    roiStartCSS: { x: number; y: number };
    roiEndCSS: { x: number; y: number };
    segmentationDragging: boolean;
    segmentationDragAxis: ViewAxis | null;
    activePaintStrokeId: number | null;
    nextPaintStrokeId: number;
    slice2DDragging: boolean;
    slice2DDidMove: boolean;
    slice2DLastX: number;
    slice2DLastY: number;
    slice2DStartX: number;
    slice2DStartY: number;
    slice2DDragAxis: ViewAxis | null;
    crosshairsEnabled: boolean;
    updateActionShortcutOverride: (event: MouseEvent) => void;
    syncThresholdRangeUI: (seg: SegmentationSettings) => void;
    drawRulerOnView: (axis: ViewAxis) => void;
    createRoiOverlay: (axis: ViewAxis) => void;
    shouldUseBrushTool: (modifiers: BrushModifiers) => boolean;
    paintBrushAtClient: (axis: ViewAxis, clientX: number, clientY: number, modifiers?: BrushModifiers) => void;
    shouldUseRegionGrowTool: (event: MouseEvent) => boolean;
    runRegionGrowToolAtClient: (axis: ViewAxis, clientX: number, clientY: number, modifiers?: BrushModifiers) => Promise<void>;
    setZoom: (nextZoom: number) => void;
    maxSlice: (axis: ViewAxis) => number;
    updateCrosshairSliceAxis: (axis: ViewAxis, index: number) => void;
    renderSlice: (axis: ViewAxis) => void;
    updateSliceIndicators: () => void;
    updatePixelInfo: () => void;
    toggleMaximize: (axis: ViewAxis) => void;
    updateRoiOverlay: () => void;
    scheduleSliceRender: () => void;
    setCrosshairFromClick: (axis: ViewAxis, canvasX: number, canvasY: number) => void;
    applyRoiSelection: (axis: ViewAxis) => boolean;
    removeRoiOverlay: () => void;
    setRoiMode: (on: boolean) => void;
    scheduleActiveRoiStatsRefresh: (options?: { force?: boolean }) => void;
    schedule3DMaskSync: (options?: { immediate?: boolean; render?: boolean }) => void;
    isNotesMode: () => boolean;
    handleNotesClick: (axis: ViewAxis, canvasX: number, canvasY: number) => boolean;
    isNotesEditorOpen: () => boolean;
    markAxisInteracted: (axis: ViewAxis) => void;
}

export function initSliceInteractionControls(host: SliceInteractionHost): void {
    // Hold the mouse wheel (middle button) and drag up/down to zoom.
    let wheelZoomLastY: number | null = null;

    const panBy = (dx: number, dy: number): void => {
        // Convert the CSS px delta to a slice px delta for each renderer
        for (const panAxis of AXES) {
            const renderer = host.sliceRenderers[panAxis];
            if (!renderer) continue;
            const canvas = host.sliceCanvases[panAxis];
            if (!canvas) continue;
            const scale = canvas.width / canvas.clientWidth;
            const [sdx, sdy] = renderer.canvasDeltaToSlice(dx * scale, dy * scale);
            renderer.panX += sdx;
            renderer.panY += sdy;
        }
        host.uiState.update({ panX: dx, panY: dy }); // trigger statechange
        host.scheduleSliceRender();
    };

    const stepSlice = (axis: ViewAxis, delta: number): void => {
        host.markAxisInteracted(axis);
        const current = host.uiState.state.slices[axis];
        const next = Math.max(0, Math.min(host.maxSlice(axis), current + delta));
        if (next !== current) {
            host.uiState.setSlice(axis, next);
            host.updateCrosshairSliceAxis(axis, next);
            host.renderSlice(axis);
            host.updateSliceIndicators();
            host.updatePixelInfo();
        }
    };

    for (const axis of AXES) {
        const canvas = host.sliceCanvases[axis];
        if (!canvas) continue;

        let scrolled = 0; // slices still to go, as a fraction
        bindTouchGestures(canvas, {
            dragIsMouse: () => host.roiMode || host.rulerMode || host.crosshairsEnabled || host.shouldUseBrushTool({}),
            onScroll: (dy) => {
                if (!host.volume) return;
                host.activeAxis = axis;
                // A stack takes about one and a half swipes over the view, a tall one more.
                scrolled += dy * Math.min(3, host.maxSlice(axis) / (1.5 * canvas.clientHeight));
                const steps = Math.trunc(scrolled);
                scrolled -= steps;
                if (steps !== 0) stepSlice(axis, steps);
            },
            onPinch: (factor, dx, dy) => {
                if (!host.volume) return;
                host.setZoom(host.uiState.state.zoom * factor);
                panBy(dx, dy);
            },
        }, host.globalAbort.signal);

        // Disable browser context menu/aux-click behavior inside slice canvases.
        canvas.addEventListener('contextmenu', (e) => e.preventDefault(), { signal: host.globalAbort.signal });
        canvas.addEventListener('auxclick', (e) => {
            if (e.button !== 0) e.preventDefault();
        }, { signal: host.globalAbort.signal });

        // Track active view
        canvas.addEventListener('mousedown', (e) => {
            if (e.button !== 0) {
                // Ignore other presses to avoid browser rocker gestures (left+right)
                // and middle-click autoscroll; the middle button zooms instead.
                e.preventDefault();
                if (e.button === 1 && host.volume) {
                    host.activeAxis = axis;
                    wheelZoomLastY = e.clientY;
                }
                return;
            }
            host.updateActionShortcutOverride(e);
            host.activeAxis = axis;
            host.syncThresholdRangeUI(host.uiState.state.segmentation);
            if (!host.volume) return;

            if (host.roiMode) {
                // Borrows the mouse from whichever tool is on, for one box.
                host.roiDragging = true;
                host.roiAxis = axis;
                const containerRect = host.viewportContainers[axis].getBoundingClientRect();
                host.roiStartCSS = { x: e.clientX - containerRect.left, y: e.clientY - containerRect.top };
                host.roiEndCSS = { ...host.roiStartCSS };
                host.createRoiOverlay(axis);
                return;
            }

            if (host.isNotesMode() && !host.isNotesEditorOpen()) {
                const rect = canvas.getBoundingClientRect();
                const dpr = canvas.width / canvas.clientWidth;
                const cx = (e.clientX - rect.left) * dpr;
                const cy = (e.clientY - rect.top) * dpr;
                if (host.handleNotesClick(axis, cx, cy)) {
                    return;
                }
            }

            if (host.rulerMode) {
                const rect = canvas.getBoundingClientRect();
                const dpr = canvas.width / canvas.clientWidth;
                const [sx, sy] = host.sliceRenderers[axis]!.canvasToSlice(
                    (e.clientX - rect.left) * dpr,
                    (e.clientY - rect.top) * dpr,
                );
                host.rulerMeasurements[axis] = { start: { x: sx, y: sy }, end: { x: sx, y: sy } };
                host.rulerDrawing = true;
                host.rulerDragAxis = axis;
                host.drawRulerOnView(axis);
                return;
            }

            if (host.shouldUseBrushTool(e)) {
                host.activePaintStrokeId = host.nextPaintStrokeId++;
                host.segmentationDragging = true;
                host.segmentationDragAxis = axis;
                host.paintBrushAtClient(axis, e.clientX, e.clientY, e);
                return;
            }
            if (host.shouldUseRegionGrowTool(e)) {
                void host.runRegionGrowToolAtClient(axis, e.clientX, e.clientY, e);
                return;
            }

            host.slice2DDragging = true;
            host.slice2DDidMove = false;
            host.slice2DLastX = e.clientX;
            host.slice2DLastY = e.clientY;
            host.slice2DStartX = e.clientX;
            host.slice2DStartY = e.clientY;
            host.slice2DDragAxis = axis;
        });

        // Wheel: Ctrl=zoom, plain=slice scroll
        canvas.addEventListener('wheel', (e) => {
            if (!host.volume) return;
            e.preventDefault();

            if (e.ctrlKey) {
                // Zoom
                const factor = e.deltaY > 0 ? 1 / 1.1 : 1.1;
                host.setZoom(host.uiState.state.zoom * factor);
            } else {
                // Slice scroll
                stepSlice(axis, e.deltaY > 0 ? 1 : -1);
            }
        }, { passive: false });

        // Double-click: maximize/restore
        canvas.addEventListener('dblclick', () => {
            host.toggleMaximize(axis);
        });
    }

    // Global mouse handlers (single set for all canvases)
    window.addEventListener('mousemove', (e) => {
        if (wheelZoomLastY !== null) {
            if (!(e.buttons & 4)) {
                wheelZoomLastY = null; // released outside the window
            } else {
                // Drag down to zoom in, up to zoom out (as in Dragonfly); 100 px doubles or halves the zoom.
                const dy = e.clientY - wheelZoomLastY;
                wheelZoomLastY = e.clientY;
                if (dy !== 0) host.setZoom(host.uiState.state.zoom * Math.pow(2, dy / 100));
                return;
            }
        }

        // Ruler drag
        if (host.rulerDrawing && host.rulerDragAxis) {
            const axis = host.rulerDragAxis;
            const canvas = host.sliceCanvases[axis];
            const renderer = host.sliceRenderers[axis];
            if (canvas && renderer) {
                const rect = canvas.getBoundingClientRect();
                const dpr = canvas.width / canvas.clientWidth;
                const [sx, sy] = renderer.canvasToSlice(
                    (e.clientX - rect.left) * dpr,
                    (e.clientY - rect.top) * dpr,
                );
                const m = host.rulerMeasurements[axis];
                if (m) {
                    m.end = { x: sx, y: sy };
                    host.drawRulerOnView(axis);
                }
            }
            return;
        }

        // ROI drag
        if (host.roiDragging && host.roiAxis) {
            const containerRect = host.viewportContainers[host.roiAxis].getBoundingClientRect();
            host.roiEndCSS = { x: e.clientX - containerRect.left, y: e.clientY - containerRect.top };
            host.updateRoiOverlay();
            return;
        }

        if (host.segmentationDragging && host.segmentationDragAxis) {
            host.paintBrushAtClient(host.segmentationDragAxis, e.clientX, e.clientY, e);
            return;
        }

        if (!host.slice2DDragging || !host.volume) return;

        const dx = e.clientX - host.slice2DLastX;
        const dy = e.clientY - host.slice2DLastY;
        host.slice2DLastX = e.clientX;
        host.slice2DLastY = e.clientY;

        // Check if we've moved enough to count as a drag
        if (Math.abs(e.clientX - host.slice2DStartX) > 3 || Math.abs(e.clientY - host.slice2DStartY) > 3) {
            host.slice2DDidMove = true;
        }

        if (host.slice2DDidMove) {
            if (host.crosshairsEnabled && host.slice2DDragAxis) {
                // Crosshair drag: continuously update crosshair position
                const canvas = host.sliceCanvases[host.slice2DDragAxis];
                if (canvas) {
                    const rect = canvas.getBoundingClientRect();
                    const dpr = canvas.width / canvas.clientWidth;
                    const cx = (e.clientX - rect.left) * dpr;
                    const cy = (e.clientY - rect.top) * dpr;
                    host.setCrosshairFromClick(host.slice2DDragAxis, cx, cy);
                }
            } else {
                panBy(dx, dy);
            }
        }
    }, { signal: host.globalAbort.signal });

    window.addEventListener('mouseup', (e) => {
        if (e.button === 1) {
            wheelZoomLastY = null;
            return;
        }
        host.updateActionShortcutOverride(e);
        // Ruler release
        if (host.rulerDrawing) {
            host.rulerDrawing = false;
            host.rulerDragAxis = null;
            return;
        }

        // ROI release
        if (host.roiDragging && host.roiAxis) {
            host.roiDragging = false;
            // A click without a box leaves the tool on.
            if (host.applyRoiSelection(host.roiAxis)) host.setRoiMode(false);
            host.removeRoiOverlay();
            return;
        }

        if (host.segmentationDragging) {
            host.segmentationDragging = false;
            host.segmentationDragAxis = null;
            host.activePaintStrokeId = null;
            // While painting, only the painted view is redrawn.
            host.scheduleSliceRender();
            host.updatePixelInfo();
            host.scheduleActiveRoiStatsRefresh({ force: true });
            host.schedule3DMaskSync({ immediate: true, render: true });
            return;
        }

        if (!host.slice2DDragging) return;
        host.slice2DDragging = false;

        // Click without drag: set crosshair
        if (!host.slice2DDidMove && host.crosshairsEnabled && host.volume && host.slice2DDragAxis) {
            const canvas = host.sliceCanvases[host.slice2DDragAxis];
            if (canvas) {
                const rect = canvas.getBoundingClientRect();
                const dpr = canvas.width / canvas.clientWidth;
                const cx = (e.clientX - rect.left) * dpr;
                const cy = (e.clientY - rect.top) * dpr;
                host.setCrosshairFromClick(host.slice2DDragAxis, cx, cy);
            }
        }

        host.slice2DDragAxis = null;
    }, { signal: host.globalAbort.signal });
}
