import type { MaskTypedArray, SliceData } from '../types.js';

/**
 * Renders a 2D slice to a canvas, with zoom, pan, aspect-correct fitting,
 * crosshair and mask overlay. This base class holds the view state and the
 * canvas/slice geometry; WebGPUSliceRenderer and WebGLSliceRenderer draw it.
 */
export abstract class SliceRenderer {
    protected windowMin = 0;
    protected windowMax = 255;
    protected sliceWidth = 0;
    protected sliceHeight = 0;

    // Zoom/pan (shared across views via ViewerApp)
    zoom = 1.0;
    panX = 0;  // in slice pixel units
    panY = 0;

    // Crosshair (in slice pixel coords, -1 = disabled)
    crosshairX = -1;
    crosshairY = -1;
    crosshairEnabled = false;
    protected rotationQuarter = 0; // 0,1,2,3 = 0,90,180,270 clockwise

    // Segmentation overlay
    maskOverlayEnabled = false;
    maskOverlayOpacity = 0.4;
    maskOverlayColor: [number, number, number] = [1.0, 0.0, 0.0];

    constructor(protected readonly canvas: HTMLCanvasElement) {}

    /**
     * Upload new slice data to the GPU. Only needed when the slice content
     * changed: zoom, pan, window and crosshair are applied by render().
     */
    abstract updateSlice(slice: SliceData): void;

    /**
     * Upload the mask for the current slice (same size as the slice at full
     * resolution), or null for none. Only needed when the mask content changed.
     */
    abstract updateMask(maskData: MaskTypedArray | null): void;

    /** Upload per-class overlay palette as [r,g,b,a] * 256 entries. */
    abstract setMaskPalette(palette: Float32Array): void;

    /** Render the current slice to the canvas */
    abstract render(): void;

    /** Clear the canvas to the viewport background */
    abstract clear(): void;

    /** Set window/level range */
    setWindow(min: number, max: number): void {
        this.windowMin = min;
        this.windowMax = max;
    }

    /** Set rotation in 90deg clockwise steps */
    setRotationQuarter(quarterTurns: number): void {
        this.rotationQuarter = ((quarterTurns % 4) + 4) % 4;
    }

    /** Get current window range */
    getWindow(): [number, number] {
        return [this.windowMin, this.windowMax];
    }

    /** Convert canvas pixel coordinates to slice pixel coordinates */
    canvasToSlice(canvasX: number, canvasY: number): [number, number] {
        const cw = this.canvas.width;
        const ch = this.canvas.height;
        const w = this.sliceWidth;
        const h = this.sliceHeight;
        if (w === 0 || h === 0) return [-1, -1];

        const fitScale = Math.min(cw / w, ch / h);
        const [rx, ry] = this.rotateCanvasDelta(
            canvasX - cw / 2,
            canvasY - ch / 2,
            (4 - this.rotationQuarter) % 4,
        );
        const sx = rx / (fitScale * this.zoom) - this.panX + w / 2;
        const sy = ry / (fitScale * this.zoom) - this.panY + h / 2;
        return [sx, sy];
    }

    /** Convert slice pixel coordinates to canvas pixel coordinates */
    sliceToCanvas(sliceX: number, sliceY: number): [number, number] {
        const cw = this.canvas.width;
        const ch = this.canvas.height;
        const w = this.sliceWidth;
        const h = this.sliceHeight;
        if (w === 0 || h === 0) return [-1, -1];

        const fitScale = Math.min(cw / w, ch / h);
        const rx = (sliceX + this.panX - w / 2) * fitScale * this.zoom;
        const ry = (sliceY + this.panY - h / 2) * fitScale * this.zoom;
        const [dx, dy] = this.rotateCanvasDelta(rx, ry, this.rotationQuarter);
        return [dx + cw / 2, dy + ch / 2];
    }

    /** Convert canvas pixel delta to slice pixel delta (for pan) */
    canvasDeltaToSlice(dx: number, dy: number): [number, number] {
        const cw = this.canvas.width;
        const ch = this.canvas.height;
        const w = this.sliceWidth;
        const h = this.sliceHeight;
        if (w === 0 || h === 0) return [0, 0];

        const fitScale = Math.min(cw / w, ch / h);
        const [rdx, rdy] = this.rotateCanvasDelta(dx, dy, (4 - this.rotationQuarter) % 4);
        return [rdx / (fitScale * this.zoom), rdy / (fitScale * this.zoom)];
    }

    /** Canvas (backing) pixels per slice pixel at the current zoom. */
    getCanvasPixelsPerSlicePixel(): number {
        const w = this.sliceWidth;
        const h = this.sliceHeight;
        if (w === 0 || h === 0) return 0;
        return Math.min(this.canvas.width / w, this.canvas.height / h) * this.zoom;
    }

    /** Get slice dimensions */
    getSliceDimensions(): [number, number] {
        return [this.sliceWidth, this.sliceHeight];
    }

    private rotateCanvasDelta(x: number, y: number, quarterTurns: number): [number, number] {
        switch (((quarterTurns % 4) + 4) % 4) {
            case 1: return [-y, x];
            case 2: return [-x, -y];
            case 3: return [y, -x];
            default: return [x, y];
        }
    }
}
