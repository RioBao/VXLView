import type { MaskTypedArray, SliceData, VoxelTypedArray } from '../types.js';
import { SliceRenderer } from './SliceRenderer.js';
import { WebGLView } from './WebGLView.js';
import shaderSource from './shaders/slice.frag?raw';

/** Texture units, in the order the samplers are passed to WebGLView. */
const SLICE = 0;
const MASK = 1;
const PALETTE = 2;

/** Draws slices with WebGL 2, for browsers without WebGPU. */
export class WebGLSliceRenderer extends SliceRenderer {
    private readonly view: WebGLView;
    private dataWidth = 0;
    private dataHeight = 0;
    private dataIsFloat = false;
    private hasData = false;
    private hasMask = false;

    constructor(canvas: HTMLCanvasElement, onLost: (message: string) => void) {
        super(canvas);
        this.view = new WebGLView(canvas, shaderSource, ['sliceData', 'maskData', 'maskPalette'], onLost);
        for (const unit of [SLICE, MASK, PALETTE]) {
            this.view.createTexture(unit, this.view.gl.TEXTURE_2D);
        }
    }

    updateSlice(slice: SliceData): void {
        const { data, width, height } = slice;
        const sliceWidth = slice.displayWidth ?? width;
        const sliceHeight = slice.displayHeight ?? height;
        // A mask uploaded for another slice size would be indexed out of step.
        if (sliceWidth !== this.sliceWidth || sliceHeight !== this.sliceHeight) this.hasMask = false;
        this.sliceWidth = sliceWidth;
        this.sliceHeight = sliceHeight;
        this.dataWidth = width;
        this.dataHeight = height;
        this.dataIsFloat = data instanceof Float32Array;
        this.upload(SLICE, data, width, height);
        this.hasData = true;
    }

    updateMask(maskData: MaskTypedArray | null): void {
        this.hasMask = !!maskData && maskData.length === this.sliceWidth * this.sliceHeight;
        if (maskData && this.hasMask) this.upload(MASK, maskData, this.sliceWidth, this.sliceHeight);
    }

    /** Upload an array as an integer texture; floats go up as their raw bits. */
    private upload(unit: number, data: VoxelTypedArray | MaskTypedArray, width: number, height: number): void {
        const { gl } = this.view;
        gl.activeTexture(gl.TEXTURE0 + unit);
        const [format, type, texels] = data instanceof Uint8Array ? [gl.R8UI, gl.UNSIGNED_BYTE, data]
            : data instanceof Uint16Array ? [gl.R16UI, gl.UNSIGNED_SHORT, data]
                : [gl.R32UI, gl.UNSIGNED_INT, new Uint32Array(data.buffer, data.byteOffset, data.length)];
        gl.texImage2D(gl.TEXTURE_2D, 0, format, width, height, 0, gl.RED_INTEGER, type, texels);
    }

    setMaskPalette(palette: Float32Array): void {
        const { gl } = this.view;
        gl.activeTexture(gl.TEXTURE0 + PALETTE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 256, 1, 0, gl.RGBA, gl.FLOAT, palette);
    }

    render(): void {
        const { view, canvas } = this;
        if (!this.hasData || view.isLost || canvas.width <= 0 || canvas.height <= 0) return;

        const { gl } = view;
        gl.uniform2f(view.uniform('window'), this.windowMin, this.windowMax);
        gl.uniform2f(view.uniform('sliceSize'), this.sliceWidth, this.sliceHeight);
        gl.uniform2f(view.uniform('dataSize'), this.dataWidth, this.dataHeight);
        gl.uniform1i(view.uniform('dataIsFloat'), Number(this.dataIsFloat));
        gl.uniform2f(view.uniform('canvasSize'), canvas.width, canvas.height);
        gl.uniform1f(view.uniform('zoom'), this.zoom);
        gl.uniform2f(view.uniform('pan'), this.panX, this.panY);
        gl.uniform1i(view.uniform('rotationQuarter'), this.rotationQuarter);
        gl.uniform2f(view.uniform('crosshair'), this.crosshairX, this.crosshairY);
        gl.uniform1i(view.uniform('crosshairEnabled'), Number(this.crosshairEnabled));
        gl.uniform1i(view.uniform('maskEnabled'), Number(this.maskOverlayEnabled && this.hasMask));
        gl.uniform1f(view.uniform('maskOpacity'), this.maskOverlayOpacity);
        gl.uniform3fv(view.uniform('maskColor'), this.maskOverlayColor);
        view.draw();
    }

    clear(): void {
        this.view.clear();
    }
}
