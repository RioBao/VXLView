import { MIPRenderer } from './MIPRenderer.js';
import type { MipUploadPrep } from './mipUploadPrep.js';
import { WebGLView } from './WebGLView.js';
import shaderSource from './shaders/mip.frag?raw';

/** Texture units, in the order the samplers are passed to WebGLView. */
const VOLUME = 0;
const BRICKS = 1;
const LABELS = 2;
const PALETTE = 3;

/**
 * Ray marches the volume with WebGL 2, for browsers without WebGPU. Kept
 * simple: projection modes and the mask overlay, no compositing or lighting.
 */
export class WebGLMIPRenderer extends MIPRenderer {
    readonly supportsCompositing = false;
    private readonly view: WebGLView;
    private volumeTexture: WebGLTexture | null = null;
    private brickTexture: WebGLTexture | null = null;
    private labelTexture: WebGLTexture | null = null;
    private frameCount = 0;

    constructor(canvas: HTMLCanvasElement, onLost: (message: string) => void) {
        super();
        this.view = new WebGLView(canvas, shaderSource, ['volume', 'bricks', 'labels', 'maskPalette'], onLost);
        this.view.createTexture(PALETTE, this.view.gl.TEXTURE_2D);
    }

    protected get isLost(): boolean {
        return this.view.isLost;
    }

    protected uploadTextures([nx, ny, nz]: [number, number, number], prep: MipUploadPrep): void {
        const { view } = this;
        const { gl } = view;
        const [bx, by, bz] = prep.brickGrid;
        while (gl.getError() !== gl.NO_ERROR) { /* drop errors from earlier calls */ }

        gl.deleteTexture(this.volumeTexture);
        gl.deleteTexture(this.brickTexture);
        this.volumeTexture = view.createTexture(VOLUME, gl.TEXTURE_3D, gl.LINEAR);
        gl.texImage3D(gl.TEXTURE_3D, 0, gl.R16F, nx, ny, nz, 0, gl.RED, gl.HALF_FLOAT, prep.f16);
        this.brickTexture = view.createTexture(BRICKS, gl.TEXTURE_3D);
        gl.texImage3D(gl.TEXTURE_3D, 0, gl.RG16F, bx, by, bz, 0, gl.RG, gl.HALF_FLOAT, prep.brickF16);

        const error = gl.getError();
        if (error !== gl.NO_ERROR) throw new Error(`WebGL volume upload failed (error ${error})`);
    }

    unloadVolume(): void {
        this.view.gl.deleteTexture(this.volumeTexture);
        this.view.gl.deleteTexture(this.brickTexture);
        this.volumeTexture = null;
        this.brickTexture = null;
        this.hasVolume = false;
        this.uploaded = null;
        this.clearLabelVolume();
    }

    setMaskPalette(palette: Float32Array): void {
        const { gl } = this.view;
        gl.activeTexture(gl.TEXTURE0 + PALETTE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 256, 1, 0, gl.RGBA, gl.FLOAT, palette);
    }

    uploadLabelVolume(labels: Uint8Array, [nx, ny, nz]: [number, number, number]): void {
        const { gl } = this.view;
        this.clearLabelVolume();
        this.labelTexture = this.view.createTexture(LABELS, gl.TEXTURE_3D);
        gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8UI, nx, ny, nz, 0, gl.RED_INTEGER, gl.UNSIGNED_BYTE, labels);
    }

    updateLabelRegion(
        labels: Uint8Array,
        [nx, ny]: [number, number, number],
        [x, y, z]: [number, number, number],
        [w, h, d]: [number, number, number],
    ): boolean {
        if (!this.labelTexture) return false;
        const { gl } = this.view;
        gl.activeTexture(gl.TEXTURE0 + LABELS);
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, nx);
        gl.pixelStorei(gl.UNPACK_IMAGE_HEIGHT, ny);
        gl.texSubImage3D(gl.TEXTURE_3D, 0, x, y, z, w, h, d, gl.RED_INTEGER, gl.UNSIGNED_BYTE, labels, x + nx * (y + ny * z));
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
        gl.pixelStorei(gl.UNPACK_IMAGE_HEIGHT, 0);
        return true;
    }

    clearLabelVolume(): void {
        this.view.gl.deleteTexture(this.labelTexture);
        this.labelTexture = null;
    }

    render(): void {
        const { view, orientation } = this;
        const { gl } = view;
        const { width, height } = gl.canvas;
        if (!this.hasVolume || view.isLost || width <= 0 || height <= 0) return;

        gl.uniform2f(view.uniform('canvasSize'), width, height);
        gl.uniformMatrix3fv(view.uniform('camera'), false, [...orientation.right, ...orientation.up, ...orientation.fwd]);
        gl.uniform1f(view.uniform('viewScale'), this.distance);
        gl.uniform2f(view.uniform('pan'), this.panX, this.panY);
        gl.uniform2f(view.uniform('window'), this.displayMin, this.displayMax);
        gl.uniform1f(view.uniform('gamma'), this.gamma);
        gl.uniform3f(view.uniform('dims'), this.dimX, this.dimY, this.dimZ);
        gl.uniform3f(view.uniform('spacing'), this.spacingX, this.spacingY, this.spacingZ);
        gl.uniform1i(view.uniform('numSteps'), this.numSteps);
        gl.uniform1i(view.uniform('renderMode'), this.renderMode);
        gl.uniform1f(view.uniform('frame'), ++this.frameCount);
        gl.uniform1i(view.uniform('maskEnabled'), Number(this.maskOverlayEnabled && this.labelTexture !== null));
        gl.uniform1f(view.uniform('maskOpacity'), this.maskOverlayOpacity);
        view.draw();
    }

    clear(): void {
        this.view.clear();
    }
}
