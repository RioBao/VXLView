import { MIPRenderer } from './MIPRenderer.js';
import type { SliceData } from '../types.js';
import type { MipUploadPrep } from './mipUploadPrep.js';
import { WebGLView } from './WebGLView.js';
import shaderSource from './shaders/mip.frag?raw';

/** Texture units, in the order the samplers are passed to WebGLView. */
const VOLUME = 0;
const BRICKS = 1;
const LABELS = 2;
const PALETTE = 3;
const CLIP_SLICE = 4;

/** Ray marches the volume with WebGL 2, for browsers without WebGPU. */
export class WebGLMIPRenderer extends MIPRenderer {
    private readonly view: WebGLView;
    private volumeTexture: WebGLTexture | null = null;
    private brickTexture: WebGLTexture | null = null;
    private labelTexture: WebGLTexture | null = null;

    constructor(canvas: HTMLCanvasElement, onLost: (message: string) => void) {
        super(canvas);
        this.view = new WebGLView(canvas, shaderSource, ['volume', 'bricks', 'labels', 'maskPalette', 'clipSlice'], onLost);
        this.view.createTexture(PALETTE, this.view.gl.TEXTURE_2D);
        this.view.createTexture(CLIP_SLICE, this.view.gl.TEXTURE_2D, this.view.gl.LINEAR);
        const { gl } = this.view;
        gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, gl.createBuffer()); // the shader's Uniforms block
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

        this.contentChanged = true;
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
        this.contentChanged = true;
    }

    setClipSlice({ data, width, height }: SliceData): void {
        const { gl } = this.view;
        gl.activeTexture(gl.TEXTURE0 + CLIP_SLICE);
        const values = data instanceof Float32Array ? data : new Float32Array(data);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, width, height, 0, gl.RED, gl.FLOAT, values);
        this.contentChanged = true;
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
        this.contentChanged = true;
        return true;
    }

    clearLabelVolume(): void {
        this.view.gl.deleteTexture(this.labelTexture);
        this.labelTexture = null;
        this.contentChanged = true;
    }

    protected drawFrame(uniforms: Float32Array): void {
        const { gl } = this.view;
        gl.bufferData(gl.UNIFORM_BUFFER, uniforms, gl.DYNAMIC_DRAW);
        gl.uniform1i(this.view.uniform('hasLabels'), Number(this.labelTexture !== null));
        this.view.draw();
    }

    protected async frameDone(): Promise<void> {
        const { gl } = this.view;
        const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (!fence) return;
        gl.flush();
        while (gl.clientWaitSync(fence, 0, 0) === gl.TIMEOUT_EXPIRED) await new Promise(resolve => setTimeout(resolve, 2));
        gl.deleteSync(fence);
    }

    clear(): void {
        this.view.clear();
    }
}
