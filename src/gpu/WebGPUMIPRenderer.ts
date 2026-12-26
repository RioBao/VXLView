import type { WebGPUContext } from './WebGPUContext.js';
import { MIPRenderer, clamp01 } from './MIPRenderer.js';
import type { SliceData } from '../types.js';
import { toFloat16, type MipUploadPrep } from './mipUploadPrep.js';
import shaderSource from './shaders/mip.wgsl?raw';

/** Edge of the bricks in the "has any label" map used to skip empty space. */
const LABEL_BRICK = 8;

function labelBrickGrid(dims: [number, number, number]): [number, number, number] {
    return [Math.ceil(dims[0] / LABEL_BRICK), Math.ceil(dims[1] / LABEL_BRICK), Math.ceil(dims[2] / LABEL_BRICK)];
}

/** Ray marches the volume with WebGPU. */
export class WebGPUMIPRenderer extends MIPRenderer {
    private gpu: WebGPUContext;
    private ctx: GPUCanvasContext;
    private pipeline: GPURenderPipeline;
    private uniformBuffer: GPUBuffer;
    private volumeTexture: GPUTexture | null = null;
    private readonly volumeSampler: GPUSampler;
    private bindGroup: GPUBindGroup | null = null;
    private bindGroupLayout: GPUBindGroupLayout;
    private brickTexture: GPUTexture | null = null;
    private labelTexture: GPUTexture | null = null;
    private labelTextureDims: [number, number, number] = [0, 0, 0];
    private labelBrickTexture: GPUTexture | null = null;
    private labelBrickTextureDims: [number, number, number] = [0, 0, 0];
    /** CPU copy of the label brick map, so region updates only rescan their bricks. */
    private labelBrickData: Uint8Array | null = null;
    private maskPaletteTexture: GPUTexture | null = null;
    private clipTexture: GPUTexture | null = null;
    private maskPaletteBytes = new Uint8Array(256 * 4);
    constructor(gpu: WebGPUContext, canvas: HTMLCanvasElement) {
        super(canvas);
        this.gpu = gpu;
        this.ctx = gpu.configureCanvas(canvas);

        const device = gpu.device;
        const shaderModule = device.createShaderModule({ code: shaderSource });

        this.uniformBuffer = device.createBuffer({
            size: 128,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.volumeSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

        this.bindGroupLayout = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
                { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'uint', viewDimension: '3d' } },
                { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
                { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'uint', viewDimension: '3d' } },
                { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
            ],
        });

        const pipelineLayout = device.createPipelineLayout({
            bindGroupLayouts: [this.bindGroupLayout],
        });

        this.pipeline = device.createRenderPipeline({
            layout: pipelineLayout,
            vertex: { module: shaderModule, entryPoint: 'vs' },
            fragment: {
                module: shaderModule,
                entryPoint: 'fs',
                targets: [{ format: gpu.preferredFormat }],
            },
            primitive: { topology: 'triangle-list' },
        });

        this.maskPaletteTexture = device.createTexture({
            size: [256, 1, 1],
            format: 'rgba8unorm',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        this.setMaskPalette(this.createDefaultMaskPalette());
        this.clearLabelVolume();
        this.setClipSlice({ data: new Uint8Array(1), width: 1, height: 1 });
    }

    protected get isLost(): boolean {
        return this.gpu.isLost;
    }

    protected uploadTextures([nx, ny, nz]: [number, number, number], prep: MipUploadPrep): void {
        const device = this.gpu.device;
        const { f16, brickF16, brickGrid } = prep;
        const [bgx, bgy, bgz] = brickGrid;

        this.volumeTexture?.destroy();
        this.brickTexture?.destroy();
        // Volume texture (r16float for predictable VRAM on very large datasets)
        this.volumeTexture = device.createTexture({
            size: [nx, ny, nz],
            format: 'r16float',
            dimension: '3d',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        device.queue.writeTexture(
            { texture: this.volumeTexture },
            f16.buffer,
            { offset: f16.byteOffset, bytesPerRow: nx * 2, rowsPerImage: ny },
            [nx, ny, nz],
        );

        // Brick min/max texture (rg16float) — used for empty-space skipping
        this.brickTexture = device.createTexture({
            size: [bgx, bgy, bgz],
            format: 'rg16float',
            dimension: '3d',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        device.queue.writeTexture(
            { texture: this.brickTexture },
            brickF16.buffer,
            { offset: brickF16.byteOffset, bytesPerRow: bgx * 4, rowsPerImage: bgy },
            [bgx, bgy, bgz],
        );

        this.contentChanged = true;
        this.rebuildBindGroup();
    }

    /** Drop the currently uploaded 3D volume resources but keep renderer state alive. */
    unloadVolume(): void {
        this.volumeTexture?.destroy();
        this.volumeTexture = null;
        this.brickTexture?.destroy();
        this.brickTexture = null;
        this.bindGroup = null;
        this.hasVolume = false;
        this.uploaded = null;
        this.clearLabelVolume();
    }

    /** Rebuild bind group (after a texture change) */
    private rebuildBindGroup(): void {
        if (!this.volumeTexture
            || !this.brickTexture
            || !this.labelTexture
            || !this.labelBrickTexture
            || !this.maskPaletteTexture
            || !this.clipTexture) {
            return;
        }
        this.bindGroup = this.gpu.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: this.uniformBuffer } },
                { binding: 1, resource: this.volumeTexture.createView() },
                { binding: 2, resource: this.volumeSampler },
                { binding: 3, resource: this.brickTexture.createView() },
                { binding: 4, resource: this.labelTexture.createView() },
                { binding: 5, resource: this.maskPaletteTexture.createView() },
                { binding: 6, resource: this.labelBrickTexture.createView() },
                { binding: 7, resource: this.clipTexture.createView() },
            ],
        });
    }

    setClipSlice({ data, width, height }: SliceData): void {
        const { device } = this.gpu;
        if (this.clipTexture?.width !== width || this.clipTexture.height !== height) {
            this.clipTexture?.destroy();
            this.clipTexture = device.createTexture({
                size: [width, height],
                format: 'r16float',
                usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            this.rebuildBindGroup();
        }
        device.queue.writeTexture({ texture: this.clipTexture }, toFloat16(data).buffer, { bytesPerRow: width * 2 }, [width, height]);
        this.contentChanged = true;
    }

    private createDefaultMaskPalette(): Float32Array {
        const palette = new Float32Array(256 * 4);
        for (let i = 0; i < 256; i++) {
            const base = i * 4;
            palette[base] = 1.0;
            palette[base + 1] = 0.0;
            palette[base + 2] = 0.0;
            palette[base + 3] = i === 0 ? 0.0 : 1.0;
        }
        return palette;
    }

    private ensureLabelTexture(dims: [number, number, number]): void {
        const [nx, ny, nz] = dims;
        if (nx <= 0 || ny <= 0 || nz <= 0) return;
        if (this.labelTexture
            && this.labelTextureDims[0] === nx
            && this.labelTextureDims[1] === ny
            && this.labelTextureDims[2] === nz) {
            return;
        }
        this.labelTexture?.destroy();
        this.labelTexture = this.gpu.device.createTexture({
            size: [nx, ny, nz],
            format: 'r8uint',
            dimension: '3d',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        this.labelTextureDims = [nx, ny, nz];
        this.rebuildBindGroup();
    }

    private ensureLabelBrickTexture(dims: [number, number, number]): void {
        const [nx, ny, nz] = dims;
        if (nx <= 0 || ny <= 0 || nz <= 0) return;
        if (this.labelBrickTexture
            && this.labelBrickTextureDims[0] === nx
            && this.labelBrickTextureDims[1] === ny
            && this.labelBrickTextureDims[2] === nz) {
            return;
        }
        this.labelBrickTexture?.destroy();
        this.labelBrickTexture = this.gpu.device.createTexture({
            size: [nx, ny, nz],
            format: 'r8uint',
            dimension: '3d',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        this.labelBrickTextureDims = [nx, ny, nz];
        this.rebuildBindGroup();
    }

    setMaskPalette(palette: Float32Array): void {
        if (!this.maskPaletteTexture) return;
        const required = 256 * 4;
        if (palette.length < required) return;
        for (let i = 0; i < required; i++) {
            this.maskPaletteBytes[i] = Math.round(clamp01(palette[i]) * 255);
        }
        this.gpu.device.queue.writeTexture(
            { texture: this.maskPaletteTexture },
            this.maskPaletteBytes.buffer,
            { offset: this.maskPaletteBytes.byteOffset, bytesPerRow: 256 * 4, rowsPerImage: 1 },
            [256, 1, 1],
        );
        this.contentChanged = true;
    }

    uploadLabelVolume(labels: Uint8Array, dims: [number, number, number]): void {
        const [nx, ny, nz] = dims;
        if (nx <= 0 || ny <= 0 || nz <= 0) return;
        if (labels.length !== nx * ny * nz) {
            throw new Error(`Label volume length mismatch: expected ${nx * ny * nz}, got ${labels.length}`);
        }

        this.ensureLabelTexture(dims);
        if (!this.labelTexture) return;

        this.gpu.device.queue.writeTexture(
            { texture: this.labelTexture },
            labels.buffer,
            { offset: labels.byteOffset, bytesPerRow: nx, rowsPerImage: ny },
            [nx, ny, nz],
        );

        const [bgx, bgy, bgz] = labelBrickGrid(dims);
        this.labelBrickData = new Uint8Array(bgx * bgy * bgz);
        this.updateLabelBricks(labels, dims, [0, 0, 0], [nx, ny, nz]);
    }

    /**
     * Re-upload only the box [origin, origin + size) of a label volume already
     * uploaded with these dims (`labels` is the whole volume). Returns false if
     * a full upload is needed instead.
     */
    updateLabelRegion(
        labels: Uint8Array,
        dims: [number, number, number],
        origin: [number, number, number],
        size: [number, number, number],
    ): boolean {
        const [nx, ny, nz] = dims;
        if (!this.labelTexture || !this.labelBrickData
            || this.labelTextureDims[0] !== nx || this.labelTextureDims[1] !== ny || this.labelTextureDims[2] !== nz) {
            return false;
        }
        const [x0, y0, z0] = origin;
        const [w, h, d] = size;
        if (w <= 0 || h <= 0 || d <= 0) return true;
        this.gpu.device.queue.writeTexture(
            { texture: this.labelTexture, origin: [x0, y0, z0] },
            labels.buffer,
            { offset: labels.byteOffset + x0 + y0 * nx + z0 * nx * ny, bytesPerRow: nx, rowsPerImage: ny },
            [w, h, d],
        );
        this.updateLabelBricks(labels, dims, origin, size);
        return true;
    }

    /** Recompute the 8³ "has any label" bricks overlapping a box and upload the brick map. */
    private updateLabelBricks(
        labels: Uint8Array,
        dims: [number, number, number],
        origin: [number, number, number],
        size: [number, number, number],
    ): void {
        const brickData = this.labelBrickData;
        if (!brickData) return;
        this.contentChanged = true;
        const [nx, ny, nz] = dims;
        const [bgx, bgy, bgz] = labelBrickGrid(dims);
        const B = LABEL_BRICK;
        const bx0 = Math.floor(origin[0] / B), bx1 = Math.floor((origin[0] + size[0] - 1) / B);
        const by0 = Math.floor(origin[1] / B), by1 = Math.floor((origin[1] + size[1] - 1) / B);
        const bz0 = Math.floor(origin[2] / B), bz1 = Math.floor((origin[2] + size[2] - 1) / B);
        for (let bz = bz0; bz <= bz1; bz++) {
            for (let by = by0; by <= by1; by++) {
                for (let bx = bx0; bx <= bx1; bx++) {
                    const x0 = bx * B, x1 = Math.min(x0 + B, nx);
                    const y0 = by * B, y1 = Math.min(y0 + B, ny);
                    const z0 = bz * B, z1 = Math.min(z0 + B, nz);
                    let hasLabel = false;
                    outer: for (let z = z0; z < z1; z++) {
                        for (let y = y0; y < y1; y++) {
                            const row = z * nx * ny + y * nx;
                            for (let x = x0; x < x1; x++) {
                                if (labels[row + x] !== 0) { hasLabel = true; break outer; }
                            }
                        }
                    }
                    brickData[(bz * bgy + by) * bgx + bx] = hasLabel ? 1 : 0;
                }
            }
        }
        this.ensureLabelBrickTexture([bgx, bgy, bgz]);
        if (this.labelBrickTexture) {
            this.gpu.device.queue.writeTexture(
                { texture: this.labelBrickTexture },
                brickData.buffer,
                { offset: 0, bytesPerRow: bgx, rowsPerImage: bgy },
                [bgx, bgy, bgz],
            );
        }
    }

    clearLabelVolume(): void {
        this.labelBrickData = null;
        this.contentChanged = true;
        const empty = new Uint8Array(1);
        this.ensureLabelTexture([1, 1, 1]);
        if (this.labelTexture) {
            this.gpu.device.queue.writeTexture(
                { texture: this.labelTexture },
                empty.buffer,
                { offset: 0, bytesPerRow: 1, rowsPerImage: 1 },
                [1, 1, 1],
            );
        }
        this.ensureLabelBrickTexture([1, 1, 1]);
        if (this.labelBrickTexture) {
            this.gpu.device.queue.writeTexture(
                { texture: this.labelBrickTexture },
                empty.buffer,
                { offset: 0, bytesPerRow: 1, rowsPerImage: 1 },
                [1, 1, 1],
            );
        }
    }

    protected drawFrame(uniforms: Float32Array): void {
        const { device } = this.gpu;
        device.queue.writeBuffer(this.uniformBuffer, 0, uniforms.buffer, uniforms.byteOffset, uniforms.byteLength);

        const encoder = device.createCommandEncoder();
        const textureView = this.ctx.getCurrentTexture().createView();

        const pass = encoder.beginRenderPass({
            colorAttachments: [{
                view: textureView,
                clearValue: { r: 0.039, g: 0.051, b: 0.075, a: 1 },
                loadOp: 'clear',
                storeOp: 'store',
            }],
        });

        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.bindGroup!);
        pass.draw(3);
        pass.end();

        device.queue.submit([encoder.finish()]);
    }

    protected frameDone(): Promise<unknown> {
        return this.gpu.device.queue.onSubmittedWorkDone();
    }

    /** Clear to the 3D viewport background tone */
    clear(): void {
        if (this.gpu.isLost) return;
        const canvas = this.ctx.canvas;
        if (canvas.width <= 0 || canvas.height <= 0) return;
        const encoder = this.gpu.device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
            colorAttachments: [{
                view: this.ctx.getCurrentTexture().createView(),
                clearValue: { r: 0.039, g: 0.051, b: 0.075, a: 1 },
                loadOp: 'clear',
                storeOp: 'store',
            }],
        });
        pass.end();
        this.gpu.device.queue.submit([encoder.finish()]);
    }

    destroy(): void {
        this.unloadVolume();
        this.labelTexture?.destroy();
        this.labelTexture = null;
        this.labelBrickTexture?.destroy();
        this.labelBrickTexture = null;
        this.maskPaletteTexture?.destroy();
        this.maskPaletteTexture = null;
        this.clipTexture?.destroy();
        this.clipTexture = null;
        this.uniformBuffer.destroy();
    }
}

