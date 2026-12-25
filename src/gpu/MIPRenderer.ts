import type { WebGPUContext } from './WebGPUContext.js';
import type { VolumeData } from '../data/VolumeData.js';
import type { VoxelDataType } from '../types.js';
import { TransferFunction, TF_PRESETS, type TFPreset } from './TransferFunction.js';
import type { MipUploadPrep } from './mipUploadPrep.js';
import MipUploadWorker from './mipUploadWorker.ts?worker';
import shaderSource from './shaders/mip.wgsl?raw';
import { CameraOrientation } from './CameraOrientation.js';

/** Edge of the bricks in the "has any label" map used to skip empty space. */
const LABEL_BRICK = 8;

function labelBrickGrid(dims: [number, number, number]): [number, number, number] {
    return [Math.ceil(dims[0] / LABEL_BRICK), Math.ceil(dims[1] / LABEL_BRICK), Math.ceil(dims[2] / LABEL_BRICK)];
}

const DEFAULT_AZIMUTH = 30 * Math.PI / 180;
const DEFAULT_ELEVATION = 20 * Math.PI / 180;

/** Quality presets matching the old viewer */
export interface MIPQuality {
    numSteps: number;
}

export const MIP_QUALITY: Record<string, MIPQuality> = {
    low: { numSteps: 200 },
    medium: { numSteps: 800 },
    high: { numSteps: 1600 },
};

/** Render mode constants */
export const RENDER_MODE = {
    MIP: 0,
    MinIP: 1,
    Average: 2,
    Compositing: 3,
} as const;

// fp16 conversion lives in ./mipUploadPrep.ts so the Worker can reuse it.

function clamp01(value: number): number {
    if (!Number.isFinite(value)) return 0;
    return Math.max(0, Math.min(1, value));
}

/**
 * Renders a 3D volume using ray marching with multiple rendering modes.
 * Supports MIP, MinIP, Average, and Compositing (DVR) with transfer function.
 * Uses hardware-filtered 3D texture and Blinn-Phong lighting.
 */
export class MIPRenderer {
    private gpu: WebGPUContext;
    private ctx: GPUCanvasContext;
    private pipeline: GPURenderPipeline;
    private uniformBuffer: GPUBuffer;
    private volumeTexture: GPUTexture | null = null;
    private volumeSampler: GPUSampler | null = null;
    private transferFunction: TransferFunction;
    private bindGroup: GPUBindGroup | null = null;
    private bindGroupLayout: GPUBindGroupLayout;
    private brickTexture: GPUTexture | null = null;
    private brickSampler: GPUSampler | null = null;
    private labelTexture: GPUTexture | null = null;
    private labelTextureDims: [number, number, number] = [0, 0, 0];
    private labelBrickTexture: GPUTexture | null = null;
    private labelBrickTextureDims: [number, number, number] = [0, 0, 0];
    /** CPU copy of the label brick map, so region updates only rescan their bricks. */
    private labelBrickData: Uint8Array | null = null;
    private maskPaletteTexture: GPUTexture | null = null;
    private maskPaletteBytes = new Uint8Array(256 * 4);
    private brickGridX = 0;
    private brickGridY = 0;
    private brickGridZ = 0;
    private maskOverlayEnabled = false;
    private maskOverlayOpacity = 0.4;
    private hasVolume = false;
    private uploadSeq = 0;
    private frameCount = 0;
    /** Pre-allocated uniform staging buffer, reused every render. */
    private readonly uniformStaging = new Float32Array(44);

    // Camera state
    readonly orientation = CameraOrientation.fromEuler(DEFAULT_AZIMUTH, DEFAULT_ELEVATION, 0);
    distance = 0.75;
    panX = 0;
    panY = 0;

    // Display
    displayMin = 0;
    displayMax = 1;
    gamma = 1.0;

    // Volume info
    private dimX = 0;
    private dimY = 0;
    private dimZ = 0;
    private spacingX = 1;
    private spacingY = 1;
    private spacingZ = 1;

    // Quality
    private numSteps = MIP_QUALITY.low.numSteps;

    // Render mode (0=MIP, 1=MinIP, 2=Average, 3=Compositing)
    private renderMode = 0;
    private opacityScale = 1.0;

    // Lighting (Phase 2)
    private ambient = 0.2;
    private diffuse = 0.7;
    private specular = 0.3;
    private shininess = 32.0;
    private lightingEnabled = 1.0;

    constructor(gpu: WebGPUContext, canvas: HTMLCanvasElement) {
        this.gpu = gpu;
        this.ctx = gpu.configureCanvas(canvas);

        const device = gpu.device;
        const shaderModule = device.createShaderModule({ code: shaderSource });

        // 32 floats x 4 bytes = 128 bytes
        this.uniformBuffer = device.createBuffer({
            size: 176,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.transferFunction = new TransferFunction(device);

        this.bindGroupLayout = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
                { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
                { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
                { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
                { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'uint', viewDimension: '3d' } },
                { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
                { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'uint', viewDimension: '3d' } },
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
    }

    /**
     * Upload volume data to GPU as a 3D texture, running fp16 conversion + brick
     * min/max scan in a Worker so the main thread stays responsive. Resolves
     * true once the textures are written, or false if a newer upload started
     * meanwhile (so a slow earlier upload, e.g. a loading preview, can never
     * replace a later one) or the device was lost.
     */
    async uploadVolumeAsync(volume: VolumeData): Promise<boolean> {
        const seq = ++this.uploadSeq;
        const prep = await this.runPrepWorker(volume);
        if (this.gpu.isLost || seq !== this.uploadSeq) return false;
        this.applyPreparedTextures(volume, prep);
        return true;
    }

    /** Apply the prepared fp16 voxel + brick min/max byte arrays to GPU textures. */
    private applyPreparedTextures(volume: VolumeData, prep: MipUploadPrep): void {
        const device = this.gpu.device;
        const [nx, ny, nz] = volume.dimensions;
        const [sx, sy, sz] = volume.spacing;

        this.dimX = nx;
        this.dimY = ny;
        this.dimZ = nz;
        this.spacingX = sx;
        this.spacingY = sy;
        this.spacingZ = sz;
        this.displayMin = volume.min;
        this.displayMax = volume.max;

        // Clear previous resources first so failed uploads do not leave stale textures bound.
        this.unloadVolume();

        try {
            const { f16, brickF16, brickGrid } = prep;
            const [bgx, bgy, bgz] = brickGrid;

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

            this.volumeSampler = device.createSampler({
                magFilter: 'linear',
                minFilter: 'linear',
            });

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

            this.brickSampler = device.createSampler({
                magFilter: 'nearest',
                minFilter: 'nearest',
            });
            this.brickGridX = bgx;
            this.brickGridY = bgy;
            this.brickGridZ = bgz;

            this.rebuildBindGroup();
            this.hasVolume = true;
        } catch (error) {
            this.unloadVolume();
            throw error;
        }
    }

    /**
     * Run the fp16 + brick min/max prep on a Worker. Sends a copy of the
     * volume's native voxel buffer (so the original isn't detached) and
     * receives transferable result buffers. The copy stays in the source
     * dtype: widening uint16 to Float32 here would double peak memory.
     */
    private runPrepWorker(volume: VolumeData): Promise<MipUploadPrep> {
        return new Promise((resolve, reject) => {
            const worker = new MipUploadWorker();

            const rawData = volume.data.slice().buffer as ArrayBuffer;
            const dataType: VoxelDataType = volume.data instanceof Uint8Array ? 'uint8'
                : volume.data instanceof Uint16Array ? 'uint16' : 'float32';
            const dims = volume.dimensions;

            worker.onmessage = (e: MessageEvent<{ type: string; f16?: ArrayBuffer; brickF16?: ArrayBuffer; brickGrid?: [number, number, number]; message?: string }>) => {
                const msg = e.data;
                if (msg.type === 'done' && msg.f16 && msg.brickF16 && msg.brickGrid) {
                    worker.terminate();
                    resolve({
                        f16: new Uint16Array(msg.f16),
                        brickF16: new Uint16Array(msg.brickF16),
                        brickGrid: msg.brickGrid,
                    });
                } else if (msg.type === 'error') {
                    worker.terminate();
                    reject(new Error(msg.message ?? 'MIP upload prep worker failed'));
                }
            };
            worker.onerror = (e) => {
                worker.terminate();
                reject(new Error(`MIP upload prep worker error: ${e.message}`));
            };

            worker.postMessage({ type: 'prep', rawData, dataType, dims }, [rawData]);
        });
    }

    /** Drop the currently uploaded 3D volume resources but keep renderer state alive. */
    unloadVolume(): void {
        this.volumeTexture?.destroy();
        this.volumeTexture = null;
        this.volumeSampler = null;
        this.brickTexture?.destroy();
        this.brickTexture = null;
        this.brickSampler = null;
        this.bindGroup = null;
        this.hasVolume = false;
        this.brickGridX = 0;
        this.brickGridY = 0;
        this.brickGridZ = 0;
        this.clearLabelVolume();
    }

    /** Rebuild bind group (after texture or TF change) */
    private rebuildBindGroup(): void {
        if (!this.volumeTexture
            || !this.volumeSampler
            || !this.brickTexture
            || !this.brickSampler
            || !this.labelTexture
            || !this.labelBrickTexture
            || !this.maskPaletteTexture) {
            return;
        }
        this.bindGroup = this.gpu.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: this.uniformBuffer } },
                { binding: 1, resource: this.volumeTexture.createView() },
                { binding: 2, resource: this.volumeSampler },
                { binding: 3, resource: this.transferFunction.texture.createView() },
                { binding: 4, resource: this.transferFunction.sampler },
                { binding: 5, resource: this.brickTexture.createView() },
                { binding: 6, resource: this.brickSampler },
                { binding: 7, resource: this.labelTexture.createView() },
                { binding: 8, resource: this.maskPaletteTexture.createView() },
                { binding: 9, resource: this.labelBrickTexture.createView() },
            ],
        });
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

    getVolumeDimensions(): [number, number, number] | null {
        if (!this.hasVolume) return null;
        return [this.dimX, this.dimY, this.dimZ];
    }

    setMaskOverlay(enabled: boolean, opacity: number): void {
        this.maskOverlayEnabled = enabled;
        this.maskOverlayOpacity = clamp01(opacity);
    }

    /**
     * Single entry point for Mask3DController to update the label overlay state.
     * Each field is optional — undefined means "leave this aspect alone".
     * `labels.data === null` (with `dims === null`) clears the label volume.
     * This bundles what used to be 4 separate calls so the controller doesn't
     * have to orchestrate which subset of overlay state changed.
     */
    applyLabelOverlay(update: {
        enabled: boolean;
        opacity: number;
        palette?: Float32Array;
        labels?: { data: Uint8Array; dims: [number, number, number] } | null;
    }): void {
        this.maskOverlayEnabled = update.enabled;
        this.maskOverlayOpacity = clamp01(update.opacity);
        if (update.palette) {
            this.setMaskPalette(update.palette);
        }
        if (update.labels !== undefined) {
            if (update.labels === null) {
                this.clearLabelVolume();
            } else {
                this.uploadLabelVolume(update.labels.data, update.labels.dims);
            }
        }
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

    /** Set quality preset */
    setQuality(name: string): void {
        const q = MIP_QUALITY[name];
        if (q) {
            this.numSteps = q.numSteps;
        }
    }

    /** Set window/level */
    setWindow(min: number, max: number): void {
        this.displayMin = min;
        this.displayMax = max;
    }

    /** Set render mode (0=MIP, 1=MinIP, 2=Average, 3=Compositing) */
    setRenderMode(mode: number): void {
        this.renderMode = mode;
    }

    /** Set transfer function from preset */
    setTransferFunction(preset: TFPreset): void {
        this.transferFunction.applyPreset(preset);
    }

    /** Set opacity scale for compositing mode */
    setOpacityScale(scale: number): void {
        this.opacityScale = scale;
    }

    /** Set lighting enabled (for compositing mode) */
    setLightingEnabled(enabled: boolean): void {
        this.lightingEnabled = enabled ? 1.0 : 0.0;
    }

    /** Get current render mode */
    getRenderMode(): number {
        return this.renderMode;
    }

    /** Get lighting enabled state */
    getLightingEnabled(): boolean {
        return this.lightingEnabled >= 0.5;
    }

    /** Get current gamma */
    getGamma(): number {
        return this.gamma;
    }

    // Turntable angles, for saved views; the camera itself is a free trackball.
    get azimuth(): number { return this.orientation.toEuler().azimuth; }
    set azimuth(value: number) { const e = this.orientation.toEuler(); this.orientation.setEuler(value, e.elevation, e.roll); }
    get elevation(): number { return this.orientation.toEuler().elevation; }
    set elevation(value: number) { const e = this.orientation.toEuler(); this.orientation.setEuler(e.azimuth, value, e.roll); }
    get roll(): number { return this.orientation.toEuler().roll; }
    set roll(value: number) { const e = this.orientation.toEuler(); this.orientation.setEuler(e.azimuth, e.elevation, value); }

    /** Set the view from turntable angles; `roll` defaults to the current roll. */
    setTurntable(azimuth: number, elevation: number, roll = this.roll): void {
        this.orientation.setEuler(azimuth, elevation, roll);
    }

    /** Reset camera to defaults */
    resetCamera(): void {
        this.orientation.setEuler(DEFAULT_AZIMUTH, DEFAULT_ELEVATION, 0);
        this.distance = 0.75;
        this.panX = 0;
        this.panY = 0;
    }

    /** Render the volume */
    render(): void {
        if (!this.hasVolume || !this.bindGroup) return;
        if (this.gpu.isLost) return;

        const device = this.gpu.device;
        const canvas = this.ctx.canvas;
        if (canvas.width <= 0 || canvas.height <= 0) return;

        this.frameCount++;

        // Write uniforms (44 floats = 176 bytes) — reuses pre-allocated staging.
        const u = this.uniformStaging;
        // u[0..2] unused (were turntable angles; the basis below replaced them)
        u[3]  = this.distance;
        u[4]  = this.panX;
        u[5]  = this.panY;
        u[6]  = this.displayMin;
        u[7]  = this.displayMax;
        u[8]  = this.gamma;
        u[9]  = this.dimX;
        u[10] = this.dimY;
        u[11] = this.dimZ;
        u[12] = this.spacingX;
        u[13] = this.spacingY;
        u[14] = this.spacingZ;
        u[15] = this.numSteps;
        u[16] = canvas.width;
        u[17] = canvas.height;
        u[18] = this.frameCount;
        u[19] = this.renderMode;
        u[20] = this.opacityScale;
        u[21] = this.ambient;
        u[22] = this.diffuse;
        u[23] = this.specular;
        u[24] = this.shininess;
        u[25] = this.lightingEnabled;
        u[26] = this.brickGridX;
        u[27] = this.brickGridY;
        u[28] = this.brickGridZ;
        u[29] = this.maskOverlayEnabled ? 1 : 0;
        u[30] = this.maskOverlayOpacity;
        // u[31] padding (stays 0)
        const { right, up, fwd } = this.orientation;
        u.set(right, 32);
        u.set(up, 36);
        u.set(fwd, 40);
        device.queue.writeBuffer(this.uniformBuffer, 0, u.buffer, u.byteOffset, u.byteLength);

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
        pass.setBindGroup(0, this.bindGroup);
        pass.draw(3);
        pass.end();

        device.queue.submit([encoder.finish()]);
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
        this.transferFunction.destroy();
        this.uniformBuffer.destroy();
    }
}

export { TF_PRESETS, type TFPreset };

