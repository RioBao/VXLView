import type { WebGPUContext } from './WebGPUContext.js';
import type { MaskTypedArray, SliceData, VoxelTypedArray } from '../types.js';
import shaderSource from './shaders/slice.wgsl?raw';

const MASK_PALETTE_SIZE = 256;
const MASK_PALETTE_STRIDE = 4;

/**
 * Renders a 2D slice to a canvas using WebGPU.
 * Supports zoom, pan, aspect-correct fitting, and crosshair overlay.
 */
export class SliceRenderer {
    private gpu: WebGPUContext;
    private ctx: GPUCanvasContext;
    private canvas: HTMLCanvasElement;
    private pipeline: GPURenderPipeline;
    private uniformBuffer: GPUBuffer;
    private sliceBuffer: GPUBuffer | null = null;
    private maskBuffer: GPUBuffer | null = null;
    private emptyMaskBuffer: GPUBuffer;
    private maskPaletteBuffer: GPUBuffer;
    private bindGroup: GPUBindGroup | null = null;
    private bindGroupLayout: GPUBindGroupLayout;
    /** Padding buffer for the rare array whose byte length isn't a multiple of 4. */
    private tailStaging = new Uint8Array(4);
    private maskPaletteStaging = new Float32Array(MASK_PALETTE_SIZE * MASK_PALETTE_STRIDE);
    /** Pre-allocated uniform staging buffer, reused every render. */
    private readonly uniformStaging = new Float32Array(24);
    /** Bind group cache key — invalidated when sliceBuffer or maskResource changes. */
    private bindGroupSliceBuffer: GPUBuffer | null = null;
    private bindGroupMaskBuffer: GPUBuffer | null = null;

    private windowMin = 0;
    private windowMax = 255;
    private sliceWidth = 0;
    private sliceHeight = 0;
    /** Size of the uploaded data; smaller than the slice for a low-res stand-in. */
    private dataWidth = 0;
    private dataHeight = 0;
    private maskResource: GPUBuffer;
    /** Element type of the uploaded slice / mask: 0 = f32, 1 = u16, 2 = u8. */
    private dataFormat = 0;
    private maskFormat = 2;
    private hasData = false;

    // Zoom/pan (shared across views via ViewerApp)
    zoom = 1.0;
    panX = 0;  // in slice pixel units
    panY = 0;

    // Crosshair (in slice pixel coords, -1 = disabled)
    crosshairX = -1;
    crosshairY = -1;
    crosshairEnabled = false;
    private rotationQuarter = 0; // 0,1,2,3 = 0,90,180,270 clockwise

    // Segmentation overlay
    maskOverlayEnabled = false;
    maskOverlayOpacity = 0.4;
    maskOverlayColor: [number, number, number] = [1.0, 0.0, 0.0];

    constructor(gpu: WebGPUContext, canvas: HTMLCanvasElement) {
        this.gpu = gpu;
        this.canvas = canvas;
        this.ctx = gpu.configureCanvas(canvas);

        const device = gpu.device;
        const shaderModule = device.createShaderModule({ code: shaderSource });

        // 12 floats × 4 bytes = 48 bytes (padded to 48)
        this.uniformBuffer = device.createBuffer({
            size: 96,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.emptyMaskBuffer = device.createBuffer({
            size: 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.maskResource = this.emptyMaskBuffer;
        this.maskPaletteBuffer = device.createBuffer({
            size: this.maskPaletteStaging.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });

        // Default palette: class 0 transparent, other classes red.
        for (let i = 0; i < MASK_PALETTE_SIZE; i++) {
            const base = i * MASK_PALETTE_STRIDE;
            this.maskPaletteStaging[base] = 1.0;
            this.maskPaletteStaging[base + 1] = 0.0;
            this.maskPaletteStaging[base + 2] = 0.0;
            this.maskPaletteStaging[base + 3] = i === 0 ? 0.0 : 1.0;
        }
        device.queue.writeBuffer(
            this.maskPaletteBuffer,
            0,
            this.maskPaletteStaging.buffer,
            this.maskPaletteStaging.byteOffset,
            this.maskPaletteStaging.byteLength,
        );

        this.bindGroupLayout = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
            ],
        });

        const pipelineLayout = device.createPipelineLayout({
            bindGroupLayouts: [this.bindGroupLayout],
        });

        this.pipeline = device.createRenderPipeline({
            layout: pipelineLayout,
            vertex: {
                module: shaderModule,
                entryPoint: 'vs',
            },
            fragment: {
                module: shaderModule,
                entryPoint: 'fs',
                targets: [{ format: gpu.preferredFormat }],
            },
            primitive: { topology: 'triangle-list' },
        });
    }

    /**
     * Upload new slice data to the GPU. Only needed when the slice content
     * changed: zoom, pan, window and crosshair are uniforms set by render().
     */
    updateSlice(slice: SliceData): void {
        const { data, width, height } = slice;

        const sizeChanged = (slice.displayWidth ?? width) !== this.sliceWidth || (slice.displayHeight ?? height) !== this.sliceHeight;
        this.sliceWidth = slice.displayWidth ?? width;
        this.sliceHeight = slice.displayHeight ?? height;
        this.dataWidth = width;
        this.dataHeight = height;
        // A mask uploaded for another slice size would be indexed out of step.
        if (sizeChanged) this.maskResource = this.emptyMaskBuffer;

        // The array is uploaded as it is; the shader unpacks 8/16-bit voxels.
        this.dataFormat = data instanceof Float32Array ? 0 : data instanceof Uint16Array ? 1 : 2;
        this.sliceBuffer = this.uploadPacked(this.sliceBuffer, data);
        this.hasData = true;
        this.refreshBindGroup();
    }

    /**
     * Upload the mask for the current slice (same size as the slice at full
     * resolution), or null for none. Only needed when the mask content changed.
     */
    updateMask(maskData: MaskTypedArray | null): void {
        let maskResource = this.emptyMaskBuffer;
        if (maskData && maskData.length === this.sliceWidth * this.sliceHeight) {
            this.maskFormat = maskData instanceof Uint16Array ? 1 : 2;
            this.maskBuffer = this.uploadPacked(this.maskBuffer, maskData);
            maskResource = this.maskBuffer;
        }
        this.maskResource = maskResource;
        this.refreshBindGroup();
    }

    /**
     * Write a typed array's bytes into a storage buffer (grown when too small)
     * and return the buffer. Storage buffers are sized in whole 32-bit words.
     */
    private uploadPacked(buffer: GPUBuffer | null, data: VoxelTypedArray | MaskTypedArray): GPUBuffer {
        const device = this.gpu.device;
        const byteLength = data.byteLength;
        const paddedLength = Math.max(4, Math.ceil(byteLength / 4) * 4);
        if (!buffer || buffer.size < paddedLength) {
            buffer?.destroy();
            buffer = device.createBuffer({
                size: paddedLength,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
        }
        const whole = byteLength - (byteLength % 4);
        if (whole > 0) device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, whole);
        if (whole < byteLength) {
            this.tailStaging.fill(0);
            this.tailStaging.set(new Uint8Array(data.buffer, data.byteOffset + whole, byteLength - whole));
            device.queue.writeBuffer(buffer, whole, this.tailStaging.buffer, 0, 4);
        }
        return buffer;
    }

    /** Recreate the bind group only when one of its buffer references changed. */
    private refreshBindGroup(): void {
        const maskResource = this.maskResource;
        if (!this.sliceBuffer) return;
        if (!this.bindGroup
            || this.bindGroupSliceBuffer !== this.sliceBuffer
            || this.bindGroupMaskBuffer !== maskResource) {
            this.bindGroup = this.gpu.device.createBindGroup({
                layout: this.bindGroupLayout,
                entries: [
                    { binding: 0, resource: { buffer: this.uniformBuffer } },
                    { binding: 1, resource: { buffer: this.sliceBuffer } },
                    { binding: 2, resource: { buffer: maskResource } },
                    { binding: 3, resource: { buffer: this.maskPaletteBuffer } },
                ],
            });
            this.bindGroupSliceBuffer = this.sliceBuffer;
            this.bindGroupMaskBuffer = maskResource;
        }
    }

    /** Upload per-class overlay palette as [r,g,b,a] * 256 entries. */
    setMaskPalette(palette: Float32Array): void {
        const required = MASK_PALETTE_SIZE * MASK_PALETTE_STRIDE;
        if (palette.length < required) return;
        this.gpu.device.queue.writeBuffer(
            this.maskPaletteBuffer,
            0,
            palette.buffer,
            palette.byteOffset,
            required * 4,
        );
    }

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

    /** Render the current slice to the canvas */
    render(): void {
        if (!this.hasData || !this.bindGroup) return;
        if (this.gpu.isLost) return;

        const device = this.gpu.device;
        const cw = this.canvas.width;
        const ch = this.canvas.height;
        if (cw <= 0 || ch <= 0) return;

        // Update uniforms (reuses pre-allocated staging buffer to avoid per-frame allocation)
        const u = this.uniformStaging;
        u[0]  = this.windowMin;
        u[1]  = this.windowMax;
        u[2]  = this.sliceWidth;
        u[3]  = this.sliceHeight;
        u[4]  = cw;
        u[5]  = ch;
        u[6]  = this.zoom;
        u[7]  = this.panX;
        u[8]  = this.panY;
        u[9]  = this.crosshairX;
        u[10] = this.crosshairY;
        u[11] = this.crosshairEnabled ? 1.0 : 0.0;
        u[12] = this.rotationQuarter;
        u[13] = this.maskOverlayEnabled ? 1.0 : 0.0;
        u[14] = this.maskOverlayOpacity;
        u[15] = this.maskOverlayColor[0];
        u[16] = this.maskOverlayColor[1];
        u[17] = this.maskOverlayColor[2];
        u[18] = this.dataWidth;
        u[19] = this.dataHeight;
        u[20] = this.dataFormat;
        u[21] = this.maskFormat;
        // u[22..23] reserved (initialised to 0 at construction; unused slots stay 0)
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
        pass.draw(3); // fullscreen triangle
        pass.end();

        device.queue.submit([encoder.finish()]);
    }

    /** Clear the canvas to black */
    clear(): void {
        if (this.gpu.isLost) return;
        if (this.canvas.width <= 0 || this.canvas.height <= 0) return;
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

    /** Reconfigure canvas context after resize */
    resize(): void {
        this.ctx = this.gpu.configureCanvas(this.canvas);
    }

    destroy(): void {
        this.sliceBuffer?.destroy();
        this.maskBuffer?.destroy();
        this.emptyMaskBuffer.destroy();
        this.maskPaletteBuffer.destroy();
        this.uniformBuffer.destroy();
        this.hasData = false;
        this.bindGroup = null;
        this.bindGroupSliceBuffer = null;
        this.bindGroupMaskBuffer = null;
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
