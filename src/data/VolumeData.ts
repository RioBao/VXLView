import type { VolumeMetadata, VoxelTypedArray, SliceData, ViewAxis } from '../types.js';
import { downsample2xAsync, downsamplePow2 } from './downsample.js';
import { volumeExtremes, type Extremes } from './extremes.js';

/**
 * Core container for 3D volume data.
 * Row-major layout: index = x + y*nx + z*nx*ny
 *
 * A volume can be created while its buffer is still being filled (progressive
 * RAW loading): the center XY slice is present first, then a sparse set of
 * preview slices, then everything from z=0 upward. Until the fill completes,
 * slices at not-yet-loaded z positions are served from the nearest preview
 * slice and flagged `isLowRes`, and min/max are an estimate.
 */
export class VolumeData {
    readonly isStreaming = false;
    readonly dimensions: [number, number, number];
    readonly dataType: string;
    readonly spacing: [number, number, number];
    readonly metadata: VolumeMetadata;
    readonly data: VoxelTypedArray;
    /** Value range. An estimate while the volume is still filling; exact once loaded. */
    min: number;
    max: number;

    /**
     * Changes whenever the content any slice would return may have changed.
     * The renderer re-extracts and re-uploads a slice only when this (or the
     * slice index) differs from what it last drew.
     */
    dataGeneration = 0;

    /** Called after each chunk lands during a progressive load (fraction 0..1). */
    onFillProgress: ((fraction: number) => void) | null = null;
    /** Coarse 3D volume built from the preview slices early in a progressive load. */
    preview3D: VolumeData | null = null;
    onPreview3D: ((preview: VolumeData) => void) | null = null;
    /** 4x-downsampled copy built during a progressive load; handed to the 3D setup once. */
    private prebuiltLowRes: VolumeData | null = null;

    // Progressive-fill state. A complete volume has filledZ === nz.
    private filledZ: number;
    private centerZ = -1;
    private previewStep = 0;
    private readonly loaded: Promise<void>;
    private resolveLoaded: () => void = () => {};
    private rejectLoaded: (err: unknown) => void = () => {};

    /** @param extremes for a downsampled volume: the source range behind each voxel, for the 3D projections. */
    constructor(data: VoxelTypedArray, metadata: VolumeMetadata, readonly extremes: Extremes | null = null) {
        this.dimensions = metadata.dimensions;
        this.dataType = metadata.dataType;
        this.spacing = metadata.spacing || [1.0, 1.0, 1.0];
        this.metadata = metadata;
        this.data = data;
        this.filledZ = this.dimensions[2];
        this.loaded = new Promise<void>((resolve, reject) => {
            this.resolveLoaded = resolve;
            this.rejectLoaded = reject;
        });
        this.loaded.catch(() => {}); // failures are reported via whenLoaded()

        if (metadata.min !== undefined && metadata.max !== undefined) {
            this.min = metadata.min;
            this.max = metadata.max;
        } else {
            const [min, max] = this.calculateMinMax();
            this.min = min;
            this.max = max;
        }
    }

    /**
     * Wrap a buffer that is still being filled. Only `centerZ` holds data yet;
     * `estimate` seeds min/max until completeFill() supplies the exact range.
     */
    static createFilling(
        data: VoxelTypedArray,
        metadata: VolumeMetadata,
        centerZ: number,
        estimate: { min: number; max: number },
    ): VolumeData {
        const volume = new VolumeData(data, { ...metadata, min: estimate.min, max: estimate.max });
        volume.filledZ = 0;
        volume.centerZ = centerZ;
        return volume;
    }

    get isLoadComplete(): boolean {
        return this.filledZ >= this.dimensions[2];
    }

    /** Resolves when every voxel is loaded (immediately for complete volumes). */
    whenLoaded(): Promise<void> {
        if (this.isLoadComplete) return Promise.resolve();
        return this.loaded;
    }

    /** Preview slices at every `step`-th z are now in the buffer. */
    markPreviewReady(step: number): void {
        this.previewStep = step;
        this.dataGeneration++;
    }

    /** Slices [0, filledZ) are fully loaded. */
    advanceFill(filledZ: number, fraction: number): void {
        this.filledZ = Math.max(this.filledZ, Math.min(filledZ, this.dimensions[2] - 1));
        this.dataGeneration++;
        this.onFillProgress?.(fraction);
    }

    setPreview3D(preview: VolumeData): void {
        this.preview3D = preview;
        this.onPreview3D?.(preview);
    }

    setPrebuiltLowRes(lowRes: VolumeData): void {
        this.prebuiltLowRes = lowRes;
    }

    /** The 4x low-res volume built while loading, if any. Returns it only once. */
    takePrebuiltLowRes(): VolumeData | null {
        const lowRes = this.prebuiltLowRes;
        this.prebuiltLowRes = null;
        return lowRes;
    }

    completeFill(range: { min: number; max: number }): void {
        this.preview3D = null;
        this.onPreview3D = null;
        this.min = this.metadata.min = range.min;
        this.max = this.metadata.max = range.max;
        this.filledZ = this.dimensions[2];
        this.dataGeneration++;
        this.resolveLoaded();
    }

    failFill(err: unknown): void {
        this.rejectLoaded(err);
    }

    /**
     * Where to read z from while filling: z itself if loaded, else the nearest
     * preview slice, else -1 (nothing loaded yet).
     */
    private sourceZ(z: number): number {
        if (z < this.filledZ || z === this.centerZ) return z;
        const step = this.previewStep;
        if (step <= 0) return -1;
        const lastSample = Math.floor((this.dimensions[2] - 1) / step) * step;
        return Math.min(lastSample, Math.round(z / step) * step);
    }

    /** Create VolumeData from a raw ArrayBuffer + metadata */
    static fromArrayBuffer(buffer: ArrayBuffer, metadata: VolumeMetadata): VolumeData {
        const [nx, ny, nz] = metadata.dimensions;
        const expectedSize = nx * ny * nz;

        let data: VoxelTypedArray;
        switch (metadata.dataType) {
            case 'uint8':
                if (buffer.byteLength < expectedSize) {
                    throw new Error(`Buffer size mismatch: expected ${expectedSize} bytes, got ${buffer.byteLength}`);
                }
                data = new Uint8Array(buffer, 0, expectedSize);
                break;
            case 'uint16':
                if (buffer.byteLength < expectedSize * 2) {
                    throw new Error(`Buffer size mismatch: expected ${expectedSize * 2} bytes, got ${buffer.byteLength}`);
                }
                data = new Uint16Array(buffer, 0, expectedSize);
                break;
            case 'float32':
                if (buffer.byteLength < expectedSize * 4) {
                    throw new Error(`Buffer size mismatch: expected ${expectedSize * 4} bytes, got ${buffer.byteLength}`);
                }
                data = new Float32Array(buffer, 0, expectedSize);
                break;
            default:
                throw new Error(`Unsupported data type: ${metadata.dataType}`);
        }

        return new VolumeData(data, metadata);
    }

    /** Extract a 2D slice from the volume */
    getSlice(axis: ViewAxis, index: number): SliceData {
        const [nx, ny, nz] = this.dimensions;
        const complete = this.isLoadComplete;
        const Ctor = this.data.constructor as new (len: number) => VoxelTypedArray;

        switch (axis) {
            case 'xy': {
                if (index < 0 || index >= nz) {
                    throw new Error(`Slice index ${index} out of bounds [0, ${nz})`);
                }
                const srcZ = complete ? index : this.sourceZ(index);
                if (srcZ < 0) return { data: new Ctor(nx * ny), width: nx, height: ny, isLowRes: true };
                const offset = srcZ * nx * ny;
                return {
                    data: this.data.slice(offset, offset + nx * ny),
                    width: nx,
                    height: ny,
                    ...(srcZ !== index ? { isLowRes: true } : {}),
                };
            }
            case 'xz': {
                if (index < 0 || index >= ny) {
                    throw new Error(`Slice index ${index} out of bounds [0, ${ny})`);
                }
                const sliceData = new Ctor(nx * nz);
                let fullRows = 0;
                for (let z = 0; z < nz; z++) {
                    const srcZ = complete ? z : this.sourceZ(z);
                    if (srcZ === z) fullRows++;
                    if (srcZ < 0) continue;
                    const rowStart = index * nx + srcZ * nx * ny;
                    sliceData.set(this.data.subarray(rowStart, rowStart + nx), z * nx);
                }
                return { data: sliceData, width: nx, height: nz, ...lowResFlags(fullRows, nz) };
            }
            case 'yz': {
                if (index < 0 || index >= nx) {
                    throw new Error(`Slice index ${index} out of bounds [0, ${nx})`);
                }
                const sliceData = new Ctor(ny * nz);
                let fullRows = 0;
                for (let z = 0; z < nz; z++) {
                    const srcZ = complete ? z : this.sourceZ(z);
                    if (srcZ === z) fullRows++;
                    if (srcZ < 0) continue;
                    const zOff = srcZ * nx * ny;
                    for (let y = 0; y < ny; y++) {
                        sliceData[y + z * ny] = this.data[index + y * nx + zOff];
                    }
                }
                return { data: sliceData, width: ny, height: nz, ...lowResFlags(fullRows, nz) };
            }
        }
    }

    /**
     * Slice for drawing only. Same as getSlice(), except that an XY slice of a
     * complete volume is a view into the volume (no copy): the caller must not
     * modify or keep it.
     */
    getRenderSlice(axis: ViewAxis, index: number): SliceData {
        if (axis === 'xy' && this.isLoadComplete) {
            const [nx, ny, nz] = this.dimensions;
            if (index < 0 || index >= nz) throw new Error(`Slice index ${index} out of bounds [0, ${nz})`);
            const offset = index * nx * ny;
            return { data: this.data.subarray(offset, offset + nx * ny), width: nx, height: ny };
        }
        return this.getSlice(axis, index);
    }

    /** Get the value at a specific 3D coordinate */
    getValue(x: number, y: number, z: number): number | null {
        const [nx, ny, nz] = this.dimensions;
        if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) {
            return null;
        }
        return this.data[x + y * nx + z * nx * ny];
    }

    /** Get summary info about the volume */
    getInfo(): {
        dimensions: [number, number, number];
        dataType: string;
        spacing: [number, number, number];
        range: [number, number];
        totalVoxels: number;
        memorySizeMB: string;
    } {
        return {
            dimensions: this.dimensions,
            dataType: this.dataType,
            spacing: this.spacing,
            range: [this.min, this.max],
            totalVoxels: this.data.length,
            memorySizeMB: (this.data.byteLength / (1024 * 1024)).toFixed(2),
        };
    }

    /** Check if this is a single-slice volume (2D image) */
    isSingleSlice(): boolean {
        return this.dimensions[2] === 1;
    }

    /** Check if this is an RGB volume */
    isRGB(): boolean {
        return this.metadata.isRGB === true;
    }

    /** Get channel label for RGB volumes */
    getChannelLabel(zIndex: number): string | null {
        if (this.metadata.isRGB && this.dimensions[2] === 3) {
            return ['Red', 'Green', 'Blue'][zIndex] || null;
        }
        return null;
    }

    /** Async slice access â€” wraps sync getSlice in a resolved Promise */
    getSliceAsync(axis: ViewAxis, index: number): Promise<SliceData> {
        return Promise.resolve(this.getSlice(axis, index));
    }

    /** Ask for a slice to be loaded — no-op for in-memory volumes */
    requestSlice(_axis: ViewAxis, _index: number): void {
        // no-op
    }

    /** Returns the volume to use for MIP rendering (self for in-memory volumes) */
    getMIPVolume(): VolumeData {
        return this;
    }

    /** Trigger prefetch â€” no-op for in-memory volumes */
    prefetch(_axis: ViewAxis, _index: number): void {
        // no-op
    }

    /** Cleanup â€” no-op for in-memory volumes */
    dispose(): void {
        // no-op
    }

    /**
     * Check if 3D volume can be downsampled (dimensions > 1 on all axes).
     */
    canEnhance3D(): boolean {
        const [nx, ny, nz] = this.dimensions;
        return nx > 1 && ny > 1 && nz > 1;
    }

    /**
     * Create a downsampled 3D volume via repeated 2× box-filter passes.
     * @param scale Downsample factor — must be a power of two (2, 4, ...).
     */
    async createDownsampledVolume(scale: number, onProgress?: (progress: number) => void): Promise<VolumeData | null> {
        if (!this.isLoadComplete) return null;
        // The first 2x pass reads the native typed array directly: widening a
        // uint16 volume to Float32 first needs 4 bytes per voxel and fails for
        // ~1 GB scans. Later passes run on the 8x smaller Float32 result.
        const passes = Math.log2(scale);
        if (!Number.isInteger(passes) || passes < 1) {
            throw new Error(`createDownsampledVolume: scale must be a power of two >= 2 (got ${scale})`);
        }
        const first = await downsample2xAsync(this.data, this.dimensions, (pct) => onProgress?.(Math.round(pct / passes)));
        const result = passes > 1
            ? downsamplePow2(first.data, first.dims, scale / 2, (pct) => onProgress?.(Math.round((100 + pct * (passes - 1)) / passes)))
            : first;
        onProgress?.(100);

        return new VolumeData(
            result.data,
            {
                ...this.metadata,
                dimensions: result.dims,
                spacing: [
                    this.spacing[0] * scale,
                    this.spacing[1] * scale,
                    this.spacing[2] * scale,
                ],
                dataType: 'float32'
            },
            await volumeExtremes(this.data, this.dimensions, scale),
        );
    }

    private calculateMinMax(): [number, number] {
        let min = Infinity;
        let max = -Infinity;
        for (let i = 0; i < this.data.length; i++) {
            const v = this.data[i];
            if (v < min) min = v;
            if (v > max) max = v;
        }
        return [min, max];
    }
}

/** Low-res flags for a slice with `fullRows` of `rows` rows at full resolution. */
function lowResFlags(fullRows: number, rows: number): Pick<SliceData, 'isLowRes' | 'fullResFraction'> {
    return fullRows < rows ? { isLowRes: true, fullResFraction: fullRows / rows } : {};
}
