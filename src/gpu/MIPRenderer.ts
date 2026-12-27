import type { MaterialLevels } from '../data/materialLevels.js';
import type { VolumeData } from '../data/VolumeData.js';
import type { SliceData, VoxelDataType, VoxelTypedArray } from '../types.js';
import type { MipUploadPrep } from './mipUploadPrep.js';
import MipUploadWorker from './mipUploadWorker.ts?worker';
import { CameraOrientation } from './CameraOrientation.js';

const DEFAULT_AZIMUTH = 30 * Math.PI / 180;
const DEFAULT_ELEVATION = 20 * Math.PI / 180;

/** What a ray shows. The numbers are stored in saved views; 2 was a plain average, 3 Compositing. */
export const RENDER_MODE = {
    MIP: 0,
    MinIP: 1,
    Sum: 2,
    Isosurface: 3,
} as const;

/** Canvas sizes to draw at, as a share of the full size. */
const SCALES = [1, 0.7, 0.5, 0.35, 0.25];
/** Longest frame while the view changes, and once it rests. The second also keeps slow GPUs from hanging. */
const MOVING_MS = 12;
const STILL_MS = 300;
/** Part of a frame's time that doesn't depend on its size. */
const OVERHEAD_MS = 4;
/** Wait this long after the last change before drawing the sharp frame. */
const SHARPEN_DELAY_MS = 120;
/** Floats in the shaders' uniform block, and where the canvas size sits in it. */
const UNIFORM_FLOATS = 32;
const CANVAS_SIZE = 20;

export function clamp01(value: number): number {
    if (!Number.isFinite(value)) return 0;
    return Math.max(0, Math.min(1, value));
}

/**
 * Renders a 3D volume by ray marching. This base class holds the camera and
 * display state, prepares uploads and decides when and how sharp to draw;
 * WebGPUMIPRenderer and WebGLMIPRenderer do the drawing.
 *
 * While the view changes it draws on a smaller canvas, which the browser
 * stretches, so that a frame takes about MOVING_MS on any GPU. The sharp frame
 * follows when the view rests.
 */
export abstract class MIPRenderer {
    protected maskOverlayEnabled = false;
    protected maskOverlayOpacity = 0.4;
    protected hasVolume = false;
    /** What is on the GPU; null without a volume or while an upload is running. */
    protected uploaded: { volume: VolumeData; voxels: VoxelTypedArray } | null = null;
    private uploadSeq = 0;
    /** Called after a changed view was drawn, to update what lies on top of it. */
    onDraw: (() => void) | null = null;

    // Frame scheduling
    /** Set when textures changed, so the next render() draws even if no setting did. */
    protected contentChanged = true;
    private fullWidth = 1;
    private fullHeight = 1;
    private uniforms = new Float32Array(UNIFORM_FLOATS);
    private drawnUniforms = new Float32Array(UNIFORM_FLOATS);
    private drawnScale = 0;
    /** Cost of a pixel in the last frames; starts as a guess for a slow laptop. */
    private msPerPixel = [1e-4];
    private drawing = false;
    private renderAgain = false;
    private sharpenTimer = 0;

    // Camera state
    readonly orientation = CameraOrientation.fromEuler(DEFAULT_AZIMUTH, DEFAULT_ELEVATION, 0);
    distance = 0.75;
    panX = 0;
    panY = 0;

    // Display
    displayMin = 0;
    displayMax = 1;
    gamma = 1.0;
    /** Grey value of the isosurface. */
    surfaceLevel = 0;
    /** Clipping plane across axis x, y or z (0 to 2), at 0 to 1 along it. Removes the side facing the viewer. */
    clip: { axis: number; position: number } | null = null;
    /** What the sum projection counts as material, and how much of it turns a pixel nearly white. */
    levels: MaterialLevels = { surface: 1, background: 0, density: 1 };

    // Volume info
    protected dimX = 0;
    protected dimY = 0;
    protected dimZ = 0;
    protected spacingX = 1;
    protected spacingY = 1;
    protected spacingZ = 1;

    protected renderMode: number = RENDER_MODE.MIP;

    constructor(protected readonly canvas: HTMLCanvasElement) {}

    protected abstract get isLost(): boolean;

    /** Create the volume and brick textures, replacing earlier ones. Throws if the GPU can't hold them. */
    protected abstract uploadTextures(dims: [number, number, number], prep: MipUploadPrep): void;

    /** Drop the currently uploaded 3D volume resources but keep renderer state alive. */
    abstract unloadVolume(): void;

    abstract setMaskPalette(palette: Float32Array): void;

    abstract uploadLabelVolume(labels: Uint8Array, dims: [number, number, number]): void;

    /**
     * Re-upload only the box [origin, origin + size) of a label volume already
     * uploaded with these dims (`labels` is the whole volume). Returns false if
     * a full upload is needed instead.
     */
    abstract updateLabelRegion(
        labels: Uint8Array,
        dims: [number, number, number],
        origin: [number, number, number],
        size: [number, number, number],
    ): boolean;

    abstract clearLabelVolume(): void;

    /** Set the slice at the clipping plane. It is usually sharper than the volume here, so the cut face shows it. */
    abstract setClipSlice(slice: SliceData): void;

    /** Draw one frame on the whole canvas; `uniforms` is laid out as in mip.wgsl. */
    protected abstract drawFrame(uniforms: Float32Array): void;

    /** Resolves when the GPU has drawn the last frame. */
    protected abstract frameDone(): Promise<unknown>;

    /** Clear to the 3D viewport background tone */
    abstract clear(): void;

    /** Set the canvas size for the sharp frame, in pixels. */
    resize(width: number, height: number): void {
        if (width === this.fullWidth && height === this.fullHeight) return;
        this.fullWidth = this.canvas.width = width;
        this.fullHeight = this.canvas.height = height;
        this.contentChanged = true;
    }

    /** Draw the current view, if it changed. Cheap to call; frames never queue up. */
    render(): void {
        this.draw(MOVING_MS);
    }

    /** Draw as sharp as fits in `budgetMs`. Returns false if that shows nothing new. */
    private draw(budgetMs: number): boolean {
        if (!this.hasVolume || this.isLost) return false;
        if (this.drawing) {
            this.renderAgain = true;
            return true;
        }
        // The median, so that a single slow frame doesn't change the sharpness.
        const msPerPixel = [...this.msPerPixel].sort((a, b) => a - b)[this.msPerPixel.length >> 1];
        const cost = (scale: number): number => OVERHEAD_MS + scale ** 2 * this.fullWidth * this.fullHeight * msPerPixel;
        // At rest, one step sharper is always safe if the last frame was fast enough. It
        // matters after a frame that only took long because the GPU was busy with a load.
        const next = SCALES[SCALES.indexOf(this.drawnScale) - 1];
        const scale = SCALES.find(s => cost(s) <= budgetMs
            || (budgetMs === STILL_MS && s === next && cost(this.drawnScale) <= STILL_MS)) ?? SCALES[SCALES.length - 1];
        this.fillUniforms();
        const changed = this.contentChanged || this.uniforms.some((value, i) => value !== this.drawnUniforms[i]);
        if (!changed && scale <= this.drawnScale) return false;

        this.drawnUniforms.set(this.uniforms);
        this.drawnScale = scale;
        this.contentChanged = false;
        const width = Math.max(1, Math.round(scale * this.fullWidth));
        const height = Math.max(1, Math.round(scale * this.fullHeight));
        if (this.canvas.width !== width) this.canvas.width = width;
        if (this.canvas.height !== height) this.canvas.height = height;
        this.uniforms[CANVAS_SIZE] = width;
        this.uniforms[CANVAS_SIZE + 1] = height;
        const pixels = width * height;

        clearTimeout(this.sharpenTimer);
        this.drawing = true;
        const start = performance.now();
        this.drawFrame(this.uniforms);
        if (changed) this.onDraw?.();
        const finish = (): void => {
            this.drawing = false;
            // Tiny frames only measure the overhead.
            if (pixels >= 10_000) {
                this.msPerPixel.push(Math.max(1, performance.now() - start - OVERHEAD_MS) / pixels);
                this.msPerPixel = this.msPerPixel.slice(-7);
            }
            const again = this.renderAgain;
            this.renderAgain = false;
            if (again && this.draw(MOVING_MS)) return;
            if (this.drawnScale < 1) this.sharpenTimer = window.setTimeout(() => this.draw(STILL_MS), SHARPEN_DELAY_MS);
        };
        this.frameDone().then(finish, finish);
        return true;
    }

    /** Everything but the canvas size, in the order of the Uniforms struct in mip.wgsl. */
    private fillUniforms(): void {
        const { right, up, fwd } = this.orientation;
        this.uniforms.set([
            this.dimX, this.dimY, this.dimZ, this.gamma,
            this.spacingX, this.spacingY, this.spacingZ, this.distance,
            ...right, this.panX,
            ...up, this.panY,
            ...fwd, this.surfaceLevel,
            0, 0, this.displayMin, this.displayMax,
            this.renderMode, Number(this.maskOverlayEnabled), this.maskOverlayOpacity, this.clip?.axis ?? -1,
            this.levels.background, this.levels.surface, this.levels.density, this.clip?.position ?? 0,
        ]);
    }

    /**
     * Upload volume data to the GPU as a 3D texture, running fp16 conversion + brick
     * min/max scan in a Worker so the main thread stays responsive. Resolves
     * true once the textures are written, or false if a newer upload started
     * meanwhile (so a slow earlier upload, e.g. a loading preview, can never
     * replace a later one) or the device was lost.
     */
    async uploadVolumeAsync(volume: VolumeData): Promise<boolean> {
        const seq = ++this.uploadSeq;
        this.uploaded = null;
        let voxels: VoxelTypedArray;
        let prep: MipUploadPrep;
        do { // again if the render mode changed meanwhile and needs other voxels
            voxels = this.voxelsFor(volume);
            prep = await this.runPrepWorker(voxels, volume.dimensions);
            if (this.isLost || seq !== this.uploadSeq) return false;
        } while (voxels !== this.voxelsFor(volume));

        [this.dimX, this.dimY, this.dimZ] = volume.dimensions;
        [this.spacingX, this.spacingY, this.spacingZ] = volume.spacing;
        this.displayMin = volume.min;
        this.displayMax = volume.max;

        // Clear previous resources first so failed uploads do not leave stale textures bound.
        this.unloadVolume();
        try {
            this.uploadTextures(volume.dimensions, prep);
            this.hasVolume = true;
            this.uploaded = { volume, voxels };
        } catch (error) {
            this.unloadVolume();
            throw error;
        }
        return true;
    }

    /**
     * The voxels to draw: a downsampled volume projects the extremes of its
     * source, because averages fade thin and small features. The isosurface and the sum need
     * the averages: extremes would thicken every wall.
     */
    private voxelsFor({ data, extremes }: VolumeData): VoxelTypedArray {
        if (extremes && this.renderMode === RENDER_MODE.MIP) return extremes.max;
        if (extremes && this.renderMode === RENDER_MODE.MinIP) return extremes.min;
        return data;
    }

    /** After a mode change: replace the uploaded voxels if the mode draws others. */
    private async updateVoxels(): Promise<void> {
        const current = this.uploaded;
        if (!current) return; // a running upload checks the mode itself
        const voxels = this.voxelsFor(current.volume);
        if (voxels === current.voxels) return;
        const prep = await this.runPrepWorker(voxels, current.volume.dimensions);
        if (this.isLost || this.uploaded !== current || voxels !== this.voxelsFor(current.volume)) return;
        this.uploadTextures(current.volume.dimensions, prep);
        this.uploaded = { volume: current.volume, voxels };
        this.render();
    }

    /**
     * Run the fp16 + brick min/max prep on a Worker. Sends a copy of the
     * volume's native voxel buffer (so the original isn't detached) and
     * receives transferable result buffers. The copy stays in the source
     * dtype: widening uint16 to Float32 here would double peak memory.
     */
    private runPrepWorker(voxels: VoxelTypedArray, dims: [number, number, number]): Promise<MipUploadPrep> {
        return new Promise((resolve, reject) => {
            const worker = new MipUploadWorker();

            const rawData = voxels.slice().buffer as ArrayBuffer;
            const dataType: VoxelDataType = voxels instanceof Uint8Array ? 'uint8'
                : voxels instanceof Uint16Array ? 'uint16' : 'float32';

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

    /**
     * Where a point of the volume (0 to 1 along each axis) is on screen: offset from
     * the centre of the view, right and down, as a share of its shorter side.
     */
    project(point: [number, number, number]): [number, number] {
        const size = [this.dimX * this.spacingX, this.dimY * this.spacingY, this.dimZ * this.spacingZ];
        const largest = Math.max(...size);
        const along = (axis: number[]): number =>
            axis.reduce((sum, a, i) => sum + a * (point[i] - 0.5) * size[i] / largest, 0);
        return [
            (along(this.orientation.right) - this.panX) * this.distance,
            (along(this.orientation.up) - this.panY) * this.distance,
        ];
    }

    getVolumeDimensions(): [number, number, number] | null {
        if (!this.hasVolume) return null;
        return [this.dimX, this.dimY, this.dimZ];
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

    /** Set window/level */
    setWindow(min: number, max: number): void {
        this.displayMin = min;
        this.displayMax = max;
    }

    /** Set one of RENDER_MODE; anything else (from a newer file) shows the default. */
    setRenderMode(mode: number): void {
        this.renderMode = (Object.values(RENDER_MODE) as number[]).includes(mode) ? mode : RENDER_MODE.MIP;
        this.updateVoxels().catch(error => console.error('3D upload for the new mode failed:', error));
    }

    /** Get current render mode */
    getRenderMode(): number {
        return this.renderMode;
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
}
