import type { VolumeData } from '../data/VolumeData.js';
import type { VoxelDataType } from '../types.js';
import type { TFPreset } from './TransferFunction.js';
import type { MipUploadPrep } from './mipUploadPrep.js';
import MipUploadWorker from './mipUploadWorker.ts?worker';
import { CameraOrientation } from './CameraOrientation.js';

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

export function clamp01(value: number): number {
    if (!Number.isFinite(value)) return 0;
    return Math.max(0, Math.min(1, value));
}

/**
 * Renders a 3D volume by ray marching. This base class holds the camera and
 * display state and prepares uploads; WebGPUMIPRenderer and the simpler
 * WebGLMIPRenderer draw it.
 */
export abstract class MIPRenderer {
    /** Whether the Compositing mode (transfer function, lighting) is available. */
    abstract readonly supportsCompositing: boolean;

    protected maskOverlayEnabled = false;
    protected maskOverlayOpacity = 0.4;
    protected hasVolume = false;
    private uploadSeq = 0;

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
    protected dimX = 0;
    protected dimY = 0;
    protected dimZ = 0;
    protected spacingX = 1;
    protected spacingY = 1;
    protected spacingZ = 1;

    // Quality
    protected numSteps = MIP_QUALITY.low.numSteps;

    // Render mode (0=MIP, 1=MinIP, 2=Average, 3=Compositing)
    protected renderMode = 0;
    protected lightingEnabled = true;

    protected abstract get isLost(): boolean;

    /** Create the volume and brick textures. Throws if the GPU can't hold them. */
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

    /** Render the volume */
    abstract render(): void;

    /** Clear to the 3D viewport background tone */
    abstract clear(): void;

    /** Set transfer function from preset (compositing mode only) */
    setTransferFunction(_preset: TFPreset): void {}

    /**
     * Upload volume data to the GPU as a 3D texture, running fp16 conversion + brick
     * min/max scan in a Worker so the main thread stays responsive. Resolves
     * true once the textures are written, or false if a newer upload started
     * meanwhile (so a slow earlier upload, e.g. a loading preview, can never
     * replace a later one) or the device was lost.
     */
    async uploadVolumeAsync(volume: VolumeData): Promise<boolean> {
        const seq = ++this.uploadSeq;
        const prep = await this.runPrepWorker(volume);
        if (this.isLost || seq !== this.uploadSeq) return false;

        [this.dimX, this.dimY, this.dimZ] = volume.dimensions;
        [this.spacingX, this.spacingY, this.spacingZ] = volume.spacing;
        this.displayMin = volume.min;
        this.displayMax = volume.max;

        // Clear previous resources first so failed uploads do not leave stale textures bound.
        this.unloadVolume();
        try {
            this.uploadTextures(volume.dimensions, prep);
            this.hasVolume = true;
        } catch (error) {
            this.unloadVolume();
            throw error;
        }
        return true;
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
        this.renderMode = mode === RENDER_MODE.Compositing && !this.supportsCompositing ? RENDER_MODE.MIP : mode;
    }

    /** Get current render mode */
    getRenderMode(): number {
        return this.renderMode;
    }

    /** Set lighting enabled (for compositing mode) */
    setLightingEnabled(enabled: boolean): void {
        this.lightingEnabled = enabled;
    }

    /** Get lighting enabled state */
    getLightingEnabled(): boolean {
        return this.lightingEnabled;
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
