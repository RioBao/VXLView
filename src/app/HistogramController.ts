import type { MIPRenderer } from '../gpu/MIPRenderer.js';
import type { SliceRenderer } from '../gpu/SliceRenderer.js';
import type { VolumeData } from '../data/VolumeData.js';
import type { StreamingVolumeData } from '../data/StreamingVolumeData.js';
import type { NetworkVolumeData } from '../data/NetworkVolumeData.js';
import type { ViewAxis } from '../types.js';
import { binsFromBucketHistogram, computeHistogramBins } from '../data/histogram.js';

const AXES: ViewAxis[] = ['xy', 'xz', 'yz'];

export interface HistogramHost {
    getVolume(): VolumeData | StreamingVolumeData | NetworkVolumeData | null;
    getSliceRenderers(): Record<ViewAxis, SliceRenderer | null>;
    getMipRenderer(): MIPRenderer | null;
    scheduleRender(): void;
}

/**
 * Owns the histogram visualisation + the active display-window range. All other
 * subsystems read the current min/max via getDisplayWindow() and write via
 * setDisplayWindowRange() so the histogram UI stays in sync.
 */
export class HistogramController {
    private bins: number[] = [];
    private windowMin = 0;
    private windowMax = 255;
    private dragging: 'min' | 'max' | null = null;
    private canvas: HTMLCanvasElement | null = null;

    constructor(
        private readonly host: HistogramHost,
        private readonly signal: AbortSignal,
    ) {}

    bind(canvas: HTMLCanvasElement): void {
        this.canvas = canvas;
        this.initHandles();
        this.bindResizeObserver();
    }

    getDisplayWindow(): { min: number; max: number } {
        return { min: this.windowMin, max: this.windowMax };
    }

    /**
     * Compute the histogram for a volume. Uses the exact one the file provides
     * when present (it describes the full-resolution data, even for the low-res
     * copy of a streaming volume); otherwise scans the data exactly, yielding to
     * the event loop between slices. Integer data uses a value-count fast path.
     */
    async computeHistogram(volume: VolumeData): Promise<void> {
        const fromFile = volume.metadata.histogram;
        if (fromFile) {
            this.bins = binsFromBucketHistogram(fromFile, volume.min, volume.max);
            return;
        }
        const ownerVolume = this.host.getVolume();
        const bins = await computeHistogramBins(volume.data, volume.min, volume.max,
            () => this.host.getVolume() !== ownerVolume);
        if (bins) this.bins = bins;
    }

    /** Initialise window range to the volume's intrinsic [min, max] and sync renderers. */
    resetForVolume(volume: VolumeData | StreamingVolumeData | NetworkVolumeData): void {
        this.windowMin = volume.min;
        this.windowMax = volume.max;
        for (const axis of AXES) {
            this.host.getSliceRenderers()[axis]?.setWindow(volume.min, volume.max);
        }
        this.host.getMipRenderer()?.setWindow(volume.min, volume.max);
    }

    applyWindow(min: number, max: number): void {
        this.setDisplayWindowRange(min, max, { syncHistogramUi: true, scheduleRender: true });
    }

    setDisplayWindowRange(
        min: number,
        max: number,
        options: { syncHistogramUi: boolean; scheduleRender: boolean },
    ): void {
        this.windowMin = min;
        this.windowMax = max;

        for (const axis of AXES) {
            this.host.getSliceRenderers()[axis]?.setWindow(min, max);
        }
        this.host.getMipRenderer()?.setWindow(min, max);

        if (options.syncHistogramUi) {
            this.draw();
            this.updateHandlePositions();
            this.updateLabels();
        }
        if (options.scheduleRender) {
            this.host.scheduleRender();
        }
    }

    /** rAF-wrapped redraw + handle/label refresh (for resize / overlay open paths). */
    refresh(): void {
        requestAnimationFrame(() => {
            this.draw();
            this.updateHandlePositions();
            this.updateLabels();
        });
    }

    draw(): void {
        const canvas = this.canvas;
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (!ctx || this.bins.length === 0) return;

        const dpr = window.devicePixelRatio || 1;
        const cssW = canvas.clientWidth;
        const cssH = canvas.clientHeight;
        if (cssW > 0 && cssH > 0) {
            canvas.width = Math.floor(cssW * dpr);
            canvas.height = Math.floor(cssH * dpr);
        }

        const w = canvas.width;
        const h = canvas.height;
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = '#1a1a1a';
        ctx.fillRect(0, 0, w, h);

        const volume = this.host.getVolume();
        if (!volume) return;

        let maxLog = 0;
        for (const b of this.bins) {
            const l = Math.log(b + 1);
            if (l > maxLog) maxLog = l;
        }
        if (maxLog === 0) return;

        const volMin = volume.min;
        const volRange = volume.max - volMin;
        const barWidth = w / 256;

        for (let i = 0; i < 256; i++) {
            const val = Math.log(this.bins[i] + 1) / maxLog;
            const barHeight = val * h;

            const binValue = volMin + (i / 255) * volRange;
            const inRange = binValue >= this.windowMin && binValue <= this.windowMax;

            ctx.fillStyle = inRange ? '#4a9eff' : '#3a3a3a';
            ctx.fillRect(i * barWidth, h - barHeight, Math.ceil(barWidth), barHeight);
        }

        if (volRange > 0) {
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1;

            const minX = ((this.windowMin - volMin) / volRange) * w;
            ctx.beginPath();
            ctx.moveTo(minX, 0);
            ctx.lineTo(minX, h);
            ctx.stroke();

            const maxX = ((this.windowMax - volMin) / volRange) * w;
            ctx.beginPath();
            ctx.moveTo(maxX, 0);
            ctx.lineTo(maxX, h);
            ctx.stroke();
        }
    }

    updateHandlePositions(): void {
        const volume = this.host.getVolume();
        if (!volume || !this.canvas) return;
        const handleMin = document.getElementById('handleMin');
        const handleMax = document.getElementById('handleMax');
        if (!handleMin || !handleMax) return;

        const volMin = volume.min;
        const volRange = volume.max - volMin;
        if (volRange <= 0) return;

        const container = this.canvas.parentElement;
        if (!container) return;
        const containerWidth = container.clientWidth;

        const minPos = ((this.windowMin - volMin) / volRange) * containerWidth;
        const maxPos = ((this.windowMax - volMin) / volRange) * containerWidth;

        handleMin.style.left = `${minPos - 5}px`;
        handleMax.style.left = `${maxPos - 5}px`;
    }

    updateLabels(): void {
        const minLabel = document.getElementById('histogramMin');
        const maxLabel = document.getElementById('histogramMax');
        if (minLabel) minLabel.textContent = Math.round(this.windowMin).toString();
        if (maxLabel) maxLabel.textContent = Math.round(this.windowMax).toString();
    }

    private initHandles(): void {
        const handleMin = document.getElementById('handleMin');
        const handleMax = document.getElementById('handleMax');
        if (!handleMin || !handleMax) return;

        const startDrag = (which: 'min' | 'max') => (e: MouseEvent) => {
            e.preventDefault();
            this.dragging = which;
        };

        handleMin.addEventListener('pointerdown', startDrag('min'), { signal: this.signal });
        handleMax.addEventListener('pointerdown', startDrag('max'), { signal: this.signal });

        window.addEventListener('pointermove', (e) => {
            if (!this.dragging) return;
            const volume = this.host.getVolume();
            if (!volume || !this.canvas) return;
            const container = this.canvas.parentElement;
            if (!container) return;
            const rect = container.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            const volMin = volume.min;
            const volRange = volume.max - volMin;
            const value = volMin + ratio * volRange;

            if (this.dragging === 'min') {
                this.windowMin = Math.min(value, this.windowMax - volRange * 0.004);
            } else {
                this.windowMax = Math.max(value, this.windowMin + volRange * 0.004);
            }

            this.applyWindow(this.windowMin, this.windowMax);
        }, { signal: this.signal });

        window.addEventListener('pointerup', () => {
            this.dragging = null;
        }, { signal: this.signal });
    }

    private bindResizeObserver(): void {
        const container = this.canvas?.parentElement;
        if (!container) return;
        const observer = new ResizeObserver(() => {
            this.draw();
            this.updateHandlePositions();
        });
        observer.observe(container);
        this.signal.addEventListener('abort', () => observer.disconnect(), { once: true });
    }
}
