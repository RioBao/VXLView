import type { SliceRenderer } from '../gpu/SliceRenderer.js';
import type { ViewAxis } from '../types.js';

type Modifiers = { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean };

export interface BrushCursorHost {
    sliceCanvases: Record<ViewAxis, HTMLCanvasElement | null>;
    sliceRenderers: Record<ViewAxis, SliceRenderer | null>;
    viewportContainers: Record<ViewAxis, HTMLElement>;
    /** Would a click with these modifiers paint with the brush? */
    shouldUseBrushTool: (modifiers: Modifiers) => boolean;
    /** 1 = paint, 0 = erase, for these modifiers. */
    getBrushPaintValue: (modifiers: Modifiers) => 0 | 1;
    getBrushRadius: () => number;
    /** Called when the outline appears or disappears, to update the mouse cursor. */
    onVisibilityChange: () => void;
}

const AXES: ViewAxis[] = ['xy', 'xz', 'yz'];

/**
 * Outline of the brush that follows the mouse on the 2D views while the brush
 * would paint, sized to the brush at the current zoom (a CSS cursor image is
 * capped at 128 px, too small for large brushes). Dashed when it would erase.
 */
export class BrushCursor {
    private readonly el: HTMLDivElement;
    private pointer: { axis: ViewAxis; clientX: number; clientY: number } | null = null;
    private modifiers: Modifiers = {};
    private shown = false;

    /** True while the outline replaces the mouse cursor on a 2D view. */
    get isShowing(): boolean {
        return this.shown;
    }

    constructor(private readonly host: BrushCursorHost, signal: AbortSignal) {
        this.el = document.createElement('div');
        this.el.className = 'brush-cursor';

        for (const axis of AXES) {
            const canvas = host.sliceCanvases[axis];
            if (!canvas) continue;
            canvas.addEventListener('mousemove', (e) => {
                this.pointer = { axis, clientX: e.clientX, clientY: e.clientY };
                this.modifiers = e;
                this.refresh();
            }, { signal });
            canvas.addEventListener('mouseleave', () => {
                this.pointer = null;
                this.refresh();
            }, { signal });
            // Zoom and slice scroll change the view under a still mouse.
            canvas.addEventListener('wheel', () => requestAnimationFrame(() => this.refresh()), { signal, passive: true });
        }
        const onKey = (e: KeyboardEvent): void => {
            this.modifiers = e;
            this.refresh();
        };
        window.addEventListener('keydown', onKey, { signal });
        window.addEventListener('keyup', onKey, { signal });
    }

    /** Re-evaluate after a tool, mode, brush size or view change. */
    refresh(): void {
        const p = this.pointer;
        const canvas = p ? this.host.sliceCanvases[p.axis] : null;
        const renderer = p ? this.host.sliceRenderers[p.axis] : null;
        const scale = renderer?.getCanvasPixelsPerSlicePixel() ?? 0;
        if (!p || !canvas || !renderer || scale <= 0 || canvas.clientWidth === 0
            || !this.host.shouldUseBrushTool(this.modifiers)) {
            this.hide();
            return;
        }

        // Centre on the voxel the brush will stamp around, like the paint op.
        const rect = canvas.getBoundingClientRect();
        const dpr = canvas.width / canvas.clientWidth;
        const [sx, sy] = renderer.canvasToSlice((p.clientX - rect.left) * dpr, (p.clientY - rect.top) * dpr);
        const [cx, cy] = renderer.sliceToCanvas(Math.floor(sx) + 0.5, Math.floor(sy) + 0.5);
        // The brush covers voxel centres within r, so its edge is at r + 0.5.
        const radius = Math.max(3, (Math.max(1, Math.floor(this.host.getBrushRadius())) + 0.5) * scale / dpr);

        const container = this.host.viewportContainers[p.axis];
        if (this.el.parentElement !== container) container.appendChild(this.el);
        const containerRect = container.getBoundingClientRect();
        const left = rect.left - containerRect.left + cx / dpr;
        const top = rect.top - containerRect.top + cy / dpr;
        this.el.style.width = this.el.style.height = `${radius * 2}px`;
        this.el.style.transform = `translate(${left - radius}px, ${top - radius}px)`;
        this.el.classList.toggle('erase', this.host.getBrushPaintValue(this.modifiers) === 0);
        this.el.style.display = 'block';
        if (!this.shown) {
            this.shown = true;
            this.host.onVisibilityChange();
        }
    }

    private hide(): void {
        this.el.style.display = 'none';
        if (this.shown) {
            this.shown = false;
            this.host.onVisibilityChange();
        }
    }
}
