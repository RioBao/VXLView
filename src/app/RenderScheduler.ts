import type { ViewAxis } from '../types.js';

export interface RenderSchedulerDeps {
    renderAll: () => void;
    renderSlices: () => void;
    renderSlice: (axis: ViewAxis) => void;
}

/**
 * Coordinates rAF-based render scheduling. Multiple callers request renders
 * during the same frame; this dedup'es them and chooses the right path:
 *   - scheduleRender()         -> renderAll on the next frame (full slices + 3D)
 *   - scheduleSliceRender()    -> renderSlices on the next frame (slices only)
 *   - scheduleAxisRender(axis) -> renderSlice(axis) on the next frame
 *
 * If a scheduleRender() arrives after a scheduleSliceRender() in the same
 * frame the pending render is upgraded to a full render (renderPendingFull).
 */
export class RenderScheduler {
    private renderPending = false;
    private renderPendingFull = false;
    private axisRenderPending = false;
    private pendingAxisRenders = new Set<ViewAxis>();

    constructor(private readonly deps: RenderSchedulerDeps) {}

    scheduleRender(): void {
        this.renderPendingFull = true;
        if (this.renderPending) return;
        this.renderPending = true;
        requestAnimationFrame(() => this.flush());
    }

    scheduleSliceRender(): void {
        if (this.renderPending) return;
        this.renderPending = true;
        requestAnimationFrame(() => this.flush());
    }

    scheduleAxisRender(axis: ViewAxis): void {
        this.pendingAxisRenders.add(axis);
        if (this.axisRenderPending) return;
        this.axisRenderPending = true;
        requestAnimationFrame(() => {
            this.axisRenderPending = false;
            const axes = Array.from(this.pendingAxisRenders);
            this.pendingAxisRenders.clear();
            for (const a of axes) {
                this.deps.renderSlice(a);
            }
        });
    }

    private flush(): void {
        this.renderPending = false;
        if (this.renderPendingFull) {
            this.renderPendingFull = false;
            this.deps.renderAll();
        } else {
            this.deps.renderSlices();
        }
    }
}
