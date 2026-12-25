import {
    createDraggableOverlayController,
    type DraggableOverlayConfig,
    type DraggableOverlayControllerHandle,
} from './DraggableOverlayController.js';

export type OverlayDockId = 'toolDock' | 'histogram' | 'segmentation' | 'slice' | 'notes';

export interface OverlayDockEntry {
    id: OverlayDockId;
    config: DraggableOverlayConfig;
    clampOnInit?: boolean;
}

/**
 * Owns the draggable overlay handles for ViewerApp's panels. Each panel is
 * registered once with a `DraggableOverlayConfig`; the manager then handles
 * clamping (single or all at once) without ViewerApp tracking per-panel state.
 */
export class OverlayDockManager {
    private readonly handles = new Map<OverlayDockId, DraggableOverlayControllerHandle>();

    constructor(
        private readonly container: HTMLElement,
        private readonly signal: AbortSignal,
    ) {}

    register(entry: OverlayDockEntry): void {
        const handle = createDraggableOverlayController(
            this.container,
            entry.config,
            { clampOnInit: entry.clampOnInit ?? false },
            this.signal,
        );
        if (handle) {
            this.handles.set(entry.id, handle);
        }
    }

    clamp(id: OverlayDockId): void {
        this.handles.get(id)?.clampPosition();
    }

    clampAll(): void {
        for (const handle of this.handles.values()) {
            handle.clampPosition();
        }
    }
}
