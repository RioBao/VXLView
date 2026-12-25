export interface TopOverlayInteractionOptions {
    topOverlay: HTMLElement | null;
    signal?: AbortSignal;
    revealThresholdY?: number;
}

export interface ThreeDOverlayInteractionOptions {
    canvas3D: HTMLCanvasElement | null;
    viewport3DControls: HTMLElement | null;
    isPanelOpen: () => boolean;
    setControlsActive: (active: boolean) => void;
    scheduleControlsFade: () => void;
    signal?: AbortSignal;
}

export function bindTopOverlayInteraction(options: TopOverlayInteractionOptions): void {
    const topOverlay = options.topOverlay;
    if (!topOverlay) return;

    const revealThresholdY = options.revealThresholdY ?? 72;
    const listenerOptions = options.signal ? { signal: options.signal } : undefined;
    let timer: number | null = null;

    const clearTimer = (): void => {
        if (timer != null) {
            clearTimeout(timer);
            timer = null;
        }
    };

    const showTopOverlay = (): void => {
        topOverlay.classList.add('reveal');
        clearTimer();
        timer = window.setTimeout(() => {
            if (!topOverlay.matches(':hover')) {
                topOverlay.classList.remove('reveal');
            }
        }, 1500);
    };

    document.addEventListener('mousemove', (e) => {
        if (e.clientY <= revealThresholdY) {
            showTopOverlay();
        }
    }, listenerOptions);

    topOverlay.addEventListener('mouseenter', () => {
        topOverlay.classList.add('reveal');
        clearTimer();
    }, listenerOptions);

    topOverlay.addEventListener('mouseleave', () => {
        clearTimer();
        timer = window.setTimeout(() => {
            topOverlay.classList.remove('reveal');
        }, 700);
    }, listenerOptions);

    if (options.signal) {
        if (options.signal.aborted) {
            clearTimer();
            return;
        }
        options.signal.addEventListener('abort', clearTimer, { once: true });
    }

    showTopOverlay();
}

export function bindThreeDOverlayInteraction(options: ThreeDOverlayInteractionOptions): void {
    const canvas3D = options.canvas3D;
    const viewport3DControls = options.viewport3DControls;
    if (!canvas3D || !viewport3DControls) return;

    const viewport3DContainer = canvas3D.parentElement;
    if (!viewport3DContainer) return;

    const listenerOptions = options.signal ? { signal: options.signal } : undefined;
    const activateControls = (): void => {
        options.setControlsActive(true);
        options.scheduleControlsFade();
    };

    viewport3DContainer.addEventListener('mouseenter', activateControls, listenerOptions);
    viewport3DContainer.addEventListener('mousemove', activateControls, listenerOptions);
    viewport3DContainer.addEventListener('mouseleave', () => {
        if (!options.isPanelOpen()) {
            options.setControlsActive(false);
        }
    }, listenerOptions);

    viewport3DControls.addEventListener('mouseenter', () => {
        options.setControlsActive(true);
    }, listenerOptions);

    viewport3DControls.addEventListener('mouseleave', () => {
        if (!options.isPanelOpen()) {
            options.scheduleControlsFade();
        }
    }, listenerOptions);
}
