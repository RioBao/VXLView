export interface DraggableOverlayConfig {
    panel: HTMLElement | null;
    grip: HTMLElement | null;
    storageKeyPrefix: string;
    defaultLeft: number;
    defaultTop: number;
    minLeft: number;
    minTop: number;
    fallbackWidth: number;
    fallbackHeight: number;
    setRightAuto?: boolean;
    setBottomAuto?: boolean;
    onPositionApplied?: () => void;
}

export interface BindDraggableOverlayOptions {
    clampOnInit?: boolean;
}

export interface DraggableOverlayControllerHandle {
    setPosition(left: number, top: number, persist?: boolean): void;
    clampPosition(): void;
    persistPosition(): void;
}

function readStoredOverlayPosition(storageKeyPrefix: string): { left: number; top: number } | null {
    try {
        const left = parseInt(localStorage.getItem(`${storageKeyPrefix}.left`) || '', 10);
        const top = parseInt(localStorage.getItem(`${storageKeyPrefix}.top`) || '', 10);
        if (Number.isFinite(left) && Number.isFinite(top)) {
            return { left, top };
        }
    } catch {
        // Ignore storage read failures.
    }
    return null;
}

export function createDraggableOverlayController(
    config: DraggableOverlayConfig,
    options: BindDraggableOverlayOptions = {},
    signal?: AbortSignal,
): DraggableOverlayControllerHandle | null {
    const panel = config.panel;
    const grip = config.grip;
    // Panels are positioned in their parent.
    const container = panel?.parentElement;
    if (!panel || !grip || !container) return null;

    const persistPosition = (): void => {
        try {
            localStorage.setItem(
                `${config.storageKeyPrefix}.left`,
                `${Math.round(parseFloat(panel.style.left || `${config.defaultLeft}`))}`,
            );
            localStorage.setItem(
                `${config.storageKeyPrefix}.top`,
                `${Math.round(parseFloat(panel.style.top || `${config.defaultTop}`))}`,
            );
        } catch {
            // Persistence is optional.
        }
    };

    const setPosition = (left: number, top: number, persist = true): void => {
        const containerRect = container.getBoundingClientRect();
        // Layout sizes, so the open/close transform animation doesn't skew them.
        const panelWidth = panel.offsetWidth || config.fallbackWidth;
        const panelHeight = panel.offsetHeight || config.fallbackHeight;
        const maxLeft = Math.max(config.minLeft, containerRect.width - panelWidth - 8);
        const maxTop = Math.max(config.minTop, containerRect.height - panelHeight - 8);

        const clampedLeft = Math.max(config.minLeft, Math.min(maxLeft, left));
        const clampedTop = Math.max(config.minTop, Math.min(maxTop, top));

        panel.style.left = `${Math.round(clampedLeft)}px`;
        panel.style.top = `${Math.round(clampedTop)}px`;
        if (config.setRightAuto) {
            panel.style.right = 'auto';
        }
        if (config.setBottomAuto) {
            panel.style.bottom = 'auto';
        }

        config.onPositionApplied?.();
        if (persist) {
            persistPosition();
        }
    };

    const clampPosition = (): void => {
        if (!panel.style.left) {
            // Never placed by hand: keep the CSS position (e.g. right-aligned)
            // instead of jumping to defaultLeft over the tool dock.
            // Layout offsets, so the open/close transform animation doesn't skew it.
            if (panel.offsetWidth > 0) {
                setPosition(panel.offsetLeft, panel.offsetTop, false);
                return;
            }
        }
        const left = parseFloat(panel.style.left || `${config.defaultLeft}`);
        const top = parseFloat(panel.style.top || `${config.defaultTop}`);
        setPosition(left, top, false);
    };

    const saved = readStoredOverlayPosition(config.storageKeyPrefix);
    if (saved) {
        setPosition(saved.left, saved.top, false);
    } else if (options.clampOnInit) {
        clampPosition();
    }

    // A panel whose content grew past the bottom moves up. offsetHeight is 0 while hidden.
    const growth = new ResizeObserver(() => {
        if (panel.offsetTop + panel.offsetHeight > container.clientHeight - 8) clampPosition();
    });
    growth.observe(panel);
    signal?.addEventListener('abort', () => growth.disconnect(), { once: true });

    let dragging = false;
    let startX = 0;
    let startY = 0;
    let startLeft = 0;
    let startTop = 0;

    const onPointerMove = (e: PointerEvent): void => {
        if (!dragging) return;
        e.preventDefault();
        const nextLeft = startLeft + (e.clientX - startX);
        const nextTop = startTop + (e.clientY - startY);
        setPosition(nextLeft, nextTop, false);
    };

    const stopDragging = (): void => {
        if (!dragging) return;
        dragging = false;
        panel.classList.remove('dragging');
        persistPosition();
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerup', stopDragging);
        window.removeEventListener('pointercancel', stopDragging);
    };

    const onPointerDown = (e: PointerEvent): void => {
        if (e.button !== 0) return;
        e.preventDefault();
        e.stopPropagation();

        const containerRect = container.getBoundingClientRect();
        const panelRect = panel.getBoundingClientRect();
        dragging = true;
        startX = e.clientX;
        startY = e.clientY;
        startLeft = panelRect.left - containerRect.left;
        startTop = panelRect.top - containerRect.top;

        panel.classList.add('dragging');
        window.addEventListener('pointermove', onPointerMove);
        window.addEventListener('pointerup', stopDragging);
        window.addEventListener('pointercancel', stopDragging);
    };

    if (signal) {
        if (signal.aborted) {
            return { setPosition, clampPosition, persistPosition };
        }
        grip.addEventListener('pointerdown', onPointerDown, { signal });
        signal.addEventListener('abort', stopDragging, { once: true });
    } else {
        grip.addEventListener('pointerdown', onPointerDown);
    }

    return { setPosition, clampPosition, persistPosition };
}
