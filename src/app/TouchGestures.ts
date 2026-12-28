export interface TouchGestureTarget {
    /** One finger acts as the mouse: a tool is on, or the view is turned by dragging. */
    dragIsMouse: () => boolean;
    /** One finger moved down by `dy` CSS px, when it doesn't act as the mouse. */
    onScroll?: (dy: number) => void;
    /** Two fingers: spread by `factor` and moved by `dx`, `dy` CSS px since the last call. */
    onPinch: (factor: number, dx: number, dy: number) => void;
}

/** A finger that moved less than this (CSS px) is still a tap. */
const TAP_SLOP = 8;
const DOUBLE_TAP_MS = 350;

/**
 * Touch for a view canvas. Drags that act as the mouse are passed on as mouse
 * events, so every tool works without knowing about touch. Single taps need
 * nothing here: the browser itself follows them with mouse events.
 */
export function bindTouchGestures(canvas: HTMLCanvasElement, target: TouchGestureTarget, signal: AbortSignal): void {
    const fingers = new Map<number, { x: number; y: number }>();
    let mode: 'undecided' | 'mouse' | 'scroll' | 'pinch' | 'done' = 'undecided';
    let start = { x: 0, y: 0 };
    let lastTap = { time: -Infinity, x: 0, y: 0 };
    let lastTouch = -Infinity;

    const mouse = (type: string, { x, y }: { x: number; y: number }): void => {
        canvas.dispatchEvent(new MouseEvent(type, {
            bubbles: true, cancelable: true, clientX: x, clientY: y, buttons: type === 'mouseup' ? 0 : 1,
        }));
    };
    const spread = (): { x: number; y: number; size: number } => {
        const [a, b] = [...fingers.values()];
        return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, size: Math.max(20, Math.hypot(a.x - b.x, a.y - b.y)) };
    };

    canvas.addEventListener('pointerdown', (e) => {
        if (e.pointerType !== 'touch') return;
        fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (fingers.size === 1) {
            mode = 'undecided';
            start = { x: e.clientX, y: e.clientY };
        } else if (mode !== 'mouse') {
            mode = fingers.size === 2 ? 'pinch' : 'done';
        }
    }, { signal });

    canvas.addEventListener('pointermove', (e) => {
        const finger = fingers.get(e.pointerId);
        if (!finger) return;
        const at = { x: e.clientX, y: e.clientY };

        if (mode === 'undecided' && Math.hypot(at.x - start.x, at.y - start.y) > TAP_SLOP) {
            mode = target.dragIsMouse() ? 'mouse' : 'scroll';
            if (mode === 'mouse') mouse('mousedown', start);
        }
        if (mode === 'pinch') {
            const before = spread();
            fingers.set(e.pointerId, at);
            const after = spread();
            target.onPinch(after.size / before.size, after.x - before.x, after.y - before.y);
            return;
        }
        if (mode === 'mouse' && e.isPrimary) mouse('mousemove', at);
        if (mode === 'scroll') target.onScroll?.(at.y - finger.y);
        if (mode !== 'undecided') fingers.set(e.pointerId, at);
    }, { signal });

    const release = (e: PointerEvent): void => {
        if (!fingers.delete(e.pointerId)) return;
        lastTouch = e.timeStamp;
        if (mode === 'mouse') {
            if (!e.isPrimary) return;
            mouse('mouseup', { x: e.clientX, y: e.clientY });
        } else if (mode === 'undecided' && e.type === 'pointerup') {
            const near = Math.hypot(e.clientX - lastTap.x, e.clientY - lastTap.y) < 30;
            const double = near && e.timeStamp - lastTap.time < DOUBLE_TAP_MS;
            lastTap = { time: double ? -Infinity : e.timeStamp, x: e.clientX, y: e.clientY };
            if (double) mouse('dblclick', lastTap);
        }
        mode = 'done'; // the finger left over from a pinch does nothing
    };
    canvas.addEventListener('pointerup', release, { signal });
    canvas.addEventListener('pointercancel', release, { signal });

    // Not every phone browser sends its own double-click; ours above is enough.
    canvas.addEventListener('dblclick', (e) => {
        if (e.isTrusted && e.timeStamp - lastTouch < 1000) e.stopImmediatePropagation();
    }, { capture: true, signal });
}
