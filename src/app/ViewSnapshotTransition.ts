export interface ViewSnapshotTransitionRunOptions {
    durationMs: number;
    onFrame: (easedProgress: number, linearProgress: number) => void;
    onComplete?: () => void;
    shouldContinue?: () => boolean;
}

const MIN_DURATION_MS = 120;
const MAX_DURATION_MS = 2000;

export function lerpNumber(from: number, to: number, t: number): number {
    return from + (to - from) * t;
}

function easeInOutSine(t: number): number {
    if (t <= 0) return 0;
    if (t >= 1) return 1;
    return -(Math.cos(Math.PI * t) - 1) / 2;
}

export function shortestAngleDeltaRad(from: number, to: number): number {
    const twoPi = Math.PI * 2;
    let delta = (to - from) % twoPi;
    if (delta > Math.PI) delta -= twoPi;
    if (delta < -Math.PI) delta += twoPi;
    return delta;
}

export class ViewSnapshotTransition {
    private frameId: number | null = null;
    private token = 0;

    cancel(): void {
        if (this.frameId != null) {
            cancelAnimationFrame(this.frameId);
            this.frameId = null;
        }
        this.token++;
    }

    run(options: ViewSnapshotTransitionRunOptions): void {
        this.cancel();
        const token = this.token;
        const safeDuration = Math.max(MIN_DURATION_MS, Math.min(MAX_DURATION_MS, Math.round(options.durationMs)));
        const startedAt = performance.now();

        const step = (now: number): void => {
            if (token !== this.token) return;
            if (options.shouldContinue && !options.shouldContinue()) {
                this.frameId = null;
                return;
            }

            const t = Math.max(0, Math.min(1, (now - startedAt) / safeDuration));
            const eased = easeInOutSine(t);
            options.onFrame(eased, t);

            if (t >= 1) {
                this.frameId = null;
                if (token !== this.token) return;
                options.onComplete?.();
                return;
            }

            this.frameId = requestAnimationFrame(step);
        };

        this.frameId = requestAnimationFrame(step);
    }
}
