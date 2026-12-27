export interface OverlayPanelState {
    histogramOpen: boolean;
    aboutOpen: boolean;
    footerInfoOpen: boolean;
    threeDPanelOpen: boolean;
}

export class OverlayPanelStateController {
    private readonly _state: OverlayPanelState;

    constructor(initial: Partial<OverlayPanelState> = {}) {
        this._state = {
            histogramOpen: false,
            aboutOpen: false,
            footerInfoOpen: false,
            threeDPanelOpen: false,
            ...initial,
        };
    }

    get state(): Readonly<OverlayPanelState> {
        return this._state;
    }

    setAboutOpen(open: boolean): void {
        this._state.aboutOpen = !!open;
    }

    toggleAboutOpen(forceOpen: boolean | null = null): boolean {
        const next = forceOpen === null ? !this._state.aboutOpen : !!forceOpen;
        this.setAboutOpen(next);
        return next;
    }

    setFooterInfoOpen(open: boolean): void {
        this._state.footerInfoOpen = !!open;
    }

    toggleFooterInfoOpen(forceOpen: boolean | null = null): boolean {
        const next = forceOpen === null ? !this._state.footerInfoOpen : !!forceOpen;
        this.setFooterInfoOpen(next);
        return next;
    }

    setThreeDPanelOpen(open: boolean): void {
        this._state.threeDPanelOpen = !!open;
    }

    toggleThreeDPanelOpen(forceOpen: boolean | null = null): boolean {
        const next = forceOpen === null ? !this._state.threeDPanelOpen : !!forceOpen;
        this.setThreeDPanelOpen(next);
        return next;
    }

    setHistogramOpen(open: boolean): void {
        this._state.histogramOpen = !!open;
    }

    toggleHistogramOpen(forceOpen: boolean | null = null): boolean {
        const next = forceOpen === null ? !this._state.histogramOpen : !!forceOpen;
        this.setHistogramOpen(next);
        return next;
    }
}
