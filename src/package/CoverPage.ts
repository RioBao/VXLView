/**
 * CoverPage — branded landing screen shown before the volume loads.
 *
 * Injects into #coverPageOverlay. Accepts an onStart callback which fires
 * when the user clicks "Start Viewing" (or the equivalent branded label).
 */

import type { InspectionPackageManifest } from './PackageManifest.js';

const COVER_EXIT_MS = 900;

export class CoverPage {
    private overlay: HTMLElement | null;
    private startBtn: HTMLButtonElement | null = null;
    private statusEl: HTMLElement | null = null;
    private logoBlobUrl: string | null = null;

    constructor() {
        this.overlay = document.getElementById('coverPageOverlay');
    }

    /**
     * Show the cover page. Renders branding, summary, disclaimer.
     * Calls onStart() when the user clicks the start button.
     */
    show(
        manifest: InspectionPackageManifest,
        logoBlobUrl: string | null,
        onStart: () => void,
    ): void {
        if (!this.overlay) return;

        this.logoBlobUrl = logoBlobUrl;
        const { branding, cover } = manifest;
        const primaryColor = sanitizeCssColor(branding.primaryColor) ?? 'var(--accent)';
        const startLabel = cover?.startLabel ?? 'Launch Viewer';
        const tagline = branding.tagline?.trim();
        const datasetDescription = cover?.summary?.trim();
        const disclaimer = cover?.disclaimer?.trim();

        this.overlay.classList.remove('is-launching', 'is-leaving');

        this.overlay.innerHTML = `
            <div class="cover-card">
                <div class="cover-brand-block">
                    ${logoBlobUrl ? `
                        <div class="cover-logo-frame">
                            <img class="cover-logo" src="${escapeHtml(logoBlobUrl)}" alt="${escapeHtml(branding.companyName)} logo">
                        </div>
                    ` : ''}
                    <div class="cover-company">${escapeHtml(branding.companyName)}</div>
                    ${tagline ? `<div class="cover-tagline">${escapeHtml(tagline)}</div>` : ''}
                </div>
                <div class="cover-dataset-block">
                    <h1 class="cover-dataset-title">${escapeHtml(branding.reportTitle)}</h1>
                    ${datasetDescription ? `<p class="cover-dataset-description">${escapeHtml(datasetDescription)}</p>` : ''}
                </div>
                <div class="cover-status" id="coverStatus">Preparing dataset...</div>
                <div class="cover-cta-row">
                    <button class="cover-start-btn" id="coverStartBtn" disabled
                        style="--cover-accent: ${primaryColor}">
                        ${escapeHtml(startLabel)}
                    </button>
                </div>
                ${disclaimer ? `<p class="cover-disclaimer">${escapeHtml(disclaimer)}</p>` : ''}
            </div>
        `;

        this.startBtn = this.overlay.querySelector('#coverStartBtn');
        this.statusEl = this.overlay.querySelector('#coverStatus');

        this.startBtn?.addEventListener('click', () => {
            this.setLaunching();
            onStart();
        }, { once: true });

        this.overlay.style.display = 'flex';
        this.overlay.removeAttribute('hidden');
    }

    /** Update the loading status text shown below the summary. */
    updateStatus(text: string): void {
        if (this.statusEl) this.statusEl.textContent = text;
    }

    /** Enable the primary CTA once the dataset is fully preloaded. */
    enableStart(): void {
        if (this.startBtn) {
            this.startBtn.disabled = false;
            this.startBtn.focus();
        }
        if (this.statusEl) this.statusEl.textContent = 'Dataset Ready';
    }

    setLaunching(): void {
        if (this.overlay) {
            this.overlay.classList.add('is-launching');
        }
        if (this.startBtn) {
            this.startBtn.disabled = true;
            this.startBtn.blur();
        }
        if (this.statusEl) this.statusEl.textContent = 'Launching viewer...';
    }

    async waitForLaunchPaint(): Promise<void> {
        if (!this.overlay || this.overlay.hasAttribute('hidden')) return;
        await new Promise<void>((resolve) => {
            requestAnimationFrame(() => {
                requestAnimationFrame(() => resolve());
            });
        });
    }

    async hideAnimated(): Promise<void> {
        if (!this.overlay || this.overlay.hasAttribute('hidden')) return;
        this.overlay.classList.add('is-leaving');
        await new Promise<void>((resolve) => {
            window.setTimeout(resolve, COVER_EXIT_MS);
        });
        this.hide();
    }

    /** Hide and clean up the cover page. */
    hide(): void {
        if (!this.overlay) return;
        this.overlay.classList.remove('is-launching', 'is-leaving');
        this.overlay.style.display = 'none';
        this.overlay.setAttribute('hidden', '');
        this.overlay.innerHTML = '';
        this.startBtn = null;
        this.statusEl = null;
    }

    revokeLogo(): void {
        if (this.logoBlobUrl && isObjectUrl(this.logoBlobUrl)) {
            URL.revokeObjectURL(this.logoBlobUrl);
        }
        this.logoBlobUrl = null;
    }

    /** Free the logo blob URL (call when done). */
    dispose(): void {
        this.hide();
        this.revokeLogo();
    }
}

function escapeHtml(text: string): string {
    return text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function sanitizeCssColor(raw: string | undefined): string | null {
    if (!raw) return null;
    const value = raw.trim();
    if (!value || value.length > 64) return null;
    if (/["'<>;]/.test(value)) return null;
    if (typeof CSS !== 'undefined' && typeof CSS.supports === 'function' && CSS.supports('color', value)) {
        return value;
    }
    return null;
}

function isObjectUrl(url: string): boolean {
    return url.startsWith('blob:');
}
