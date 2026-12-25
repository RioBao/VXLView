/**
 * PackageModeController — manages view-only state when loading an inspection package.
 *
 * Responsibilities:
 *  - Tracks active/inactive state
 *  - Applies and reverts branding (title, accent color, header text)
 *  - Provides isActive flag for UI guards
 */

import type { InspectionPackageManifest } from './PackageManifest.js';

export class PackageModeController {
    private _manifest: InspectionPackageManifest | null = null;
    private _originalTitle: string = document.title;
    private _originalAccent: string = '';
    private _fileNameEl: HTMLElement | null = null;
    private _originalFileName: string = '';

    get isActive(): boolean {
        return this._manifest !== null;
    }

    get manifest(): InspectionPackageManifest | null {
        return this._manifest;
    }

    enter(manifest: InspectionPackageManifest): void {
        this._manifest = manifest;
    }

    exit(): void {
        this._manifest = null;
    }

    /**
     * Apply branding to the container element and document.
     * Stores original values so they can be reverted later.
     */
    applyBranding(containerEl: HTMLElement): void {
        if (!this._manifest) return;
        const { branding } = this._manifest;

        // Save originals
        this._originalTitle = document.title;
        this._originalAccent = containerEl.style.getPropertyValue('--accent');

        // Update document title
        document.title = `${branding.reportTitle} — ${branding.companyName}`;

        // Override accent color if specified
        if (branding.primaryColor) {
            containerEl.style.setProperty('--accent', branding.primaryColor);
        }

        // Update header filename display to show report title
        const fileNameEl = document.getElementById('fileName');
        if (fileNameEl) {
            this._fileNameEl = fileNameEl;
            this._originalFileName = fileNameEl.textContent ?? '';
            fileNameEl.textContent = branding.reportTitle;
        }
    }

    /**
     * Revert all branding changes applied by applyBranding().
     */
    revertBranding(containerEl: HTMLElement): void {
        document.title = this._originalTitle;

        if (this._originalAccent) {
            containerEl.style.setProperty('--accent', this._originalAccent);
        } else {
            containerEl.style.removeProperty('--accent');
        }

        if (this._fileNameEl) {
            this._fileNameEl.textContent = this._originalFileName;
            this._fileNameEl = null;
        }
    }
}
