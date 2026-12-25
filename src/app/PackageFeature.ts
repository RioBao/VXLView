import type { VolumeData } from '../data/VolumeData.js';
import { NetworkVolumeData } from '../data/NetworkVolumeData.js';
import { StreamingVolumeData } from '../data/StreamingVolumeData.js';
import { isVolumeFullyLoaded, type ViewerVolume } from '../data/VolumeStore.js';
import type { InspectionNote, ViewSnapshot } from '../inspection/InspectionTypes.js';
import {
    exportInspectionPackage,
    suggestPackageFilename,
    streamPackageFiles,
    computePackageFileList,
    type ExportVolumeSpec,
    type ExternalVolumeRef,
    type StreamingVolumeRef,
} from '../package/PackageExporter.js';
import { PackageLoader, PackageLoadError } from '../package/PackageLoader.js';
import { loadPackageBranding } from '../package/packageBranding.js';
import type { InspectionPackageManifest, RoiRef } from '../package/PackageManifest.js';
import { PackageModeController } from '../package/PackageMode.js';
import { CoverPage } from '../package/CoverPage.js';
import { loadRoiFromVxl } from '../package/RoiVxlLoader.js';
import { PackagePublisher } from '../package/PackagePublisher.js';
import type { ROIEntry } from '../segmentation/ROIModel.js';
import type { SegmentationStore } from '../segmentation/SegmentationStore.js';

const SHARE_SERVER_URL_KEY = 'vxlview_server_url';
const ACCESS_KEY_STORAGE_KEY = 'vxlview_access_key';

export interface PackageFeatureHost {
    getDropZoneEl: () => HTMLElement;
    resetForNewVolume: () => void;
    setUiLoading: (loading: boolean) => void;
    setUiFileLoaded: (name: string) => void;
    showLoadingOverlay: (message: string) => void;
    updateLoadingOverlay: (message: string) => void;
    hideLoadingOverlay: () => void;
    showErrorOverlay: (message: string) => void;
    showWarningOverlay: (title: string, message: string) => void;
    setFileNameText: (text: string) => void;
    setImageInfoText: (text: string) => void;
    refreshFooterInfoDetails: () => void;
    getCurrentVolume: () => ViewerVolume | null;
    replaceCurrentVolume: (
        volume: ViewerVolume,
        options: { disposePreviousStreaming: boolean; reset3DCache: boolean; resetResolution: boolean },
    ) => void;
    normalizeNavigationForVolume: (volume: ViewerVolume) => void;
    wireStreamingCallbacks: (volume: StreamingVolumeData | NetworkVolumeData) => void;
    configureSegmentationForVolume: (volume: ViewerVolume) => void;
    displayVolume: () => void;
    applyViewSnapshot: (snapshot: ViewSnapshot) => void;
    captureViewSnapshot: () => ViewSnapshot;
    getAllNotes: () => InspectionNote[];
    importNotesFromManifest: (notes: InspectionNote[]) => void;
    beginImportedNotesGuidedReview: (delayMs?: number) => void;
    ensureMaskVolumeForCurrentVolume: () => void;
    getRoiEntries: () => ROIEntry[];
    findRoiById: (id: string | null) => ROIEntry | null;
    addRoiWithClassId: (
        classId: number,
        options?: {
            id?: string;
            name?: string;
            colorHex?: string;
            visible?: boolean;
            locked?: boolean;
            description?: string;
            createdAt?: string;
        },
    ) => ROIEntry | null;
    getSegmentationStore: () => SegmentationStore;
    resetMaskSliceCaches: () => void;
    mark3DMaskDirty: () => void;
    mark3DPaletteDirty: () => void;
    schedule3DMaskSync: (options?: { immediate?: boolean; render?: boolean }) => void;
    scheduleSliceRender: () => void;
    renderRoiList: () => void;
    refreshExportPackageBtnState: () => void;
    getFileNameForExport: () => string;
    /** Notes and ROIs are now safely stored; closing the tab need not warn. */
    markWorkSaved: () => void;
}

export class PackageFeature {
    private readonly packageMode = new PackageModeController();
    private readonly coverPage = new CoverPage();

    constructor(private readonly host: PackageFeatureHost) {}

    dispose(): void {
        this.resetRuntimeState();
    }

    resetRuntimeState(): void {
        const wasActive = this.packageMode.isActive;
        if (wasActive) {
            this.packageMode.revertBranding(this.host.getDropZoneEl());
            this.packageMode.exit();
        }
        this.coverPage.hide();
        if (wasActive) {
            this.host.refreshExportPackageBtnState();
        }
    }

    canExportCurrentVolume(volume: ViewerVolume | null): boolean {
        return volume !== null
            && isVolumeFullyLoaded(volume)
            && !this.packageMode.isActive
            && !this.isNetworkVolume(volume);
    }

    /** Sharing needs a server; without one the Share button is not shown. */
    isShareConfigured(): boolean {
        return this.getShareServerUrl() !== '';
    }

    /** Share is available for all volume types (in-memory, network, and streaming). */
    canShareCurrentVolume(volume: ViewerVolume | null): boolean {
        return volume !== null && isVolumeFullyLoaded(volume) && !this.packageMode.isActive;
    }

    async loadFromManifest(manifestUrl: string): Promise<void> {
        const loader = new PackageLoader(manifestUrl);
        await this.loadFromPackageLoader(loader, 'Loading package...');
    }

    async loadFromPackageZip(zip: string | File): Promise<void> {
        this.host.resetForNewVolume();
        this.host.setUiLoading(true);
        this.host.showLoadingOverlay('Loading package...');

        let loader: PackageLoader;
        try {
            this.host.updateLoadingOverlay('Reading package...');
            loader = await (typeof zip === 'string' ? PackageLoader.fromZipUrl(zip) : PackageLoader.fromZipFile(zip));
        } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            this.host.showErrorOverlay(`Failed to load package: ${msg}`);
            this.host.setUiLoading(false);
            return;
        }

        await this.loadFromPackageLoader(loader, 'Loading package...', true);
    }

    async handleExportPackage(): Promise<void> {
        const volume = this.host.getCurrentVolume();
        if (!volume) {
            return;
        }
        if (this.isNetworkVolume(volume)) {
            this.host.showWarningOverlay(
                'Export Unavailable',
                'Export is unavailable for network-streamed volumes.',
            );
            return;
        }
        if (volume.isStreaming) {
            this.host.showWarningOverlay(
                'Export Unavailable',
                'Export for large streaming volumes is not supported yet. '
                + 'This file is loaded in streaming mode because it exceeds the in-memory browser limit.',
            );
            return;
        }
        if (!('data' in volume)) return;
        const volumeData = volume as VolumeData;

        this.host.showLoadingOverlay('Exporting package...');
        const brandingBundle = await loadPackageBranding(this.host.getFileNameForExport() || 'Inspection Package');
        const store = this.host.getSegmentationStore();
        const rois = this.host.getRoiEntries().map(entry => ({ entry, store }));

        try {
            const blob = await exportInspectionPackage({
                volume: volumeData,
                viewSnapshot: this.host.captureViewSnapshot(),
                notes: this.host.getAllNotes(),
                rois,
                branding: brandingBundle.branding,
                cover: brandingBundle.cover,
                logoFile: brandingBundle.logoFile,
                onProgress: (stage, pct) => {
                    this.host.updateLoadingOverlay(`Export: ${stage} ${pct}%`);
                },
            });
            const filename = suggestPackageFilename(brandingBundle.branding);
            const url = URL.createObjectURL(blob);
            const anchor = document.createElement('a');
            anchor.href = url;
            anchor.download = filename;
            anchor.click();
            URL.revokeObjectURL(url);
            this.host.markWorkSaved();
        } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            console.error('[Package] Export failed:', err);
            this.host.showErrorOverlay(`Export failed: ${msg}`);
            return;
        }

        this.host.hideLoadingOverlay();
    }

    async handleSharePackage(): Promise<void> {
        const volume = this.host.getCurrentVolume();
        if (!volume || !this.canShareCurrentVolume(volume)) {
            return;
        }

        const serverUrl = this.getShareServerUrl();
        if (!serverUrl) {
            this.host.showWarningOverlay(
                'Share Unavailable',
                'No share server configured. Set VITE_SHARE_SERVER_URL at build time or vxlview_server_url in localStorage.',
            );
            return;
        }

        const dialog = new ShareDialog(serverUrl, this.host);

        if (volume instanceof NetworkVolumeData) {
            // Already hosted — create a manifest that references the existing VXL URL.
            // No re-packing or re-uploading of the volume data.
            const spec: ExternalVolumeRef = {
                dimensions: volume.dimensions,
                spacing: volume.spacing,
                dataType: volume.dataType,
                externalUrl: volume.sourceUrl,
            };
            await dialog.show(spec);
        } else if (volume instanceof StreamingVolumeData) {
            // Large local file — pack on the fly reading slab-by-slab.
            const exportFile = volume.getExportFile();
            const exportLowRes = volume.getExportLowRes();
            if (!exportFile || !exportLowRes) {
                this.host.showWarningOverlay('Share Unavailable', 'Volume data is no longer available.');
                return;
            }
            const spec: StreamingVolumeRef = {
                dimensions: volume.dimensions,
                spacing: volume.spacing,
                metadata: volume.metadata,
                dataType: volume.dataType,
                min: volume.min,
                max: volume.max,
                file: exportFile,
                lowRes: exportLowRes,
                byteSwap: volume.byteSwap,
            };
            await dialog.show(spec);
        } else {
            // In-memory VolumeData — existing pack-and-upload path.
            if (!('data' in volume)) return;
            await dialog.show(volume as VolumeData);
        }
    }

    private getShareServerUrl(): string {
        // Build-time env var takes precedence (cast needed — VITE_* vars are user-defined)
        const buildTimeUrl = (import.meta.env as Record<string, string | undefined>)['VITE_SHARE_SERVER_URL'];
        if (buildTimeUrl) return buildTimeUrl;
        // Runtime localStorage fallback
        return localStorage.getItem(SHARE_SERVER_URL_KEY) ?? '';
    }

    private isNetworkVolume(volume: ViewerVolume): boolean {
        return volume instanceof NetworkVolumeData;
    }

    private async loadFromPackageLoader(loader: PackageLoader, initialOverlayText: string, alreadyPrepared = false): Promise<void> {
        if (!alreadyPrepared) {
            this.host.resetForNewVolume();
            this.host.setUiLoading(true);
            this.host.showLoadingOverlay(initialOverlayText);
        }

        let manifest: InspectionPackageManifest;
        try {
            this.host.updateLoadingOverlay('Reading manifest...');
            manifest = await loader.fetchManifest();
        } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            this.host.showErrorOverlay(`Failed to load package manifest: ${msg}`);
            this.host.setUiLoading(false);
            return;
        }

        if (window.location.search.includes('manifest=')) {
            const cleanUrl = new URL(window.location.href);
            cleanUrl.searchParams.delete('manifest');
            history.replaceState(null, '', cleanUrl.toString());
        }

        const remainingMs = PackageLoader.checkExpiry(manifest);
        if (remainingMs !== -1 && remainingMs <= 0) {
            console.warn('[ViewerApp] Manifest expiresAt indicates link may have expired');
        }

        this.packageMode.enter(manifest);
        this.packageMode.applyBranding(this.host.getDropZoneEl());
        this.host.refreshExportPackageBtnState();

        const logoBlobUrl = await loader.fetchLogo(manifest);

        if (manifest.cover?.enabled) {
            this.host.hideLoadingOverlay();
            this.host.setUiLoading(false);

            const preloadPromise = loader.startPreload(manifest, (stage, pct) => {
                this.coverPage.updateStatus(`${stage}${pct !== undefined ? ` ${pct}%` : ''}`);
            });
            let preloadErrorHandled = false;
            const handlePreloadError = (err: unknown): void => {
                if (preloadErrorHandled) return;
                preloadErrorHandled = true;
                this.handlePackageLoadFailure(err, logoBlobUrl);
            };

            this.coverPage.show(manifest, logoBlobUrl, () => {
                void preloadPromise
                    .then(async (volume) => {
                        await this.coverPage.waitForLaunchPaint();
                        await this.finishPackageLoad(manifest, volume, loader, logoBlobUrl, {
                            showLoadingOverlay: false,
                            updateStatus: (text) => this.coverPage.updateStatus(text),
                            revokeLogoOnComplete: false,
                        });
                        await this.coverPage.hideAnimated();
                        this.coverPage.revokeLogo();
                    })
                    .catch((err) => {
                        handlePreloadError(err);
                    });
            });

            preloadPromise.then(() => {
                this.coverPage.enableStart();
            }).catch((err) => {
                handlePreloadError(err);
            });
            return;
        }

        try {
            this.host.updateLoadingOverlay('Loading volume...');
            const volume = await loader.startPreload(manifest, (stage, pct) => {
                this.host.updateLoadingOverlay(`${stage}${pct !== undefined ? ` ${pct}%` : ''}`);
            });
            await this.finishPackageLoad(manifest, volume, loader, logoBlobUrl);
        } catch (err) {
            this.handlePackageLoadFailure(err, logoBlobUrl);
        }
    }

    private handlePackageLoadFailure(error: unknown, logoBlobUrl: string | null): void {
        this.coverPage.hide();
        this.host.hideLoadingOverlay();
        this.host.setUiLoading(false);
        if (logoBlobUrl?.startsWith('blob:')) {
            URL.revokeObjectURL(logoBlobUrl);
        }
        if (this.packageMode.isActive) {
            this.packageMode.revertBranding(this.host.getDropZoneEl());
            this.packageMode.exit();
            this.host.refreshExportPackageBtnState();
        }

        let userMessage: string;
        const isExpiredOrDeniedLink = error instanceof PackageLoadError
            && (
                error.httpStatus === 403
                || error.httpStatus === 404
                || (error.httpStatus === 400 && error.message.includes('Failed to fetch manifest'))
            );
        if (isExpiredOrDeniedLink) {
            userMessage = 'This inspection link is invalid, expired, or access was denied. Please request a new link.';
            console.error('[ViewerApp] Package load failure detail:', error.message);
        } else {
            userMessage = error instanceof Error ? error.message : String(error);
        }
        this.host.showErrorOverlay(userMessage);
    }

    private async finishPackageLoad(
        manifest: InspectionPackageManifest,
        volume: ViewerVolume,
        loader: PackageLoader,
        logoBlobUrl: string | null,
        options?: {
            showLoadingOverlay?: boolean;
            updateStatus?: (text: string) => void;
            revokeLogoOnComplete?: boolean;
        },
    ): Promise<void> {
        const showLoadingOverlay = options?.showLoadingOverlay ?? true;
        const updateStatus = options?.updateStatus;
        const revokeLogoOnComplete = options?.revokeLogoOnComplete ?? true;

        if (showLoadingOverlay) {
            this.host.showLoadingOverlay('Initializing...');
            this.host.setUiLoading(true);
        } else {
            updateStatus?.('Preparing viewer...');
        }

        this.host.replaceCurrentVolume(volume, {
            disposePreviousStreaming: false,
            reset3DCache: false,
            resetResolution: false,
        });
        this.host.normalizeNavigationForVolume(volume);
        if (volume.isStreaming) {
            this.host.wireStreamingCallbacks(volume as StreamingVolumeData | NetworkVolumeData);
        }

        const info = volume.getInfo();
        const title = manifest.branding.reportTitle;
        this.host.setFileNameText(title);
        const [w, h, d] = info.dimensions;
        this.host.setImageInfoText(`${w}x${h}x${d} ${info.dataType} (Package)`);
        this.host.refreshFooterInfoDetails();
        this.host.configureSegmentationForVolume(volume);

        this.host.displayVolume();
        this.host.applyViewSnapshot(manifest.initialViewState);

        if (manifest.rois && manifest.rois.length > 0) {
            if (showLoadingOverlay) {
                this.host.updateLoadingOverlay('Loading ROIs...');
            } else {
                updateStatus?.('Loading dataset assets...');
            }
            await this.loadPackageRois(manifest.rois, loader, volume.dimensions);
        }
        if (manifest.notes && manifest.notes.length > 0) {
            this.host.importNotesFromManifest(manifest.notes);
        }

        this.host.setUiFileLoaded(title);
        this.host.setUiLoading(false);
        if (showLoadingOverlay) {
            this.host.hideLoadingOverlay();
        }
        this.host.refreshExportPackageBtnState();
        if (manifest.notes && manifest.notes.length > 0) {
            this.host.beginImportedNotesGuidedReview(1100);
        }

        if (revokeLogoOnComplete && logoBlobUrl?.startsWith('blob:')) URL.revokeObjectURL(logoBlobUrl);
    }

    private async loadPackageRois(
        roiRefs: RoiRef[],
        loader: PackageLoader,
        dims: [number, number, number],
    ): Promise<void> {
        this.host.ensureMaskVolumeForCurrentVolume();

        for (const roiRef of roiRefs) {
            try {
                const existingRoi = this.host.findRoiById(roiRef.id);
                let classId: number;
                if (existingRoi) {
                    classId = existingRoi.classId;
                } else {
                    const maxClassId = this.host.getRoiEntries().reduce((m, r) => Math.max(m, r.classId), 0);
                    const newRoi = this.host.addRoiWithClassId(maxClassId + 1, {
                        id: roiRef.id,
                        name: roiRef.label,
                        colorHex: roiRef.color,
                        locked: true,
                        description: roiRef.description,
                        createdAt: roiRef.createdAt,
                    });
                    if (!newRoi) continue;
                    classId = newRoi.classId;
                }

                const vxlBuffer = await loader.loadRoiVxl(roiRef);
                loadRoiFromVxl(vxlBuffer, classId, this.host.getSegmentationStore(), dims);
            } catch (err) {
                console.warn(`[Package] Failed to load ROI "${roiRef.label}":`, err);
            }
        }

        this.host.resetMaskSliceCaches();
        this.host.mark3DMaskDirty();
        this.host.mark3DPaletteDirty();
        this.host.schedule3DMaskSync({ render: true });
        this.host.scheduleSliceRender();
        this.host.renderRoiList();
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// ShareDialog — multi-state modal for browser-direct S3 upload
// ──────────────────────────────────────────────────────────────────────────────

class ShareDialog {
    private overlay: HTMLElement | null = null;
    private abortController: AbortController | null = null;

    constructor(
        private readonly serverUrl: string,
        private readonly host: PackageFeatureHost,
    ) {}

    async show(volume: ExportVolumeSpec): Promise<void> {
        this.overlay = document.createElement('div');
        this.overlay.className = 'share-dialog-backdrop';
        document.body.appendChild(this.overlay);
        await this.runInputPhase(volume);
    }

    private close(): void {
        this.overlay?.remove();
        this.overlay = null;
        this.abortController?.abort();
        this.abortController = null;
    }

    private setContent(html: string): void {
        if (!this.overlay) return;
        this.overlay.innerHTML = `<div class="share-dialog-card">${html}</div>`;
    }

    // ── State: input ──────────────────────────────────────────────────────────

    private async runInputPhase(volume: ExportVolumeSpec): Promise<void> {
        const savedKey = localStorage.getItem(ACCESS_KEY_STORAGE_KEY) ?? '';
        this.setContent(`
            <div class="share-dialog-title">Share Inspection Package</div>
            <div class="share-dialog-body">
                <label class="share-dialog-label" for="shareKeyInput">Access key</label>
                <input id="shareKeyInput" class="share-dialog-input" type="password"
                    placeholder="XXXX-XXXX-XXXX-XXXX" value="${escapeHtml(savedKey)}" autocomplete="off">
                <div id="shareKeyError" class="share-dialog-error" style="display:none"></div>
            </div>
            <div class="share-dialog-actions">
                <button id="shareDialogShareBtn" class="share-dialog-btn-primary">Share</button>
                <button id="shareDialogCancelBtn" class="share-dialog-btn-secondary">Cancel</button>
            </div>
        `);

        const card = this.overlay!.querySelector('.share-dialog-card')!;
        const input = card.querySelector('#shareKeyInput') as HTMLInputElement;
        const errorEl = card.querySelector('#shareKeyError') as HTMLElement;
        const shareBtn = card.querySelector('#shareDialogShareBtn') as HTMLButtonElement;
        const cancelBtn = card.querySelector('#shareDialogCancelBtn') as HTMLButtonElement;

        input.focus();

        cancelBtn.addEventListener('click', () => this.close());
        this.overlay!.addEventListener('click', (e) => {
            if (e.target === this.overlay) this.close();
        });

        shareBtn.addEventListener('click', async () => {
            const key = input.value.trim();
            if (!key) {
                errorEl.textContent = 'Please enter a access key.';
                errorEl.style.display = '';
                input.focus();
                return;
            }
            localStorage.setItem(ACCESS_KEY_STORAGE_KEY, key);
            await this.runPublishPhase(key, volume);
        });

        input.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') shareBtn.click();
            if (e.key === 'Escape') this.close();
        });
    }

    // ── State: packing / uploading ────────────────────────────────────────────

    private async runPublishPhase(accessKey: string, volume: ExportVolumeSpec): Promise<void> {
        this.abortController = new AbortController();

        const brandingBundle = await loadPackageBranding(this.host.getFileNameForExport() || 'Inspection Package');
        const store = this.host.getSegmentationStore();
        const rois = this.host.getRoiEntries().map(entry => ({ entry, store }));

        const opts = {
            volume,
            viewSnapshot: this.host.captureViewSnapshot(),
            notes: this.host.getAllNotes(),
            rois,
            branding: brandingBundle.branding,
            cover: brandingBundle.cover,
            logoFile: brandingBundle.logoFile,
        };

        const fileList = computePackageFileList(opts);

        this.showProgress('Preparing...', 0, null, null, null, null);

        const publisher = new PackagePublisher({ shareServerUrl: this.serverUrl, accessKey });
        const generator = streamPackageFiles({
            ...opts,
            streaming: true,
            onProgress: (stage, pct) => {
                this.showProgress(`${stage}`, pct, null, null, null, null);
            },
        });

        try {
            const result = await publisher.publish(
                fileList,
                generator,
                (fileIndex, totalFiles, bytesUploaded, bytesTotal, fileName) => {
                    this.showProgress(
                        `Uploading ${fileName}`,
                        bytesTotal > 0 ? Math.round((bytesUploaded / bytesTotal) * 100) : 0,
                        fileIndex + 1,
                        totalFiles,
                        bytesUploaded,
                        bytesTotal,
                    );
                },
                this.abortController.signal,
            );
            this.host.markWorkSaved();
            this.showDone(result.shareLink, result.expiresAt);
        } catch (err) {
            if (err instanceof DOMException && err.name === 'AbortError') {
                this.close();
                return;
            }
            const msg = err instanceof Error ? err.message : String(err);
            this.showError(msg, () => void this.runPublishPhase(accessKey, volume));
        }
    }

    private showProgress(
        stage: string,
        pct: number,
        fileIndex: number | null,
        totalFiles: number | null,
        bytesUploaded: number | null,
        bytesTotal: number | null,
    ): void {
        if (!this.overlay) return;

        let card = this.overlay.querySelector('.share-dialog-card');
        if (!card || !card.querySelector('.share-dialog-progress-track')) {
            // First time entering progress state — build the card skeleton
            this.setContent(`
                <div class="share-dialog-title">Sharing Package</div>
                <div class="share-dialog-body">
                    <div id="shareProgressStage" class="share-dialog-stage"></div>
                    <div class="share-dialog-progress-track">
                        <div id="shareProgressFill" class="share-dialog-progress-fill"></div>
                    </div>
                    <div id="shareProgressFileInfo" class="share-dialog-file-info"></div>
                    <div id="shareProgressByteInfo" class="share-dialog-byte-info"></div>
                </div>
                <div class="share-dialog-actions">
                    <button id="shareDialogCancelBtn" class="share-dialog-btn-secondary">Cancel</button>
                </div>
            `);
            card = this.overlay.querySelector('.share-dialog-card')!;
            (card.querySelector('#shareDialogCancelBtn') as HTMLButtonElement)
                .addEventListener('click', () => { this.abortController?.abort(); this.close(); });
        }

        const stageEl = card.querySelector('#shareProgressStage') as HTMLElement | null;
        const fillEl = card.querySelector('#shareProgressFill') as HTMLElement | null;
        const fileInfoEl = card.querySelector('#shareProgressFileInfo') as HTMLElement | null;
        const byteInfoEl = card.querySelector('#shareProgressByteInfo') as HTMLElement | null;

        if (stageEl) stageEl.textContent = stage;
        if (fillEl) fillEl.style.width = `${Math.max(0, Math.min(100, pct))}%`;
        if (fileInfoEl) {
            fileInfoEl.textContent = fileIndex !== null && totalFiles !== null
                ? `File ${fileIndex} / ${totalFiles}` : '';
        }
        if (byteInfoEl) {
            byteInfoEl.textContent = bytesUploaded !== null && bytesTotal !== null && bytesTotal > 0
                ? `${formatMB(bytesUploaded)} / ${formatMB(bytesTotal)} MB` : '';
        }
    }

    // ── State: done ───────────────────────────────────────────────────────────

    private showDone(shareLink: string, expiresAt: string): void {
        const expiryDate = new Date(expiresAt).toLocaleDateString(undefined, {
            year: 'numeric', month: 'short', day: 'numeric',
        });
        this.setContent(`
            <div class="share-dialog-title">Link Created!</div>
            <div class="share-dialog-body">
                <div class="share-dialog-success-icon">&#10003;</div>
                <div class="share-dialog-label">Share link (expires ${expiryDate})</div>
                <div class="share-dialog-link-row">
                    <input id="shareLinkInput" class="share-dialog-input" type="text"
                        value="${escapeHtml(shareLink)}" readonly>
                    <button id="shareCopyBtn" class="share-dialog-btn-copy">Copy</button>
                </div>
            </div>
            <div class="share-dialog-actions">
                <button id="shareDialogDoneBtn" class="share-dialog-btn-primary">Done</button>
            </div>
        `);

        const card = this.overlay!.querySelector('.share-dialog-card')!;
        const copyBtn = card.querySelector('#shareCopyBtn') as HTMLButtonElement;
        const linkInput = card.querySelector('#shareLinkInput') as HTMLInputElement;
        const doneBtn = card.querySelector('#shareDialogDoneBtn') as HTMLButtonElement;

        linkInput.select();

        copyBtn.addEventListener('click', async () => {
            try {
                await navigator.clipboard.writeText(shareLink);
                copyBtn.textContent = 'Copied!';
                setTimeout(() => { copyBtn.textContent = 'Copy'; }, 2000);
            } catch {
                linkInput.select();
                document.execCommand('copy');
            }
        });

        doneBtn.addEventListener('click', () => this.close());
    }

    // ── State: error ──────────────────────────────────────────────────────────

    private showError(message: string, onRetry: () => void): void {
        this.setContent(`
            <div class="share-dialog-title">Share Failed</div>
            <div class="share-dialog-body">
                <div class="share-dialog-error-icon">&#x26A0;</div>
                <div class="share-dialog-error-text">${escapeHtml(message)}</div>
            </div>
            <div class="share-dialog-actions">
                <button id="shareDialogRetryBtn" class="share-dialog-btn-primary">Retry</button>
                <button id="shareDialogCloseBtn" class="share-dialog-btn-secondary">Close</button>
            </div>
        `);

        const card = this.overlay!.querySelector('.share-dialog-card')!;
        (card.querySelector('#shareDialogRetryBtn') as HTMLButtonElement)
            .addEventListener('click', onRetry);
        (card.querySelector('#shareDialogCloseBtn') as HTMLButtonElement)
            .addEventListener('click', () => this.close());
    }
}

function escapeHtml(s: string): string {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function formatMB(bytes: number): string {
    return (bytes / (1024 * 1024)).toFixed(1);
}
