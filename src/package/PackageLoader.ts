/**
 * PackageLoader — fetch and resolve a VXL inspection package manifest.
 *
 * Handles:
 *  - Fetching and validating package.json manifest
 *  - Resolving relative URLs relative to the manifest's base URL
 *  - Preloading the volume via loadVxlFromUrl()
 *  - Loading individual ROI .vxl files (fully, not Range-streamed)
 *  - Fetching the logo as a blob: URL
 *  - Loading from a ZIP: an exported package opened from disk, or a server-hosted one (?zip=...)
 */

import { strFromU8, unzipSync } from 'fflate';
import { validateManifest, type InspectionPackageManifest, type RoiRef } from './PackageManifest.js';
import { loadVxlFromUrl } from '../loaders/VxlLoader.js';
import type { NetworkVolumeData } from '../data/NetworkVolumeData.js';
import type { LoadProgress } from '../loaders/VolumeLoader.js';
import { bytesPerVoxel, parseVxl, stackBytes, vxlDtypeToVoxelDataType } from '../formats/vxl.js';
import { VolumeData } from '../data/VolumeData.js';

export type PackagePreloadedVolume = NetworkVolumeData | VolumeData;

/** Structured fetch error preserving HTTP status for caller to branch on. */
export class PackageLoadError extends Error {
    constructor(message: string, public readonly httpStatus?: number) {
        super(message);
        this.name = 'PackageLoadError';
    }
}

/**
 * If `err` is a plain Error whose message contains "HTTP NNN", re-throw it as a
 * PackageLoadError with the extracted status. Otherwise return it unchanged.
 * This bridges generic errors from VxlLoader / NetworkVolumeData into the
 * structured error type so callers can branch on httpStatus.
 */
function promoteHttpError(err: unknown): unknown {
    if (err instanceof PackageLoadError) return err;
    if (err instanceof Error) {
        const m = err.message.match(/\bHTTP\s+(\d{3})\b/i);
        if (m) return new PackageLoadError(err.message, parseInt(m[1], 10));
    }
    return err;
}

export class PackageLoader {
    /** Base URL derived from manifest URL (strips the filename component). */
    readonly baseUrl: string;
    private readonly zipEntries: Map<string, Uint8Array> | null;
    private readonly zipBasePath: string;
    private manifestCache: InspectionPackageManifest | null = null;

    constructor(private readonly manifestUrl: string, zipEntries?: Map<string, Uint8Array>, zipManifestPath = 'package.json') {
        this.zipEntries = zipEntries ?? null;
        if (this.zipEntries) {
            this.baseUrl = '';
            const normalized = normalizePath(zipManifestPath);
            const slash = normalized.lastIndexOf('/');
            this.zipBasePath = slash >= 0 ? normalized.slice(0, slash + 1) : '';
            return;
        }

        // Strip the filename to get the base directory URL
        const lastSlash = manifestUrl.lastIndexOf('/');
        this.baseUrl = lastSlash >= 0 ? manifestUrl.slice(0, lastSlash + 1) : './';
        this.zipBasePath = '';
    }

    static async fromZipUrl(zipUrl: string): Promise<PackageLoader> {
        const resp = await fetch(zipUrl);
        if (!resp.ok) {
            throw new Error(`Failed to fetch package archive (HTTP ${resp.status}): ${zipUrl}`);
        }
        return PackageLoader.fromZipBytes(new Uint8Array(await resp.arrayBuffer()), zipUrl);
    }

    static async fromZipFile(file: File): Promise<PackageLoader> {
        return PackageLoader.fromZipBytes(new Uint8Array(await file.arrayBuffer()), file.name);
    }

    private static fromZipBytes(bytes: Uint8Array, source: string): PackageLoader {
        const unzipped = unzipSync(bytes);
        const entries = new Map<string, Uint8Array>();
        for (const [path, data] of Object.entries(unzipped)) {
            if (data.length === 0 && path.endsWith('/')) continue;
            entries.set(normalizePath(path), data);
        }
        const manifestPath = pickManifestPath(entries);
        if (!manifestPath) {
            throw new Error('Package archive does not contain package.json');
        }
        return new PackageLoader(source, entries, manifestPath);
    }

    /**
     * Fetch and validate the package manifest JSON.
     * Throws if the fetch fails or the manifest is invalid.
     */
    async fetchManifest(): Promise<InspectionPackageManifest> {
        if (this.manifestCache) return this.manifestCache;

        if (this.zipEntries) {
            const manifestBytes = this.getZipEntry('package.json');
            const raw: unknown = JSON.parse(strFromU8(manifestBytes));
            const manifest = validateManifest(raw);
            this.manifestCache = manifest;
            return manifest;
        }

        const resp = await fetch(this.manifestUrl);
        if (!resp.ok) {
            throw new PackageLoadError(`Failed to fetch manifest (HTTP ${resp.status}): ${this.manifestUrl}`, resp.status);
        }
        const raw: unknown = await resp.json();
        const manifest = validateManifest(raw);
        this.manifestCache = manifest;
        return manifest;
    }

    /**
     * Start preloading the volume from the manifest's volume.vxlPath.
     * Returns a NetworkVolumeData (URL manifest) or VolumeData (ZIP manifest).
     */
    async startPreload(
        manifest: InspectionPackageManifest,
        onProgress?: LoadProgress,
    ): Promise<PackagePreloadedVolume> {
        if (this.zipEntries) {
            onProgress?.('Loading volume bytes...', 10);
            const bytes = this.getZipEntry(manifest.volume.vxlPath!);
            onProgress?.('Parsing VXL...', 55);
            const volume = this.loadVolumeFromVxlBytes(bytes);
            onProgress?.('Ready', 100);
            return volume;
        }

        const volumeUrl = manifest.volume.vxlUrl ?? this.resolveUrl(manifest.volume.vxlPath!);
        try {
            return await loadVxlFromUrl(volumeUrl, onProgress);
        } catch (err) {
            throw promoteHttpError(err);
        }
    }

    /**
     * Fetch a ROI VXL file entirely (ROI masks are small enough for full download).
     */
    async loadRoiVxl(roiRef: RoiRef): Promise<ArrayBuffer> {
        if (this.zipEntries) {
            const bytes = this.getZipEntry(roiRef.vxlPath!);
            return (bytes.buffer as ArrayBuffer).slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
        }

        const url = roiRef.vxlUrl ?? this.resolveUrl(roiRef.vxlPath!);
        const resp = await fetch(url);
        if (!resp.ok) {
            throw new PackageLoadError(`Failed to fetch ROI VXL (HTTP ${resp.status}): ${url}`, resp.status);
        }
        return resp.arrayBuffer();
    }

    /**
     * Resolve the branding logo for display.
     * For manifest-backed packages, return the original URL directly so SVGs
     * render with their native MIME type. ZIP packages still use blob URLs.
     */
    async fetchLogo(manifest: InspectionPackageManifest): Promise<string | null> {
        const { logoPath, logoUrl } = manifest.branding;

        if (this.zipEntries) {
            if (!logoPath) return null;
            try {
                const logo = this.getZipEntry(logoPath);
                const logoBytes = (logo.buffer as ArrayBuffer).slice(logo.byteOffset, logo.byteOffset + logo.byteLength);
                const blob = new Blob([logoBytes], { type: inferLogoMimeType(logoPath) });
                return URL.createObjectURL(blob);
            } catch {
                return null;
            }
        }

        const logoSrc = logoUrl ?? (logoPath ? this.resolveUrl(logoPath) : null);
        if (!logoSrc) return null;

        return logoSrc;
    }

    /**
     * Advisory expiry check. Returns remaining milliseconds (may be negative if expired),
     * or -1 if no expiresAt is set. Client clocks may be wrong — use for UX hints only.
     */
    static checkExpiry(manifest: InspectionPackageManifest): number {
        if (!manifest.expiresAt) return -1;
        const expires = new Date(manifest.expiresAt).getTime();
        return expires - Date.now();
    }

    /** Resolve a path from the manifest (relative to the manifest's directory). */
    resolveUrl(relativePath: string): string {
        if (this.zipEntries) {
            return normalizePath(joinPath(this.zipBasePath, relativePath));
        }

        // If already absolute, return as-is
        if (/^https?:\/\//.test(relativePath) || relativePath.startsWith('/')) {
            return relativePath;
        }
        return this.baseUrl + relativePath;
    }

    private getZipEntry(pathFromManifest: string): Uint8Array {
        if (!this.zipEntries) {
            throw new Error('Package archive entry lookup called without archive data');
        }
        const resolved = this.resolveUrl(pathFromManifest);
        const entry = this.zipEntries.get(resolved);
        if (!entry) {
            throw new Error(`Missing package archive entry: ${resolved}`);
        }
        return entry;
    }

    /** Build an in-memory volume from a whole .vxl file: its full-resolution xy stack is the volume in RAW order. */
    private loadVolumeFromVxlBytes(vxlBytes: Uint8Array): VolumeData {
        const vxlBuffer = (vxlBytes.buffer as ArrayBuffer).slice(vxlBytes.byteOffset, vxlBytes.byteOffset + vxlBytes.byteLength);
        const container = parseVxl(vxlBuffer);
        const full = container.levels[container.levels.length - 1];
        const dataType = vxlDtypeToVoxelDataType(container.dtype);
        const start = full.offsets.xy;
        const end = start + stackBytes(full.dims, bytesPerVoxel(dataType));
        if (end > vxlBuffer.byteLength) throw new Error('VXL file is truncated');

        return VolumeData.fromArrayBuffer(vxlBuffer.slice(start, end), {
            dimensions: full.dims,
            dataType,
            spacing: container.spacing,
            spacingUnknown: container.spacingUnknown || undefined,
            min: container.valueMin,
            max: container.valueMax,
        });
    }
}

function normalizePath(path: string): string {
    let normalized = path.replace(/\\/g, '/');
    if (normalized.startsWith('./')) normalized = normalized.slice(2);
    if (normalized.startsWith('/')) normalized = normalized.slice(1);
    const out: string[] = [];
    const parts = normalized.split('/');
    for (const part of parts) {
        if (part === '' || part === '.') continue;
        if (part === '..') {
            if (out.length > 0) out.pop();
            continue;
        }
        out.push(part);
    }
    return out.join('/');
}

function joinPath(base: string, relative: string): string {
    const full = `${base}${relative}`;
    return normalizePath(full);
}

function pickManifestPath(entries: Map<string, Uint8Array>): string | null {
    if (entries.has('package.json')) return 'package.json';
    const candidates = Array.from(entries.keys())
        .filter((path) => path.toLowerCase().endsWith('/package.json'))
        .sort((a, b) => a.length - b.length);
    return candidates[0] ?? null;
}

function inferLogoMimeType(path: string): string {
    const lower = path.toLowerCase();
    if (lower.endsWith('.svg')) return 'image/svg+xml';
    if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
    if (lower.endsWith('.webp')) return 'image/webp';
    if (lower.endsWith('.gif')) return 'image/gif';
    return 'image/png';
}
