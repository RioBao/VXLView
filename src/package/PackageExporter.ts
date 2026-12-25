/**
 * PackageExporter — assembles an inspection package ZIP for download.
 *
 * Flow:
 *   1. Pack main volume → dataset.vxl via Web Worker (all three axis stacks when
 *      the package will be streamed from a server, xy only for a ZIP download)
 *   2. For each ROI → extract binary mask bits, pack as single-level uint8 VXL
 *   3. Build package.json manifest
 *   4. Read logo file bytes if provided
 *   5. Stream everything into a ZIP via fflate's Zip class (store-only, no compression)
 *   6. Return Blob for download
 *
 * All three volume types are supported: VolumeData (in-memory), ExternalVolumeRef
 * (already-hosted VXL — skips re-upload), and StreamingVolumeRef (large local file
 * packed slab-by-slab without loading all data into memory).
 */

import { Zip, ZipPassThrough } from 'fflate';
import type { VolumeData } from '../data/VolumeData.js';
import type { VolumeMetadata, VoxelDataType } from '../types.js';
import type { ROIEntry } from '../segmentation/ROIModel.js';
import type { SegmentationStore } from '../segmentation/SegmentationStore.js';
import type { InspectionNote, ViewSnapshot } from '../inspection/InspectionTypes.js';
import type { ViewAxis } from '../types.js';
import {
    packRoiMaskVxl,
    packedVolumeBytes,
    roiMaskVxlBytes,
    type PackRequest,
} from './BrowserVxlPacker.js';
import { VXL_AXES } from '../formats/vxl.js';
import type { PackageBranding, CoverConfig, InspectionPackageManifest, RoiRef } from './PackageManifest.js';

/**
 * An already-hosted VXL volume — share by reference, no re-packing.
 * Used when sharing a NetworkVolumeData that is already served from S3/CDN.
 */
export interface ExternalVolumeRef {
    readonly dimensions: [number, number, number];
    readonly spacing: [number, number, number];
    readonly dataType: VoxelDataType;
    readonly externalUrl: string;
}

/**
 * A large local file loaded in streaming mode — pack on the fly by reading
 * the File slab by slab without loading all data into memory at once.
 */
export interface StreamingVolumeRef {
    readonly dimensions: [number, number, number];
    readonly spacing: [number, number, number];
    readonly metadata: VolumeMetadata;
    readonly dataType: VoxelDataType;
    readonly min: number;
    readonly max: number;
    readonly file: File;
    readonly lowRes: VolumeData;
    /** `file` holds big-endian elements that must be swapped while packing. */
    readonly byteSwap?: boolean;
}

/** Union of all supported volume inputs for export/share. */
export type ExportVolumeSpec = VolumeData | ExternalVolumeRef | StreamingVolumeRef;

function isExternalVolumeRef(v: ExportVolumeSpec): v is ExternalVolumeRef {
    return 'externalUrl' in v;
}

function isStreamingVolumeRef(v: ExportVolumeSpec): v is StreamingVolumeRef {
    return 'file' in v && 'lowRes' in v;
}

/** A single file yielded from the package streaming generator. */
export interface PackageFile {
    name: string;
    /** Populated for small files (ROIs, logo, manifest) and non-streaming volumes. */
    data?: Uint8Array;
    /** Populated for large streamed volumes (dataset.vxl when streaming: true). */
    stream?: AsyncIterable<Uint8Array>;
    contentType: string;
    sizeBytes: number;
}

/** Estimated file info for pre-upload planning (sizes are approximations). */
export interface PackageFileInfo {
    name: string;
    sizeBytes: number;
    contentType: string;
}

export interface ExportRoiSpec {
    entry: ROIEntry;
    store: SegmentationStore;
}

export interface ExportOptions {
    volume: ExportVolumeSpec;
    viewSnapshot: ViewSnapshot;
    notes: InspectionNote[];
    rois: ExportRoiSpec[];
    branding: PackageBranding;
    cover?: CoverConfig;
    logoFile?: File;
    onProgress?: (stage: string, pct: number) => void;
    /**
     * True for the share/upload path: the volume is packed with all three axis
     * stacks (it will be streamed slice by slice) and large volumes are yielded
     * as `stream` rather than packed into memory. The ZIP export path uses
     * false (default): xy stack only, one buffer.
     */
    streaming?: boolean;
}

const LARGE_PACKED_BYTES_WARNING = 400 * 1024 * 1024; // 400 MB
const REQUESTED_MAX_PACKED_BYTES = 5 * 1024 * 1024 * 1024; // product limit
const ZIP_WRITER_MAX_BYTES = 4 * 1024 * 1024 * 1024; // fflate practical file limit
const EFFECTIVE_MAX_PACKED_BYTES = Math.min(REQUESTED_MAX_PACKED_BYTES, ZIP_WRITER_MAX_BYTES);

/**
 * The server only hands out multipart uploads (which a streamed file needs)
 * for files of at least this size; smaller volumes are packed into one buffer.
 */
const STREAM_MIN_BYTES = 100 * 1024 * 1024;

/** A package streamed from a server stores all three axis stacks; a ZIP is read whole and only needs xy. */
function axesFor(opts: Pick<ExportOptions, 'streaming'>): ViewAxis[] {
    return opts.streaming ? [...VXL_AXES] : ['xy'];
}

/** Exact packed size of the main volume. */
function packedBytes(volume: VolumeData | StreamingVolumeRef, axes: ViewAxis[]): number {
    return packedVolumeBytes(
        volume.dimensions,
        volume.dataType as VoxelDataType,
        axes,
        isStreamingVolumeRef(volume) ? 'file' : 'memory',
    );
}

function formatGiB(bytes: number): string {
    return (bytes / (1024 * 1024 * 1024)).toFixed(2);
}

/**
 * Pack a volume in a Web Worker using a pull-based credit protocol: the worker
 * streams the file in chunks and reads the source only as fast as the chunks
 * are consumed, so neither side holds the whole packed file.
 *
 * Returns the exact size and a lazy chunk generator factory; nothing is read
 * until the generator is pulled.
 */
async function packVolumeStreamed(
    volume: VolumeData | StreamingVolumeRef,
    axes: ViewAxis[],
    onProgress?: (stage: string, pct: number) => void,
): Promise<{ totalBytes: number; chunks: () => AsyncGenerator<Uint8Array> }> {
    const worker = new Worker(
        new URL('./VxlPackWorker.ts', import.meta.url),
        { type: 'module' },
    );

    let source: PackRequest['source'];
    if (isStreamingVolumeRef(volume)) {
        const lr = volume.lowRes;
        const lowRes = Float32Array.from(lr.data).buffer as ArrayBuffer;
        source = { kind: 'file', file: volume.file, byteSwap: volume.byteSwap ?? false, lowRes, lowResDims: lr.dimensions };
    } else {
        // A copy the worker can own; the viewer keeps using the original.
        const copy = volume.data.slice();
        source = { kind: 'memory', data: copy.buffer as ArrayBuffer };
    }
    const request: PackRequest & { type: 'pack' } = {
        type: 'pack',
        dataType: volume.dataType as VoxelDataType,
        dims: volume.dimensions,
        spacing: volume.spacing,
        spacingUnknown: volume.metadata.spacingUnknown,
        valueMin: volume.min,
        valueMax: volume.max,
        axes,
        source,
    };
    worker.postMessage(request, source.kind === 'memory' ? [source.data] : [source.lowRes]);

    // The worker announces the size before reading anything.
    const totalBytes = await new Promise<number>((resolve, reject) => {
        worker.onmessage = (e) => {
            const msg = e.data as { type: string; totalBytes?: number; message?: string };
            if (msg.type === 'metadata') {
                resolve(msg.totalBytes!);
            } else if (msg.type === 'error') {
                worker.terminate();
                reject(new Error(msg.message));
            }
        };
        worker.onerror = (e) => {
            worker.terminate();
            reject(new Error(`Worker error: ${e.message}`));
        };
    });

    function chunks(): AsyncGenerator<Uint8Array> {
        type QueueItem =
            | { kind: 'chunk'; data: Uint8Array }
            | { kind: 'done' }
            | { kind: 'error'; error: Error };

        const queue: QueueItem[] = [];
        let queueResolve: (() => void) | null = null;
        const push = (item: QueueItem): void => {
            queue.push(item);
            const r = queueResolve; queueResolve = null; r?.();
        };

        worker.onmessage = (e) => {
            const msg = e.data as { type: string; data?: ArrayBuffer; stage?: string; pct?: number; message?: string };
            if (msg.type === 'chunk') push({ kind: 'chunk', data: new Uint8Array(msg.data!) });
            else if (msg.type === 'done') push({ kind: 'done' });
            else if (msg.type === 'error') push({ kind: 'error', error: new Error(msg.message) });
            else if (msg.type === 'progress') onProgress?.(msg.stage ?? '', msg.pct ?? 0);
        };
        worker.onerror = (e) => push({ kind: 'error', error: new Error(`Worker error: ${e.message}`) });

        async function pullNext(): Promise<QueueItem> {
            while (queue.length === 0) {
                await new Promise<void>(r => { queueResolve = r; });
            }
            return queue.shift()!;
        }

        return (async function* () {
            try {
                while (true) {
                    worker.postMessage({ type: 'next' }); // send credit
                    const item = await pullNext();
                    if (item.kind === 'chunk') {
                        yield item.data;
                    } else if (item.kind === 'done') {
                        break;
                    } else {
                        throw item.error;
                    }
                }
            } finally {
                worker.postMessage({ type: 'cancel' });
                worker.terminate();
            }
        })();
    }

    return { totalBytes, chunks };
}

/** Pack a ROI binary mask as a single-level uint8 VXL (sync — one byte per voxel, copied as is). */
function packRoiMask(store: SegmentationStore, roi: ROIEntry, dims: [number, number, number], spacing: [number, number, number]): ArrayBuffer | null {
    const bits = store.buildClassMaskBits(roi.classId);
    if (!bits) return null;
    return packRoiMaskVxl(bits, dims, spacing);
}

/**
 * Compute the list of files (names + sizes) for a given ExportOptions.
 * Used by PackagePublisher to initiate the upload session before packing begins.
 * Volume and ROI sizes are exact; the server validates actual sizes via HeadObject.
 */
export function computePackageFileList(opts: ExportOptions): PackageFileInfo[] {
    const { volume, rois, logoFile } = opts;
    const files: PackageFileInfo[] = [];

    if (!isExternalVolumeRef(volume)) {
        // External refs use the existing URL — no upload needed for dataset.vxl
        files.push({
            name: 'dataset.vxl',
            sizeBytes: packedBytes(volume, axesFor(opts)),
            contentType: 'application/octet-stream',
        });
    }

    for (const { entry } of rois) {
        const roiFileName = `roi_${entry.id.replace(/[^a-z0-9_-]/gi, '_')}.vxl`;
        files.push({
            name: roiFileName,
            sizeBytes: roiMaskVxlBytes(volume.dimensions),
            contentType: 'application/octet-stream',
        });
    }

    if (logoFile) {
        const ext = getFileExtension(logoFile.name).toLowerCase();
        const contentType = ext === '.png' ? 'image/png'
            : ext === '.jpg' || ext === '.jpeg' ? 'image/jpeg'
            : ext === '.svg' ? 'image/svg+xml'
            : 'application/octet-stream';
        files.push({
            name: `logo${getFileExtension(logoFile.name)}`,
            sizeBytes: logoFile.size,
            contentType,
        });
    }

    // package.json — ~5 KB estimate
    files.push({ name: 'package.json', sizeBytes: 5120, contentType: 'application/json' });

    return files;
}

/**
 * Streaming generator that yields package files one at a time.
 * Yields dataset.vxl → roi_*.vxl files → logo → package.json (last).
 * The manifest is built incrementally and emitted last.
 */
export async function* streamPackageFiles(opts: ExportOptions): AsyncGenerator<PackageFile> {
    const { volume, viewSnapshot, notes, rois, branding, cover, logoFile, onProgress } = opts;

    // --- dataset.vxl (skipped for ExternalVolumeRef — volume is already hosted) ---
    if (!isExternalVolumeRef(volume)) {
        onProgress?.('Packing volume...', 5);
        const progressCb = (stage: string, pct: number): void => {
            onProgress?.(`Volume: ${stage}`, 5 + Math.round(pct * 0.5));
        };

        const { totalBytes, chunks } = await packVolumeStreamed(volume, axesFor(opts), progressCb);
        if (opts.streaming && totalBytes >= STREAM_MIN_BYTES) {
            // Upload path: chunks go straight into a multipart upload; no large buffer is allocated.
            yield {
                name: 'dataset.vxl',
                stream: chunks(),
                contentType: 'application/octet-stream',
                sizeBytes: totalBytes,
            };
        } else {
            // ZIP export (and small uploads): collect the chunks into one buffer.
            const volumeBytes = new Uint8Array(totalBytes);
            let pos = 0;
            for await (const chunk of chunks()) {
                volumeBytes.set(chunk, pos);
                pos += chunk.byteLength;
            }
            yield {
                name: 'dataset.vxl',
                data: volumeBytes,
                contentType: 'application/octet-stream',
                sizeBytes: volumeBytes.byteLength,
            };
        }
    }

    // --- roi_*.vxl files ---
    const roiRefs: RoiRef[] = [];
    for (let i = 0; i < rois.length; i++) {
        const { entry, store } = rois[i];
        const roiFileName = `roi_${entry.id.replace(/[^a-z0-9_-]/gi, '_')}.vxl`;
        onProgress?.(`Packing ROI: ${entry.name}`, 55 + Math.round((i / Math.max(1, rois.length)) * 20));

        const roiBuffer = packRoiMask(store, entry, volume.dimensions, volume.spacing);
        if (roiBuffer) {
            const roiBytes = new Uint8Array(roiBuffer);
            yield {
                name: roiFileName,
                data: roiBytes,
                contentType: 'application/octet-stream',
                sizeBytes: roiBytes.byteLength,
            };
            roiRefs.push({
                id: entry.id,
                label: entry.name,
                color: entry.colorHex,
                vxlPath: roiFileName,
                description: entry.description,
                createdAt: entry.createdAt,
            });
        }
    }

    // --- logo ---
    onProgress?.('Adding assets...', 76);
    let logoPath: string | undefined;
    if (logoFile) {
        const logoBytes = new Uint8Array(await logoFile.arrayBuffer());
        const ext = getFileExtension(logoFile.name).toLowerCase();
        const contentType = ext === '.png' ? 'image/png'
            : ext === '.jpg' || ext === '.jpeg' ? 'image/jpeg'
            : ext === '.svg' ? 'image/svg+xml'
            : 'application/octet-stream';
        const logoName = `logo${getFileExtension(logoFile.name)}`;
        yield {
            name: logoName,
            data: logoBytes,
            contentType,
            sizeBytes: logoBytes.byteLength,
        };
        logoPath = logoName;
    }

    // --- package.json (last — references all other file names) ---
    onProgress?.('Building manifest...', 80);
    const manifest: InspectionPackageManifest = {
        format: 'vxl-inspection-package-v1',
        packageVersion: 1,
        createdAt: new Date().toISOString(),
        branding: { ...branding, logoPath },
        cover,
        volume: isExternalVolumeRef(volume)
            ? {
                vxlUrl: volume.externalUrl,
                dims: volume.dimensions,
                spacing: volume.spacing,
                dtype: volume.dataType,
            }
            : {
                vxlPath: 'dataset.vxl',
                dims: volume.dimensions,
                spacing: volume.spacing,
                dtype: volume.dataType,
            },
        initialViewState: viewSnapshot,
        notes,
        rois: roiRefs.length > 0 ? roiRefs : undefined,
    };
    const manifestBytes = new TextEncoder().encode(JSON.stringify(manifest, null, 2));
    yield {
        name: 'package.json',
        data: manifestBytes,
        contentType: 'application/json',
        sizeBytes: manifestBytes.byteLength,
    };
}

/**
 * Build a streaming ZIP Blob from a map of filename → Uint8Array.
 */
async function buildZipBlob(files: Map<string, Uint8Array>): Promise<Blob> {
    return new Promise((resolve, reject) => {
        const chunks: ArrayBuffer[] = [];

        const zip = new Zip((err, data, final) => {
            if (err) {
                reject(err);
                return;
            }
            // Cast to ArrayBuffer to satisfy strict typing (fflate uses Uint8Array<ArrayBufferLike>)
            const copy = (data.buffer as ArrayBuffer).slice(data.byteOffset, data.byteOffset + data.byteLength);
            chunks.push(copy);
            if (final) {
                resolve(new Blob(chunks, { type: 'application/zip' }));
            }
        });

        for (const [name, data] of files) {
            const entry = new ZipPassThrough(name);
            zip.add(entry);
            entry.push(data, true); // true = last chunk
        }

        zip.end();
    });
}

/**
 * Export an inspection package as a ZIP Blob.
 *
 * Consumes streamPackageFiles() to build the file map, then zips everything.
 * @returns Blob for download, or throws on error.
 */
export async function exportInspectionPackage(opts: ExportOptions): Promise<Blob> {
    const { volume, rois } = opts;

    // ---- Size checks ---------------------------------------------------------
    const estimatedVolumeBytes = isExternalVolumeRef(volume) ? 0 : packedBytes(volume, axesFor(opts));
    const estimatedRoiBytes = roiMaskVxlBytes(volume.dimensions) * rois.length;
    const estimatedTotalBytes = estimatedVolumeBytes + estimatedRoiBytes;
    if (estimatedVolumeBytes > LARGE_PACKED_BYTES_WARNING) {
        const mb = Math.round(estimatedVolumeBytes / 1024 / 1024);
        console.warn(`[PackageExporter] Large volume: estimated packed size ~${mb} MB`);
    }
    if (estimatedTotalBytes > EFFECTIVE_MAX_PACKED_BYTES) {
        throw new Error(
            `Estimated package size (${formatGiB(estimatedTotalBytes)} GB) exceeds the current ZIP export limit (${formatGiB(EFFECTIVE_MAX_PACKED_BYTES)} GB).`,
        );
    }

    // Collect all files from the streaming generator (streaming: false — full buffers always present)
    const files = new Map<string, Uint8Array>();
    for await (const file of streamPackageFiles(opts)) {
        // data is always populated when streaming is not requested (the default)
        files.set(file.name, file.data!);
    }

    // Final raw-bytes sanity check before ZIP assembly
    let rawFileBytes = 0;
    for (const bytes of files.values()) {
        rawFileBytes += bytes.byteLength;
    }
    if (rawFileBytes > EFFECTIVE_MAX_PACKED_BYTES) {
        throw new Error(
            `Package payload size (${formatGiB(rawFileBytes)} GB) exceeds the current ZIP export limit (${formatGiB(EFFECTIVE_MAX_PACKED_BYTES)} GB).`,
        );
    }

    opts.onProgress?.('Creating ZIP...', 85);
    const zipBlob = await buildZipBlob(files);

    opts.onProgress?.('Done', 100);
    return zipBlob;
}

function getFileExtension(filename: string): string {
    const dot = filename.lastIndexOf('.');
    return dot >= 0 ? filename.slice(dot) : '';
}

/**
 * Helper used by ViewerApp: suggests a download filename from branding or volume name.
 */
export function suggestPackageFilename(branding: PackageBranding): string {
    const stem = branding.reportTitle
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '_')
        .replace(/^_|_$/g, '')
        || 'inspection_package';
    return `${stem}.zip`;
}

