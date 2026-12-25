/** Supported file format extensions, matching old viewer config */
export const SUPPORTED_FORMATS = {
    image: ['jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp'],
    tiff: ['tif', 'tiff'],
    raw: ['raw'],
    rawMetadata: ['json', 'volumeinfo', 'dat'],
    dicom: ['dcm', 'dicom', 'ima'],
    nifti: ['nii', 'nii.gz'],
    vxl: ['vxl'],
    package: ['zip'],
} as const;

/** A grouped set of files ready for loading */
export interface FileGroup {
    type: '2d-image' | 'tiff' | '3d-raw' | 'dicom' | 'nifti' | 'vxl' | 'package';
    files: File[];
    name: string;
    /** For 3d-raw: paired metadata file */
    metadataFile?: File;
}

/** Result of grouping: loadable groups plus human-readable reasons for anything left out. */
export interface GroupResult {
    groups: FileGroup[];
    warnings: string[];
}

type FileHandler = (result: GroupResult) => void;

/**
 * Manages file input via button click and drag-and-drop.
 * Groups selected files by type before handing them to the viewer.
 */
export class FilePicker {
    private fileInput: HTMLInputElement;
    private dropZone: HTMLElement;
    private onFiles: FileHandler;

    constructor(fileInput: HTMLInputElement, dropZone: HTMLElement, onFiles: FileHandler) {
        this.fileInput = fileInput;
        this.dropZone = dropZone;
        this.onFiles = onFiles;
        this.bind();
    }

    private bind(): void {
        // File input change
        this.fileInput.addEventListener('change', () => {
            if (this.fileInput.files && this.fileInput.files.length > 0) {
                this.onFiles(groupFiles(Array.from(this.fileInput.files)));
                this.fileInput.value = '';
            }
        });

        // Drag-and-drop
        this.dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            this.dropZone.classList.add('drag-over');
        });

        this.dropZone.addEventListener('dragleave', (e) => {
            if (!this.dropZone.contains(e.relatedTarget as Node)) {
                this.dropZone.classList.remove('drag-over');
            }
        });

        this.dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            this.dropZone.classList.remove('drag-over');
            const dt = e.dataTransfer;
            if (!dt) return;
            // Entries must be read synchronously inside the drop handler.
            const entries = Array.from(dt.items ?? [])
                .map(item => item.webkitGetAsEntry?.())
                .filter((entry): entry is FileSystemEntry => !!entry);
            const fallbackFiles = Array.from(dt.files ?? []);
            void collectDroppedFiles(entries, fallbackFiles).then((files) => {
                if (files.length > 0) this.onFiles(groupFiles(files));
            });
        });
    }

    /** Programmatically open the file picker dialog */
    open(): void {
        this.fileInput.click();
    }
}

/**
 * Expand dropped folders recursively. `dataTransfer.files` lists a folder as a
 * single unreadable entry, so directories have to be walked via the entry API.
 */
async function collectDroppedFiles(entries: FileSystemEntry[], fallback: File[]): Promise<File[]> {
    if (entries.length === 0 || !entries.some(e => e.isDirectory)) return fallback;

    const files: File[] = [];
    const visit = async (entry: FileSystemEntry): Promise<void> => {
        if (entry.isFile) {
            files.push(await new Promise<File>((resolve, reject) =>
                (entry as FileSystemFileEntry).file(resolve, reject)));
        } else if (entry.isDirectory) {
            const reader = (entry as FileSystemDirectoryEntry).createReader();
            // readEntries returns results in batches; call until it yields nothing.
            for (;;) {
                const batch = await new Promise<FileSystemEntry[]>((resolve, reject) =>
                    reader.readEntries(resolve, reject));
                if (batch.length === 0) break;
                for (const child of batch) await visit(child);
            }
        }
    };
    try {
        for (const entry of entries) await visit(entry);
    } catch (err) {
        console.warn('Failed to read dropped folder, using top-level files only:', err);
        return fallback;
    }
    return files;
}

// ---------- File grouping logic (ported from old FileParser.js) ----------

function getExtension(filename: string): string {
    const lower = filename.toLowerCase();
    // Handle .nii.gz compound extension
    if (lower.endsWith('.nii.gz')) return 'nii.gz';
    const parts = lower.split('.');
    return parts.length > 1 ? parts[parts.length - 1] : '';
}

/**
 * Many scanners write DICOM without an extension (IM000001, I10, ...). Such
 * files are only candidates; the loader skips any that do not parse.
 */
function isDicomCandidate(filename: string, ext: string): boolean {
    if (SUPPORTED_FORMATS.dicom.includes(ext as typeof SUPPORTED_FORMATS.dicom[number])) return true;
    return ext === '' && !filename.startsWith('.');
}

function isNiftiFile(filename: string): boolean {
    const lower = filename.toLowerCase();
    return lower.endsWith('.nii') || lower.endsWith('.nii.gz');
}

/**
 * Group an array of files by type, pairing RAW files with their metadata.
 * Ported from old viewer's FileParser.groupFiles + groupFilesAsync (sync subset).
 *
 * Several single-file TIFFs are combined into one stack (sorted by name), which
 * is how most CT reconstruction software exports slices.
 */
export function groupFiles(files: File[]): GroupResult {
    const groups: FileGroup[] = [];
    const warnings: string[] = [];
    const rawMap = new Map<string, { raw?: File; meta?: File }>();
    const processed = new Set<File>();

    // First pass: identify raw + metadata files
    for (const file of files) {
        const ext = getExtension(file.name);

        if (ext === 'raw') {
            const basename = file.name.replace(/\.raw$/i, '');
            if (!rawMap.has(basename)) rawMap.set(basename, {});
            rawMap.get(basename)!.raw = file;
            processed.add(file);
        } else if (ext === 'json') {
            const basename = file.name.replace(/\.json$/i, '');
            if (!rawMap.has(basename)) rawMap.set(basename, {});
            rawMap.get(basename)!.meta = file;
            processed.add(file);
        } else if (ext === 'volumeinfo') {
            // volumeinfo files: name.raw.volumeinfo
            const basename = file.name.replace(/\.raw\.volumeinfo$/i, '');
            if (!rawMap.has(basename)) rawMap.set(basename, {});
            const entry = rawMap.get(basename)!;
            if (!entry.meta) entry.meta = file; // json takes priority
            processed.add(file);
        } else if (ext === 'dat') {
            const basename = file.name.replace(/\.dat$/i, '');
            if (!rawMap.has(basename)) rawMap.set(basename, {});
            const entry = rawMap.get(basename)!;
            if (!entry.meta) entry.meta = file; // json/volumeinfo take priority
            processed.add(file);
        }
    }

    // Create 3d-raw groups from paired files
    for (const [basename, entry] of rawMap) {
        if (entry.raw && entry.meta) {
            groups.push({
                type: '3d-raw',
                files: [entry.raw],
                name: basename,
                metadataFile: entry.meta,
            });
        } else if (entry.raw) {
            warnings.push(
                `"${basename}.raw" has no metadata file. Add "${basename}.json", `
                + `"${basename}.raw.volumeinfo" or "${basename}.dat" next to it.`,
            );
        } else if (entry.meta) {
            warnings.push(`"${entry.meta.name}" has no matching .raw file.`);
        }
    }

    // Second pass: remaining files
    const dicomFiles: File[] = [];
    const tiffFiles: File[] = [];
    const unsupported: string[] = [];

    for (const file of files) {
        if (processed.has(file)) continue;

        const ext = getExtension(file.name);

        if (isNiftiFile(file.name)) {
            groups.push({ type: 'nifti', files: [file], name: file.name });
        } else if (ext === 'vxl') {
            groups.push({ type: 'vxl', files: [file], name: file.name });
        } else if (ext === 'zip') {
            groups.push({ type: 'package', files: [file], name: file.name });
        } else if (isDicomCandidate(file.name, ext)) {
            dicomFiles.push(file);
        } else if (SUPPORTED_FORMATS.tiff.includes(ext as typeof SUPPORTED_FORMATS.tiff[number])) {
            tiffFiles.push(file);
        } else if (SUPPORTED_FORMATS.image.includes(ext as typeof SUPPORTED_FORMATS.image[number])) {
            groups.push({ type: '2d-image', files: [file], name: file.name });
        } else {
            unsupported.push(file.name);
        }
    }

    if (tiffFiles.length === 1) {
        groups.push({ type: 'tiff', files: tiffFiles, name: tiffFiles[0].name });
    } else if (tiffFiles.length > 1) {
        const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });
        tiffFiles.sort((a, b) => collator.compare(a.name, b.name));
        groups.push({
            type: 'tiff',
            files: tiffFiles,
            name: `TIFF stack (${tiffFiles.length} files)`,
        });
    }

    // Group all DICOM files together; the loader splits by series
    if (dicomFiles.length > 0) {
        groups.push({
            type: 'dicom',
            files: dicomFiles,
            name: `DICOM series (${dicomFiles.length} files)`,
        });
    }

    if (unsupported.length > 0) {
        const sample = unsupported.slice(0, 3).map(n => `"${n}"`).join(', ');
        const more = unsupported.length > 3 ? ` and ${unsupported.length - 3} more` : '';
        warnings.push(`Unsupported file type: ${sample}${more}.`);
    }
    if (groups.length > 1) {
        warnings.push(`${groups.length} datasets were selected; only "${groups[0].name}" is loaded.`);
    }

    return { groups, warnings };
}
