import type { FileGroup } from '../app/FilePicker.js';
import type { VolumeMetadata } from '../types.js';
import type { VolumeData } from '../data/VolumeData.js';
import type { StreamingVolumeData } from '../data/StreamingVolumeData.js';
import { loadRawProgressive, loadRawStreaming } from './RawLoader.js';
import { loadDicom } from './DicomLoader.js';
import { loadNifti } from './NiftiLoader.js';
import { loadTiff, loadTiffStack } from './TiffLoader.js';
import { loadImage } from './ImageLoader.js';
import { openVxlFile } from './VxlLoader.js';

/** Progress callback for loading stages */
export type LoadProgress = (stage: string, pct?: number) => void;

// RAW files above this are never read into memory: browsers cap a single
// ArrayBuffer near 2 GB, and slices are streamed from the File instead.
const STREAMING_THRESHOLD = 2 * 1024 * 1024 * 1024; // 2GB

/**
 * Dispatch a FileGroup to the appropriate loader.
 *
 * RAW files up to 2 GB load progressively into memory: the returned volume has
 * its center slice and keeps filling in the background (see
 * loadRawProgressive). If the buffer can't be allocated, the file is streamed
 * instead so it still opens. Larger RAW files always stream. Other formats
 * always load fully. A local .vxl is loaded as the RAW volume it contains.
 *
 * `signal` aborts an in-progress RAW read (e.g. the user opened another file).
 */
export async function loadVolume(
    group: FileGroup,
    onProgress?: LoadProgress,
    signal?: AbortSignal,
): Promise<VolumeData | StreamingVolumeData> {
    switch (group.type) {
        case '3d-raw': {
            if (!group.metadataFile) throw new Error('RAW file has no paired metadata file');
            return loadRaw(group.files[0], group.metadataFile, onProgress, signal);
        }
        case 'vxl': {
            const { rawFile, metadata } = await openVxlFile(group.files[0]);
            return loadRaw(rawFile, metadata, onProgress, signal);
        }
        case 'dicom':
            onProgress?.('Loading DICOM series...');
            return loadDicom(group);
        case 'nifti':
            onProgress?.('Loading NIfTI...');
            return loadNifti(group.files[0]);
        case 'tiff':
            if (group.files.length > 1) return loadTiffStack(group.files, onProgress);
            onProgress?.('Loading TIFF...');
            return loadTiff(group.files[0]);
        case '2d-image':
            onProgress?.('Loading image...');
            return loadImage(group.files[0]);
        default:
            throw new Error(`Unknown file group type: ${group.type}`);
    }
}

async function loadRaw(
    rawFile: File,
    metadata: File | VolumeMetadata,
    onProgress?: LoadProgress,
    signal?: AbortSignal,
): Promise<VolumeData | StreamingVolumeData> {
    if (rawFile.size > STREAMING_THRESHOLD) {
        return loadRawStreaming(rawFile, metadata, onProgress);
    }
    try {
        return await loadRawProgressive(rawFile, metadata, onProgress, signal);
    } catch (err) {
        signal?.throwIfAborted();
        console.warn('Full RAW load failed; falling back to streaming:', err);
        return loadRawStreaming(rawFile, metadata, onProgress);
    }
}
