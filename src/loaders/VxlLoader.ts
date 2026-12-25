import type { VolumeMetadata } from '../types.js';
import {
    bytesPerVoxel,
    parseVxl,
    parseVxlLevelCount,
    stackBytes,
    vxlDtypeToVoxelDataType,
    vxlPrefixBytes,
    VXL_HEADER_BYTES,
} from '../formats/vxl.js';
import { NetworkVolumeData } from '../data/NetworkVolumeData.js';
import type { LoadProgress } from './VolumeLoader.js';

/**
 * Size of the first request. The file starts with header, level table and the
 * smallest level's xy stack (a complete low-res volume, at most ~1 MB for
 * typical scans), so this one request is usually all the first image needs.
 */
const FIRST_REQUEST_BYTES = 1536 * 1024;

async function fetchRange(url: string, start: number, endInclusive: number, what: string): Promise<ArrayBuffer> {
    const resp = await fetch(url, { headers: { Range: `bytes=${start}-${endInclusive}` } });
    if (resp.status === 200) {
        throw new Error(
            'The server returned HTTP 200 instead of 206 for a Range request. '
            + 'Make sure the server (Azure Blob, S3, nginx, etc.) supports Range requests '
            + 'and CORS is configured to expose the Content-Range header.',
        );
    }
    if (resp.status !== 206) {
        throw new Error(`Unexpected HTTP ${resp.status} when fetching ${what} from: ${url}`);
    }
    return resp.arrayBuffer();
}

/**
 * Open a .vxl file at a URL for streaming over HTTP Range requests.
 *
 * One round-trip to the first image in the common case: the first request
 * returns header, level table and the smallest level. Further requests are
 * only needed for files whose level table or smallest level don't fit in it.
 * The returned volume then fetches slices on demand and upgrades its low-res
 * volume in the background (see NetworkVolumeData).
 */
export async function loadVxlFromUrl(
    url: string,
    onProgress?: LoadProgress,
): Promise<NetworkVolumeData> {
    onProgress?.('Fetching volume...', 0);
    let head = await fetchRange(url, 0, FIRST_REQUEST_BYTES - 1, 'VXL header');

    const prefixBytes = vxlPrefixBytes(parseVxlLevelCount(head));
    if (head.byteLength < prefixBytes) {
        head = await fetchRange(url, 0, prefixBytes - 1, 'VXL level table');
    }
    const container = parseVxl(head);

    // The smallest level is the starting low-res volume (for a file without a
    // pyramid that is the whole volume).
    const level = container.levels[0];
    const bytes = stackBytes(level.dims, bytesPerVoxel(vxlDtypeToVoxelDataType(container.dtype)));
    const start = level.offsets.xy;
    let stack: ArrayBuffer;
    if (start + bytes <= head.byteLength) {
        stack = head.slice(start, start + bytes);
    } else {
        onProgress?.('Fetching preview...', 40);
        stack = await fetchRange(url, start, start + bytes - 1, 'VXL preview level');
        if (stack.byteLength < bytes) throw new Error('VXL file is truncated: preview level is incomplete');
    }

    onProgress?.('Ready', 100);
    const lowRes = NetworkVolumeData.buildLevelVolume(container, 0, stack);
    return new NetworkVolumeData(container, url, lowRes, 0);
}

/**
 * Open a .vxl file from disk. The full-resolution xy stack is the volume in
 * plain RAW order, so it is handed to the RAW loader as a slice of the file
 * (no data is read here beyond the header and level table).
 */
export async function openVxlFile(file: File): Promise<{ rawFile: File; metadata: VolumeMetadata }> {
    const levelCount = parseVxlLevelCount(await file.slice(0, VXL_HEADER_BYTES).arrayBuffer());
    const container = parseVxl(await file.slice(0, vxlPrefixBytes(levelCount)).arrayBuffer());
    const full = container.levels[levelCount - 1];
    const dataType = vxlDtypeToVoxelDataType(container.dtype);
    const start = full.offsets.xy;
    const end = start + stackBytes(full.dims, bytesPerVoxel(dataType));
    if (end > file.size) {
        throw new Error(`VXL file is truncated: expected at least ${end} bytes, got ${file.size}.`);
    }
    return {
        // Name and date are kept: the brick cache identifies files by them.
        rawFile: new File([file.slice(start, end)], file.name, { lastModified: file.lastModified }),
        metadata: {
            dimensions: full.dims,
            dataType,
            spacing: container.spacing,
            spacingUnknown: container.spacingUnknown || undefined,
            min: container.valueMin,
            max: container.valueMax,
        },
    };
}
