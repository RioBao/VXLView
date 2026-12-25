/** Parsers for the sidecar files that describe a RAW volume: .json, .volumeinfo and .dat. */

import type { BucketHistogram, VolumeMetadata, VoxelDataType } from '../types.js';
import { voxelSpacing } from '../data/voxelSize.js';

export async function parseMetadataFile(file: File): Promise<VolumeMetadata> {
    const ext = file.name.toLowerCase().split('.').pop() ?? '';
    const text = await file.text();

    let metadata: VolumeMetadata;
    if (ext === 'json') {
        metadata = parseJSON(text);
    } else if (ext === 'volumeinfo') {
        metadata = parseVolumeinfo(text);
    } else if (ext === 'dat') {
        metadata = parseDat(text);
    } else {
        throw new Error(`Unknown metadata format: .${ext}`);
    }

    validateMetadata(metadata);
    return metadata;
}

function parseJSON(text: string): VolumeMetadata {
    const obj = JSON.parse(text);
    // Normalize dataType alias
    if (obj.dataType?.toLowerCase() === 'float') obj.dataType = 'float32';
    return {
        dimensions: obj.dimensions,
        dataType: obj.dataType,
        ...voxelSpacing(obj.spacing),
        byteOrder: normalizeByteOrder(obj.byteOrder),
        isRGB: obj.isRGB,
        min: obj.min,
        max: obj.max,
        description: obj.description,
    };
}

function normalizeByteOrder(raw: unknown): VolumeMetadata['byteOrder'] {
    if (raw === undefined || raw === null || raw === '') return undefined;
    const v = String(raw).trim().toLowerCase();
    if (v === 'little-endian' || v === 'little' || v === 'le') return 'little-endian';
    if (v === 'big-endian' || v === 'big' || v === 'be') return 'big-endian';
    throw new Error(`Invalid byteOrder "${raw}". Use "little-endian" or "big-endian".`);
}

function parseVolumeinfo(text: string): VolumeMetadata {
    const section: Record<string, string> = {};
    // The histogram is one line per bucket (65536 in CERA files). Its values go
    // straight into an array: collecting them as keyed strings first made this
    // parse the slowest step before the first image (~70 ms vs ~25 ms).
    const buckets: number[] = [];
    let bucketCount = NaN;
    let current: 'volume' | 'histogram' | null = null;

    let pos = 0;
    while (pos < text.length) {
        let end = text.indexOf('\n', pos);
        if (end < 0) end = text.length;
        const line = text.slice(pos, end).trim();
        pos = end + 1;
        if (line.startsWith('[') && line.endsWith(']')) {
            current = line === '[Volume]' ? 'volume'
                : line === '[VolumeHistogram]' ? 'histogram'
                : null;
            continue;
        }
        if (!current) continue;
        const eqIdx = line.indexOf('=');
        if (eqIdx < 0) continue;
        const key = line.slice(0, eqIdx).trim();
        const value = line.slice(eqIdx + 1).trim();
        if (current === 'volume') {
            section[key] = value;
        } else if (key === 'BucketCount') {
            bucketCount = parseInt(value);
        } else if (key.startsWith('Bucket')) {
            const suffix = key.slice(6);
            const index = Number(suffix);
            if (Number.isInteger(index) && index >= 0 && String(index) === suffix) buckets[index] = parseFloat(value);
        }
    }

    const sizeX = parseInt(section.SizeX);
    const sizeY = parseInt(section.SizeY);
    const sizeZ = parseInt(section.SizeZ);
    if (isNaN(sizeX) || isNaN(sizeY) || isNaN(sizeZ)) {
        throw new Error('Missing or invalid SizeX/SizeY/SizeZ in volumeinfo');
    }

    let dataType = (section.Datatype as VoxelDataType) || 'uint16';
    // Normalize "float" to "float32"
    if (dataType.toLowerCase() === 'float') dataType = 'float32';

    return {
        dimensions: [sizeX, sizeY, sizeZ],
        dataType,
        ...voxelSpacing([section.VoxelSizeX, section.VoxelSizeY, section.VoxelSizeZ].map(parseFloat)),
        byteOrder: 'little-endian',
        min: section.Min !== undefined ? parseFloat(section.Min) : undefined,
        max: section.Max !== undefined ? parseFloat(section.Max) : undefined,
        description: section.Description,
        histogram: parseVolumeinfoHistogram(bucketCount, buckets, section),
    };
}

/**
 * CERA writes an exact full-volume histogram: BucketCount buckets spanning
 * [Min, Max] (verified against a 1 G-voxel scan: identical counts).
 */
function parseVolumeinfoHistogram(
    bucketCount: number,
    buckets: number[],
    volume: Record<string, string>,
): BucketHistogram | undefined {
    const min = parseFloat(volume.Min);
    const max = parseFloat(volume.Max);
    if (!(bucketCount > 1) || !Number.isFinite(min) || !Number.isFinite(max) || max <= min) return undefined;
    const counts = new Float64Array(bucketCount);
    let total = 0;
    for (let i = 0; i < bucketCount; i++) {
        const n = buckets[i];
        if (n === undefined || !Number.isFinite(n) || n < 0) return undefined;
        counts[i] = n;
        total += n;
    }
    return total > 0 ? { counts, min, max } : undefined;
}

function parseDat(text: string): VolumeMetadata {
    const map: Record<string, string> = {};
    for (const line of text.split('\n')) {
        const trimmed = line.trim();
        if (!trimmed || trimmed.startsWith('#')) continue;
        const idx = trimmed.indexOf(':');
        if (idx === -1) continue;
        map[trimmed.slice(0, idx).trim().toLowerCase()] = trimmed.slice(idx + 1).trim();
    }

    const resolution = (map.resolution || '').split(/\s+/).map(v => parseInt(v, 10)).filter(Number.isFinite);
    if (resolution.length !== 3) {
        throw new Error('Missing or invalid Resolution in DAT file');
    }

    const spacingVals = (map.slicethickness || map.spacing || '').split(/\s+/).map(parseFloat).filter(Number.isFinite);

    const format = (map.format || '').trim().toUpperCase();
    let dataType: VoxelDataType;
    switch (format) {
        case 'UCHAR': case 'UINT8': case 'BYTE': dataType = 'uint8'; break;
        case 'USHORT': case 'UINT16': dataType = 'uint16'; break;
        case 'FLOAT': case 'FLOAT32': dataType = 'float32'; break;
        default: throw new Error(`Unsupported DAT format: ${format || 'unknown'}`);
    }

    return {
        dimensions: resolution as [number, number, number],
        dataType,
        ...voxelSpacing(spacingVals),
    };
}

function validateMetadata(m: VolumeMetadata): void {
    if (!m.dimensions || m.dimensions.length !== 3) {
        throw new Error('Metadata must contain "dimensions" array with 3 elements');
    }
    if (m.dimensions.some(d => d <= 0)) {
        throw new Error('All dimensions must be positive values');
    }
    if (!m.dataType) {
        throw new Error('Metadata must contain "dataType" field');
    }
    const valid: VoxelDataType[] = ['uint8', 'uint16', 'float32'];
    if (!valid.includes(m.dataType)) {
        throw new Error(`Invalid dataType "${m.dataType}". Must be one of: ${valid.join(', ')}`);
    }
}
