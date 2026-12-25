#!/usr/bin/env tsx
/**
 * vxl-pack — CLI tool to convert a RAW binary volume + metadata into a .vxl file
 * (slice stacks per axis with a resolution pyramid; see src/formats/vxl.ts).
 *
 * Usage:
 *   npx tsx tools/vxl-pack.ts input.raw input.json  output.vxl
 *   npx tsx tools/vxl-pack.ts input.raw input.volumeinfo output.vxl
 *   npx tsx tools/vxl-pack.ts input.raw input.dat   output.vxl
 *
 * The RAW file is read in passes and never held whole, so volumes larger than
 * memory work. The output is about 3.4x the RAW size (1.14x with --xy-only).
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { swapBytesInPlace } from '../src/data/byteOrder.js';
import type { ViewAxis } from '../src/types.js';
import { VXL_AXES, bytesPerVoxel } from '../src/formats/vxl.js';
import {
    allocVoxels,
    buildPyramid,
    chooseFirstScale,
    downsampleLevel,
    planVxl,
    writeVxl,
    type VxlLevelSource,
} from '../src/formats/vxlWriter.js';
import { voxelSpacing } from '../src/data/voxelSize.js';

interface VolumeMetadata {
    dimensions: [number, number, number];
    dataType: 'uint8' | 'uint16' | 'float32';
    spacing: [number, number, number];
    spacingUnknown?: boolean;
    min?: number;
    max?: number;
    byteOrder?: 'little-endian' | 'big-endian';
}

// ---- Metadata parsers (Node versions using fs.readFileSync) ------------------

function parseMetadataFile(metaPath: string): VolumeMetadata {
    const ext = path.extname(metaPath).toLowerCase().slice(1);
    const text = fs.readFileSync(metaPath, 'utf-8');
    let meta: VolumeMetadata;
    if (ext === 'json') {
        meta = parseJSON(text);
    } else if (ext === 'volumeinfo') {
        meta = parseVolumeinfo(text);
    } else if (ext === 'dat') {
        meta = parseDat(text);
    } else {
        throw new Error(`Unknown metadata format: .${ext}`);
    }
    validateMetadata(meta);
    return meta;
}

function parseJSON(text: string): VolumeMetadata {
    const obj = JSON.parse(text);
    if (obj.dataType?.toLowerCase() === 'float') obj.dataType = 'float32';
    return {
        dimensions: obj.dimensions,
        dataType:   obj.dataType,
        ...voxelSpacing(obj.spacing),
        min:        obj.min,
        max:        obj.max,
        byteOrder:  normalizeByteOrder(obj.byteOrder),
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
    let inVolume = false;
    for (const line of text.split('\n')) {
        const trimmed = line.trim();
        if (trimmed === '[Volume]') { inVolume = true; continue; }
        if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
            if (inVolume) break;
            continue;
        }
        if (inVolume && trimmed.includes('=')) {
            const eqIdx = trimmed.indexOf('=');
            section[trimmed.slice(0, eqIdx).trim()] = trimmed.slice(eqIdx + 1).trim();
        }
    }
    const nx = parseInt(section.SizeX);
    const ny = parseInt(section.SizeY);
    const nz = parseInt(section.SizeZ);
    if (isNaN(nx) || isNaN(ny) || isNaN(nz)) {
        throw new Error('Missing or invalid SizeX/SizeY/SizeZ in volumeinfo');
    }
    let dataType = (section.Datatype as 'uint8' | 'uint16' | 'float32') || 'uint16';
    if (dataType.toLowerCase() === 'float') dataType = 'float32';
    return {
        dimensions: [nx, ny, nz],
        dataType,
        ...voxelSpacing([section.VoxelSizeX, section.VoxelSizeY, section.VoxelSizeZ].map(parseFloat)),
        min: section.Min !== undefined ? parseFloat(section.Min) : undefined,
        max: section.Max !== undefined ? parseFloat(section.Max) : undefined,
    };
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
    if (resolution.length !== 3) throw new Error('Missing or invalid Resolution in DAT file');
    const spacingVals = (map.slicethickness || map.spacing || '').split(/\s+/).map(parseFloat).filter(v => isFinite(v));
    const format = (map.format || '').trim().toUpperCase();
    let dataType: 'uint8' | 'uint16' | 'float32';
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
    if (!m.dimensions || m.dimensions.length !== 3) throw new Error('dimensions must have 3 elements');
    if (m.dimensions.some(d => d <= 0)) throw new Error('All dimensions must be positive');
    if (!m.dataType) throw new Error('dataType is required');
    const valid = ['uint8', 'uint16', 'float32'];
    if (!valid.includes(m.dataType)) throw new Error(`Invalid dataType: ${m.dataType}`);
}


// ---- RAW file as the full-resolution level ------------------------------------

function rawFileLevel(fd: number, meta: VolumeMetadata): VxlLevelSource {
    const [nx, ny] = meta.dimensions;
    const bpv = bytesPerVoxel(meta.dataType);
    const sliceBytes = nx * ny * bpv;
    const swap = meta.byteOrder === 'big-endian';
    return {
        dims: meta.dimensions,
        readSlices(z0, z1) {
            const out = allocVoxels(meta.dataType, (z1 - z0) * nx * ny);
            const bytes = Buffer.from(out.buffer);
            let done = 0;
            while (done < bytes.length) {
                const n = fs.readSync(fd, bytes, done, bytes.length - done, z0 * sliceBytes + done);
                if (n <= 0) throw new Error('Unexpected end of RAW file');
                done += n;
            }
            if (swap) swapBytesInPlace(out.buffer as ArrayBuffer, bpv);
            return out;
        },
    };
}

/** One pass over the file for min/max, for metadata that doesn't carry them. */
async function scanRange(full: VxlLevelSource): Promise<[number, number]> {
    const [nx, ny, nz] = full.dims;
    const runSlices = Math.max(1, Math.floor((64 * 1024 * 1024) / (nx * ny * 4)));
    let min = Infinity;
    let max = -Infinity;
    for (let z0 = 0; z0 < nz; z0 += runSlices) {
        const run = await full.readSlices(z0, Math.min(nz, z0 + runSlices));
        for (let i = 0; i < run.length; i++) {
            const v = run[i];
            if (v < min) min = v;
            if (v > max) max = v;
        }
    }
    return [min, max];
}

// ---- Main ---------------------------------------------------------------------

function log(msg: string): void {
    process.stderr.write(msg + '\n');
}

const MB = 1024 * 1024;

async function main(): Promise<void> {
    const argv = process.argv.slice(2);
    const xyOnly = argv.includes('--xy-only');
    const memoryArg = argv.find(a => a.startsWith('--memory-mb='));
    const positional = argv.filter(a => !a.startsWith('--'));
    if (positional.length < 3) {
        process.stderr.write(
            'Usage: vxl-pack.ts [--xy-only] [--memory-mb=N] <input.raw> <metadata.(json|volumeinfo|dat)> <output.vxl>\n'
            + '  --xy-only      Store only the xy stack (for files that are downloaded whole, not streamed)\n'
            + '  --memory-mb=N  Memory for building the xz/yz stacks (default 256); more means fewer passes\n',
        );
        process.exit(1);
    }
    const [rawPath, metaPath, outPath] = positional;
    const bandBytes = (memoryArg ? Number(memoryArg.split('=')[1]) : 256) * MB;

    const meta = parseMetadataFile(metaPath);
    const [nx, ny, nz] = meta.dimensions;
    const bpv = bytesPerVoxel(meta.dataType);
    log(`Volume: ${nx}x${ny}x${nz} ${meta.dataType}, voxel size ${meta.spacingUnknown ? 'unknown' : `${meta.spacing.join(' x ')} mm`}`);
    const expectedBytes = nx * ny * nz * bpv;
    const rawSize = fs.statSync(rawPath).size;
    if (rawSize < expectedBytes) {
        throw new Error(`RAW file too small: expected ${expectedBytes} bytes, got ${rawSize}`);
    }

    const fd = fs.openSync(rawPath, 'r');
    const full = rawFileLevel(fd, meta);

    let [valueMin, valueMax] = [meta.min, meta.max];
    if (valueMin === undefined || valueMax === undefined) {
        log('Scanning value range...');
        [valueMin, valueMax] = await scanRange(full);
    }
    log(`Value range: [${valueMin}, ${valueMax}]`);

    // Lower levels are held in memory; the first one is 2x smaller unless that is too big.
    const firstScale = chooseFirstScale(meta.dimensions, 1024 * MB);
    log(`Building lower-resolution levels (first level ${firstScale}x smaller)...`);
    const lower = buildPyramid(await downsampleLevel(full, firstScale), meta.dataType);
    const levels = [...lower, full];
    for (const level of levels) log(`  level ${level.dims.join('x')}`);

    const axes: ViewAxis[] = xyOnly ? ['xy'] : [...VXL_AXES];
    const options = { dataType: meta.dataType, spacing: meta.spacing, spacingUnknown: meta.spacingUnknown, valueMin, valueMax, axes };
    const { totalBytes } = planVxl(options, levels.map(l => l.dims));
    log(`Writing ${outPath}: ${(totalBytes / MB).toFixed(1)} MB (${axes.join(', ')} stacks)`);

    const out = fs.openSync(outPath, 'w');
    let lastPct = -1;
    for await (const chunk of writeVxl({
        ...options,
        levels,
        bandBytes,
        onProgress: (written, total) => {
            const pct = Math.floor((written / total) * 100);
            if (pct !== lastPct && process.stderr.isTTY) process.stderr.write(`\r  ${pct}%`);
            lastPct = pct;
        },
    })) {
        fs.writeSync(out, chunk);
    }
    if (process.stderr.isTTY) process.stderr.write('\n');
    fs.closeSync(out);
    fs.closeSync(fd);
    log(`Done. ${(fs.statSync(outPath).size / MB).toFixed(1)} MB`);
}

main().catch((err) => {
    process.stderr.write(`Error: ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
});
