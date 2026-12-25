/**
 * VXL binary container format (version 2, "slice stacks") — shared by the
 * browser app and the CLI packer.
 *
 * A volume is stored as a pyramid of resolution levels. Each level holds up to
 * three copies of its voxels, one per viewing axis, each laid out so that a
 * slice of that axis is one contiguous byte range:
 *
 *   xy stack: nz slices of nx × ny   index = x + y*nx + z*nx*ny   (plain RAW order)
 *   xz stack: ny slices of nx × nz   index = x + z*nx + y*nx*nz
 *   yz stack: nx slices of ny × nz   index = y + z*ny + x*ny*nz
 *
 * A viewer streaming the file over HTTP fetches exactly the slice on screen
 * with one Range request, on any axis and at any level. That costs ~3.4x the
 * raw size in storage; files that are only ever read whole (ROI masks,
 * downloadable packages) store just the xy stack.
 *
 * Layout (little-endian, voxels uncompressed in their native type):
 *   [Header: 256 bytes]
 *   [Level table: 40 bytes per level, smallest level first, full resolution last]
 *   [Stacks: per level in table order: xy, then xz, then yz]
 *
 * The smallest level's xy stack directly follows the level table, so the first
 * request of a remote load can carry header, table and a complete low-res
 * volume. Voxels are not compressed: lossless codecs save under 10% on CT data
 * and would cost a decode step on every slice.
 */

import type { ViewAxis, VoxelDataType } from '../types.js';

// ---- Constants ----------------------------------------------------------------

export const VXL_MAGIC = 0x004C5856; // "VXL\0" as u32 LE
export const VXL_VERSION = 2;
export const VXL_HEADER_BYTES = 256;
export const VXL_LEVEL_ENTRY_BYTES = 40;
/** Stack order within a level, and bit order of the header's axis mask. */
export const VXL_AXES: readonly ViewAxis[] = ['xy', 'xz', 'yz'];

export enum VxlDtype {
    Uint8   = 0,
    Uint16  = 1,
    Float32 = 2,
}

// ---- Types --------------------------------------------------------------------

export type Dims = [number, number, number];

export interface VxlLevel {
    dims: Dims;
    /** Absolute byte offset of each axis stack; 0 when the file doesn't store that axis. */
    offsets: Record<ViewAxis, number>;
}

export interface VxlContainer {
    dtype: VxlDtype;
    /** Full-resolution dimensions (same as the last level's). */
    dims: Dims;
    /** Voxel size in mm. */
    spacing: Dims;
    /** The source gave no voxel size; `spacing` is a placeholder. */
    spacingUnknown?: boolean;
    valueMin: number;
    valueMax: number;
    /** Smallest first; the last entry is full resolution. */
    levels: VxlLevel[];
}

// ---- Type conversions ---------------------------------------------------------

export function vxlDtypeToVoxelDataType(dtype: VxlDtype): VoxelDataType {
    switch (dtype) {
        case VxlDtype.Uint8:   return 'uint8';
        case VxlDtype.Uint16:  return 'uint16';
        case VxlDtype.Float32: return 'float32';
        default: throw new Error(`Unknown VxlDtype: ${dtype}`);
    }
}

export function voxelDataTypeToVxlDtype(dt: VoxelDataType): VxlDtype {
    switch (dt) {
        case 'uint8':   return VxlDtype.Uint8;
        case 'uint16':  return VxlDtype.Uint16;
        case 'float32': return VxlDtype.Float32;
        default: throw new Error(`Unknown VoxelDataType: ${dt}`);
    }
}

export function bytesPerVoxel(dt: VoxelDataType): number {
    return dt === 'uint8' ? 1 : dt === 'uint16' ? 2 : 4;
}

// ---- Geometry -----------------------------------------------------------------

/** Width and height of one slice of `axis`, and how many slices that axis has. */
export function sliceShape(axis: ViewAxis, dims: Dims): { width: number; height: number; count: number } {
    const [nx, ny, nz] = dims;
    if (axis === 'xy') return { width: nx, height: ny, count: nz };
    if (axis === 'xz') return { width: nx, height: nz, count: ny };
    return { width: ny, height: nz, count: nx };
}

/** Bytes of one axis stack of a level (the same for every axis). */
export function stackBytes(dims: Dims, bpv: number): number {
    return dims[0] * dims[1] * dims[2] * bpv;
}

/** Byte range of one slice within the file, or null if the file doesn't store that axis. */
export function sliceByteRange(
    level: VxlLevel,
    axis: ViewAxis,
    index: number,
    bpv: number,
): { offset: number; length: number } | null {
    const base = level.offsets[axis];
    if (!base) return null;
    const { width, height } = sliceShape(axis, level.dims);
    const length = width * height * bpv;
    return { offset: base + index * length, length };
}

/** Bytes of header + level table: everything before the first stack. */
export function vxlPrefixBytes(levelCount: number): number {
    return VXL_HEADER_BYTES + levelCount * VXL_LEVEL_ENTRY_BYTES;
}

/**
 * Assign stack offsets for a file holding `levelDims` (smallest first) with
 * the given axes. Returns the levels and the total file size.
 */
export function layoutVxl(
    levelDims: Dims[],
    axes: readonly ViewAxis[],
    bpv: number,
): { levels: VxlLevel[]; totalBytes: number } {
    let offset = vxlPrefixBytes(levelDims.length);
    const levels = levelDims.map((dims): VxlLevel => {
        const offsets: Record<ViewAxis, number> = { xy: 0, xz: 0, yz: 0 };
        for (const axis of VXL_AXES) {
            if (!axes.includes(axis)) continue;
            offsets[axis] = offset;
            offset += stackBytes(dims, bpv);
        }
        return { dims, offsets };
    });
    return { levels, totalBytes: offset };
}

// ---- Parse / encode -----------------------------------------------------------

/**
 * Number of levels, from the first 256 bytes. Throws for anything that isn't a
 * version-2 VXL file. Use with vxlPrefixBytes() to know how much parseVxl() needs.
 */
export function parseVxlLevelCount(buffer: ArrayBuffer): number {
    if (buffer.byteLength < VXL_HEADER_BYTES) {
        throw new Error(`VXL header requires ${VXL_HEADER_BYTES} bytes, got ${buffer.byteLength}`);
    }
    const v = new DataView(buffer);
    const magic = v.getUint32(0, true);
    if (magic !== VXL_MAGIC) {
        throw new Error(`Not a VXL file — bad magic: 0x${magic.toString(16).padStart(8, '0')}`);
    }
    const version = v.getUint32(4, true);
    if (version !== VXL_VERSION) {
        throw new Error(
            `Unsupported VXL version ${version} (this viewer reads version ${VXL_VERSION}). `
            + 'Re-create the file from its source data.',
        );
    }
    const levelCount = v.getUint32(12, true);
    if (levelCount < 1 || levelCount > 64) throw new Error(`Invalid VXL level count: ${levelCount}`);
    return levelCount;
}

/** Parse header + level table. `buffer` must hold at least vxlPrefixBytes(levelCount) bytes. */
export function parseVxl(buffer: ArrayBuffer): VxlContainer {
    const levelCount = parseVxlLevelCount(buffer);
    if (buffer.byteLength < vxlPrefixBytes(levelCount)) {
        throw new Error(`VXL level table truncated: need ${vxlPrefixBytes(levelCount)} bytes, got ${buffer.byteLength}`);
    }
    const v = new DataView(buffer);
    const dtype = v.getUint8(8) as VxlDtype;
    vxlDtypeToVoxelDataType(dtype); // validates
    const axisMask = v.getUint8(9);
    const dims: Dims = [v.getUint32(16, true), v.getUint32(20, true), v.getUint32(24, true)];
    const spacing: Dims = [v.getFloat32(28, true), v.getFloat32(32, true), v.getFloat32(36, true)];
    const spacingUnknown = v.getUint8(10) === 1;
    const valueMin = v.getFloat32(40, true);
    const valueMax = v.getFloat32(44, true);

    const levels: VxlLevel[] = [];
    for (let i = 0; i < levelCount; i++) {
        const base = VXL_HEADER_BYTES + i * VXL_LEVEL_ENTRY_BYTES;
        const offsets: Record<ViewAxis, number> = { xy: 0, xz: 0, yz: 0 };
        VXL_AXES.forEach((axis, bit) => {
            if (axisMask & (1 << bit)) offsets[axis] = Number(v.getBigUint64(base + 12 + bit * 8, true));
        });
        levels.push({
            dims: [v.getUint32(base, true), v.getUint32(base + 4, true), v.getUint32(base + 8, true)],
            offsets,
        });
    }
    if (!levels[levelCount - 1].offsets.xy) throw new Error('VXL file has no xy stack');
    return { dtype, dims, spacing, spacingUnknown, valueMin, valueMax, levels };
}

/** Encode header + level table. */
export function encodeVxlPrefix(container: VxlContainer): ArrayBuffer {
    const buf = new ArrayBuffer(vxlPrefixBytes(container.levels.length));
    const v = new DataView(buf);
    const full = container.levels[container.levels.length - 1];
    let axisMask = 0;
    VXL_AXES.forEach((axis, bit) => { if (full.offsets[axis]) axisMask |= 1 << bit; });

    v.setUint32(0, VXL_MAGIC, true);
    v.setUint32(4, VXL_VERSION, true);
    v.setUint8(8, container.dtype);
    v.setUint8(9, axisMask);
    v.setUint8(10, container.spacingUnknown ? 1 : 0);
    // byte 11 reserved
    v.setUint32(12, container.levels.length, true);
    container.dims.forEach((n, i) => v.setUint32(16 + i * 4, n, true));
    container.spacing.forEach((s, i) => v.setFloat32(28 + i * 4, s, true));
    v.setFloat32(40, container.valueMin, true);
    v.setFloat32(44, container.valueMax, true);
    // bytes 48-255 reserved

    container.levels.forEach((level, i) => {
        const base = VXL_HEADER_BYTES + i * VXL_LEVEL_ENTRY_BYTES;
        level.dims.forEach((n, k) => v.setUint32(base + k * 4, n, true));
        VXL_AXES.forEach((axis, bit) => v.setBigUint64(base + 12 + bit * 8, BigInt(level.offsets[axis]), true));
        // bytes base+36..39 reserved
    });
    return buf;
}
