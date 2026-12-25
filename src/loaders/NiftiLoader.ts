import type { VolumeMetadata } from '../types.js';
import { VolumeData } from '../data/VolumeData.js';
import { voxelSpacing } from '../data/voxelSize.js';

/** Load a NIfTI (.nii or .nii.gz) file into a VolumeData */
export async function loadNifti(file: File): Promise<VolumeData> {
    let buffer = await file.arrayBuffer();
    // By content, not name: some servers unpack a .gz file on the way.
    if (buffer.byteLength > 2 && new DataView(buffer).getUint16(0) === 0x1f8b) {
        buffer = await decompressGzip(buffer);
    }

    const { data, metadata } = parseNifti(buffer);
    return new VolumeData(data, metadata);
}

async function decompressGzip(buffer: ArrayBuffer): Promise<ArrayBuffer> {
    if (typeof DecompressionStream === 'undefined') {
        throw new Error('Gzip decompression not supported in this browser');
    }
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([buffer]).stream().pipeThrough(ds);
    return new Response(stream).arrayBuffer();
}

function parseNifti(buffer: ArrayBuffer): { data: Float32Array; metadata: VolumeMetadata } {
    const view = new DataView(buffer);
    let littleEndian = true;

    let headerSize = view.getInt32(0, true);
    if (headerSize !== 348) {
        headerSize = view.getInt32(0, false);
        if (headerSize !== 348) throw new Error('Invalid NIfTI header');
        littleEndian = false;
    }

    const dim0 = view.getInt16(40, littleEndian);
    const dim1 = view.getInt16(42, littleEndian);
    const dim2 = view.getInt16(44, littleEndian);
    const dim3 = view.getInt16(46, littleEndian);
    const dim4 = view.getInt16(48, littleEndian);

    if (dim0 < 3 || dim1 <= 0 || dim2 <= 0 || dim3 <= 0) {
        throw new Error('Invalid NIfTI dimensions');
    }

    const datatype = view.getInt16(70, littleEndian);
    const voxOffset = view.getFloat32(108, littleEndian);
    const slope = view.getFloat32(112, littleEndian);
    const intercept = view.getFloat32(116, littleEndian);

    const pixdim: number[] = [];
    for (let i = 0; i < 8; i++) {
        pixdim.push(view.getFloat32(76 + i * 4, littleEndian));
    }

    // xyzt_units: 1 = metres, 2 = mm, 3 = microns; 0 (not set) is read as mm by convention.
    const spaceUnit = view.getUint8(123) & 7;
    const toMm = spaceUnit === 1 ? 1000 : spaceUnit === 3 ? 0.001 : 1;
    const { spacing, spacingUnknown } = voxelSpacing([pixdim[1], pixdim[2], pixdim[3]].map(v => v * toMm));

    const qformCode = view.getInt16(252, littleEndian);
    const sformCode = view.getInt16(254, littleEndian);

    const bpv = bytesPerVoxel(datatype);
    if (!bpv) throw new Error(`Unsupported NIfTI datatype: ${datatype}`);

    const totalVoxels = dim1 * dim2 * dim3;
    const dataOffset = Math.max(0, Math.floor(voxOffset));
    const dataView = new DataView(buffer, dataOffset);

    const s = (slope === 0 || !Number.isFinite(slope)) ? 1 : slope;
    const inter = Number.isFinite(intercept) ? intercept : 0;

    const raw = new Float32Array(totalVoxels);

    if (datatype === 128) {
        // RGB24 → grayscale via BT.601 — no typed-array fast path (3 bytes per voxel)
        let bytePos = 0;
        for (let idx = 0; idx < totalVoxels; idx++) {
            const r = dataView.getUint8(bytePos);
            const g = dataView.getUint8(bytePos + 1);
            const b = dataView.getUint8(bytePos + 2);
            raw[idx] = (0.299 * r + 0.587 * g + 0.114 * b) * s + inter;
            bytePos += 3;
        }
    } else {
        // Try the fast path: when the file is little-endian and the data offset
        // is aligned to the voxel size, we can construct a native typed-array
        // view and let Float32Array.set widen it in C++.
        const aligned = dataOffset % bpv === 0;
        const src = (littleEndian && aligned) ? makeTypedArrayView(buffer, dataOffset, datatype, totalVoxels) : null;
        if (src) {
            if (s === 1 && inter === 0) {
                raw.set(src);
            } else {
                for (let i = 0; i < totalVoxels; i++) raw[i] = src[i] * s + inter;
            }
        } else {
            // Slow path: per-voxel DataView reads (handles BE and unaligned data)
            let bytePos = 0;
            for (let idx = 0; idx < totalVoxels; idx++) {
                raw[idx] = readValue(dataView, bytePos, datatype, littleEndian) * s + inter;
                bytePos += bpv;
            }
        }
    }

    // Determine axis permutation and flip signs from NIfTI orientation header,
    // then apply display convention (Y and Z point up on screen).
    const { perm, signs } = readOrientation(view, littleEndian, pixdim, qformCode, sformCode);
    const oriented = reorient(raw, [dim1, dim2, dim3], perm, signs);

    // Reorder spacing to match axis permutation
    const orientedSpacing: [number, number, number] = [
        spacing[perm[0]],
        spacing[perm[1]],
        spacing[perm[2]],
    ];

    return {
        data: oriented.data,
        metadata: {
            dimensions: oriented.dims,
            dataType: 'float32',
            spacing: orientedSpacing,
            spacingUnknown,
            description: dim4 > 1 ? 'NIfTI (first volume)' : 'NIfTI',
        },
    };
}

/**
 * Read the NIfTI orientation (sform or qform) and compute:
 *  - perm[outAxis] = which input voxel axis (0=i, 1=j, 2=k) maps to display axis outAxis
 *  - signs[outAxis] = +1 (direct) or -1 (flip) for that mapping
 *
 * Display convention: world Y (anterior) and Z (superior) are flipped so they
 * point "up" on screen (canvas Y grows downward).
 */
function readOrientation(
    view: DataView,
    le: boolean,
    pixdim: number[],
    qformCode: number,
    sformCode: number,
): { perm: [number, number, number]; signs: [number, number, number] } {
    // columns[j] = direction of voxel j-axis in world (RAS) space
    let columns: [number, number, number][] | null = null;

    if (sformCode > 0) {
        // srow_x = row 0 at offsets 280,284,288; srow_y at 296,300,304; srow_z at 312,316,320
        // Column j of affine = [M[0][j], M[1][j], M[2][j]] = direction of voxel j in world space
        columns = [
            [view.getFloat32(280, le), view.getFloat32(296, le), view.getFloat32(312, le)],
            [view.getFloat32(284, le), view.getFloat32(300, le), view.getFloat32(316, le)],
            [view.getFloat32(288, le), view.getFloat32(304, le), view.getFloat32(320, le)],
        ];
    } else if (qformCode > 0) {
        // Build rotation matrix columns from quaternion (NIfTI-1 spec)
        const b = view.getFloat32(256, le);
        const c = view.getFloat32(260, le);
        const d = view.getFloat32(264, le);
        const a = Math.sqrt(Math.max(0, 1 - b * b - c * c - d * d));
        const qfac = pixdim[0] < 0 ? -1 : 1;
        columns = [
            [a * a + b * b - c * c - d * d, 2 * (b * c + a * d),         2 * (b * d - a * c)               ],
            [2 * (b * c - a * d),            a * a + c * c - b * b - d * d, 2 * (c * d + a * b)              ],
            [qfac * 2 * (b * d + a * c),    qfac * 2 * (c * d - a * b),   qfac * (a * a + d * d - b * b - c * c)],
        ];
    }

    if (!columns) {
        // No orientation info — assume identity (RAS), apply display convention only
        return { perm: [0, 1, 2], signs: [1, -1, -1] };
    }

    // Normalize each column to unit length
    const norm = columns.map(col => {
        const len = Math.sqrt(col[0] ** 2 + col[1] ** 2 + col[2] ** 2) || 1;
        return [col[0] / len, col[1] / len, col[2] / len] as [number, number, number];
    });

    // Find best permutation: perm[worldAxis] = which voxel axis (column) aligns with that world axis.
    // We search all 6 permutations and pick the one maximising sum of |alignment|.
    const permutations: [number, number, number][] = [
        [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0],
    ];

    let bestPerm: [number, number, number] = [0, 1, 2];
    let bestScore = -Infinity;
    for (const p of permutations) {
        // p[worldAxis] = voxelAxis → norm[voxelAxis][worldAxis] = alignment component
        const score = Math.abs(norm[p[0]][0]) + Math.abs(norm[p[1]][1]) + Math.abs(norm[p[2]][2]);
        if (score > bestScore) {
            bestScore = score;
            bestPerm = [...p] as [number, number, number];
        }
    }

    // Sign: positive means voxel axis and world axis point the same direction
    const rawSigns: [number, number, number] = [
        norm[bestPerm[0]][0] >= 0 ? 1 : -1,
        norm[bestPerm[1]][1] >= 0 ? 1 : -1,
        norm[bestPerm[2]][2] >= 0 ? 1 : -1,
    ];

    // Display convention: flip Y and Z.
    // World Y (anterior) and Z (superior) should display "up", but canvas Y grows downward,
    // so we invert those axes so that row 0 of each slice shows the anatomically "top" direction.
    return {
        perm: bestPerm,
        signs: [rawSigns[0], -rawSigns[1], -rawSigns[2]],
    };
}

/**
 * Reorient voxel data according to the given axis permutation and flip signs.
 *
 * perm[outAxis] = which input voxel axis provides data for output display axis outAxis.
 * signs[outAxis] = +1 (same direction) or -1 (flipped).
 *
 * Implementation: pre-compute the constant `base` offset and per-axis source-index
 * increments, then sweep the destination in linear order — no per-voxel array
 * allocation, no perm/signs lookups in the inner loop.
 */
function reorient(
    src: Float32Array,
    dims: [number, number, number],
    perm: [number, number, number],
    signs: [number, number, number],
): { data: Float32Array; dims: [number, number, number] } {
    // Early exit: identity transform
    if (perm[0] === 0 && perm[1] === 1 && perm[2] === 2 &&
        signs[0] === 1 && signs[1] === 1 && signs[2] === 1) {
        return { data: src, dims };
    }

    const outDims: [number, number, number] = [dims[perm[0]], dims[perm[1]], dims[perm[2]]];
    const [ox, oy, oz] = outDims;
    const out = new Float32Array(ox * oy * oz);

    // Source strides along input axes (row-major)
    const srcStrides = [1, dims[0], dims[0] * dims[1]];
    // Per output axis: source-index increment per +1 of that output coord
    const stepX = signs[0] * srcStrides[perm[0]];
    const stepY = signs[1] * srcStrides[perm[1]];
    const stepZ = signs[2] * srcStrides[perm[2]];
    // Constant offset: source coord starts at (dims[perm[i]] - 1) when sign is negative, else 0
    const base =
        (signs[0] > 0 ? 0 : (dims[perm[0]] - 1) * srcStrides[perm[0]])
        + (signs[1] > 0 ? 0 : (dims[perm[1]] - 1) * srcStrides[perm[1]])
        + (signs[2] > 0 ? 0 : (dims[perm[2]] - 1) * srcStrides[perm[2]]);

    let dstIdx = 0;
    for (let z = 0; z < oz; z++) {
        const baseZ = base + z * stepZ;
        for (let y = 0; y < oy; y++) {
            let srcIdx = baseZ + y * stepY;
            for (let x = 0; x < ox; x++) {
                out[dstIdx++] = src[srcIdx];
                srcIdx += stepX;
            }
        }
    }

    return { data: out, dims: outDims };
}

/**
 * Construct a native typed-array view over the buffer for the given NIfTI
 * datatype. Returns null for RGB24 (datatype 128) since it has no 1:1
 * native typed-array. Caller is responsible for verifying alignment and
 * endianness (this path is only valid on little-endian files).
 */
function makeTypedArrayView(
    buffer: ArrayBuffer,
    offset: number,
    dt: number,
    count: number,
): ArrayLike<number> | null {
    switch (dt) {
        case 2:   return new Uint8Array(buffer, offset, count);
        case 4:   return new Int16Array(buffer, offset, count);
        case 8:   return new Int32Array(buffer, offset, count);
        case 16:  return new Float32Array(buffer, offset, count);
        case 64:  return new Float64Array(buffer, offset, count);
        case 256: return new Int8Array(buffer, offset, count);
        case 512: return new Uint16Array(buffer, offset, count);
        case 768: return new Uint32Array(buffer, offset, count);
        default:  return null;
    }
}

function bytesPerVoxel(dt: number): number {
    switch (dt) {
        case 2: return 1;    // uint8
        case 4: return 2;    // int16
        case 8: return 4;    // int32
        case 16: return 4;   // float32
        case 64: return 8;   // float64
        case 128: return 3;  // RGB24
        case 256: return 1;  // int8
        case 512: return 2;  // uint16
        case 768: return 4;  // uint32
        default: return 0;
    }
}

function readValue(view: DataView, offset: number, dt: number, le: boolean): number {
    switch (dt) {
        case 2: return view.getUint8(offset);
        case 4: return view.getInt16(offset, le);
        case 8: return view.getInt32(offset, le);
        case 16: return view.getFloat32(offset, le);
        case 64: return view.getFloat64(offset, le);
        case 256: return view.getInt8(offset);
        case 512: return view.getUint16(offset, le);
        case 768: return view.getUint32(offset, le);
        default: return 0;
    }
}
