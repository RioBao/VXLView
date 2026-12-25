/**
 * BrowserVxlPacker — main-thread side of VXL packing: the request the pack
 * worker takes, exact size prediction, and the small synchronous packer for
 * ROI masks. The heavy lifting is in VxlPackWorker / formats/vxlWriter.
 */

import type { ViewAxis, VoxelDataType } from '../types.js';
import { encodeVxlPrefix, type Dims } from '../formats/vxl.js';
import { planVxl, pyramidDims } from '../formats/vxlWriter.js';

export interface PackRequest {
    dataType: VoxelDataType;
    dims: Dims;
    spacing: Dims;
    spacingUnknown?: boolean;
    valueMin: number;
    valueMax: number;
    /** All three for a volume that will be streamed; ['xy'] for one that is downloaded whole. */
    axes: ViewAxis[];
    source:
        /** The whole volume, in RAW order, in `dataType`. */
        | { kind: 'memory'; data: ArrayBuffer }
        /**
         * A RAW file read on demand. `lowRes` is the volume downsampled 4x
         * (float32), which the viewer already holds for a streaming volume.
         */
        | { kind: 'file'; file: File; byteSwap: boolean; lowRes: ArrayBuffer; lowResDims: Dims };
}

export type PackSourceKind = PackRequest['source']['kind'];

/**
 * How much smaller the first level below full resolution is. A file source
 * reuses the viewer's 4x low-res volume instead of making another pass.
 */
export function firstPyramidScale(kind: PackSourceKind): number {
    return kind === 'file' ? 4 : 2;
}

/** Dimensions of every level a packed volume will hold, smallest first. */
export function packedLevelDims(dims: Dims, kind: PackSourceKind): Dims[] {
    return [...pyramidDims(dims, firstPyramidScale(kind)), dims];
}

/** Exact size of the .vxl the pack worker produces for a volume. */
export function packedVolumeBytes(
    dims: Dims,
    dataType: VoxelDataType,
    axes: readonly ViewAxis[],
    kind: PackSourceKind,
): number {
    const plan = planVxl(
        { dataType, spacing: [1, 1, 1], valueMin: 0, valueMax: 0, axes },
        packedLevelDims(dims, kind),
    );
    return plan.totalBytes;
}

/** Size of a ROI mask file for a volume of these dimensions. */
export function roiMaskVxlBytes(dims: Dims): number {
    return planVxl({ dataType: 'uint8', spacing: [1, 1, 1], valueMin: 0, valueMax: 1, axes: ['xy'] }, [dims]).totalBytes;
}

/**
 * Pack a ROI mask (one byte per voxel, 0 or 1, RAW order) as a single-level,
 * xy-only uint8 VXL: header + level table followed by the bytes as they are.
 */
export function packRoiMaskVxl(bits: Uint8Array, dims: Dims, spacing: Dims): ArrayBuffer {
    const { container, totalBytes } = planVxl(
        { dataType: 'uint8', spacing, valueMin: 0, valueMax: 1, axes: ['xy'] },
        [dims],
    );
    const out = new Uint8Array(totalBytes);
    out.set(new Uint8Array(encodeVxlPrefix(container)), 0);
    out.set(bits.subarray(0, dims[0] * dims[1] * dims[2]), container.levels[0].offsets.xy);
    return out.buffer;
}
