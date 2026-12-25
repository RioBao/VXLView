/**
 * RoiVxlLoader — import a VXL ROI mask into the segmentation MaskVolume.
 *
 * ROI masks are single-level uint8 VXLs (see packRoiMaskVxl): the xy stack is
 * the mask in RAW order, blitted directly via
 * SegmentationStore.importClassFromBuffer. Other voxel types are reduced to a
 * binary mask first.
 */

import {
    parseVxl,
    VxlDtype,
} from '../formats/vxl.js';
import type { SegmentationStore } from '../segmentation/SegmentationStore.js';

export interface RoiVxlLoadResult {
    classId: number;
    voxelCount: number;
}

/**
 * Load a ROI mask from a VXL ArrayBuffer into the segmentation store.
 *
 * @param vxlBuffer     Raw bytes of the .vxl file (fully downloaded)
 * @param classId       Target class ID to assign to non-zero voxels
 * @param store         SegmentationStore (maskVolume must already be initialized)
 * @param expectedDims  Expected [nx, ny, nz] — throws if mismatch
 */
export function loadRoiFromVxl(
    vxlBuffer: ArrayBuffer,
    classId: number,
    store: SegmentationStore,
    expectedDims: [number, number, number],
): RoiVxlLoadResult {
    const container = parseVxl(vxlBuffer);
    const [ex, ey, ez] = expectedDims;
    const [hx, hy, hz] = container.dims;
    if (hx !== ex || hy !== ey || hz !== ez) {
        throw new Error(
            `ROI VXL dimensions mismatch: expected ${ex}×${ey}×${ez}, got ${hx}×${hy}×${hz}`,
        );
    }

    // Full resolution is the last level; its xy stack is the mask in RAW order.
    const offset = container.levels[container.levels.length - 1].offsets.xy;
    const voxelCount = hx * hy * hz;
    const bpv = container.dtype === VxlDtype.Uint8 ? 1 : container.dtype === VxlDtype.Uint16 ? 2 : 4;
    if (offset + voxelCount * bpv > vxlBuffer.byteLength) {
        throw new Error('ROI VXL is truncated');
    }

    // Fast path: uint8 — blit raw bytes directly, no intermediate array.
    if (container.dtype === VxlDtype.Uint8) {
        const changed = store.importClassFromBuffer(classId, new Uint8Array(vxlBuffer, offset, voxelCount));
        return { classId, voxelCount: changed };
    }

    // Other types: build a binary mask (1 = voxel belongs to the ROI).
    // The stack may not be aligned for a typed-array view, so copy it out.
    const stack = vxlBuffer.slice(offset, offset + voxelCount * bpv);
    const values = container.dtype === VxlDtype.Uint16 ? new Uint16Array(stack) : new Float32Array(stack);
    const bits = new Uint8Array(voxelCount);
    let setCount = 0;
    for (let i = 0; i < voxelCount; i++) {
        if (values[i] !== 0) {
            bits[i] = 1;
            setCount++;
        }
    }
    store.importClassFromBuffer(classId, bits);
    return { classId, voxelCount: setCount };
}
