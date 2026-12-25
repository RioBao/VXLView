import type { MaskTypedArray, ViewAxis } from '../types.js';

export type MaskClassDataType = 'uint8' | 'uint16';
export type MaskBackend = 'dense' | 'sparse';

export interface MaskSliceData {
    data: MaskTypedArray;
    width: number;
    height: number;
}

/** Compact result of a bulk slice-selection write, used for undo. */
export interface SliceSelectionResult {
    changed: number;
    /** Linear voxel indices (in 3D flat layout) of every voxel that changed. */
    undoLinear: Uint32Array;
    /** Previous class id of each changed voxel; same length as undoLinear. */
    undoBefore: MaskTypedArray;
}

/** Inclusive voxel bounds of the mask region changed since it was last consumed. */
export interface MaskChangedBox {
    x0: number; y0: number; z0: number;
    x1: number; y1: number; z1: number;
}

export interface MaskVolume {
    readonly dimensions: [number, number, number];
    readonly classDataType: MaskClassDataType;
    readonly maxClassId: number;
    readonly backend: MaskBackend;
    getVoxel(x: number, y: number, z: number): number;
    setVoxel(x: number, y: number, z: number, classId: number): boolean;
    getNonZeroVoxelCount(): number;
    getClassVoxelCount(classId: number): number;
    forEachVoxelOfClass(classId: number, visitor: (x: number, y: number, z: number) => void): number;
    remapClass(sourceClassId: number, targetClassId: number): number;
    /**
     * Write `classId` to every voxel whose 2D index within the slice appears in
     * `selectedIndices`. Returns compact flat-array undo data (no per-voxel
     * JS objects) and calls markAllDirty once rather than per voxel.
     *
     * @param eraseFromClassId  When set, only voxels currently holding this class are
     *                          written (restricts the eraser to the active ROI).
     */
    writeSliceSelection(axis: ViewAxis, sliceIndex: number, width: number, selectedIndices: Uint32Array, classId: number, eraseFromClassId?: number): SliceSelectionResult;
    /**
     * Write `classId` to every voxel whose 2D index within the slice has bits[i] != 0.
     * This is a fast direct-write path used by bulk thresholding (no undo payload).
     *
     * @param eraseFromClassId  When set, only voxels currently holding this class are
     *                          written (restricts the eraser to the active ROI).
     */
    writeSliceBits(axis: ViewAxis, sliceIndex: number, width: number, bits: Uint8Array, classId: number, eraseFromClassId?: number): number;
    /** Restore voxels to previous class ids — the undo counterpart of writeSliceSelection. */
    restoreLinearValues(linear: Uint32Array, before: MaskTypedArray): number;
    clear(): void;
    fill(classId: number): void;
    getSlice(axis: ViewAxis, index: number, target?: MaskTypedArray): MaskSliceData;
    consumeSliceDirty(axis: ViewAxis, index: number): boolean;
    markAllDirty(): void;
    /**
     * Region changed since the last call ('all' after bulk edits, null when
     * unchanged), and reset. Used to update the 3D overlay incrementally.
     */
    consumeChangedBox(): MaskChangedBox | 'all' | null;
    /**
     * Copy the box [x0, x0+w) × [y0, y0+h) × [z0, z0+d) (inside the volume) into
     * `out` at index x + y*w + z*w*h. Much faster than getVoxel per voxel.
     */
    readBox(x0: number, y0: number, z0: number, w: number, h: number, d: number, out: MaskTypedArray): void;
    /** Bulk-write classId where sourceBuffer[i] != 0. Buffer must be nx*ny*nz flat XYZ. */
    blitClassFromBuffer(classId: number, sourceBuffer: Uint8Array): number;
    /** Estimated memory usage in bytes (mask data only). */
    estimateMemoryBytes(): number;
    /** Verify classCounts against actual voxel data. Auto-repairs on mismatch. Returns true if consistent. */
    validateClassCounts(): boolean;
    dispose(): void;
}

export interface CreateMaskOptions {
    preferredBackend?: 'auto' | MaskBackend;
    classDataType?: MaskClassDataType;
    maxDenseVoxels?: number;
    chunkSize?: number;
    memoryBudgetBytes?: number;
}
