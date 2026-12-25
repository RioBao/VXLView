/** Orthogonal slice axis */
export type ViewAxis = 'xy' | 'xz' | 'yz';

/** All viewport identifiers including 3D */
export type ViewId = ViewAxis | '3d';

/** Top-level interaction mode */
export enum AppMode {
    Viewing = 'viewing',
    Measuring = 'measuring',
    Segmentation = 'segmentation',
    Notes = 'notes',
}

/** Supported voxel data types */
export type VoxelDataType = 'uint8' | 'uint16' | 'float32';

/** TypedArray types used for voxel data */
export type VoxelTypedArray = Uint8Array | Uint16Array | Float32Array;

/** TypedArray types used for segmentation mask data */
export type MaskTypedArray = Uint8Array | Uint16Array;

/** Segmentation tool identifier */
export type SegmentationTool = 'brush' | 'threshold' | 'region-grow';

/** Segmentation mode tool identifier */
export type SegmentationModeTool = 'brush' | 'threshold' | 'region-grow' | null;

export type BrushMode = 'full' | 'otsu-lower' | 'otsu-upper';

/** Segmentation UI/runtime settings */
export interface SegmentationSettings {
    enabled: boolean;
    visible: boolean;
    overlayOpacity: number;
    color: [number, number, number];
    activeROIId: string | null;
    activeTool: SegmentationModeTool;
    showOnlyActive: boolean;
    aiPreviewMask: unknown | null;
    isPinned: boolean;
    activeClassId: number;
    tool: SegmentationTool;
    brushRadius: number;
    /** Full paints everything under the brush; Otsu modes only the lower/upper local Otsu class. */
    brushMode: BrushMode;
    paintValue: 0 | 1;
    thresholdMin: number;
    thresholdMax: number;
    regionGrowTolerance: number;
    regionGrowSliceRadius: number;
}

/** Volume metadata describing the loaded dataset */
export interface VolumeMetadata {
    dimensions: [number, number, number];
    dataType: VoxelDataType;
    /** Voxel size in mm; 1×1×1 while `spacingUnknown` is true. */
    spacing: [number, number, number];
    /** True: the file gave no voxel size. False: it didn't, but the user entered one. */
    spacingUnknown?: boolean;
    byteOrder?: 'little-endian' | 'big-endian';
    isRGB?: boolean;
    min?: number;
    max?: number;
    description?: string;
    /** Exact histogram of the full-resolution data, when the file provides one. */
    histogram?: BucketHistogram;
}

/**
 * Histogram with `counts.length` evenly spaced buckets: bucket i holds values
 * around min + i / (counts.length - 1) * (max - min).
 */
export interface BucketHistogram {
    counts: Float64Array;
    min: number;
    max: number;
}

/** 2D slice extracted from a volume */
export interface SliceData {
    data: VoxelTypedArray;
    width: number;
    height: number;
    isLowRes?: boolean;
    /** For a low-res slice: share (0..1) of its rows already at full resolution. */
    fullResFraction?: number;
    /**
     * Set (by getRenderSlice only) when `data` is coarser than the slice it stands
     * for: the full-resolution size it is displayed at. `width`/`height` then
     * describe `data`, and the renderer stretches it on the GPU.
     */
    displayWidth?: number;
    displayHeight?: number;
}
