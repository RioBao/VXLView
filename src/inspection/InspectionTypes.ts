import type { ViewAxis } from '../types.js';

/** Snapshot of the entire viewer state for note anchoring */
export interface ViewSnapshot {
    slices: { xy: number; xz: number; yz: number };
    crosshairPos: { x: number; y: number; z: number };
    crosshairsEnabled: boolean;
    zoom: number;
    pan: {
        xy: { x: number; y: number };
        xz: { x: number; y: number };
        yz: { x: number; y: number };
    };
    viewRotationQuarter: number;
    windowMin: number;
    windowMax: number;
    maximizedView: string | null;
    mip: {
        azimuth: number;
        elevation: number;
        /** Absent in views saved before the trackball camera. */
        roll?: number;
        distance: number;
        /** Absent in views saved before it was kept. */
        pan?: { x: number; y: number };
        gamma: number;
        /** One of RENDER_MODE. */
        renderMode: number;
        /** Iso value; absent if it was never shown. */
        surfaceLevel?: number;
        /** The slice the 3D view is cut open at; absent if it isn't. */
        clip?: ViewAxis;
    };
}

/** Spatial anchor for a note — always voxel-based */
export interface NoteAnchor {
    type: 'voxel';
    voxel: [number, number, number];
}

/** A single inspection note with location anchor and saved view state */
export interface InspectionNote {
    id: string;
    title: string;
    body: string;
    createdAt: string;       // ISO timestamp
    anchor: NoteAnchor;
    viewState: ViewSnapshot;
    roiIds: string[];        // references to ROI entries (may be empty)
}

/** Segmentation portion of an inspection package (reuses existing format shape) */
export interface SegmentationPackageRef {
    format: string;
    [key: string]: unknown;
}

/** Top-level inspection package — exported/imported as JSON */
export interface InspectionPackagePayload {
    format: 'viewer-inspection-package-v1';
    packageVersion: 1;
    createdAt: string;
    volumeInfo: {
        dimensions: [number, number, number];
        spacing: [number, number, number];
        dataType: string;
    };
    notes: InspectionNote[];
    segmentation?: SegmentationPackageRef;
}
