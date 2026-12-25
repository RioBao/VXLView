import type { VolumeMetadata } from '../types.js';

type Spacing = Pick<VolumeMetadata, 'spacing' | 'spacingUnknown'>;

/**
 * Spacing metadata from a file's voxel size in mm. Unless all three values are
 * usable the size is marked unknown, so that nothing is reported in mm.
 */
export function voxelSpacing(mm?: ArrayLike<unknown> | null): Spacing {
    const [x, y, z] = [0, 1, 2].map(i => Number(mm?.[i]));
    if ([x, y, z].every(v => Number.isFinite(v) && v > 0)) return { spacing: [x, y, z] };
    return { spacing: [1, 1, 1], spacingUnknown: true };
}

/** Apply a voxel size entered by the user (the same on every axis). */
export function setVoxelSize(volume: { spacing: number[]; metadata: VolumeMetadata }, mm: number): void {
    volume.spacing.fill(mm);
    volume.metadata.spacing.fill(mm);
    volume.metadata.spacingUnknown = false;
}
