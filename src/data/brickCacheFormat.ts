import type { VoxelDataType } from '../types.js';

/**
 * Shared by the fill worker (which reads/writes the brick cache) and
 * VolumeCache.ts (which manages it on the main thread). Kept free of side
 * effects: importing the worker module itself would run its message handler.
 */

/** Brick edge length of the cache layout. */
export const CACHE_BRICK = 32;
/** OPFS directory holding one subdirectory per cached volume. */
export const CACHE_DIR = 'volume-cache';
/** Bump when the on-disk layout changes; older copies are then ignored. */
export const CACHE_META_VERSION = 1;

/** Stored next to the bricks; a copy is only used when `complete` is true. */
export interface CacheMeta {
    version: number;
    key: string;
    name: string;
    size: number;
    lastModified: number;
    dims: [number, number, number];
    dataType: VoxelDataType;
    brickSize: number;
    lowResDims: [number, number, number];
    min: number;
    max: number;
    bytes: number;
    lastUsed: number;
    complete: boolean;
}

