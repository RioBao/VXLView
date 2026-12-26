import type { VolumeMetadata } from '../types.js';
import { CACHE_BRICK, CACHE_DIR, CACHE_META_VERSION, type CacheMeta } from './brickCacheFormat.js';

/**
 * Local brick cache for large streaming RAW files: management on the main
 * thread (the worker in fillWorker.ts does the reading and writing).
 *
 * The first time a large file is opened, its first background pass also
 * writes a copy reorganised into 32³ bricks to the browser's private storage
 * (OPFS, on the local disk; nothing is uploaded). After that, any XZ/YZ plane
 * loads from bricks instead of a pass over the whole file, and reopening the
 * same file reuses the copy. Users can turn this off (limited disk space);
 * it is also skipped automatically when space is short, and the oldest copies
 * are removed first to make room.
 */

const ENABLED_KEY = 'vxlview.brickCache.enabled';
/** Leave this much of the browser's storage quota free for everything else. */
const QUOTA_HEADROOM = 0.1;

export type CachePlan =
    | { mode: 'off'; reason: string }
    | { mode: 'attach'; key: string }
    | { mode: 'build'; key: string; meta: Omit<CacheMeta, 'lowResDims' | 'min' | 'max' | 'complete' | 'lastUsed'> };

export function isBrickCacheSupported(): boolean {
    return typeof navigator !== 'undefined' && typeof navigator.storage?.getDirectory === 'function';
}

export function isBrickCacheEnabled(): boolean {
    try {
        return localStorage.getItem(ENABLED_KEY) !== 'false';
    } catch {
        return true;
    }
}

export function setBrickCacheEnabled(enabled: boolean): void {
    try {
        localStorage.setItem(ENABLED_KEY, String(enabled));
    } catch {
        // Storage blocked: the setting just won't persist.
    }
}

/** Bytes a copy of this volume takes: bricks padded to whole 32³ blocks. */
export function brickCacheBytes(metadata: VolumeMetadata): number {
    const bpe = metadata.dataType === 'uint8' ? 1 : metadata.dataType === 'uint16' ? 2 : 4;
    const [nx, ny, nz] = metadata.dimensions;
    const padded = (n: number) => Math.ceil(n / CACHE_BRICK) * CACHE_BRICK;
    return padded(nx) * padded(ny) * padded(nz) * bpe;
}

/** Identifies one file + format; any change (re-export, different metadata) gets a new copy. */
function cacheKey(file: File, metadata: VolumeMetadata): string {
    const text = [file.name, file.size, file.lastModified, metadata.dimensions.join('x'),
        metadata.dataType, metadata.byteOrder ?? 'little-endian', CACHE_META_VERSION].join('|');
    // FNV-1a, 2 x 32-bit for a short, filesystem-safe name.
    let h1 = 0x811c9dc5;
    let h2 = 0x01000193;
    for (let i = 0; i < text.length; i++) {
        const c = text.charCodeAt(i);
        h1 = Math.imul(h1 ^ c, 0x01000193);
        h2 = Math.imul(h2 ^ c, 0x811c9dc5);
    }
    return `v${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
}

async function cacheRoot(): Promise<FileSystemDirectoryHandle> {
    const root = await navigator.storage.getDirectory();
    return root.getDirectoryHandle(CACHE_DIR, { create: true });
}

/** Directory handles are async-iterable in browsers; the DOM typings here don't declare it. */
async function listDirectories(dir: FileSystemDirectoryHandle): Promise<[string, FileSystemDirectoryHandle][]> {
    const out: [string, FileSystemDirectoryHandle][] = [];
    const entries = (dir as unknown as { entries(): AsyncIterable<[string, FileSystemHandle]> }).entries();
    for await (const [name, handle] of entries) {
        if (handle.kind === 'directory') out.push([name, handle as FileSystemDirectoryHandle]);
    }
    return out;
}

async function readMeta(dir: FileSystemDirectoryHandle): Promise<CacheMeta | null> {
    try {
        const file = await (await dir.getFileHandle('meta.json')).getFile();
        return JSON.parse(await file.text()) as CacheMeta;
    } catch {
        return null;
    }
}

/** All copies on disk, newest use first. Incomplete ones (interrupted writes) have meta === null. */
async function listCopies(): Promise<{ key: string; meta: CacheMeta | null }[]> {
    const root = await cacheRoot();
    const copies = await Promise.all((await listDirectories(root)).map(async ([key, dir]) => ({ key, meta: await readMeta(dir) })));
    return copies.sort((a, b) => (b.meta?.lastUsed ?? 0) - (a.meta?.lastUsed ?? 0));
}

/**
 * Decide how to use the cache for this file: reuse a complete copy, build one
 * (making room by removing the oldest copies), or skip it.
 */
export async function planBrickCache(file: File, metadata: VolumeMetadata): Promise<CachePlan> {
    if (!isBrickCacheSupported()) return { mode: 'off', reason: 'browser storage not available' };
    if (!isBrickCacheEnabled()) return { mode: 'off', reason: 'turned off in settings' };
    try {
        const key = cacheKey(file, metadata);
        const root = await cacheRoot();
        const copies: Awaited<ReturnType<typeof listCopies>> = [];
        for (const copy of await listCopies()) {
            const outdated = copy.meta && copy.meta.version !== CACHE_META_VERSION;
            // Copies in an older layout are never read again.
            if (outdated) await root.removeEntry(copy.key, { recursive: true }).catch(() => {});
            else copies.push(copy);
        }
        const mine = copies.find(c => c.key === key);
        if (mine?.meta?.complete) return { mode: 'attach', key };

        const needed = brickCacheBytes(metadata) * 1.02 + 64 * 1024 * 1024; // + low-res copy and slack
        const estimate = await navigator.storage.estimate();
        const quota = (estimate.quota ?? 0) * (1 - QUOTA_HEADROOM);
        let usage = estimate.usage ?? 0;
        // Oldest first; incomplete copies (never usable) before any complete one.
        const evictable = copies.filter(c => c.key !== key).reverse()
            .sort((a, b) => Number(!!a.meta?.complete) - Number(!!b.meta?.complete));
        while (usage + needed > quota && evictable.length > 0) {
            const victim = evictable.shift()!;
            await root.removeEntry(victim.key, { recursive: true }).catch(() => {});
            usage = (await navigator.storage.estimate()).usage ?? usage;
        }
        if (usage + needed > quota) {
            return { mode: 'off', reason: `not enough browser storage (${formatBytes(needed)} needed)` };
        }
        return {
            mode: 'build',
            key,
            meta: {
                version: CACHE_META_VERSION,
                key,
                name: file.name,
                size: file.size,
                lastModified: file.lastModified,
                dims: metadata.dimensions,
                dataType: metadata.dataType,
                brickSize: CACHE_BRICK,
                bytes: brickCacheBytes(metadata),
            },
        };
    } catch (err) {
        return { mode: 'off', reason: err instanceof Error ? err.message : String(err) };
    }
}

/** Total size and count of complete copies, for the settings UI. */
export async function brickCacheUsage(): Promise<{ count: number; bytes: number }> {
    if (!isBrickCacheSupported()) return { count: 0, bytes: 0 };
    try {
        const copies = (await listCopies()).filter(c => c.meta?.complete);
        return { count: copies.length, bytes: copies.reduce((sum, c) => sum + (c.meta?.bytes ?? 0), 0) };
    } catch {
        return { count: 0, bytes: 0 };
    }
}

/**
 * Remove every copy. A copy that is open in this or another tab can't be
 * removed while in use; it is skipped and reported.
 */
export async function clearBrickCache(): Promise<{ removed: number; inUse: number }> {
    if (!isBrickCacheSupported()) return { removed: 0, inUse: 0 };
    const root = await cacheRoot();
    let removed = 0;
    let inUse = 0;
    for (const [key] of await listDirectories(root)) {
        try {
            await root.removeEntry(key, { recursive: true });
            removed++;
        } catch {
            inUse++;
        }
    }
    return { removed, inUse };
}

export function formatBytes(bytes: number): string {
    if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
    if (bytes >= 1024 ** 2) return `${Math.round(bytes / 1024 ** 2)} MB`;
    return `${Math.round(bytes / 1024)} KB`;
}
