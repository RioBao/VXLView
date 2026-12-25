import type { VolumeMetadata } from '../types.js';

/** True when RAW bytes must be swapped to match the platform's little-endian typed arrays. */
export function needsByteSwap(metadata: Pick<VolumeMetadata, 'byteOrder' | 'dataType'>): boolean {
    return metadata.byteOrder === 'big-endian' && metadata.dataType !== 'uint8';
}

/**
 * Reverse the byte order of every element in `buf`, in place.
 * Only the whole elements are swapped; a trailing partial element is left alone.
 */
export function swapBytesInPlace(buf: ArrayBuffer, bytesPerElement: number): void {
    if (bytesPerElement === 2) {
        const u16 = new Uint16Array(buf, 0, buf.byteLength >>> 1);
        for (let i = 0; i < u16.length; i++) {
            const v = u16[i];
            u16[i] = ((v & 0xff) << 8) | (v >>> 8);
        }
    } else if (bytesPerElement === 4) {
        const u32 = new Uint32Array(buf, 0, buf.byteLength >>> 2);
        for (let i = 0; i < u32.length; i++) {
            const v = u32[i];
            u32[i] = ((v & 0xff) << 24) | ((v & 0xff00) << 8) | ((v >>> 8) & 0xff00) | (v >>> 24);
        }
    }
}
