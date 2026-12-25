import * as UTIF from 'utif2';
import type { IFD } from 'utif2';
import { VolumeData } from '../data/VolumeData.js';
import type { VoxelTypedArray } from '../types.js';
import { swapBytesInPlace } from '../data/byteOrder.js';
import { voxelSpacing } from '../data/voxelSize.js';

/** Read a numeric tag value from an IFD, returning a fallback if absent */
function tagVal(ifd: IFD, key: string, fallback: number): number {
    const v = ifd[key];
    if (v == null) return fallback;
    if (typeof v === 'number') return v;
    if (Array.isArray(v)) return Number(v[0]) || fallback;
    return fallback;
}

/**
 * How a grayscale page's samples are stored. Anything other than unsigned
 * 8/16-bit is widened to float32, since the viewer has no signed or 32-bit
 * integer voxel types.
 */
type GrayFormat = 'uint8' | 'uint16' | 'int16' | 'uint32' | 'int32' | 'float32';

/** TIFF SampleFormat (tag 339): 1 = unsigned int, 2 = signed int, 3 = IEEE float. */
const SAMPLE_FORMAT_INT = 2;
const SAMPLE_FORMAT_FLOAT = 3;

/** Classify a decoded page, or return null for colour / unsupported layouts. */
function grayFormatOf(ifd: IFD): GrayFormat | null {
    const bps = tagVal(ifd, 't258', 8);
    const spp = tagVal(ifd, 't277', 1);
    const photo = tagVal(ifd, 't262', 1);
    const sampleFormat = tagVal(ifd, 't339', 1);
    if (spp !== 1 || (photo !== 0 && photo !== 1)) return null;

    if (bps === 16) return sampleFormat === SAMPLE_FORMAT_INT ? 'int16' : 'uint16';
    if (bps === 32) {
        if (sampleFormat === SAMPLE_FORMAT_FLOAT) return 'float32';
        return sampleFormat === SAMPLE_FORMAT_INT ? 'int32' : 'uint32';
    }
    // 8-bit and lower bit depths go through UTIF's RGBA conversion.
    return 'uint8';
}

function volumeDataType(format: GrayFormat): 'uint8' | 'uint16' | 'float32' {
    if (format === 'uint8' || format === 'uint16') return format;
    return 'float32';
}

function allocateVolume(format: GrayFormat, length: number): VoxelTypedArray {
    switch (volumeDataType(format)) {
        case 'uint8': return new Uint8Array(length);
        case 'uint16': return new Uint16Array(length);
        default: return new Float32Array(length);
    }
}

/**
 * Write one decoded grayscale page into `dst` at `offset`.
 * UTIF already converts 16-bit big-endian samples to little-endian, but leaves
 * 32-bit samples in file order, so those are swapped here.
 */
function copyGrayPage(ifd: IFD, format: GrayFormat, dst: VoxelTypedArray, offset: number): void {
    const count = ifd.width * ifd.height;

    if (format === 'uint8') {
        const rgba = UTIF.toRGBA8(ifd);
        for (let i = 0, j = offset; i < rgba.length; i += 4, j++) dst[j] = rgba[i];
        return;
    }

    const bpe = format === 'uint16' || format === 'int16' ? 2 : 4;
    // Copy to an aligned buffer: UTIF's output is not guaranteed to be aligned.
    const bytes = ifd.data.slice(0, count * bpe);
    const buf = bytes.buffer as ArrayBuffer;
    const isLE = (ifd as unknown as { isLE?: boolean }).isLE !== false;
    if (bpe === 4 && !isLE) swapBytesInPlace(buf, 4);

    switch (format) {
        case 'uint16': dst.set(new Uint16Array(buf, 0, count), offset); break;
        case 'int16': dst.set(new Int16Array(buf, 0, count), offset); break;
        case 'uint32': dst.set(new Uint32Array(buf, 0, count), offset); break;
        case 'int32': dst.set(new Int32Array(buf, 0, count), offset); break;
        case 'float32': dst.set(new Float32Array(buf, 0, count), offset); break;
    }
}

/** Load a TIFF file into a VolumeData */
export async function loadTiff(file: File): Promise<VolumeData> {
    const buffer = await file.arrayBuffer();
    const ifds = UTIF.decode(buffer);

    if (ifds.length === 0) throw new Error('No images found in TIFF file');

    // Multi-page TIFF → stack as 3D volume
    if (ifds.length > 1) {
        return loadMultiPageTiff(buffer, ifds);
    }

    // Single page
    return loadSinglePage(buffer, ifds[0]);
}

/**
 * Load a folder-style TIFF stack: one file per z-slice, already sorted by name.
 * Only the first page of each file is used. Files are decoded one at a time so
 * peak memory stays near the size of the output volume.
 */
export async function loadTiffStack(
    files: File[],
    onProgress?: (stage: string, pct?: number) => void,
): Promise<VolumeData> {
    if (files.length === 0) throw new Error('No TIFF files provided');

    let width = 0;
    let height = 0;
    let format: GrayFormat = 'uint8';
    let volume: VoxelTypedArray | null = null;

    for (let z = 0; z < files.length; z++) {
        const buffer = await files[z].arrayBuffer();
        const ifds = UTIF.decode(buffer);
        if (ifds.length === 0) throw new Error(`"${files[z].name}" contains no images`);
        const ifd = ifds[0];
        UTIF.decodeImage(buffer, ifd);
        const pageFormat = grayFormatOf(ifd) ?? 'uint8';

        if (!volume) {
            width = ifd.width;
            height = ifd.height;
            format = pageFormat;
            volume = allocateVolume(format, width * height * files.length);
        } else if (ifd.width !== width || ifd.height !== height) {
            throw new Error(
                `"${files[z].name}" is ${ifd.width}×${ifd.height}, expected ${width}×${height} like "${files[0].name}"`,
            );
        } else if (pageFormat !== format) {
            throw new Error(`"${files[z].name}" has sample format ${pageFormat}, expected ${format}`);
        }

        copyGrayPage(ifd, format, volume, z * width * height);
        onProgress?.('Loading TIFF stack...', Math.round(((z + 1) / files.length) * 100));
        // Yield so progress paints on long stacks.
        if (z % 8 === 7) await new Promise(r => setTimeout(r, 0));
    }

    return new VolumeData(volume!, {
        dimensions: [width, height, files.length],
        dataType: volumeDataType(format),
        ...voxelSpacing(),
    });
}

/** Stack multiple TIFF pages as z-slices in a 3D volume */
function loadMultiPageTiff(buffer: ArrayBuffer, ifds: IFD[]): VolumeData {
    // Decode first page to determine format
    UTIF.decodeImage(buffer, ifds[0]);
    const width = ifds[0].width;
    const height = ifds[0].height;
    // Colour stacks fall back to the red channel, as before.
    const format = grayFormatOf(ifds[0]) ?? 'uint8';
    const numSlices = ifds.length;
    const sliceSize = width * height;
    const volume = allocateVolume(format, sliceSize * numSlices);

    for (let z = 0; z < numSlices; z++) {
        if (z > 0) UTIF.decodeImage(buffer, ifds[z]);
        if (ifds[z].width !== width || ifds[z].height !== height) {
            throw new Error(`TIFF page ${z} has different dimensions`);
        }
        const pageFormat = grayFormatOf(ifds[z]) ?? 'uint8';
        if (pageFormat !== format) {
            throw new Error(`TIFF page ${z} has a different sample format (${pageFormat}, expected ${format})`);
        }
        copyGrayPage(ifds[z], format, volume, z * sliceSize);
    }

    return new VolumeData(volume, {
        dimensions: [width, height, numSlices],
        dataType: volumeDataType(format),
        ...voxelSpacing(),
    });
}

/** Load a single TIFF page */
function loadSinglePage(buffer: ArrayBuffer, ifd: IFD): VolumeData {
    UTIF.decodeImage(buffer, ifd);

    const width = ifd.width;
    const height = ifd.height;
    const format = grayFormatOf(ifd);

    if (format) {
        const data = allocateVolume(format, width * height);
        copyGrayPage(ifd, format, data, 0);
        return new VolumeData(data, {
            dimensions: [width, height, 1],
            dataType: volumeDataType(format),
            ...voxelSpacing(),
        });
    }

    // RGB: store as 3 z-slices
    const rgba = UTIF.toRGBA8(ifd);
    const sliceSize = width * height;
    const data = new Uint8Array(sliceSize * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j++) {
        data[j] = rgba[i];
        data[j + sliceSize] = rgba[i + 1];
        data[j + sliceSize * 2] = rgba[i + 2];
    }
    return new VolumeData(data, {
        dimensions: [width, height, 3],
        dataType: 'uint8',
        ...voxelSpacing(),
        isRGB: true,
    });
}
