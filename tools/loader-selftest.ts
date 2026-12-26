/**
 * Loader self-test: builds small DICOM, NIfTI, RAW metadata and VXL inputs in
 * memory and checks the voxel size and grey values they load with, and the
 * low-res copy made of large volumes.
 *
 *   npm run test:loaders
 */

import { volumeExtremes, type Extremes } from '../src/data/extremes.js';
import { setVoxelSize, voxelSpacing } from '../src/data/voxelSize.js';
import type { VolumeData } from '../src/data/VolumeData.js';
import { encodeVxlPrefix, parseVxl } from '../src/formats/vxl.js';
import { planVxl } from '../src/formats/vxlWriter.js';
import { loadDicom } from '../src/loaders/DicomLoader.js';
import { loadNifti } from '../src/loaders/NiftiLoader.js';
import { parseMetadataFile } from '../src/loaders/rawMetadata.js';

let failures = 0;

async function test(name: string, run: () => Promise<string | null> | string | null): Promise<void> {
    let problem: string | null;
    try {
        problem = await run();
    } catch (err) {
        problem = `threw: ${err instanceof Error ? err.message : err}`;
    }
    if (problem) failures++;
    console.log(`${problem ? 'FAIL' : 'ok  '} ${name}${problem ? ` (${problem})` : ''}`);
}

/** Compare a volume's spacing (null: unknown) and the first voxel of each slice. */
function compare(volume: VolumeData, spacing: number[] | null, firsts?: number[]): string | null {
    const near = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) < 1e-5);
    const unknown = volume.metadata.spacingUnknown === true;
    if (unknown !== (spacing === null)) return `spacingUnknown is ${unknown}`;
    if (!near(volume.spacing, spacing ?? [1, 1, 1])) return `spacing ${volume.spacing}`;
    const [nx, ny, nz] = volume.dimensions;
    const got = Array.from({ length: nz }, (_, z) => volume.data[z * nx * ny]);
    return firsts && !near(got, firsts) ? `first voxels ${got}` : null;
}

// ---- DICOM ----

const LONG_VRS = ['OB', 'OW', 'SQ', 'UC', 'UN', 'UR', 'UT'];

function element(group: number, id: number, vr: string, value: string | number | Buffer, undefinedLength = false): Buffer {
    let body = typeof value === 'number' ? Buffer.from([value & 255, value >> 8])
        : typeof value === 'string' ? Buffer.from(value, 'latin1') : value;
    if (body.length % 2) body = Buffer.concat([body, Buffer.from(vr === 'UI' || vr === 'OW' ? [0] : [32])]);
    const long = LONG_VRS.includes(vr);
    const head = Buffer.alloc(long ? 12 : 8);
    head.writeUInt16LE(group, 0);
    head.writeUInt16LE(id, 2);
    head.write(vr, 4, 'latin1');
    if (long) head.writeUInt32LE(undefinedLength ? 0xffffffff : body.length, 8);
    else head.writeUInt16LE(body.length, 6);
    return Buffer.concat([head, body, ...(undefinedLength ? [marker(0xe0dd, 0)] : [])]);
}

function marker(id: number, length: number): Buffer {
    const b = Buffer.alloc(8);
    b.writeUInt16LE(0xfffe, 0);
    b.writeUInt16LE(id, 2);
    b.writeUInt32LE(length, 4);
    return b;
}

function sequence(group: number, id: number, items: Buffer[][], undefinedLength = false): Buffer {
    const body = items.map((parts) => {
        const item = Buffer.concat(parts);
        return undefinedLength
            ? Buffer.concat([marker(0xe000, 0xffffffff), item, marker(0xe00d, 0)])
            : Buffer.concat([marker(0xe000, item.length), item]);
    });
    return element(group, id, 'SQ', Buffer.concat(body), undefinedLength);
}

const PIXEL_SPACING = element(0x28, 0x30, 'DS', '0.05\\0.04');
const position = (z: number): Buffer => element(0x20, 0x32, 'DS', `0\\0\\${z}`);
const orientation = element(0x20, 0x37, 'DS', '1\\0\\0\\0\\1\\0');
const rescale = (slope: number, intercept: number): Buffer[] =>
    [element(0x28, 0x1052, 'DS', String(intercept)), element(0x28, 0x1053, 'DS', String(slope))];

/** A square image; `parts` are extra elements, in tag order around the image ones. */
function dicom(size: number, pixels: Uint8Array | Uint16Array, before: Buffer[] = [], after: Buffer[] = [], frames = 1): File {
    return new File([Buffer.concat([
        Buffer.alloc(128), Buffer.from('DICM'),
        element(2, 0x10, 'UI', '1.2.840.10008.1.2.1'),
        ...before,
        element(0x28, 2, 'US', 1),
        element(0x28, 8, 'IS', String(frames)),
        element(0x28, 0x10, 'US', size),
        element(0x28, 0x11, 'US', size),
        element(0x28, 0x100, 'US', pixels.BYTES_PER_ELEMENT * 8),
        element(0x28, 0x103, 'US', 0),
        ...after,
        element(0x7fe0, 0x10, 'OW', Buffer.from(pixels.buffer, pixels.byteOffset, pixels.byteLength)),
    ])], 'a.dcm');
}

const load = (files: File[]): Promise<VolumeData> =>
    loadDicom({ files } as unknown as Parameters<typeof loadDicom>[0]);

/** Slices at z = 0, 0.1, 0.2; slice z holds the value 10 + z. */
const series = (extra: Buffer[] = [], after: Buffer[] = [PIXEL_SPACING], size = 4, type: typeof Uint8Array | typeof Uint16Array = Uint16Array): File[] =>
    [0, 1, 2].map(z => dicom(size, new type(size * size).fill(10 + z), [...extra, position(z / 10), orientation], after));

const frames = new Uint16Array(48).map((_, i) => 10 + Math.floor(i / 16));
const pixelMeasures = sequence(0x28, 0x9110, [[element(0x18, 0x50, 'DS', '0.1'), PIXEL_SPACING]]);

await test('DICOM series', async () => compare(await load(series()), [0.04, 0.05, 0.1], [10, 11, 12]));
await test('DICOM with a UC field', async () =>
    compare(await load(series([element(8, 0x119, 'UC', 'long code value')])), [0.04, 0.05, 0.1], [10, 11, 12]));
await test('DICOM with a UR field', async () =>
    compare(await load(series([element(8, 0x120, 'UR', 'http://a.example/x')])), [0.04, 0.05, 0.1], [10, 11, 12]));
await test('DICOM, 8 bit, odd number of pixels', async () =>
    compare(await load(series([], [PIXEL_SPACING], 5, Uint8Array)), [0.04, 0.05, 0.1], [10, 11, 12]));
await test('DICOM without pixel spacing', async () => compare(await load(series([], [])), null, [10, 11, 12]));
await test('DICOM, plain multi-frame', async () =>
    compare(await load([dicom(4, frames, [element(0x18, 0x88, 'DS', '0.2')], [PIXEL_SPACING], 3)]), [0.04, 0.05, 0.2], [10, 11, 12]));
await test('DICOM with too few pixels is refused', async () => {
    try {
        await load([dicom(4, new Uint16Array(8))]);
    } catch (err) {
        return String(err).includes('shorter than the image') ? null : String(err);
    }
    return 'loaded';
});
for (const undefinedLength of [false, true]) {
    const kind = undefinedLength ? 'undefined' : 'explicit';
    await test(`enhanced DICOM, shared values (${kind} lengths)`, async () => {
        const shared = sequence(0x5200, 0x9229, [[pixelMeasures, sequence(0x28, 0x9145, [rescale(2, -1000)], undefinedLength)]], undefinedLength);
        return compare(await load([dicom(4, frames, [], [shared], 3)]), [0.04, 0.05, 0.1], [-980, -978, -976]);
    });
    await test(`enhanced DICOM, per-frame values (${kind} lengths)`, async () => {
        // Stored back to front, each frame with its own rescale.
        const shared = sequence(0x5200, 0x9229, [[sequence(0x20, 0x9116, [[orientation]], undefinedLength), pixelMeasures]], undefinedLength);
        const perFrame = sequence(0x5200, 0x9230, [0.6, 0.3, 0].map((z, i) => [
            sequence(0x20, 0x9113, [[position(z)]], undefinedLength),
            sequence(0x28, 0x9145, [rescale(1, 100 * i)], undefinedLength),
        ]), undefinedLength);
        return compare(await load([dicom(4, frames, [], [shared, perFrame], 3)]), [0.04, 0.05, 0.3], [212, 111, 10]);
    });
}

// ---- NIfTI ----

function nifti(units: number, size: number): File {
    const b = Buffer.alloc(352 + 64 * 2);
    b.writeInt32LE(348, 0);
    [3, 4, 4, 4, 1].forEach((n, i) => b.writeInt16LE(n, 40 + i * 2));
    b.writeInt16LE(4, 70); // int16
    b.writeInt16LE(16, 72);
    [1, size, size, size].forEach((v, i) => b.writeFloatLE(v, 76 + i * 4));
    b.writeFloatLE(352, 108);
    b[123] = units;
    return new File([b], 'a.nii');
}

const NIFTI_SECONDS = 8; // the time unit shares the byte with the space unit
for (const [name, units, size, mm] of [['mm', 2, 0.05, 0.05], ['microns', 3 + NIFTI_SECONDS, 50, 0.05], ['metres', 1, 0.001, 1], ['no unit', 0, 0.05, 0.05]] as const) {
    await test(`NIfTI in ${name}`, async () => compare(await loadNifti(nifti(units, size)), [mm, mm, mm]));
}
await test('NIfTI without voxel size', async () => compare(await loadNifti(nifti(2, 0)), null));

// ---- RAW metadata ----

const VOLUMEINFO = '[Volume]\nSizeX=2\nSizeY=2\nSizeZ=2\nDatatype=uint8\n';
const DAT = 'Resolution: 2 2 2\nFormat: UCHAR\n';
const JSON_META = { dimensions: [2, 2, 2], dataType: 'uint8' };
for (const [name, text, known] of [
    ['m.json', JSON.stringify({ ...JSON_META, spacing: [0.1, 0.1, 0.1] }), true],
    ['m.json', JSON.stringify(JSON_META), false],
    ['m.volumeinfo', `${VOLUMEINFO}VoxelSizeX=0.1\nVoxelSizeY=0.1\nVoxelSizeZ=0.1\n`, true],
    ['m.volumeinfo', VOLUMEINFO, false],
    ['m.dat', `${DAT}SliceThickness: 0.1 0.1 0.1\n`, true],
    ['m.dat', DAT, false],
] as const) {
    await test(`${name} ${known ? 'with' : 'without'} voxel size`, async () => {
        const meta = await parseMetadataFile(new File([text], name));
        return meta.spacing[2] === (known ? 0.1 : 1) && !meta.spacingUnknown === known ? null : JSON.stringify(meta);
    });
}

// ---- VXL and entered sizes ----

await test('VXL keeps an unknown voxel size, and an entered one', () => {
    const reopen = (size: ReturnType<typeof voxelSpacing>): { spacing: number[]; spacingUnknown?: boolean } =>
        parseVxl(encodeVxlPrefix(planVxl({ dataType: 'uint8', ...size, valueMin: 0, valueMax: 1, axes: ['xy'] }, [[2, 2, 2]]).container));
    const metadata = { dimensions: [2, 2, 2] as [number, number, number], dataType: 'uint8' as const, ...voxelSpacing() };
    if (!reopen(metadata).spacingUnknown) return 'unknown was lost';
    setVoxelSize({ spacing: metadata.spacing, metadata }, 0.25);
    const entered = reopen(metadata);
    return !entered.spacingUnknown && entered.spacing.every(v => v === 0.25) ? null : JSON.stringify(entered);
});

// ---- Low-res copy ----

/** The fill worker, run in this thread. */
const worker = globalThis as unknown as { self: { onmessage?: (e: { data: unknown }) => void; postMessage(res: unknown): void } };
worker.self = { postMessage() {} };
await import('../src/data/fillWorker.js');

const TYPES = { uint8: Uint8Array, uint16: Uint16Array, float32: Float32Array };
for (const dataType of ['uint8', 'uint16', 'float32'] as const) {
    await test(`low-res copy of a ${dataType} volume`, async () => {
        const [nx, ny, nz] = [13, 10, 7]; // no multiples of 4
        const data = new TYPES[dataType](nx * ny * nz).map((_, i) => ((i * 7919) % 251) - (dataType === 'float32' ? 125 : 0));
        const dims = [4, 3, 2];
        const blocks = Array.from({ length: 4 * 3 * 2 }, (): number[] => []);
        data.forEach((v, i) => {
            const [x, y, z] = [i % nx, Math.floor(i / nx) % ny, Math.floor(i / (nx * ny))];
            blocks[(x >> 2) + (y >> 2) * dims[0] + (z >> 2) * dims[0] * dims[1]].push(v);
        });
        const result = await new Promise<{ lowRes: Float32Array; extremes: Extremes; min: number; max: number }>((resolve) => {
            worker.self.postMessage = res => resolve(res as never);
            worker.self.onmessage!({ data: { type: 'chunk', id: 1, buffer: data.slice().buffer, dataType, nx, ny, slices: nz } });
        });
        for (const extremes of [result.extremes, await volumeExtremes(data, [nx, ny, nz], 4)]) {
            if (blocks.some((b, i) => extremes.min[i] !== Math.min(...b) || extremes.max[i] !== Math.max(...b))) return 'wrong extremes';
        }
        if (blocks.some((b, i) => Math.abs(result.lowRes[i] - b.reduce((s, v) => s + v, 0) / b.length) > 1e-3)) return 'wrong averages';
        const all = blocks.flat();
        return result.min === Math.min(...all) && result.max === Math.max(...all) ? null : `range ${result.min}..${result.max}`;
    });
}

console.log(failures ? `${failures} FAILED` : 'ALL OK');
process.exit(failures ? 1 : 0);
