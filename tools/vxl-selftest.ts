/**
 * Self-test for the VXL writer and format helpers: packs small volumes with
 * tiny memory budgets (forcing several bands and read runs) and checks every
 * voxel of every stack of every level against the format definition.
 *
 *   npm run test:vxl
 */
import { parseVxl, sliceByteRange, sliceShape, bytesPerVoxel, vxlDtypeToVoxelDataType } from '../src/formats/vxl.js';
import { writeVxl, memoryLevel, buildPyramid, downsampleLevel, planVxl, pyramidDims } from '../src/formats/vxlWriter.js';

let failures = 0;
const check = (ok: boolean, msg: string) => { if (!ok) { failures++; console.log('FAIL', msg); } };

for (const [dataType, Ctor, dims, axes] of [
    ['uint16', Uint16Array, [37, 29, 23], ['xy', 'xz', 'yz']],
    ['float32', Float32Array, [150, 131, 140], ['xy', 'xz', 'yz']],
    ['uint8', Uint8Array, [16, 9, 5], ['xy']],
] as const) {
    const [nx, ny, nz] = dims;
    const data = new Ctor(nx * ny * nz);
    for (let i = 0; i < data.length; i++) data[i] = dataType === 'float32' ? Math.sin(i) * 3 : (i * 7919) % 251;
    const full = memoryLevel(data, [nx, ny, nz]);
    const lower = buildPyramid(await downsampleLevel(full, 2), dataType);
    const levels = [...lower, full];
    const chunks: Uint8Array[] = [];
    // tiny budgets force several bands and several read runs
    for await (const c of writeVxl({ dataType, spacing: [0.1, 0.2, 0.3], valueMin: -1, valueMax: 9, axes: [...axes], levels, bandBytes: nx * nz * 3 * bytesPerVoxel(dataType), readRunBytes: nx * ny * 2 * bytesPerVoxel(dataType) })) chunks.push(c);
    const total = chunks.reduce((s, c) => s + c.byteLength, 0);
    const file = new Uint8Array(total); let pos = 0; for (const c of chunks) { file.set(c, pos); pos += c.byteLength; }
    const plan = planVxl({ dataType, spacing: [1, 1, 1], valueMin: 0, valueMax: 0, axes: [...axes] }, levels.map(l => l.dims));
    check(plan.totalBytes === total, `${dataType} size ${plan.totalBytes} vs ${total}`);
    const c = parseVxl(file.buffer);
    check(vxlDtypeToVoxelDataType(c.dtype) === dataType && c.dims.join() === dims.join() && c.levels.length === levels.length, `${dataType} header`);
    check(Math.abs(c.spacing[1] - 0.2) < 1e-6 && c.valueMin === -1 && c.valueMax === 9, `${dataType} spacing/range`);
    check(JSON.stringify(pyramidDims([nx, ny, nz], 2)) === JSON.stringify(lower.map(l => l.dims)), `${dataType} pyramidDims`);
    const bpv = bytesPerVoxel(dataType);
    // every voxel of every stack of every level
    for (let li = 0; li < levels.length; li++) {
        const [lx, ly, lz] = levels[li].dims;
        const src = await levels[li].readSlices(0, lz);
        for (const axis of ['xy', 'xz', 'yz'] as const) {
            const { width, height, count } = sliceShape(axis, [lx, ly, lz]);
            const r0 = sliceByteRange(c.levels[li], axis, 0, bpv);
            check((r0 !== null) === (axes as readonly string[]).includes(axis), `${dataType} L${li} ${axis} presence`);
            if (!r0) continue;
            let bad = 0;
            for (let i = 0; i < count; i++) {
                const r = sliceByteRange(c.levels[li], axis, i, bpv)!;
                const slice = new Ctor(file.buffer.slice(r.offset, r.offset + r.length));
                for (let v = 0; v < height; v++) for (let u = 0; u < width; u++) {
                    const [x, y, z] = axis === 'xy' ? [u, v, i] : axis === 'xz' ? [u, i, v] : [i, u, v];
                    if (slice[u + v * width] !== src[x + y * lx + z * lx * ly]) bad++;
                }
            }
            check(bad === 0, `${dataType} L${li} ${axis}: ${bad} wrong voxels`);
        }
    }
    console.log(dataType, dims.join('x'), 'levels', levels.map(l => l.dims.join('x')).join(' '), 'bytes', total);
}
console.log(failures === 0 ? 'ALL OK' : `${failures} FAILURES`);
process.exit(failures === 0 ? 0 : 1);
