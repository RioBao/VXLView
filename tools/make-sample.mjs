/**
 * Writes a small synthetic CT scan (a machined part with holes, pores and a
 * dense insert) to testdata/sample/, so the viewer can be tried without real data.
 *
 *   npm run sample
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const outDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'testdata', 'sample');
const [nx, ny, nz] = [192, 192, 160];

let seed = 1;
/** Deterministic noise in [0, 1), so every run writes the same file. */
const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
};

const pores = Array.from({ length: 40 }, () => {
    const angle = random() * 2 * Math.PI;
    const radius = 34 + random() * 40;
    return { x: nx / 2 + radius * Math.cos(angle), y: ny / 2 + radius * Math.sin(angle), z: 25 + random() * 110, r: 1.5 + random() * 3.5 };
});

const data = new Uint16Array(nx * ny * nz);
for (let z = 0, i = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++, i++) {
            const dx = x - nx / 2;
            const dy = y - ny / 2;
            const r = Math.hypot(dx, dy);
            let value = 2000; // air
            if (z >= 15 && z < 145 && r < 80 && r > 24) value = 26000; // body with a centre bore
            for (let k = 0; k < 6; k++) { // bolt holes
                const a = (k * Math.PI) / 3;
                if (Math.hypot(dx - 55 * Math.cos(a), dy - 55 * Math.sin(a)) < 8) value = 2000;
            }
            if (z >= 60 && z < 100 && r > 26 && r < 32) value = 48000; // dense ring
            data[i] = value + random() * 1500;
        }
    }
}
for (const p of pores) {
    const reach = Math.ceil(p.r);
    for (let z = Math.floor(p.z) - reach; z <= p.z + reach; z++) {
        for (let y = Math.floor(p.y) - reach; y <= p.y + reach; y++) {
            for (let x = Math.floor(p.x) - reach; x <= p.x + reach; x++) {
                if (Math.hypot(x - p.x, y - p.y, z - p.z) < p.r) data[x + y * nx + z * nx * ny] = 2000 + random() * 1500;
            }
        }
    }
}

fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, 'sample.raw'), data);
fs.writeFileSync(path.join(outDir, 'sample.json'), JSON.stringify({ dimensions: [nx, ny, nz], dataType: 'uint16', spacing: [0.1, 0.1, 0.1] }));
console.log(`Wrote sample.raw and sample.json to ${outDir}. Open both files together in the viewer.`);
