/**
 * Writes a synthetic CT scan of a chip package with known small features, to
 * check what stays visible in the 3D views: through-silicon vias (TSVs) of
 * 100 x 10 and 50 x 5 um, voids in solder bumps and cracks in the die.
 *
 *   node tools/bench/make-phantom.mjs <out.raw> [--size=640] [--noise=0] [--defects=no]
 *
 * One voxel is 2.5 um, so the thin vias are two voxels wide. --noise is the
 * standard deviation in grey values; 16 is a poor scan (the step from air to
 * plastic is 39). Next to the RAW file it writes <out>.json (metadata) and
 * <out>.features.json (kind, position and size of every feature, in voxels).
 */
import fs from 'node:fs';

const args = process.argv.slice(2);
const out = args.find(a => !a.startsWith('--'));
const flag = (name, fallback) => args.find(a => a.startsWith(`--${name}=`))?.slice(name.length + 3) ?? fallback;
if (!out) {
    console.error('Usage: make-phantom.mjs <out.raw> [--size=640] [--noise=0] [--defects=no]');
    process.exit(1);
}
const n = Number(flag('size', 640));
const noise = Number(flag('noise', 0));
const defects = flag('defects', 'yes') !== 'no';
const GREY = { air: 8, plastic: 47, silicon: 70, solder: 164, copper: 203 };

/** Repeatable random numbers (mulberry32), so every run writes the same file. */
let seed = 1;
const random = () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

const at = f => Math.round(f * n);
const box = (x0, x1, y0, y1, z0, z1, grey) => ({ x0: at(x0), x1: at(x1), y0: at(y0), y1: at(y1), z0: at(z0), z1: at(z1), grey });
const boxes = [
    box(0.08, 0.92, 0.08, 0.92, 0.25, 0.75, GREY.plastic),
    box(0.2, 0.8, 0.2, 0.8, 0.48, 0.62, GREY.silicon),
    // A copper pin in every variant, so that all have the same grey value range.
    box(0.1, 0.12, 0.1, 0.12, 0.3, 0.7, GREY.copper),
];
const die = boxes[1];

const features = [];
const spheres = []; // x, y, z, r, grey; later ones overwrite earlier ones
const vias = [];    // x, y, z0, z1, r

const bumpRadius = at(0.032);
const bumpZ = die.z0 - Math.round(bumpRadius * 0.8);
const voidRadii = [1, 2, 3, 5, 8];
for (let j = 0, k = 0; j < 6; j++) {
    for (let i = 0; i < 6; i++, k++) {
        const [x, y] = [at(0.25 + i * 0.1), at(0.25 + j * 0.1)];
        spheres.push([x, y, bumpZ, bumpRadius, GREY.solder]);
        if (!defects || k % 2) continue;
        const r = voidRadii[(k / 2) % voidRadii.length];
        const [dx, dy, dz] = [0, 0, 0].map(() => (random() - 0.5) * bumpRadius * 0.6);
        spheres.push([x + dx, y + dy, bumpZ + dz, r, GREY.air]);
        features.push({ kind: `void ${r * 2} voxels`, center: [x + dx, y + dy, bumpZ + dz], size: [r * 2, r * 2, r * 2] });
    }
}
for (const [kind, length, radius, y0] of [['TSV 100x10 um', 40, 2, 0.28], ['TSV 50x5 um', 20, 1, 0.52]]) {
    if (!defects) continue;
    for (let j = 0; j < 4; j++) {
        for (let i = 0; i < 10; i++) {
            const via = [at(0.25 + i * 0.055), at(y0 + j * 0.055), die.z1 - 4 - length, die.z1 - 4, radius];
            vias.push(via);
            features.push({ kind, center: [via[0], via[1], (via[2] + via[3]) / 2], size: [radius * 2, radius * 2, length] });
        }
    }
}
/** Tilted cracks through the die that reach its top: x = x0 + slope * (y - y0). */
const cracks = defects ? [1, 2, 3].map((width, i) => ({ width, x: at(0.3 + i * 0.18), y0: at(0.72), y1: at(0.79), slope: 0.3 })) : [];
for (const c of cracks) {
    features.push({ kind: `crack ${c.width} voxels`, center: [c.x + c.slope * (c.y1 - c.y0) / 2, (c.y0 + c.y1) / 2, (die.z0 + die.z1) / 2], size: [c.width, c.y1 - c.y0, die.z1 - die.z0] });
}

/** Share of a voxel inside a shape whose surface is `d` voxels further out. */
const cover = d => Math.max(0, Math.min(1, d + 0.5));

seed = 2; // the same noise with and without defects
const noiseTable = new Float32Array(1 << 20);
if (noise) for (let i = 0; i < noiseTable.length; i++) noiseTable[i] = Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random()) * noise;

const plane = new Float32Array(n * n);
const slice = new Uint8ClampedArray(n * n);
const fd = fs.openSync(out, 'w');
for (let z = 0; z < n; z++) {
    plane.fill(GREY.air);
    for (const b of boxes) {
        if (z < b.z0 || z >= b.z1) continue;
        for (let y = b.y0; y < b.y1; y++) plane.fill(b.grey, y * n + b.x0, y * n + b.x1);
    }
    const disc = (cx, cy, r, grey, dist) => {
        for (let y = Math.max(0, Math.floor(cy - r - 1)); y <= Math.min(n - 1, cy + r + 1); y++) {
            for (let x = Math.max(0, Math.floor(cx - r - 1)); x <= Math.min(n - 1, cx + r + 1); x++) {
                const c = cover(dist(x - cx, y - cy));
                if (c > 0) plane[y * n + x] += (grey - plane[y * n + x]) * c;
            }
        }
    };
    for (const [x, y, sz, r, grey] of spheres) {
        if (Math.abs(z - sz) <= r + 1) disc(x, y, r, grey, (dx, dy) => r - Math.hypot(dx, dy, z - sz));
    }
    for (const [x, y, z0, z1, r] of vias) if (z >= z0 && z < z1) disc(x, y, r, GREY.copper, (dx, dy) => r - Math.hypot(dx, dy));
    if (z >= die.z0 && z < die.z1) {
        for (const c of cracks) {
            for (let y = c.y0; y < c.y1; y++) {
                const x0 = Math.round(c.x + c.slope * (y - c.y0));
                plane.fill(GREY.air, y * n + x0, y * n + x0 + c.width);
            }
        }
    }
    for (let y = 0; y < n; y++) {
        const shift = noise ? Math.floor(random() * (noiseTable.length - n)) : 0;
        for (let x = 0, i = y * n; x < n; x++, i++) {
            slice[i] = plane[i] + (noise ? noiseTable[shift + x] : 0);
        }
    }
    fs.writeSync(fd, slice);
}
fs.closeSync(fd);
const stem = out.replace(/\.raw$/i, '');
fs.writeFileSync(`${stem}.json`, JSON.stringify({ dimensions: [n, n, n], dataType: 'uint8', spacing: [0.0025, 0.0025, 0.0025] }));
fs.writeFileSync(`${stem}.features.json`, JSON.stringify(features, null, 1));
console.log(`${out}: ${n}^3 uint8, ${features.length} features`);
