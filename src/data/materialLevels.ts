import type { VolumeData } from './VolumeData.js';

/** Grey values that tell material from its surroundings, for the Isosurface and Sum projection views. */
export interface MaterialLevels {
    /** Where the first surface is shown. */
    surface: number;
    /** What surrounds the material: air, or the plastic around solder balls. */
    background: number;
    /** Material along a typical dense ray: grey value above background, times length (the volume's largest side is 1). */
    density: number;
}

export function materialLevels(volume: VolumeData): MaterialLevels {
    const surface = surfaceThreshold(volume);
    const background = commonestBelow(volume, surface);
    return { surface, background, density: denseRay(volume, background, surface) };
}

/** What a voxel adds to a sum projection: its grey value above background, faded in up to `surface` to keep noise out. */
function weighted(value: number, background: number, surface: number): number {
    const above = Math.max(0, value - background);
    return above * Math.min(1, above / (surface - background)) ** 2;
}

/** The commonest grey value below `limit`. */
function commonestBelow({ data, min }: VolumeData, limit: number): number {
    const counts = new Uint32Array(256);
    const scale = counts.length / (limit - min);
    const step = Math.max(1, Math.floor(data.length / SAMPLES)) | 1;
    for (let i = 0; i < data.length; i += step) {
        if (data[i] < limit) counts[Math.floor((data[i] - min) * scale)]++;
    }
    return min + (counts.indexOf(Math.max(...counts)) + 0.5) / scale;
}

/** The 99th percentile of the sum projection along z. */
function denseRay({ data, dimensions: [nx, ny, nz], spacing }: VolumeData, background: number, surface: number): number {
    const step = Math.max(1, Math.round(Math.sqrt(data.length / SAMPLES)));
    const rays = new Float64Array(Math.ceil(nx / step) * Math.ceil(ny / step));
    for (let z = 0; z < nz; z++) {
        let ray = 0;
        for (let y = 0; y < ny; y += step) {
            for (let x = 0; x < nx; x += step) rays[ray++] += weighted(data[(z * ny + y) * nx + x], background, surface);
        }
    }
    const voxelLength = spacing[2] / Math.max(nx * spacing[0], ny * spacing[1], nz * spacing[2]);
    return rays.sort()[Math.floor(rays.length * 0.99)] * voxelLength || 1;
}

/** Voxels looked at; more would not move the result but would delay the view. */
const SAMPLES = 2_000_000;
/** Edges weaker than this share of the strongest are mostly noise. */
const EDGE_FLOOR = 0.25;

/**
 * Grey value for the first surface shown: the average grey value at material
 * edges, each voxel weighted by how strong its edge is (RATS, Kittler 1985).
 * Unlike a histogram split (Otsu) it does not depend on how much of the scan
 * each material fills, which matters for a few solder balls in much plastic.
 */
function surfaceThreshold({ data, dimensions: [nx, ny, nz], min, max }: VolumeData): number {
    const rowStep = Math.max(1, Math.floor(data.length / SAMPLES)) | 1; // odd, so it covers all rows of a slice in turn
    const visit = (use: (value: number, edge: number) => void): void => {
        for (let row = ny + 1; row < ny * (nz - 1); row += rowStep) {
            const y = row % ny;
            if (y === 0 || y === ny - 1) continue;
            for (let i = row * nx + 1; i < row * nx + nx - 1; i++) {
                use(data[i], Math.max(
                    Math.abs(data[i + 1] - data[i - 1]),
                    Math.abs(data[i + nx] - data[i - nx]),
                    Math.abs(data[i + nx * ny] - data[i - nx * ny]),
                ));
            }
        }
    };
    let strongest = 0;
    visit((_, edge) => { if (edge > strongest) strongest = edge; });
    let sum = 0;
    let weight = 0;
    visit((value, edge) => {
        if (edge < strongest * EDGE_FLOOR) return;
        sum += value * edge;
        weight += edge;
    });
    return weight > 0 ? sum / weight : (min + max) / 2;
}
