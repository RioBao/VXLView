import type { VolumeData } from './VolumeData.js';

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
export function surfaceThreshold({ data, dimensions: [nx, ny, nz], min, max }: VolumeData): number {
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
