import type { ViewAxis } from '../../types.js';
import { localOtsuThreshold, stampBrush2p5D } from '../MaskTools.js';
import type { SegmentationOp, SegmentationOpContext, SegmentationOpResult } from '../OpsQueue.js';

interface VoxelDelta {
    x: number;
    y: number;
    z: number;
    before: number;
    after: number;
}

/** Numeric key for (x,y,z) — unique for volumes up to 65536 per axis. */
function voxelKey(x: number, y: number, z: number): number {
    return (z * 65536 + y) * 65536 + x;
}

export interface PaintStrokeOpParams {
    axis: ViewAxis;
    sliceIndex: number;
    sliceX: number;
    sliceY: number;
    radius: number;
    classId: number;
    sliceRadius?: number;
    /** When set, the eraser only affects voxels currently holding this class ID. */
    eraseFromClassId?: number;
    mergeKey?: string;
    onVoxelChanged?: (x: number, y: number, z: number, previousClassId: number, nextClassId: number) => void;
    /**
     * Local Otsu brush: split the image values under the stamp at their Otsu
     * threshold and only touch the lower (darker) or upper (brighter) class.
     */
    otsu?: {
        range: 'lower' | 'upper';
        getValue: (x: number, y: number, z: number) => number | null;
    };
}

class PaintStrokeOp implements SegmentationOp {
    readonly type = 'paint-stroke';
    readonly mergeKey?: string;
    private committed = false;
    private deltas: VoxelDelta[] = [];
    private deltaIndex = new Map<number, number>();
    private onVoxelChanged?: PaintStrokeOpParams['onVoxelChanged'];

    private readonly axis: ViewAxis;
    private readonly sliceIndex: number;
    private readonly sliceX: number;
    private readonly sliceY: number;
    private readonly radius: number;
    private readonly classId: number;
    private readonly sliceRadius: number;
    private readonly eraseFromClassId: number | undefined;
    private readonly otsu: PaintStrokeOpParams['otsu'];

    constructor(params: PaintStrokeOpParams) {
        this.axis = params.axis;
        this.sliceIndex = params.sliceIndex;
        this.sliceX = params.sliceX;
        this.sliceY = params.sliceY;
        this.radius = params.radius;
        this.classId = params.classId;
        this.sliceRadius = Math.max(0, Math.floor(params.sliceRadius ?? 0));
        this.eraseFromClassId = params.eraseFromClassId;
        this.otsu = params.otsu;
        this.mergeKey = params.mergeKey;
        this.onVoxelChanged = params.onVoxelChanged;
    }

    apply(ctx: SegmentationOpContext): SegmentationOpResult {
        if (!this.committed) {
            this.committed = true;
            const include = this.otsuFilter(ctx.mask.dimensions);
            if (include === null) return { changedVoxels: 0 };
            stampBrush2p5D(
                ctx.mask,
                this.axis,
                this.sliceIndex,
                this.sliceX,
                this.sliceY,
                this.radius,
                this.classId,
                this.sliceRadius,
                this.eraseFromClassId,
                (x, y, z, previousClassId, nextClassId) => {
                    const key = voxelKey(x, y, z);
                    const existing = this.deltaIndex.get(key);
                    if (existing == null) {
                        this.deltaIndex.set(key, this.deltas.length);
                        this.deltas.push({ x, y, z, before: previousClassId, after: nextClassId });
                    } else {
                        this.deltas[existing].after = nextClassId;
                    }
                    this.onVoxelChanged?.(x, y, z, previousClassId, nextClassId);
                },
                include,
            );
            return { changedVoxels: this.deltas.length };
        }

        let changed = 0;
        for (const delta of this.deltas) {
            const previous = ctx.mask.getVoxel(delta.x, delta.y, delta.z);
            if (previous === delta.after) continue;
            if (ctx.mask.setVoxel(delta.x, delta.y, delta.z, delta.after)) {
                changed++;
                this.onVoxelChanged?.(delta.x, delta.y, delta.z, previous, delta.after);
            }
        }
        return { changedVoxels: changed };
    }

    /** Undefined: stamp everything. Null: Otsu found nothing to split, stamp nothing. */
    private otsuFilter(dimensions: [number, number, number]): ((x: number, y: number, z: number) => boolean) | null | undefined {
        const otsu = this.otsu;
        if (!otsu) return undefined;
        const threshold = localOtsuThreshold(
            dimensions, this.axis, this.sliceIndex, this.sliceX, this.sliceY,
            this.radius, this.sliceRadius, otsu.getValue,
        );
        if (threshold === null) return null;
        const upper = otsu.range === 'upper';
        return (x, y, z) => {
            const v = otsu.getValue(x, y, z);
            return v != null && (upper ? v >= threshold : v < threshold);
        };
    }

    undo(ctx: SegmentationOpContext): SegmentationOpResult {
        let changed = 0;
        for (let i = this.deltas.length - 1; i >= 0; i--) {
            const delta = this.deltas[i];
            const previous = ctx.mask.getVoxel(delta.x, delta.y, delta.z);
            if (previous === delta.before) continue;
            if (ctx.mask.setVoxel(delta.x, delta.y, delta.z, delta.before)) {
                changed++;
                this.onVoxelChanged?.(delta.x, delta.y, delta.z, previous, delta.before);
            }
        }
        return { changedVoxels: changed };
    }

    merge(next: SegmentationOp): void {
        if (!(next instanceof PaintStrokeOp)) return;
        for (const delta of next.deltas) {
            const key = voxelKey(delta.x, delta.y, delta.z);
            const existing = this.deltaIndex.get(key);
            if (existing == null) {
                this.deltaIndex.set(key, this.deltas.length);
                this.deltas.push({ ...delta });
            } else {
                this.deltas[existing].after = delta.after;
            }
        }
    }
}

export function createPaintStrokeOp(params: PaintStrokeOpParams): SegmentationOp {
    return new PaintStrokeOp(params);
}
