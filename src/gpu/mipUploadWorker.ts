/**
 * MIP upload prep worker — runs fp16 conversion + brick min/max scan off the
 * main thread so large 3D uploads don't block the UI.
 *
 * Protocol (one-shot per worker instance):
 *   in  → { type: 'prep', rawData: ArrayBuffer, dataType, dims: [nx, ny, nz] }
 *         rawData is a copy of the volume's native voxel buffer (transferred).
 *   out → { type: 'done', f16: ArrayBuffer, brickF16: ArrayBuffer,
 *           brickGrid: [bgx, bgy, bgz] }   // both buffers transferred
 *   out → { type: 'error', message: string }
 */

import type { VoxelDataType, VoxelTypedArray } from '../types.js';
import { prepMipUpload } from './mipUploadPrep.js';

interface PrepRequest {
    type: 'prep';
    rawData: ArrayBuffer;
    dataType: VoxelDataType;
    dims: [number, number, number];
}

function viewAs(buffer: ArrayBuffer, dataType: VoxelDataType): VoxelTypedArray {
    switch (dataType) {
        case 'uint8': return new Uint8Array(buffer);
        case 'uint16': return new Uint16Array(buffer);
        case 'float32': return new Float32Array(buffer);
    }
}

self.onmessage = (e: MessageEvent<PrepRequest>) => {
    if (e.data.type !== 'prep') return;
    try {
        const voxels = viewAs(e.data.rawData, e.data.dataType);
        const result = prepMipUpload(voxels, e.data.dims);
        const f16Buf = result.f16.buffer as ArrayBuffer;
        const brickBuf = result.brickF16.buffer as ArrayBuffer;
        (self as unknown as Worker).postMessage(
            { type: 'done', f16: f16Buf, brickF16: brickBuf, brickGrid: result.brickGrid },
            [f16Buf, brickBuf],
        );
    } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        (self as unknown as Worker).postMessage({ type: 'error', message });
    }
};
