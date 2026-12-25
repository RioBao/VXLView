import type { MIPRenderer } from './MIPRenderer.js';
import type { SliceRenderer } from './SliceRenderer.js';
import { WebGPUContext } from './WebGPUContext.js';
import { WebGPUMIPRenderer } from './WebGPUMIPRenderer.js';
import { WebGPUSliceRenderer } from './WebGPUSliceRenderer.js';

/** Creates the renderers for whichever graphics API the browser offers. */
export interface Graphics {
    readonly maxTextureDimension3D: number;
    createSliceRenderer(canvas: HTMLCanvasElement): SliceRenderer;
    createMIPRenderer(canvas: HTMLCanvasElement): MIPRenderer;
}

/**
 * Use WebGPU, or WebGL 2 where WebGPU is missing or fails to start. Throws the
 * WebGPU error if neither works. `onLost` is called if the GPU stops responding.
 */
export async function createGraphics(onLost: (message: string) => void): Promise<Graphics> {
    try {
        const gpu = await WebGPUContext.create();
        gpu.onLost = onLost;
        return {
            maxTextureDimension3D: gpu.device.limits.maxTextureDimension3D,
            createSliceRenderer: canvas => new WebGPUSliceRenderer(gpu, canvas),
            createMIPRenderer: canvas => new WebGPUMIPRenderer(gpu, canvas),
        };
    } catch (err) {
        const gl = document.createElement('canvas').getContext('webgl2');
        if (!gl) throw err;
        console.warn('WebGPU is not available, using WebGL instead:', err);
        const [{ WebGLSliceRenderer }, { WebGLMIPRenderer }] = await Promise.all([
            import('./WebGLSliceRenderer.js'),
            import('./WebGLMIPRenderer.js'),
        ]);
        const maxTextureDimension3D = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE) as number;
        gl.getExtension('WEBGL_lose_context')?.loseContext(); // only needed for the check
        return {
            maxTextureDimension3D,
            createSliceRenderer: canvas => new WebGLSliceRenderer(canvas, onLost),
            createMIPRenderer: canvas => new WebGLMIPRenderer(canvas, onLost),
        };
    }
}
