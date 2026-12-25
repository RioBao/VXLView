const VERTEX_SHADER = `#version 300 es
void main() {
    // Fullscreen triangle: 3 vertices, no vertex buffer needed
    gl_Position = vec4(float(gl_VertexID & 1) * 4.0 - 1.0, float(gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0);
}`;

/**
 * A canvas drawn by one fullscreen WebGL 2 fragment shader. Holds the little
 * plumbing the two WebGL renderers share.
 */
export class WebGLView {
    readonly gl: WebGL2RenderingContext;
    private readonly program: WebGLProgram;
    private readonly locations = new Map<string, WebGLUniformLocation | null>();

    /** `samplers` are the shader's texture uniforms, in texture unit order. */
    constructor(
        canvas: HTMLCanvasElement,
        fragmentShader: string,
        samplers: string[],
        onLost: (message: string) => void,
    ) {
        const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false });
        if (!gl) throw new Error('WebGL 2 is not available.');
        this.gl = gl;
        canvas.addEventListener('webglcontextlost', () => onLost('WebGL context lost'));

        const program = gl.createProgram();
        const shaders = ([[gl.VERTEX_SHADER, VERTEX_SHADER], [gl.FRAGMENT_SHADER, fragmentShader]] as const)
            .map(([type, source]) => {
                const shader = gl.createShader(type)!;
                gl.shaderSource(shader, source);
                gl.compileShader(shader);
                gl.attachShader(program, shader);
                return shader;
            });
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
            const log = shaders.map(shader => gl.getShaderInfoLog(shader)).join('\n');
            throw new Error(`WebGL shader failed: ${log}\n${gl.getProgramInfoLog(program)}`);
        }
        this.program = program;

        gl.useProgram(program);
        samplers.forEach((name, unit) => gl.uniform1i(this.uniform(name), unit));
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.clearColor(0.039, 0.051, 0.075, 1); // viewport background #0a0d13
    }

    get isLost(): boolean {
        return this.gl.isContextLost();
    }

    uniform(name: string): WebGLUniformLocation | null {
        let location = this.locations.get(name);
        if (location === undefined) {
            location = this.gl.getUniformLocation(this.program, name);
            this.locations.set(name, location);
        }
        return location;
    }

    /** Create a texture and leave it bound to `unit`, where the shader reads it. */
    createTexture(unit: number, target: GLenum, filter: GLenum = this.gl.NEAREST): WebGLTexture {
        const { gl } = this;
        const texture = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(target, texture);
        gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, filter);
        gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, filter);
        for (const wrap of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) {
            gl.texParameteri(target, wrap, gl.CLAMP_TO_EDGE);
        }
        return texture;
    }

    /** Draw with the current uniforms and textures. */
    draw(): void {
        const { gl } = this;
        gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    clear(): void {
        this.gl.clear(this.gl.COLOR_BUFFER_BIT);
    }
}
