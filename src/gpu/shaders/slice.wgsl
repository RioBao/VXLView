// Slice rendering shader
// Renders a 2D grayscale slice with zoom, pan, aspect-correct fitting, and crosshair overlay

struct Uniforms {
    windowMin: f32,
    windowMax: f32,
    sliceWidth: f32,
    sliceHeight: f32,
    canvasWidth: f32,
    canvasHeight: f32,
    zoom: f32,
    panX: f32,
    panY: f32,
    crosshairX: f32,     // in slice pixel coords
    crosshairY: f32,     // in slice pixel coords
    crosshairEnabled: f32, // > 0.5 = on
    rotationQuarter: f32,  // 0,1,2,3 = 0,90,180,270 clockwise
    maskEnabled: f32,      // > 0.5 = overlay on
    maskOpacity: f32,      // [0,1]
    maskColorR: f32,
    maskColorG: f32,
    maskColorB: f32,
    dataWidth: f32,        // size of sliceData; smaller than the slice for a low-res stand-in
    dataHeight: f32,
    dataFormat: f32,       // voxel type of sliceData: 0 = f32, 1 = u16, 2 = u8
    maskFormat: f32,       // label type of maskData: 1 = u16, 2 = u8
};

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// Both buffers hold the CPU-side typed array as it is, viewed as 32-bit words:
// the shader unpacks 8/16-bit elements instead of the CPU widening every slice.
@group(0) @binding(1) var<storage, read> sliceData: array<u32>;
@group(0) @binding(2) var<storage, read> maskData: array<u32>;
@group(0) @binding(3) var<storage, read> maskPalette: array<vec4f>;

/** Element `i` of a packed buffer: format 1 = 16-bit, 2 = 8-bit elements (little-endian). */
fn unpackWord(word: u32, i: u32, format: u32) -> u32 {
    if (format == 1u) { return (word >> ((i & 1u) * 16u)) & 0xFFFFu; }
    return (word >> ((i & 3u) * 8u)) & 0xFFu;
}

fn voxel(i: u32) -> f32 {
    let format = u32(u.dataFormat + 0.5);
    if (format == 0u) { return bitcast<f32>(sliceData[i]); }
    if (format == 1u) { return f32(unpackWord(sliceData[i >> 1u], i, 1u)); }
    return f32(unpackWord(sliceData[i >> 2u], i, 2u));
}

fn maskLabel(i: u32) -> u32 {
    if (u32(u.maskFormat + 0.5) == 1u) { return unpackWord(maskData[i >> 1u], i, 1u); }
    return unpackWord(maskData[i >> 2u], i, 2u);
}

fn rotateQuarter(v: vec2f, quarter: i32) -> vec2f {
    switch quarter {
        case 1: { return vec2f(-v.y, v.x); }
        case 2: { return vec2f(-v.x, -v.y); }
        case 3: { return vec2f(v.y, -v.x); }
        default: { return v; }
    }
}

// Fullscreen triangle: 3 vertices, no vertex buffer needed
@vertex
fn vs(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32(i32(vertexIndex & 1u)) * 4.0 - 1.0;
    let y = f32(i32(vertexIndex >> 1u)) * 4.0 - 1.0;
    out.position = vec4f(x, y, 0.0, 1.0);
    // UV: [0,1] range, flip Y so top-left is (0,0)
    out.uv = vec2f((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs(in: VertexOutput) -> @location(0) vec4f {
    let w = u.sliceWidth;
    let h = u.sliceHeight;

    // Canvas pixel position centered at origin
    let canvasPos = (in.uv - 0.5) * vec2f(u.canvasWidth, u.canvasHeight);

    // Fit scale: canvas pixels per slice pixel (aspect-correct contain)
    let fitScale = min(u.canvasWidth / w, u.canvasHeight / h);

    // Map canvas position to slice pixel coords with zoom/pan and 90deg rotation steps.
    let q = i32(u.rotationQuarter + 0.5);
    let invQ = (4 - q) % 4;
    let sampleCanvasPos = rotateQuarter(canvasPos, invQ);
    let slicePos = sampleCanvasPos / (fitScale * u.zoom) - vec2f(u.panX, u.panY) + vec2f(w, h) * 0.5;

    // Crosshair overlay (draw on top regardless of bounds)
    if (u.crosshairEnabled > 0.5) {
        let chSlice = vec2f(u.crosshairX, u.crosshairY);
        // Convert crosshair from slice to canvas space
        let chCanvasRaw = (chSlice - vec2f(w, h) * 0.5 + vec2f(u.panX, u.panY)) * fitScale * u.zoom;
        let chCanvas = rotateQuarter(chCanvasRaw, q);
        // Distance in canvas pixels
        let dist = abs(canvasPos - chCanvas);
        let radialDist = length(canvasPos - chCanvas);
        let ring = abs(radialDist - 4.0) < 0.85;
        if (dist.x < 0.75 || dist.y < 0.75 || ring) {
            return vec4f(1.0, 1.0, 0.0, 1.0); // yellow crosshair
        }
    }

    // Bounds check
    if (slicePos.x < 0.0 || slicePos.x >= w || slicePos.y < 0.0 || slicePos.y >= h) {
        return vec4f(0.039, 0.051, 0.075, 1.0); // match viewport background #0a0d13
    }

    // Slice pixel -> data texel. Identity when the data is full resolution; a
    // low-res stand-in is stretched here instead of being upscaled on the CPU.
    let dw = u.dataWidth;
    let dh = u.dataHeight;
    let dataPos = (slicePos + vec2f(0.5, 0.5)) * vec2f(dw / w, dh / h) - vec2f(0.5, 0.5);

    // Bilinear interpolation for smooth zoomed display
    let px = clamp(dataPos.x, 0.0, dw - 1.001);
    let py = clamp(dataPos.y, 0.0, dh - 1.001);

    let x0 = u32(floor(px));
    let y0 = u32(floor(py));
    let x1 = min(x0 + 1u, u32(dw) - 1u);
    let y1 = min(y0 + 1u, u32(dh) - 1u);

    let fx = px - floor(px);
    let fy = py - floor(py);

    let width = u32(dw);
    let v00 = voxel(y0 * width + x0);
    let v10 = voxel(y0 * width + x1);
    let v01 = voxel(y1 * width + x0);
    let v11 = voxel(y1 * width + x1);

    let v0 = mix(v00, v10, fx);
    let v1 = mix(v01, v11, fx);
    let value = mix(v0, v1, fy);

    // Window/level mapping
    let range = u.windowMax - u.windowMin;
    let normalized = clamp((value - u.windowMin) / max(range, 0.001), 0.0, 1.0);

    var color = vec3f(normalized, normalized, normalized);
    if (u.maskEnabled > 0.5) {
        // The mask is always full resolution: index it by slice pixel.
        let mx = u32(clamp(slicePos.x, 0.0, w - 1.0));
        let my = u32(clamp(slicePos.y, 0.0, h - 1.0));
        let m = maskLabel(my * u32(w) + mx);
        if (m > 0u) {
            var overlay = vec3f(u.maskColorR, u.maskColorG, u.maskColorB);
            var overlayAlpha = clamp(u.maskOpacity, 0.0, 1.0);
            let paletteLength = arrayLength(&maskPalette);
            if (m < paletteLength) {
                let paletteEntry = maskPalette[m];
                overlay = paletteEntry.xyz;
                overlayAlpha *= clamp(paletteEntry.w, 0.0, 1.0);
            }
            if (overlayAlpha > 0.0) {
                color = mix(color, overlay, overlayAlpha);
            }
        }
    }

    return vec4f(color, 1.0);
}
