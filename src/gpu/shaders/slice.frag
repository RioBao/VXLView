#version 300 es
// WebGL version of slice.wgsl: keep the two in step.
precision highp float;
precision highp int;
precision highp usampler2D;

uniform vec2 window;          // min, max
uniform vec2 sliceSize;
uniform vec2 dataSize;        // size of sliceData; smaller than the slice for a low-res stand-in
uniform bool dataIsFloat;     // sliceData holds the bits of 32-bit floats
uniform vec2 canvasSize;
uniform float zoom;
uniform vec2 pan;
uniform int rotationQuarter;  // 0,1,2,3 = 0,90,180,270 clockwise
uniform vec2 crosshair;       // in slice pixel coords
uniform bool crosshairEnabled;
uniform bool maskEnabled;
uniform float maskOpacity;
uniform vec3 maskColor;
uniform usampler2D sliceData;
uniform usampler2D maskData;
uniform sampler2D maskPalette;

out vec4 fragColor;

vec2 rotateQuarter(vec2 v, int quarter) {
    if (quarter == 1) return vec2(-v.y, v.x);
    if (quarter == 2) return -v;
    if (quarter == 3) return vec2(v.y, -v.x);
    return v;
}

float voxel(ivec2 p) {
    uint value = texelFetch(sliceData, p, 0).r;
    return dataIsFloat ? uintBitsToFloat(value) : float(value);
}

void main() {
    // Canvas pixel position centered at origin, y down
    vec2 canvasPos = vec2(gl_FragCoord.x, canvasSize.y - gl_FragCoord.y) - canvasSize * 0.5;
    vec2 fit = canvasSize / sliceSize;
    float scale = min(fit.x, fit.y) * zoom;

    if (crosshairEnabled) {
        vec2 center = rotateQuarter((crosshair - sliceSize * 0.5 + pan) * scale, rotationQuarter);
        vec2 dist = abs(canvasPos - center);
        if (dist.x < 0.75 || dist.y < 0.75 || abs(length(dist) - 4.0) < 0.85) {
            fragColor = vec4(1.0, 1.0, 0.0, 1.0);
            return;
        }
    }

    vec2 slicePos = rotateQuarter(canvasPos, (4 - rotationQuarter) % 4) / scale - pan + sliceSize * 0.5;
    if (any(lessThan(slicePos, vec2(0.0))) || any(greaterThanEqual(slicePos, sliceSize))) {
        fragColor = vec4(0.039, 0.051, 0.075, 1.0); // match viewport background #0a0d13
        return;
    }

    // Bilinear interpolation (integer textures can't be filtered by the hardware)
    vec2 dataPos = clamp((slicePos + 0.5) * dataSize / sliceSize - 0.5, vec2(0.0), dataSize - 1.001);
    ivec2 p0 = ivec2(dataPos);
    ivec2 p1 = min(p0 + 1, ivec2(dataSize) - 1);
    vec2 f = fract(dataPos);
    float value = mix(
        mix(voxel(p0), voxel(ivec2(p1.x, p0.y)), f.x),
        mix(voxel(ivec2(p0.x, p1.y)), voxel(p1), f.x),
        f.y);

    vec3 color = vec3(clamp((value - window.x) / max(window.y - window.x, 0.001), 0.0, 1.0));

    if (maskEnabled) {
        // The mask is always full resolution: index it by slice pixel.
        uint label = texelFetch(maskData, ivec2(slicePos), 0).r;
        if (label > 0u) {
            vec4 overlay = label < 256u ? texelFetch(maskPalette, ivec2(label, 0), 0) : vec4(maskColor, 1.0);
            color = mix(color, overlay.rgb, clamp(overlay.a * maskOpacity, 0.0, 1.0));
        }
    }
    fragColor = vec4(color, 1.0);
}
