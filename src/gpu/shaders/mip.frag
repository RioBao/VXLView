#version 300 es
// WebGL version of mip.wgsl, without the darkening of gaps in the Surface mode.
// See mip.wgsl for how it works; keep the two in step.
precision highp float;
precision highp int;
precision highp sampler3D;
precision highp usampler3D;

layout(std140) uniform Uniforms {
    vec3 dims;
    float gamma;
    vec3 spacing;
    float zoom;
    vec3 right;
    float panX;
    vec3 up;
    float panY;
    vec3 forward;
    float surfaceLevel;
    vec2 canvas;
    vec2 window;
    float mode;
    float maskEnabled;
    float maskOpacity;
    float clipAxis;
    float background;
    float material;
    float density;
    float clipPosition;
};
uniform bool hasLabels;
uniform sampler3D volume;
uniform sampler3D bricks;
uniform usampler3D labels;
uniform sampler2D maskPalette;
uniform sampler2D clipSlice;

out vec4 fragColor;

const int MIP = 0;
const int MINIP = 1;
const int SUM = 2;
const int SURFACE = 3;
const float BRICK = 8.0;
const vec3 BACKGROUND = vec3(0.039, 0.051, 0.075);

float sampleVolume(vec3 p) {
    return textureLod(volume, p / dims, 0.0).r;
}

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

vec3 gradient(vec3 p, float h) {
    return vec3(
        sampleVolume(p + vec3(h, 0.0, 0.0)) - sampleVolume(p - vec3(h, 0.0, 0.0)),
        sampleVolume(p + vec3(0.0, h, 0.0)) - sampleVolume(p - vec3(0.0, h, 0.0)),
        sampleVolume(p + vec3(0.0, 0.0, h)) - sampleVolume(p - vec3(0.0, 0.0, h)));
}

float sampleClipSlice(vec3 p, vec3 across, vec3 down) {
    float sum = 0.0;
    for (int i = 0; i < 16; i++) {
        vec3 q = p + ((float(i & 3) - 1.5) * across + (float(i >> 2) - 1.5) * down) * 0.25;
        sum += textureLod(clipSlice, clipAxis == 2.0 ? q.xy : clipAxis == 1.0 ? q.xz : q.yz, 0.0).r;
    }
    return sum / 16.0;
}

float windowed(float value) {
    return clamp((value - window.x) / max(window.y - window.x, 1e-6), 0.0, 1.0);
}

vec3 shadeSurface(vec3 p) {
    vec3 slope = (gradient(p, 1.0) + 0.5 * gradient(p, 2.0)) / spacing;
    vec3 normal = -normalize(slope + forward * 1e-6 * (window.y - window.x));
    vec3 light = normalize(-forward - 0.55 * up - 0.45 * right);
    float diffuse = max(dot(normal, light), 0.0);
    float fill = 0.18 + 0.14 * max(-dot(normal, forward), 0.0) - 0.08 * dot(normal, up);
    float shine = pow(max(dot(normal, normalize(light - forward)), 0.0), 40.0) * 0.3;
    return pow(vec3(0.80, 0.82, 0.85) * (0.62 * diffuse + fill) + shine, vec3(1.0 / 1.5));
}

void main() {
    int view = int(mode);
    vec3 empty = view == SURFACE ? BACKGROUND : vec3(0.0);
    fragColor = vec4(empty, 1.0);
    vec2 pixel = vec2(gl_FragCoord.x, canvas.y - gl_FragCoord.y);

    // Orthographic ray in a space where the volume's largest side is 1.
    vec2 onScreen = (pixel - canvas * 0.5) / (canvas.y * zoom) + vec2(panX, panY);
    vec3 origin = onScreen.x * right + onScreen.y * up - 1.5 * forward;
    vec3 size = dims * spacing;
    size /= max(size.x, max(size.y, size.z));
    vec3 dir = mix(forward, vec3(1e-6), lessThan(abs(forward), vec3(1e-6)));

    // Clip it to the volume box.
    vec3 t0 = (-0.5 * size - origin) / dir;
    vec3 t1 = (0.5 * size - origin) / dir;
    vec3 tMin = min(t0, t1);
    vec3 tMax = max(t0, t1);
    float near = max(tMin.x, max(tMin.y, tMin.z));
    float far = min(tMax.x, min(tMax.y, tMax.z));
    bool onClip = false;
    vec3 clipNormal = vec3(equal(vec3(0.0, 1.0, 2.0), vec3(clipAxis)));
    if (clipAxis >= 0.0) {
        float plane = dot((clipPosition - 0.5) * size - origin, clipNormal) / dot(dir, clipNormal);
        onClip = plane >= near;
        near = max(near, plane);
    }
    if (near >= far) return;

    // From here on distances along the ray are in voxels.
    vec3 toVoxel = dims / size;
    float voxelsPerUnit = length(dir * toVoxel);
    vec3 ray = dir * toVoxel / voxelsPerUnit;
    vec3 start = (origin + dir * near) * toVoxel + 0.5 * dims;
    float end = (far - near) * voxelsPerUnit;

    float stepSize = view == SURFACE ? 0.5 : 1.0;
    ivec3 lastBrick = textureSize(bricks, 0) - 1;
    vec3 nextFace = step(vec3(0.0), ray);

    float best = view == MINIP ? 1e20 : window.x;
    float sum = 0.0;
    float count = 0.0;
    vec4 overlay = vec4(0.0);
    float surface = -1.0;
    bool masked = hasLabels && maskEnabled > 0.5;

    float s = view == SURFACE ? 0.0 : hash(floor(pixel));
    int maxSteps = int(2.0 * (dims.x + dims.y + dims.z)) + 16;
    // Counted, with the end test on its own: "i < maxSteps && s <= end" crashes an Intel driver.
    for (int i = 0; i < maxSteps; i++) {
        if (s > end) break;
        vec3 p = start + ray * s;
        vec2 brick = texelFetch(bricks, clamp(ivec3(p / BRICK), ivec3(0), lastBrick), 0).rg;
        bool useful = view == MIP ? brick.y > best && best < window.y
            : view == MINIP ? brick.x < best && best > window.x && brick.y >= window.x
            : view == SUM ? brick.y > background
            : surface < 0.0 && brick.y >= surfaceLevel;
        if (!useful && !masked) {
            vec3 exits = ((floor(p / BRICK) + nextFace) * BRICK - p) / ray;
            s += max(min(exits.x, min(exits.y, exits.z)), 0.0) + 0.01;
            continue;
        }

        if (useful) {
            float value = sampleVolume(p);
            count += 1.0;
            float above = max(value - background, 0.0);
            float solid = min(above / (material - background), 1.0);
            sum += above * solid * solid;
            best = view == MINIP ? min(best, value) : max(best, value);
            if (view == SURFACE && value >= surfaceLevel) {
                surface = s;
                if (!masked) break;
            }
        }
        if (masked && overlay.a < 0.99) {
            uint label = texelFetch(labels, clamp(ivec3(p), ivec3(0), textureSize(labels, 0) - 1), 0).r;
            if (label > 0u) {
                vec4 color = texelFetch(maskPalette, ivec2(label, 0), 0);
                float alpha = clamp(color.a * maskOpacity * stepSize / voxelsPerUnit * 80.0, 0.0, 1.0);
                overlay += vec4(color.rgb * alpha, alpha) * (1.0 - overlay.a);
            }
        }
        s += stepSize;
    }

    vec3 color = empty;
    if (view == SURFACE) {
        if (surface == 0.0) {
            float value = sampleVolume(start);
            if (onClip) {
                float pixelSize = 1.0 / (canvas.y * zoom);
                vec3 slant = dir / dot(dir, clipNormal);
                vec3 across = (right - slant * dot(right, clipNormal)) * pixelSize / size;
                vec3 down = (up - slant * dot(up, clipNormal)) * pixelSize / size;
                value = sampleClipSlice(start / dims, across, down);
            }
            color = vec3(windowed(value));
        } else if (surface > 0.0) {
            float outside = surface - stepSize;
            float inside = surface;
            for (int i = 0; i < 5; i++) {
                float middle = 0.5 * (outside + inside);
                if (sampleVolume(start + ray * middle) >= surfaceLevel) inside = middle; else outside = middle;
            }
            color = shadeSurface(start + ray * inside);
        }
    } else if (view == SUM) {
        color = vec3(1.0 - exp(-1.3 * sum / (voxelsPerUnit * density * gamma)));
    } else if (count > 0.0) {
        color = vec3(pow(windowed(best), gamma));
    }
    fragColor = vec4(mix(color, overlay.rgb, overlay.a), 1.0);
}
