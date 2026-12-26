#version 300 es
// Simplified WebGL version of mip.wgsl: MIP, MinIP and Average with the mask
// overlay, fixed step size, no compositing or lighting.
precision highp float;
precision highp int;
precision highp sampler3D;
precision highp usampler3D;

uniform vec2 canvasSize;
uniform mat3 camera;      // right, up (points down the screen), forward, in volume space
uniform float viewScale;
uniform vec2 pan;
uniform vec2 window;      // min, max
uniform float gamma;
uniform vec3 dims;
uniform vec3 spacing;
uniform int numSteps;
uniform int renderMode;   // 0 = MIP, 1 = MinIP, 2 = Average
uniform float frame;
uniform bool maskEnabled;
uniform float maskOpacity;
uniform sampler3D volume;
uniform sampler3D bricks; // min, max of each 8^3 brick
uniform usampler3D labels;
uniform sampler2D maskPalette;

out vec4 fragColor;

// Jittered ray start to eliminate banding
float hash(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
    fragColor = vec4(0.0, 0.0, 0.0, 1.0);
    vec2 pixel = vec2(gl_FragCoord.x, canvasSize.y - gl_FragCoord.y);

    // Orthographic ray in a space where the volume's largest side is 1
    vec2 screenPos = (pixel - canvasSize * 0.5) / (canvasSize.y * viewScale) + pan;
    vec3 dir = camera[2];
    vec3 origin = camera * vec3(screenPos, -1.5);
    vec3 size = dims * spacing;
    size /= max(size.x, max(size.y, size.z));

    // Clip the ray to the volume box
    vec3 t0 = (-0.5 * size - origin) / dir;
    vec3 t1 = (0.5 * size - origin) / dir;
    vec3 tMin = min(t0, t1);
    vec3 tMax = max(t0, t1);
    float near = max(max(tMin.x, max(tMin.y, tMin.z)), 0.0);
    float far = min(tMax.x, min(tMax.y, tMax.z));
    if (near >= far) return;

    vec3 toVoxel = dims / size;
    float stepSize = (far - near) / float(numSteps);
    float brickSize = 8.0 / max(toVoxel.x, max(toVoxel.y, toVoxel.z));

    float maxVal = -1e20;
    float minVal = 1e20;
    float sum = 0.0;
    float count = 0.0;
    vec4 overlay = vec4(0.0);

    float t = near + hash(pixel + vec2(frame * 0.7919, 0.0)) * stepSize;
    // Counted, because where a ray clips a corner the step is too small to change t:
    // "while (t <= far)" never ended there and the browser dropped the GPU. The
    // separate break matters: "i <= numSteps && t <= far" crashes an Intel driver.
    for (int i = 0; i <= numSteps; i++) {
        if (t > far) break;
        vec3 voxPos = clamp((origin + dir * t) * toVoxel + dims * 0.5, vec3(0.0), dims - 0.001);
        if (texelFetch(bricks, ivec3(voxPos) / 8, 0).g < window.x) {
            t += max(brickSize, stepSize); // nothing visible in this brick
            continue;
        }

        float value = texture(volume, (voxPos + 0.5) / dims).r;
        maxVal = max(maxVal, value);
        minVal = min(minVal, value);
        sum += value;
        count += 1.0;

        if (maskEnabled && overlay.a < 0.99) {
            uint label = texelFetch(labels, ivec3(voxPos), 0).r;
            if (label > 0u) {
                vec4 color = texelFetch(maskPalette, ivec2(label, 0), 0);
                float alpha = clamp(color.a * maskOpacity * stepSize * 80.0, 0.0, 1.0);
                overlay += vec4(color.rgb * alpha, alpha) * (1.0 - overlay.a);
            }
        }
        t += stepSize;
    }
    if (count == 0.0) return;

    float result = renderMode == 1 ? minVal : renderMode == 2 ? sum / count : maxVal;
    float gray = pow(clamp((result - window.x) / max(window.y - window.x, 0.001), 0.0, 1.0), gamma);
    fragColor = vec4(mix(vec3(gray), overlay.rgb, overlay.a), 1.0);
}
