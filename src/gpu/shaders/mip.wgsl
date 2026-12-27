// 3D view: marches one ray per pixel through the volume, one sample per voxel.
//
// MIP and MinIP keep one sample of the ray, Sum adds up the material. The
// isosurface mode stops where the grey value first reaches a level and lights that
// point. Bricks of 8^3 voxels that cannot change the pixel are stepped over.
// mip.frag is the WebGL version of this file; keep the two in step.

struct Uniforms {
    dims: vec3f,
    gamma: f32,
    spacing: vec3f,
    zoom: f32,
    // Camera basis in volume space; up points down the screen.
    right: vec3f,
    panX: f32,
    up: vec3f,
    panY: f32,
    forward: vec3f,
    surfaceLevel: f32,
    canvas: vec2f,
    window: vec2f,      // grey values shown as black and white
    mode: f32,
    maskEnabled: f32,
    maskOpacity: f32,
    clipAxis: f32,      // the clipping plane cuts across x, y or z; -1 for none
    // Sum projection: see MaterialLevels
    background: f32,
    material: f32,
    density: f32,
    clipPosition: f32,  // 0 to 1 along the axis
};

const MIP = 0;
const MINIP = 1;
const SUM = 2;
const SURFACE = 3;

const BRICK = 8.0;
const BACKGROUND = vec3f(0.039, 0.051, 0.075);

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var volumeTex: texture_3d<f32>;
@group(0) @binding(2) var volumeSampler: sampler;
@group(0) @binding(3) var brickTex: texture_3d<f32>;       // lowest and highest value a sample in each brick can have
@group(0) @binding(4) var labelTex: texture_3d<u32>;
@group(0) @binding(5) var maskPaletteTex: texture_2d<f32>;
@group(0) @binding(6) var labelBrickTex: texture_3d<u32>;  // 1 where a brick has any label
@group(0) @binding(7) var clipSliceTex: texture_2d<f32>;    // the slice at the clipping plane

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    // Fullscreen triangle
    return vec4f(f32(vi & 1u) * 4.0 - 1.0, f32(vi >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// Positions are in voxels: voxel i spans [i, i + 1).
fn sampleVolume(p: vec3f) -> f32 {
    return textureSampleLevel(volumeTex, volumeSampler, p / u.dims, 0.0).r;
}

fn hash(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(12.9898, 78.233))) * 43758.5453);
}

fn gradient(p: vec3f, h: f32) -> vec3f {
    return vec3f(
        sampleVolume(p + vec3f(h, 0.0, 0.0)) - sampleVolume(p - vec3f(h, 0.0, 0.0)),
        sampleVolume(p + vec3f(0.0, h, 0.0)) - sampleVolume(p - vec3f(0.0, h, 0.0)),
        sampleVolume(p + vec3f(0.0, 0.0, h)) - sampleVolume(p - vec3f(0.0, 0.0, h)),
    );
}

// Grey value of the slice at the clipping plane, averaged over a pixel: `p` is the
// point on the plane, `across` and `down` lead to the next pixels. All 0 to 1.
fn sampleClipSlice(p: vec3f, across: vec3f, down: vec3f) -> f32 {
    var sum = 0.0;
    for (var i = 0; i < 16; i++) {
        let q = p + ((f32(i & 3) - 1.5) * across + (f32(i >> 2u) - 1.5) * down) * 0.25;
        let uv = select(select(q.yz, q.xz, u.clipAxis == 1.0), q.xy, u.clipAxis == 2.0);
        sum += textureSampleLevel(clipSliceTex, volumeSampler, uv, 0.0).r;
    }
    return sum / 16.0;
}

// Share of open space around a surface point: darkens gaps and holes.
fn openness(p: vec3f, normal: vec3f) -> f32 {
    let side = normalize(cross(normal, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(normal.x) > 0.7)));
    let other = cross(normal, side);
    var blocked = 0.0;
    var weight = 0.4;
    var reach = 1.5;
    for (var i = 0; i < 4; i++) {
        var hits = 0.0;
        hits += step(u.surfaceLevel, sampleVolume(p + (normal + 0.8 * side) * reach));
        hits += step(u.surfaceLevel, sampleVolume(p + (normal - 0.8 * side) * reach));
        hits += step(u.surfaceLevel, sampleVolume(p + (normal + 0.8 * other) * reach));
        hits += step(u.surfaceLevel, sampleVolume(p + (normal - 0.8 * other) * reach));
        blocked += weight * hits * 0.25;
        weight *= 0.75;
        reach *= 2.0;
    }
    return clamp(1.0 - 0.8 * blocked, 0.15, 1.0);
}

fn windowed(value: f32) -> f32 {
    return clamp((value - u.window.x) / max(u.window.y - u.window.x, 1e-6), 0.0, 1.0);
}

fn shadeSurface(p: vec3f) -> vec3f {
    // Mixing two distances hides the facets of trilinear sampling.
    let slope = (gradient(p, 1.0) + 0.5 * gradient(p, 2.0)) / u.spacing;
    let normal = -normalize(slope + u.forward * 1e-6 * (u.window.y - u.window.x));
    let open = openness(p, normal);
    let light = normalize(-u.forward - 0.55 * u.up - 0.45 * u.right);
    let halfway = normalize(light - u.forward);
    let diffuse = max(dot(normal, light), 0.0);
    let fill = 0.18 + 0.14 * max(-dot(normal, u.forward), 0.0) - 0.08 * dot(normal, u.up);
    let shine = pow(max(dot(normal, halfway), 0.0), 40.0) * 0.3;
    let color = vec3f(0.80, 0.82, 0.85) * (0.62 * diffuse + fill * open) * mix(0.55, 1.0, open) + shine * open;
    return pow(color, vec3f(1.0 / 1.5));
}

@fragment
fn fs(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let mode = i32(u.mode);
    let empty = vec4f(select(vec3f(0.0), BACKGROUND, mode == SURFACE), 1.0);

    // Orthographic ray in a space where the volume's largest side is 1.
    // One pixel, and this pixel's place, where the shorter side of the view is 1 before zooming.
    let pixelSize = 1.0 / (min(u.canvas.x, u.canvas.y) * u.zoom);
    let screen = (pixel.xy - u.canvas * 0.5) * pixelSize + vec2f(u.panX, u.panY);
    let origin = screen.x * u.right + screen.y * u.up - 1.5 * u.forward;
    var size = u.dims * u.spacing;
    size /= max(size.x, max(size.y, size.z));
    let dir = select(u.forward, vec3f(1e-6), abs(u.forward) < vec3f(1e-6));

    // Clip it to the volume box.
    let t0 = (-0.5 * size - origin) / dir;
    let t1 = (0.5 * size - origin) / dir;
    let tMin = min(t0, t1);
    let tMax = max(t0, t1);
    var near = max(tMin.x, max(tMin.y, tMin.z));
    let far = min(tMax.x, min(tMax.y, tMax.z));
    // The clipping plane removes what lies in front of it.
    var onClip = false;
    let clipNormal = vec3f(vec3f(0.0, 1.0, 2.0) == vec3f(u.clipAxis));
    if (u.clipAxis >= 0.0) {
        let plane = dot((u.clipPosition - 0.5) * size - origin, clipNormal) / dot(dir, clipNormal);
        onClip = plane >= near;
        near = max(near, plane);
    }
    if (near >= far) { return empty; }

    // From here on distances along the ray are in voxels.
    let toVoxel = u.dims / size;
    let voxelsPerUnit = length(dir * toVoxel);
    let ray = dir * toVoxel / voxelsPerUnit;
    let start = (origin + dir * near) * toVoxel + 0.5 * u.dims;
    let end = (far - near) * voxelsPerUnit;

    let stepSize = select(1.0, 0.5, mode == SURFACE);
    let lastBrick = vec3i(textureDimensions(brickTex)) - 1;
    let nextFace = step(vec3f(0.0), ray);

    var best = select(u.window.x, 1e20, mode == MINIP);
    var sum = 0.0;
    var count = 0.0;
    var overlay = vec4f(0.0);
    var surface = -1.0;

    // Projections start at a random depth, which turns banding into fine grain.
    var s = select(hash(floor(pixel.xy)), 0.0, mode == SURFACE);
    // Every step or skipped brick moves on, so this is always enough.
    let maxSteps = i32(2.0 * (u.dims.x + u.dims.y + u.dims.z)) + 16;
    for (var i = 0; i < maxSteps; i++) {
        if (s > end) { break; }
        let p = start + ray * s;
        let brickIndex = clamp(vec3i(p / BRICK), vec3i(0), lastBrick);
        let brick = textureLoad(brickTex, brickIndex, 0).rg;

        var useful = false;
        switch mode {
            case MIP: { useful = brick.y > best && best < u.window.y; }
            // Bricks darker than the window (air around the part) don't count.
            case MINIP: { useful = brick.x < best && best > u.window.x && brick.y >= u.window.x; }
            case SUM: { useful = brick.y > u.background; }
            default: { useful = surface < 0.0 && brick.y >= u.surfaceLevel; }
        }
        let labelled = u.maskEnabled > 0.5 && overlay.a < 0.99 && textureLoad(labelBrickTex, min(brickIndex, vec3i(textureDimensions(labelBrickTex)) - 1), 0).r > 0u;
        if (!useful && !labelled) {
            let exits = ((floor(p / BRICK) + nextFace) * BRICK - p) / ray;
            s += max(min(exits.x, min(exits.y, exits.z)), 0.0) + 0.01;
            continue;
        }

        if (useful) {
            let value = sampleVolume(p);
            count += 1.0;
            let above = max(value - u.background, 0.0);
            let solid = min(above / (u.material - u.background), 1.0);
            sum += above * solid * solid; // fades noise out
            best = select(max(best, value), min(best, value), mode == MINIP);
            if (mode == SURFACE && value >= u.surfaceLevel) {
                surface = s;
                if (u.maskEnabled < 0.5) { break; }
            }
        }
        if (labelled) {
            let label = textureLoad(labelTex, min(vec3i(p), vec3i(textureDimensions(labelTex)) - 1), 0).r;
            if (label > 0u) {
                let color = textureLoad(maskPaletteTex, vec2u(label, 0u), 0);
                let alpha = clamp(color.a * u.maskOpacity * stepSize / voxelsPerUnit * 80.0, 0.0, 1.0);
                overlay += vec4f(color.rgb * alpha, alpha) * (1.0 - overlay.a);
            }
        }
        s += stepSize;
    }

    var color = empty.rgb;
    if (mode == SURFACE) {
        if (surface == 0.0) {
            // The volume is cut here, by its border or the clipping plane: show its grey values, like a slice.
            var value = sampleVolume(start);
            if (onClip) {
                // One pixel to the side, followed along the ray back to the plane.
                let slant = dir / dot(dir, clipNormal);
                let across = (u.right - slant * dot(u.right, clipNormal)) * pixelSize / size;
                let down = (u.up - slant * dot(u.up, clipNormal)) * pixelSize / size;
                value = sampleClipSlice(start / u.dims, across, down);
            }
            color = vec3f(windowed(value));
        } else if (surface > 0.0) {
            var outside = surface - stepSize;
            var inside = surface;
            for (var i = 0; i < 5; i++) {
                let middle = 0.5 * (outside + inside);
                if (sampleVolume(start + ray * middle) >= u.surfaceLevel) { inside = middle; } else { outside = middle; }
            }
            color = shadeSurface(start + ray * inside);
        }
    } else if (mode == SUM) {
        color = vec3f(1.0 - exp(-1.3 * sum / (voxelsPerUnit * u.density * u.gamma)));
    } else if (count > 0.0) {
        color = vec3f(pow(windowed(best), u.gamma));
    }
    return vec4f(mix(color, overlay.rgb, overlay.a), 1.0);
}
