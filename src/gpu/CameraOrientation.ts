type Vec3 = [number, number, number];

/**
 * Orientation of the 3D view camera as an orthonormal basis in volume space:
 * `right` and `up` span the screen (`up` points down the screen, matching the
 * shader's uv), `fwd` is the viewing direction. Rotations are applied about
 * the screen axes (trackball), so dragging always moves the volume the way
 * the mouse moves, whatever its current orientation — no turntable flips.
 *
 * azimuth/elevation/roll (Z-up turntable angles) remain as a conversion for
 * saved views; elevation is in [-90°, 90°] and roll covers the rest.
 */
export class CameraOrientation {
    right: Vec3 = [0, 1, 0];
    up: Vec3 = [0, 0, 1];
    fwd: Vec3 = [-1, 0, 0];

    static fromEuler(azimuth: number, elevation: number, roll: number): CameraOrientation {
        const o = new CameraOrientation();
        o.setEuler(azimuth, elevation, roll);
        return o;
    }

    setEuler(azimuth: number, elevation: number, roll: number): void {
        const sa = Math.sin(azimuth), ca = Math.cos(azimuth);
        const se = Math.sin(elevation), ce = Math.cos(elevation);
        const sr = Math.sin(roll), cr = Math.cos(roll);
        const right0: Vec3 = [-sa, ca, 0];
        const up0: Vec3 = [-ca * se, -sa * se, ce];
        this.fwd = [-ce * ca, -ce * sa, -se];
        this.right = [right0[0] * cr + up0[0] * sr, right0[1] * cr + up0[1] * sr, right0[2] * cr + up0[2] * sr];
        this.up = [-right0[0] * sr + up0[0] * cr, -right0[1] * sr + up0[1] * cr, -right0[2] * sr + up0[2] * cr];
    }

    toEuler(): { azimuth: number; elevation: number; roll: number } {
        const [fx, fy, fz] = this.fwd;
        const elevation = Math.asin(Math.max(-1, Math.min(1, -fz)));
        // Looking straight along Z the azimuth is arbitrary; roll absorbs it.
        const azimuth = Math.hypot(fx, fy) < 1e-9 ? 0 : Math.atan2(-fy, -fx);
        const sa = Math.sin(azimuth), ca = Math.cos(azimuth), se = Math.sin(elevation), ce = Math.cos(elevation);
        const cr = dot(this.right, [-sa, ca, 0]);
        const sr = dot(this.right, [-ca * se, -sa * se, ce]);
        return { azimuth, elevation, roll: Math.atan2(sr, cr) };
    }

    /**
     * Trackball drag: the volume follows the mouse. `dx`/`dy` are angles in
     * radians for a drag right/down on screen.
     */
    track(dx: number, dy: number): void {
        if (dx !== 0) this.rotate([...this.up], -dx);
        if (dy !== 0) this.rotate([...this.right], dy);
        this.orthonormalize();
    }

    /** Spin the volume clockwise on screen by `angle` radians. */
    spin(angle: number): void {
        this.rotate([...this.fwd], angle);
        this.orthonormalize();
    }

    /** Rotate the camera basis about `axis` (unit) by `angle` (Rodrigues). */
    private rotate(axis: Vec3, angle: number): void {
        this.right = rotateVec(this.right, axis, angle);
        this.up = rotateVec(this.up, axis, angle);
        this.fwd = rotateVec(this.fwd, axis, angle);
    }

    /** Re-square the basis so floating-point drift never accumulates. */
    private orthonormalize(): void {
        const f = normalize(this.fwd);
        const r = normalize(sub(this.right, scale(f, dot(this.right, f))));
        // Keep the basis handedness of setEuler: up = right × fwd.
        this.fwd = f;
        this.right = r;
        this.up = cross(r, f);
    }
}

function dot(a: Vec3, b: Vec3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function scale(a: Vec3, s: number): Vec3 { return [a[0] * s, a[1] * s, a[2] * s]; }
function sub(a: Vec3, b: Vec3): Vec3 { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross(a: Vec3, b: Vec3): Vec3 {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function normalize(a: Vec3): Vec3 { return scale(a, 1 / Math.hypot(a[0], a[1], a[2])); }
function rotateVec(v: Vec3, k: Vec3, angle: number): Vec3 {
    const c = Math.cos(angle), s = Math.sin(angle);
    const kxv = cross(k, v);
    const kdv = dot(k, v) * (1 - c);
    return [v[0] * c + kxv[0] * s + k[0] * kdv, v[1] * c + kxv[1] * s + k[1] * kdv, v[2] * c + kxv[2] * s + k[2] * kdv];
}
