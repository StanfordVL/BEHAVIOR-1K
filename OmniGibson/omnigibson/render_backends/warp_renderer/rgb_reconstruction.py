"""Reconstruct RGB from jittered, denoised samples and the previous camera image.

Material contrast is restored before upsampling. Reprojection follows camera motion
only, so independently moving objects may leave trails or lose fine detail.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp

from omnigibson.render_backends.warp_renderer.oidn_denoising import _finish_oidn
from omnigibson.render_backends.warp_renderer.ray_tracer import camera_rotation


@wp.func
def tex(a: wp.array4d(dtype=wp.uint8), c: int, y: int, x: int):
    x = wp.clamp(x, 0, a.shape[2] - 1)
    y = wp.clamp(y, 0, a.shape[1] - 1)
    return wp.vec3(float(a[c, y, x, 0]), float(a[c, y, x, 1]), float(a[c, y, x, 2])) / 255.0


@wp.func
def sample(a: wp.array4d(dtype=wp.uint8), c: int, y: float, x: float):
    i = int(wp.floor(x))
    j = int(wp.floor(y))
    u = x - float(i)
    v = y - float(j)
    return wp.lerp(
        wp.lerp(tex(a, c, j, i), tex(a, c, j, i + 1), u), wp.lerp(tex(a, c, j + 1, i), tex(a, c, j + 1, i + 1), u), v
    )


@wp.kernel
def _restore_texture(
    color: wp.array4d(dtype=wp.uint8),
    out: wp.array4d(dtype=wp.uint8),
    z: wp.array3d(dtype=float),
    alb: wp.array3d(dtype=wp.vec3),
):
    c, y, x = wp.tid()
    v = tex(color, c, y, x)
    l = tex(color, c, y, x - 1)
    r = tex(color, c, y, x + 1)
    up = tex(color, c, y - 1, x)
    down = tex(color, c, y + 1, x)
    # Mark one-sample silhouettes so the temporal filter responds quickly.
    d = z[c, y, x]
    thin = False
    for axis in range(2):
        a = z[c, wp.max(0, y - axis), wp.max(0, x - 1 + axis)]
        b = z[c, wp.min(z.shape[1] - 1, y + axis), wp.min(z.shape[2] - 1, x + 1 - axis)]
        if d > 0.0 and (a <= 0.0 or a > d * 1.08) and (b <= 0.0 or b > d * 1.08):
            thin = True
    mean = 0.25 * (l + r + up + down)
    residual = wp.vec3(0.0)
    if not thin and x > 0 and y > 0 and x + 1 < z.shape[2] and y + 1 < z.shape[1]:
        # Reject neighborhoods crossing geometry or strong reflectance edges.
        err = wp.max(wp.abs(z[c, y, x - 1] - d), wp.abs(z[c, y, x + 1] - d))
        err = wp.max(err, wp.max(wp.abs(z[c, y - 1, x] - d), wp.abs(z[c, y + 1, x] - d)))
        if err < 0.01 + 0.022 * d:
            m = 0.25 * (alb[c, y, x - 1] + alb[c, y, x + 1] + alb[c, y - 1, x] + alb[c, y + 1, x])
            contrast = wp.cw_div(alb[c, y, x] - m, m + wp.vec3(0.045))
            response = 1.0 / (1.0 + 7.0 * wp.length_sq(contrast))
            residual = wp.cw_mul(contrast, wp.cw_mul(v, wp.vec3(1.0) - v)) * response
    for k in range(3):
        lo = wp.min(wp.min(l[k], r[k]), wp.min(up[k], down[k]))
        hi = wp.max(wp.max(l[k], r[k]), wp.max(up[k], down[k]))
        # Bound ringing on either side of high contrast transitions.
        span = wp.max(hi, v[k]) - wp.min(lo, v[k])
        limit = wp.min(0.075, span * 0.32)
        strength = 1.9 * span / (span + 0.014) / (1.0 + 1.7 * span)
        delta = wp.clamp(strength * (v[k] - mean[k]), -limit, limit)
        lower = wp.max(0.0, wp.min(lo, v[k]) - wp.min(0.019, span * 0.12))
        upper = wp.min(1.0, wp.max(hi, v[k]) + wp.min(0.019, span * 0.12))
        if residual[k] * (v[k] - mean[k]) > 0.0:
            delta += wp.clamp(residual[k], -0.046, 0.046)
            lower = wp.max(0.0, lower - 0.026)
            upper = wp.min(1.0, upper + 0.026)
        if thin:
            delta = wp.clamp(0.8 * (v[k] - mean[k]), -0.075, 0.075)
            lower = 0.0
            upper = 1.0
        out[c, y, x, k] = wp.uint8(int(wp.clamp(v[k] + delta, lower, upper) * 255.0 + 0.5))
    out[c, y, x, 3] = wp.uint8(int(thin))


@wp.kernel
def _resolve(
    color: wp.array4d(dtype=wp.uint8),
    depth: wp.array3d(dtype=float),
    cur: wp.array2d(dtype=float),
    prev: wp.array2d(dtype=float),
    last: wp.array3d(dtype=float),
    rgb: wp.array4d(dtype=wp.uint8),
    dst: wp.array4d(dtype=wp.uint8),
    jx: float,
    jy: float,
    ox: float,
    oy: float,
    reuse: int,
):
    c, y, x = wp.tid()
    w = dst.shape[2]
    h = dst.shape[1]
    sw = color.shape[2]
    sh = color.shape[1]
    sx = float(sw) / float(w)
    sy = float(sh) / float(h)
    u = (float(x) + 0.5) * sx - 0.5 - jx
    v = (float(y) + 0.5) * sy - 0.5 - jy
    i = wp.clamp(int(u + 0.5), 0, sw - 1)
    j = wp.clamp(int(v + 0.5), 0, sh - 1)
    dx = (u - float(i)) / sx
    dy = (v - float(j)) / sy
    radius = dx * dx + dy * dy
    confidence = wp.exp(-2.7 * radius)
    closest = tex(color, c, j, i)
    a = wp.lerp(sample(color, c, v, u), closest, 0.82 * confidence)
    thin = color[c, j, i, 3] == wp.uint8(1)
    dep = depth[c, j, i]
    # Project the current surface point into the previous camera.
    t = cur[c, 12] / float(h)
    f = wp.normalize(wp.vec3((2.0 * float(x) + 1.0 - float(w)) * t, (float(h) - 2.0 * float(y) - 1.0) * t, -1.0)) * dep
    r = wp.mat33(cur[c, 3], cur[c, 4], cur[c, 5], cur[c, 6], cur[c, 7], cur[c, 8], cur[c, 9], cur[c, 10], cur[c, 11])
    old = wp.mat33(
        prev[c, 3], prev[c, 4], prev[c, 5], prev[c, 6], prev[c, 7], prev[c, 8], prev[c, 9], prev[c, 10], prev[c, 11]
    )
    p = r * f + wp.vec3(cur[c, 0] - prev[c, 0], cur[c, 1] - prev[c, 1], cur[c, 2] - prev[c, 2])
    q = wp.transpose(old) * p
    scale = 0.5 * float(h) / prev[c, 12] / wp.max(-q[2], 0.001)
    ix = q[0] * scale + float(w) * 0.5 - 0.5
    iy = -q[1] * scale + float(h) * 0.5 - 0.5
    px = wp.clamp(int((ix + 0.5) * sx - ox), 0, sw - 1)
    py = wp.clamp(int((iy + 0.5) * sy - oy), 0, sh - 1)
    good = reuse == 1 and q[2] < 0.0 and ix >= -0.5 and iy >= -0.5 and ix < float(w) - 0.5 and iy < float(h) - 0.5
    # Limit old colors to the current neighborhood when the two disagree.
    if good:
        history = sample(rgb, c, iy, ix)
        delta = wp.abs(wp.length(p) - last[c, py, px])
        motion = wp.abs(ix - float(x)) + wp.abs(iy - float(y))
        error = wp.length_sq(a - history)
        weight = (0.98 - 0.27 * confidence) / (1.0 + wp.min(motion * 0.098, 0.28) + 8.0 * confidence * error)
        if delta > 0.025 + 0.04 * dep:
            weight = weight * 0.81
        if error > 0.003:
            i = int(wp.floor(u))
            j = int(wp.floor(v))
            lo = wp.vec3(1.0)
            hi = wp.vec3(0.0)
            for l in range(4):
                val = tex(color, c, j + l // 2, i + l % 2)
                for k in range(3):
                    lo[k] = wp.min(val[k], lo[k])
                    hi[k] = wp.max(val[k], hi[k])
            for k in range(3):
                history[k] = wp.clamp(history[k], lo[k] - 0.03, hi[k] + 0.03)
        # Keep the response fast for large changes or motion. Reduce the gain when
        # the reprojected history agrees with the current neighborhood.
        if thin:
            weight *= 0.65
        elif delta <= 0.025 + 0.04 * dep:
            change = wp.length_sq(a - history)
            steady = 0.7 / (1.0 + motion * 3.0 + change * 28.0)
            weight += steady * (1.0 - weight)
        a = wp.lerp(a, history, weight)
    for k in range(3):
        dst[c, y, x, k] = wp.uint8(int(wp.clamp(a[k], 0.0, 1.0) * 255.0 + 0.5))
    if dst.shape[3] == 4:
        dst[c, y, x, 3] = wp.uint8(255)


def _offset(t):
    # Stratified sequence traversing a 3x3 subpixel grid.
    i = (0, 5, 7, 2, 3, 8, 1, 6, 4)[t % 9]
    return ((i % 3 - 1) / 3, (i // 3 - 1) / 3)


@dataclass
class Reconstruction:
    """Keep a single previous frame for a stable, ordered group of views."""

    key: tuple
    frame: int = 0
    pose: wp.array | None = None
    depth: wp.array | None = None
    pixels: wp.array | None = None

    @staticmethod
    def trace_size(width, height):
        return max(1, round(width / 2.5)), max(1, round(height / 2.5))

    def render(self, renderer, render_rgb, denoiser, cameras, width, height, rgba):
        device = renderer.device
        w, h = self.trace_size(width, height)
        n = len(cameras)
        # Pack the unjittered pose for reprojection without flattening each basis into Python scalars.
        data = np.empty((n, 13), dtype=np.float32)
        data[:, :3] = [cam["pos"] for cam in cameras]
        data[:, 3:12].reshape(n, 3, 3)[:] = [camera_rotation(cam) for cam in cameras]
        data[:, 12] = np.tan(np.radians([cam["fov"] for cam in cameras]) * 0.5)
        pose = wp.array(data, dtype=float, device=device)
        jx, jy = _offset(self.frame)
        # Shift rays on a 3x3 grid and correct for rounding on non-square images.
        rotation = data[:, 3:12].reshape(n, 3, 3).copy()
        rotation[:, :, 2] += (rotation[:, :, 1] * jy - rotation[:, :, 0] * jx) * (2 * data[:, 12, None] / h)
        rotation[:, :, 0] *= (width * h) / (height * w)
        views = [dict(cam, ray_rotation=r) for cam, r in zip(cameras, rotation, strict=True)]
        job = render_rgb(views, w, h, None, share_camera_seed=True)
        denoiser(*job.inputs)
        color = _finish_oidn(renderer, job.aovs, job.inputs[-1], job.scale, None, job.exposure, True)
        depth = job.aovs["depth"]
        enhanced = wp.empty_like(color)
        wp.launch(_restore_texture, (n, h, w), [color, enhanced, depth, job.aovs["albedo"]], device=device)
        out = wp.empty((n, height, width, 4 if rgba else 3), dtype=wp.uint8, device=device)
        previous = (self.pose, self.depth, self.pixels) if self.frame else (pose, depth, out)
        wp.launch(
            _resolve,
            (n, height, width),
            [enhanced, depth, pose, *previous, out, jx, jy, *_offset(self.frame - 1), int(self.frame > 0)],
            device=device,
        )
        # Camera observations are writable and depth is reused as trace scratch.
        self.pose, self.depth, self.pixels = pose, wp.clone(depth), wp.clone(out)
        self.frame += 1
        return out
