"""Reduce frame-to-frame noise by reusing radiance from earlier camera captures.

Reprojection checks depth, normals, and surface identity before blending earlier
samples into the current view. When the scene and camera hold still, the backend
can average independently sampled frames directly. A separate luminance history
helps preserve water brightness through denoising. History belongs to one camera
and is reset when the renderer is rebuilt.
"""

import math

import numpy as np
import warp as wp

from omnigibson.render_backends.warp_renderer.ray_tracer import WATER_HISTORY_ID, look_at_rotation, luminance

_TILE_WIDTH = 16


@wp.kernel(enable_backward=False)
def _measure(
    raw: wp.array3d(dtype=wp.vec3),
    filtered: wp.array3d(dtype=wp.vec3),
    tags: wp.array3d(dtype=int),
    stride: int,
    totals: wp.array(dtype=wp.vec3),
):
    view, y, x = wp.tid()
    x0, y0 = x * stride, y * stride
    width, height = raw.shape[2], raw.shape[1]
    # Water usually covers a small part of the image. Probe the tile before scanning it.
    nearby = int(0)
    for i in range(9):
        px = wp.min(x0 + (i % 3) * (stride // 2 - 1), width - 1)
        py = wp.min(y0 + (i // 3) * (stride // 2 - 1), height - 1)
        nearby += int(tags[view, py, px] == WATER_HISTORY_ID)
    if nearby == 0:
        return
    total = wp.vec3(0.0)
    for oy in range(wp.min(stride, height - y0)):
        for ox in range(wp.min(stride, width - x0)):
            px, py = x0 + ox, y0 + oy
            if tags[view, py, px] == WATER_HISTORY_ID:
                total += wp.vec3(
                    wp.max(0.0, luminance(raw[view, py, px])),
                    wp.max(0.0, luminance(filtered[view, py, px])),
                    1.0,
                )
    wp.atomic_add(totals, view, total)


@wp.kernel(enable_backward=False)
def _update(totals: wp.array(dtype=wp.vec3), gain: wp.array(dtype=float)):
    view = wp.tid()
    record = totals[view]
    if record[2] < 64.0:
        gain[view] = 1.0
        return
    relative = (record[0] - record[1]) / wp.max(record[1], 8.0 * record[2])
    # Limit the correction after estimating the mean, so rare bright paths still contribute.
    ratio = 1.0 + 0.8 * wp.clamp(relative, -0.25, 0.50)
    gain[view] = wp.lerp(gain[view], ratio, 0.18)


@wp.kernel(enable_backward=False)
def _apply(color: wp.array3d(dtype=wp.vec3), tags: wp.array3d(dtype=int), gain: wp.array(dtype=float)):
    view, y, x = wp.tid()
    if tags[view, y, x] == WATER_HISTORY_ID:
        color[view, y, x] *= gain[view]


class WaterRadiance:
    """A short exposure history for the visible water in each camera view."""

    def __init__(self, device, view_count):
        self.gain = wp.full(view_count, 1.0, dtype=wp.float32, device=device)
        self.totals = wp.empty(view_count, dtype=wp.vec3, device=device)

    def update(self, color, raw, tags):
        views, height, width = color.shape
        device = color.device
        stride = _TILE_WIDTH
        tiles = (views, (height + stride - 1) // stride, (width + stride - 1) // stride)
        self.totals.zero_()
        wp.launch(_measure, tiles, inputs=[raw, color, tags, stride], outputs=[self.totals], device=device)
        wp.launch(_update, views, inputs=[self.totals, self.gain], device=device)
        wp.launch(_apply, color.shape, inputs=[color, tags, self.gain], device=device)


def _pose(camera):
    rotation = look_at_rotation(camera["pos"], camera["look_at"], camera.get("up", (0, 0, 1)))
    return wp.vec3(*camera["pos"]), wp.mat33(*rotation.flatten()), math.tan(math.radians(camera["fov"]) * 0.5)


@wp.func
def cubic_weights(t: float) -> wp.vec4:
    tt = t * t
    return wp.vec4(
        -0.5 * t * (1.0 - t) * (1.0 - t),
        1.0 + tt * (1.5 * t - 2.5),
        t * (0.5 + t * (2.0 - 1.5 * t)),
        -0.5 * tt * (1.0 - t),
    )


@wp.kernel(enable_backward=False)
def _accumulate(
    current: wp.array3d(dtype=wp.vec3),
    depth: wp.array3d(dtype=float),
    normal: wp.array3d(dtype=wp.vec3),
    surface: wp.array3d(dtype=wp.int32),
    previous: wp.array3d(dtype=wp.vec3),
    past_depth: wp.array3d(dtype=float),
    past_normal: wp.array3d(dtype=wp.vec3),
    past_surface: wp.array3d(dtype=wp.int32),
    past_confidence: wp.array3d(dtype=float),
    origin: wp.vec3,
    rotation: wp.mat33,
    fov: float,
    old_origin: wp.vec3,
    old_rotation: wp.mat33,
    old_fov: float,
    height: int,
    width: int,
    enabled: int,
    first_opaque_id: int,
    output: wp.array3d(dtype=wp.vec3),
    confidence: wp.array3d(dtype=float),
):
    c, y, x = wp.tid()
    value = wp.vec3(current[c, y, x])
    output[c, y, x] = value
    confidence[c, y, x] = 0.0
    guide = surface[c, y, x]
    water = guide == WATER_HISTORY_ID
    if enabled == 0 or (guide < 0 and not water):
        return
    aspect = float(width) / float(height)
    ray = wp.normalize(
        rotation
        * wp.vec3(
            ((float(x) + 0.5) * 2.0 / float(width) - 1.0) * fov * aspect,
            (1.0 - (float(y) + 0.5) * 2.0 / float(height)) * fov,
            -1.0,
        )
    )
    delta = origin - old_origin + ray * depth[c, y, x]
    view = wp.transpose(old_rotation) * delta
    if view[2] >= -0.05:
        return
    fx = (0.5 + 0.5 * view[0] / (-view[2] * old_fov * aspect)) * float(width) - 0.5
    fy = (0.5 - 0.5 * view[1] / (-view[2] * old_fov)) * float(height) - 0.5
    if fx < 0.0 or fy < 0.0 or fx >= float(width - 1) or fy >= float(height - 1):
        return
    motion = wp.length(wp.vec2(fx - float(x), fy - float(y)))
    ix, iy = int(fx), int(fy)
    dx, dy = fx - float(ix), fy - float(iy)
    distance = wp.length(delta)
    current_normal = normal[c, y, x]
    # The water mesh deforms between frames. Require a close depth and normal match.
    depth_tolerance = wp.where(water, 0.010, wp.max(0.012, 0.007 * distance))
    normal_threshold = wp.where(water, 0.93, 0.90)
    estimate = wp.vec3(0.0)
    weights = float(0.0)
    count = float(0.0)
    use_cubic = (
        guide >= first_opaque_id and ix >= 1 and iy >= 1 and ix + 2 < width and iy + 2 < height and motion > 1.0e-3
    )
    wcx, wcy = cubic_weights(dx), cubic_weights(dy)
    cubic = wp.vec3(0.0)
    cubic_weight = float(0.0)
    for k in range(4):
        bx, by = k % 2, k // 2
        i, j = ix + bx, iy + by
        weight = wp.where(bx == 0, 1.0 - dx, dx) * wp.where(by == 0, 1.0 - dy, dy)
        if (
            past_surface[c, j, i] == guide
            and wp.abs(past_depth[c, j, i] - distance) < depth_tolerance
            and wp.dot(past_normal[c, j, i], current_normal) > normal_threshold
        ):
            estimate = estimate + weight * previous[c, j, i]
            count = count + weight * past_confidence[c, j, i]
            weights = weights + weight
            if use_cubic:
                wt = wcx[bx + 1] * wcy[by + 1]
                cubic += wt * previous[c, j, i]
                cubic_weight += wt
        else:
            use_cubic = False
    if weights < 0.5:
        return
    estimate = estimate / weights
    if use_cubic:
        # Omit the four corner taps whose combined weight is small. Ignore the
        # whole cubic estimate if its wider footprint crosses a surface boundary.
        for k in range(8):
            side = k % 2
            lane = (k // 2) % 2
            bx = wp.where(k < 4, side * 3, lane + 1)
            by = wp.where(k < 4, lane + 1, side * 3)
            i, j = ix + bx - 1, iy + by - 1
            if not (
                past_surface[c, j, i] == guide
                and wp.abs(past_depth[c, j, i] - distance) < depth_tolerance
                and wp.dot(past_normal[c, j, i], current_normal) > normal_threshold
            ):
                use_cubic = False
                break
            wt = wcx[bx] * wcy[by]
            cubic += wt * previous[c, j, i]
            cubic_weight += wt
        if use_cubic:
            # Repeated bilinear resampling blurs textures. Keep half its
            # smoothing to limit ringing and flicker on moving camera sweeps.
            estimate = wp.lerp(estimate, cubic / cubic_weight, 0.5)
    count = wp.min(count / weights + 1.0, wp.where(water, 3.0, 8.0))
    # Clamp stale illumination during reflections, camera motion, and changes in visibility.
    lower, upper = wp.vec3(value), wp.vec3(value)
    for k in range(4):
        ox = (k % 2) * (2 * (k // 2) - 1)
        oy = (1 - k % 2) * (2 * (k // 2) - 1)
        i, j = wp.clamp(x + ox, 0, width - 1), wp.clamp(y + oy, 0, height - 1)
        if surface[c, j, i] == guide:
            neighbor = current[c, j, i]
            lower = wp.vec3(wp.min(lower[0], neighbor[0]), wp.min(lower[1], neighbor[1]), wp.min(lower[2], neighbor[2]))
            upper = wp.vec3(wp.max(upper[0], neighbor[0]), wp.max(upper[1], neighbor[1]), wp.max(upper[2], neighbor[2]))
    margin = 0.045 * wp.max(wp.length(value), 0.01)
    bounded = wp.vec3(
        wp.clamp(estimate[0], lower[0] - margin, upper[0] + margin),
        wp.clamp(estimate[1], lower[1] - margin, upper[1] + margin),
        wp.clamp(estimate[2], lower[2] - margin, upper[2] + margin),
    )
    blend = wp.min(0.82, count / (count + 1.0)) * weights / (1.0 + motion * 0.015)
    if water:
        blend = wp.min(blend, 0.64)
    intensity = wp.max(wp.length(value), wp.length(estimate))
    change = wp.length(value - estimate) / wp.max(intensity, 0.01)
    retention = 1.0 - wp.smoothstep(0.25, 0.65, change)
    blend = blend * retention
    count = count * retention
    output[c, y, x] = wp.lerp(value, bounded, blend)
    confidence[c, y, x] = count


class ReflectionHistory:
    """Persistent history belongs to one camera resource and one renderer generation."""

    def __init__(self, device, shape, epoch, first_opaque_id=0x7FFFFFFF):
        self.device, self.shape, self.epoch = device, shape, epoch
        self.first_opaque_id = first_opaque_id
        self.pose = None
        self.body_q = None
        self.water_radiance = None
        dtypes = (wp.vec3, wp.float32, wp.vec3, wp.int32, wp.float32)
        self.previous = [wp.empty(shape, dtype=dtype, device=device) for dtype in dtypes]
        self.output = wp.empty(shape, dtype=wp.vec3, device=device)
        self.confidence = wp.empty(shape, dtype=wp.float32, device=device)

    def moved_bodies(self, body_q):
        moved = np.zeros(len(body_q), dtype=bool)
        if self.body_q is not None:
            moved = np.any(np.abs(body_q[:, :3] - self.body_q[:, :3]) > 1.0e-5, axis=1)
            q, previous = body_q[:, 3:], self.body_q[:, 3:]
            # A quaternion and its negation represent the same orientation.
            rotation = np.minimum(np.max(np.abs(q - previous), axis=1), np.max(np.abs(q + previous), axis=1))
            moved |= rotation > 1.0e-5
        return wp.array(moved, dtype=wp.bool, device=self.device)

    def update(self, color, aovs, camera, body_q, *, preserve_water_radiance=False):
        pose = _pose(camera)
        depth, normal, identity = (aovs[key] for key in ("depth", "normal", "reflection_id"))
        if preserve_water_radiance:
            if self.water_radiance is None:
                self.water_radiance = WaterRadiance(self.device, self.shape[0])
            self.water_radiance.update(color, aovs["radiance"], identity)
        else:
            self.water_radiance = None
        wp.launch(
            _accumulate,
            self.shape,
            inputs=[
                color,
                depth,
                normal,
                identity,
                *self.previous,
                *pose,
                *(self.pose or pose),
                *self.shape[1:],
                int(self.pose is not None),
                self.first_opaque_id,
            ],
            outputs=[self.output, self.confidence],
            device=self.device,
        )
        # The renderer reuses its guides. Keep owned snapshots and rotate the buffers we wrote.
        for target, source in zip(self.previous[1:4], (depth, normal, identity)):
            wp.copy(target, source)
        self.previous[0], self.output = self.output, self.previous[0]
        self.previous[4], self.confidence = self.confidence, self.previous[4]
        self.pose, self.body_q = pose, body_q.copy()
        return self.previous[0]


@wp.kernel(enable_backward=False)
def _average_settled_radiance(current: wp.array3d(dtype=wp.vec3), weight: float, average: wp.array3d(dtype=wp.vec3)):
    c, y, x = wp.tid()
    average[c, y, x] = wp.lerp(average[c, y, x], current[c, y, x], weight)


class SettledHistory:
    """Accumulate one independently sampled frame whenever the scene and camera hold still."""

    def __init__(self, device, shape, epoch):
        self.device, self.shape, self.epoch = device, shape, epoch
        self.pose = self.body_q = self.average = None
        self.samples = 0
        self.sequence = 0

    def seed(self, camera, body_q):
        pose = (
            tuple(camera["pos"]),
            tuple(camera["look_at"]),
            tuple(camera.get("up", (0, 0, 1))),
            camera["fov"],
        )
        if pose != self.pose or not np.array_equal(self.body_q, body_q):
            self.pose, self.body_q = pose, body_q.copy()
            self.samples = 0
            return 0
        self.sequence = self.sequence % 65_536 + 1
        return 7919 * self.sequence

    def update(self, color, aovs):
        if self.average is None:
            self.average = wp.empty(self.shape, dtype=wp.vec3, device=self.device)
        self.samples = min(self.samples + 1, 16)
        if self.samples == 1:
            wp.copy(self.average, color)
        else:
            wp.launch(
                _average_settled_radiance,
                self.shape,
                inputs=[color, 1.0 / self.samples],
                outputs=[self.average],
                device=self.device,
            )
        return self.average
