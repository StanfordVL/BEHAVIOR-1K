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

from omnigibson.render_backends.warp_renderer.ray_tracer import WATER_HISTORY_ID, camera_rotation, luminance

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


@wp.func
def cubic_weights(t: float) -> wp.vec4:
    tt = t * t
    return wp.vec4(
        -0.5 * t * (1.0 - t) * (1.0 - t),
        1.0 + tt * (1.5 * t - 2.5),
        t * (0.5 + t * (2.0 - 1.5 * t)),
        -0.5 * tt * (1.0 - t),
    )


@wp.struct
class _HistoryView:
    previous: wp.array3d(dtype=wp.vec3)
    past_depth: wp.array3d(dtype=float)
    past_normal: wp.array3d(dtype=wp.vec3)
    past_surface: wp.array3d(dtype=wp.int32)
    past_confidence: wp.array3d(dtype=float)
    output: wp.array3d(dtype=wp.vec3)
    confidence: wp.array3d(dtype=float)
    origin: wp.vec3
    rotation: wp.mat33
    fov: float
    old_origin: wp.vec3
    old_rotation: wp.mat33
    old_fov: float
    enabled: int
    gain: wp.array(dtype=float)


_HISTORY_VIEW_DTYPE = np.dtype(_HistoryView.numpy_dtype())


@wp.func
def accumulate_reflection_pixel(
    current: wp.array3d(dtype=wp.vec3),
    depth: wp.array3d(dtype=float),
    normal: wp.array3d(dtype=wp.vec3),
    surface: wp.array3d(dtype=wp.int32),
    view_history: _HistoryView,
    height: int,
    width: int,
    first_opaque_id: int,
    c: int,
    y: int,
    x: int,
):
    previous = view_history.previous
    past_depth = view_history.past_depth
    past_normal = view_history.past_normal
    past_surface = view_history.past_surface
    past_confidence = view_history.past_confidence
    output = view_history.output
    confidence = view_history.confidence
    origin = view_history.origin
    rotation = view_history.rotation
    fov = view_history.fov
    old_origin = view_history.old_origin
    old_rotation = view_history.old_rotation
    old_fov = view_history.old_fov
    enabled = view_history.enabled
    value = wp.vec3(current[c, y, x])
    output[0, y, x] = value
    confidence[0, y, x] = 0.0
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
            past_surface[0, j, i] == guide
            and wp.abs(past_depth[0, j, i] - distance) < depth_tolerance
            and wp.dot(past_normal[0, j, i], current_normal) > normal_threshold
        ):
            estimate = estimate + weight * previous[0, j, i]
            count = count + weight * past_confidence[0, j, i]
            weights = weights + weight
            if use_cubic:
                wt = wcx[bx + 1] * wcy[by + 1]
                cubic += wt * previous[0, j, i]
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
                past_surface[0, j, i] == guide
                and wp.abs(past_depth[0, j, i] - distance) < depth_tolerance
                and wp.dot(past_normal[0, j, i], current_normal) > normal_threshold
            ):
                use_cubic = False
                break
            wt = wcx[bx] * wcy[by]
            cubic += wt * previous[0, j, i]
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
    output[0, y, x] = wp.lerp(value, bounded, blend)
    confidence[0, y, x] = count


@wp.kernel(enable_backward=False)
def _accumulate(
    current: wp.array3d(dtype=wp.vec3),
    depth: wp.array3d(dtype=float),
    normal: wp.array3d(dtype=wp.vec3),
    surface: wp.array3d(dtype=wp.int32),
    records: wp.array(dtype=_HistoryView),
    height: int,
    width: int,
    first_opaque_id: int,
):
    c, y, x = wp.tid()
    accumulate_reflection_pixel(current, depth, normal, surface, records[c], height, width, first_opaque_id, c, y, x)


@wp.func
def save_reflection_pixel(
    depth: wp.array3d(dtype=float),
    normal: wp.array3d(dtype=wp.vec3),
    surface: wp.array3d(dtype=wp.int32),
    record: _HistoryView,
    c: int,
    y: int,
    x: int,
):
    record.past_depth[0, y, x] = depth[c, y, x]
    record.past_normal[0, y, x] = normal[c, y, x]
    record.past_surface[0, y, x] = surface[c, y, x]


@wp.kernel(enable_backward=False)
def _save_history(
    current: wp.array3d(dtype=wp.vec3),
    depth: wp.array3d(dtype=float),
    normal: wp.array3d(dtype=wp.vec3),
    surface: wp.array3d(dtype=wp.int32),
    records: wp.array(dtype=_HistoryView),
):
    c, y, x = wp.tid()
    record = records[c]
    save_reflection_pixel(depth, normal, surface, record, c, y, x)
    current[c, y, x] = record.output[0, y, x]


@wp.kernel(enable_backward=False)
def _update_water_gain(totals: wp.array(dtype=wp.vec3), views: wp.array(dtype=_HistoryView)):
    i = wp.tid()
    total = totals[i]
    record = views[i]
    if total[2] < 64.0:
        record.gain[0] = 1.0
        return
    relative = (total[0] - total[1]) / wp.max(total[1], 8.0 * total[2])
    ratio = 1.0 + 0.8 * wp.clamp(relative, -0.25, 0.50)
    record.gain[0] = wp.lerp(record.gain[0], ratio, 0.18)


@wp.kernel(enable_backward=False)
def _apply_water_gain(
    color: wp.array3d(dtype=wp.vec3), tags: wp.array3d(dtype=int), views: wp.array(dtype=_HistoryView)
):
    c, y, x = wp.tid()
    if tags[c, y, x] == WATER_HISTORY_ID:
        record = views[c]
        color[c, y, x] *= record.gain[0]


def _body_motion(current, previous):
    """Compare poses with an optional leading dimension for previous snapshots."""
    delta = np.moveaxis(np.abs(current - previous), -1, 0)
    translation = (delta[0] > 1.0e-5) | (delta[1] > 1.0e-5) | (delta[2] > 1.0e-5)
    # A quaternion and its negation represent the same orientation.
    opposite = np.moveaxis(np.abs(current[..., 3:] + previous[..., 3:]), -1, 0)
    difference = np.maximum(np.maximum(delta[3], delta[4]), np.maximum(delta[5], delta[6]))
    negated_difference = np.maximum(np.maximum(opposite[0], opposite[1]), np.maximum(opposite[2], opposite[3]))
    return translation | (np.minimum(difference, negated_difference) > 1.0e-5)


def body_motion_masks(current, snapshots):
    """Compute one motion mask per distinct camera snapshot."""
    masks = {}
    if None in snapshots:
        masks[None] = bytes(len(current))
    items = [(key, previous) for key, previous in snapshots.items() if key is not None]
    # Bound the temporary pose and difference arrays when many cameras have different histories.
    stride = max(1, 32_768 // max(1, len(current)))
    if len(items) <= 1 or stride == 1:
        masks.update((key, _body_motion(current, previous).tobytes()) for key, previous in items)
    else:
        for start in range(0, len(items), stride):
            keys, previous = zip(*items[start : start + stride], strict=True)
            rows = _body_motion(current, np.stack(previous))
            masks.update((key, row.tobytes()) for key, row in zip(keys, rows, strict=True))
    return masks


@wp.struct
class _BodyPoseSnapshot:
    poses: wp.array(dtype=wp.transform)


@wp.kernel(enable_backward=False)
def _compare_body_poses(
    current: wp.array(dtype=wp.transform),
    snapshots: wp.array(dtype=_BodyPoseSnapshot),
    masks: wp.array2d(dtype=wp.bool),
):
    view, body = wp.tid()
    previous = snapshots[view].poses
    if previous.shape[0] == 0:
        masks[view, body] = False
        return

    a, b = current[body], previous[body]
    position = wp.transform_get_translation(a) - wp.transform_get_translation(b)
    moved = wp.abs(position[0]) > 1.0e-5 or wp.abs(position[1]) > 1.0e-5 or wp.abs(position[2]) > 1.0e-5
    if not moved:
        q, p = wp.transform_get_rotation(a), wp.transform_get_rotation(b)
        same = wp.vec4(wp.abs(q[0] - p[0]), wp.abs(q[1] - p[1]), wp.abs(q[2] - p[2]), wp.abs(q[3] - p[3]))
        opposite = wp.vec4(wp.abs(q[0] + p[0]), wp.abs(q[1] + p[1]), wp.abs(q[2] + p[2]), wp.abs(q[3] + p[3]))
        same_error = wp.max(wp.max(same[0], same[1]), wp.max(same[2], same[3]))
        opposite_error = wp.max(wp.max(opposite[0], opposite[1]), wp.max(opposite[2], opposite[3]))
        # Match the CPU comparison when a quaternion component is undefined.
        moved = (
            not wp.isnan(wp.dot(same, same))
            and not wp.isnan(wp.dot(opposite, opposite))
            and wp.min(same_error, opposite_error) > 1.0e-5
        )
    masks[view, body] = moved


def device_body_motion_masks(current, previous):
    """Compare device snapshots in render batch order without copying their pose data."""
    snapshots = []
    for poses in previous:
        snapshot = _BodyPoseSnapshot()
        snapshot.poses = poses
        snapshots.append(snapshot)
    device = current.device
    masks = wp.empty((len(snapshots), len(current)), dtype=wp.bool, device=device)
    records = wp.array(snapshots, dtype=_BodyPoseSnapshot, device=device)
    wp.launch(_compare_body_poses, masks.shape, [current, records], [masks], device=device)
    return masks.flatten()


class ReflectionHistory:
    """Persistent history belongs to one camera resource and one renderer generation."""

    def __init__(self, device, shape, epoch, first_opaque_id=0x7FFFFFFF):
        self.device, self.shape, self.epoch = device, shape, epoch
        self.first_opaque_id = first_opaque_id
        self.pose = None
        self.body_q = None
        self.device_body_q = None
        self.water_gain = None
        self._view_template = None
        dtypes = (wp.vec3, wp.float32, wp.vec3, wp.int32, wp.float32)
        self.previous = [wp.empty(shape, dtype=dtype, device=device) for dtype in dtypes]
        self.output = self.confidence = None

    def body_motion(self, body_q):
        if self.body_q is None:
            return np.zeros(len(body_q), dtype=bool)
        return _body_motion(body_q, self.body_q)

    def moved_bodies(self, body_q):
        return wp.array(self.body_motion(body_q), dtype=wp.bool, device=self.device)

    def update(self, color, aovs, camera, body_q, *, preserve_water_radiance=False):
        return update_reflection_history(
            color, aovs, (self,), (camera,), body_q.copy(), preserve_water_radiance=preserve_water_radiance
        )


def _history_view_template(history, device, preserve_water_radiance):
    if history.output is None:
        history.output = wp.empty(history.shape, dtype=wp.vec3, device=device)
        history.confidence = wp.empty(history.shape, dtype=wp.float32, device=device)
    if preserve_water_radiance and history.water_gain is None:
        history.water_gain = wp.full(1, 1.0, dtype=wp.float32, device=device)
    if not preserve_water_radiance:
        history.water_gain = None
    gain = history.water_gain
    template = history._view_template
    if template is None or template[0] is not gain:
        view = _HistoryView()
        view.previous, view.past_depth, view.past_normal, view.past_surface, view.past_confidence = history.previous
        view.output, view.confidence, view.gain = history.output, history.confidence, gain
        template = history._view_template = gain, np.array(view.numpy_value(), dtype=_HISTORY_VIEW_DTYPE)
    return template[1]


def prepare_reflection_history(histories, cameras, device, *, preserve_water_radiance):
    """Upload reusable buffer descriptors with current and previous camera poses."""
    records = np.array(
        [_history_view_template(history, device, preserve_water_radiance) for history in histories],
        dtype=_HISTORY_VIEW_DTYPE,
    )
    # Rotating the dense buffers changes their addresses while preserving their shapes and strides.
    records["previous"]["data"] = [history.previous[0].ptr for history in histories]
    records["past_confidence"]["data"] = [history.previous[4].ptr for history in histories]
    records["output"]["data"] = [history.output.ptr for history in histories]
    records["confidence"]["data"] = [history.confidence.ptr for history in histories]
    positions = np.asarray([camera["pos"] for camera in cameras], dtype=np.float32)
    rotations = np.asarray([camera_rotation(camera) for camera in cameras], dtype=np.float32)
    tangents = np.asarray([math.tan(math.radians(camera["fov"]) * 0.5) for camera in cameras], dtype=np.float32)
    poses = list(zip(positions, rotations, tangents, strict=True))
    previous_poses = [history.pose or pose for history, pose in zip(histories, poses, strict=True)]
    old_positions, old_rotations, old_tangents = zip(*previous_poses, strict=True)
    records["origin"], records["rotation"], records["fov"] = positions, rotations, tangents
    records["old_origin"], records["old_rotation"], records["old_fov"] = old_positions, old_rotations, old_tangents
    records["enabled"] = [history.pose is not None for history in histories]
    return poses, wp.array(records, dtype=_HistoryView, device=device)


def apply_water_radiance(color, aovs, records):
    count, height, width = color.shape
    device = color.device
    stride = _TILE_WIDTH
    totals = wp.zeros(count, dtype=wp.vec3, device=device)
    tiles = (count, (height + stride - 1) // stride, (width + stride - 1) // stride)
    identity = aovs["reflection_id"]
    wp.launch(_measure, tiles, inputs=[aovs["radiance"], color, identity, stride], outputs=[totals], device=device)
    wp.launch(_update_water_gain, count, inputs=[totals, records], device=device)
    wp.launch(_apply_water_gain, color.shape, inputs=[color, identity, records], device=device)


def advance_reflection_history(histories, poses, body_q):
    for history, pose in zip(histories, poses, strict=True):
        history.previous[0], history.output = history.output, history.previous[0]
        history.previous[4], history.confidence = history.confidence, history.previous[4]
        history.pose = pose
        history.body_q = body_q
        history.device_body_q = None


def update_reflection_history(color, aovs, histories, cameras, body_q, *, preserve_water_radiance, write_buffers=None):
    """Reproject a camera batch while keeping each camera's history independent."""
    device = color.device
    if write_buffers is not None:
        write_limit = max(len(write_buffers), len(histories))
        for history in histories:
            if history.output is None and write_buffers:
                history.output, history.confidence = write_buffers.pop()
    poses, records = prepare_reflection_history(
        histories, cameras, device, preserve_water_radiance=preserve_water_radiance
    )
    depth, normal, identity = (aovs[key] for key in ("depth", "normal", "reflection_id"))
    _, height, width = color.shape
    if preserve_water_radiance:
        apply_water_radiance(color, aovs, records)
    wp.launch(
        _accumulate,
        color.shape,
        inputs=[color, depth, normal, identity, records, height, width, histories[0].first_opaque_id],
        device=device,
    )
    # Copy the guides before the renderer reuses them and swap in the new history.
    wp.launch(_save_history, color.shape, inputs=[color, depth, normal, identity, records], device=device)
    advance_reflection_history(histories, poses, body_q)
    if write_buffers is not None:
        # The new history stays with each camera. Later batches on this stream can write to the old buffers.
        for history in histories:
            if len(write_buffers) < write_limit:
                write_buffers.append((history.output, history.confidence))
            history.output = history.confidence = None
    return color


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
