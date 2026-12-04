"""Preserve the sampled mean luminance of water through denoising."""

import warp as wp

from omnigibson.render_backends.warp_renderer.renderer import WATER_HISTORY_ID, luminance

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
