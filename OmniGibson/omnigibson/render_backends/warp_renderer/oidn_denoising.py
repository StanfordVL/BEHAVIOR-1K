"""Denoise Warp-rendered HDR radiance and produce 8-bit camera images.

Bind the Intel Open Image Denoise (OIDN) 2.x C API through ctypes and pass it CUDA
buffers for radiance, albedo, and normals. The frame pipeline can preserve material
detail and apply temporal accumulation before tone mapping to RGB or RGBA.
The CUDA library is loaded from the active environment or the ``OIDN_LIBRARY`` override.
"""

import ctypes
import os
import sys
from collections import deque
from functools import cache, lru_cache
from pathlib import Path
from typing import NamedTuple

import warp as wp

from omnigibson.render_backends.warp_renderer.camera_geometry import (
    MIXED_CAMERA_TILE_PIXELS,
    build_mixed_camera_layout,
    mixed_camera_pixel,
)
from omnigibson.render_backends.warp_renderer.ray_tracer import tonemap_kernel, write_tonemapped_rgb
from omnigibson.render_backends.warp_renderer.temporal_accumulation import (
    _HistoryView,
    accumulate_reflection_pixel,
    advance_reflection_history,
    apply_water_radiance,
    prepare_reflection_history,
    save_reflection_pixel,
)

DEVICE_TYPE_CUDA = 3
FORMAT_FLOAT3 = 3
QUALITY = {"fast": 4, "balanced": 5, "high": 6}
SMALL_GRAPH_PIXEL_BUDGET = 1_500_000
SMALL_OIDN_IMAGE_PIXELS = 6_400


def _lib():
    path = Path(
        os.environ.get(
            "OIDN_LIBRARY", str(Path(sys.prefix) / "opt/oidn-2.5.1.x86_64.linux/lib/libOpenImageDenoise.so.2")
        )
    )
    if not path.is_file():
        raise RuntimeError(
            "Install the CUDA-enabled OIDN 2.5.1 Linux archive under sys.prefix/opt, or set OIDN_LIBRARY to libOpenImageDenoise.so.2"
        )
    lib = ctypes.CDLL(str(path))
    vp, cp, i, sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t
    lib.oidnNewCUDADevice.restype = vp
    lib.oidnNewCUDADevice.argtypes = [ctypes.POINTER(i), ctypes.POINTER(vp), i]
    lib.oidnCommitDevice.argtypes = [vp]
    lib.oidnGetDeviceError.restype = i
    lib.oidnGetDeviceError.argtypes = [vp, ctypes.POINTER(cp)]
    lib.oidnNewFilter.restype = vp
    lib.oidnNewFilter.argtypes = [vp, cp]
    lib.oidnSetSharedFilterImage.argtypes = [vp, cp, vp, i, sz, sz, sz, sz, sz]
    lib.oidnSetFilterBool.argtypes = [vp, cp, ctypes.c_bool]
    lib.oidnSetFilterInt.argtypes = [vp, cp, i]
    lib.oidnCommitFilter.argtypes = [vp]
    lib.oidnExecuteFilter.argtypes = [vp]
    lib.oidnExecuteFilterAsync.argtypes = [vp]
    lib.oidnSyncDevice.argtypes = [vp]
    lib.oidnReleaseFilter.argtypes = [vp]
    lib.oidnReleaseDevice.argtypes = [vp]
    return lib


class Denoiser:
    """Denoise an (N, H, W) vec3 radiance array with albedo + normal guides, writing into ``output``."""

    def __init__(self, device="cuda:0", quality="balanced"):
        self.lib = _lib()
        dev = wp.get_device(device)
        ids = (ctypes.c_int * 1)(dev.ordinal)
        streams = (ctypes.c_void_p * 1)(wp.get_stream(dev).cuda_stream)
        self.device = self.lib.oidnNewCUDADevice(ids, streams, 1)
        if not self.device:
            raise RuntimeError("OIDN could not create a CUDA device")
        self.lib.oidnCommitDevice(self.device)
        self._check()
        self.quality = QUALITY[quality]
        self.filters = {}

    def close(self):
        for f in self.filters.values():
            self.lib.oidnReleaseFilter(f)
        self.filters.clear()
        if self.device:
            self.lib.oidnReleaseDevice(self.device)
            self.device = None

    def _check(self):
        msg = ctypes.c_char_p()
        if self.lib.oidnGetDeviceError(self.device, ctypes.byref(msg)):
            raise RuntimeError(f"OIDN: {msg.value.decode() if msg.value else 'error'}")

    def __call__(self, color, albedo, normal, output):
        n, h, w = color.shape
        images = ((b"color", color), (b"albedo", albedo), (b"normal", normal), (b"output", output))
        for cam in range(n):
            self.lib.oidnExecuteFilter(self._filter(images, cam, w, h))
        self._check()
        return output

    def _filter(self, images, camera, width, height):
        key = (camera, height, width, *(array.ptr for _, array in images))
        if key not in self.filters:
            f = self.lib.oidnNewFilter(self.device, b"RT")
            offset = camera * height * width * 12
            for name, array in images:
                self.lib.oidnSetSharedFilterImage(f, name, array.ptr + offset, FORMAT_FLOAT3, width, height, 0, 0, 0)
            self.lib.oidnSetFilterBool(f, b"hdr", True)
            self.lib.oidnSetFilterInt(f, b"quality", self.quality)
            self.lib.oidnCommitFilter(f)
            self._check()
            self.filters[key] = f
        return self.filters[key]


class BatchDenoiser:
    """Share CUDA workers across cameras and optionally replay warmed OIDN filters."""

    def __init__(self, device, quality, workers=4, *, graph_workers=0):
        self.device, self.quality = device, quality
        self.worker_count, self.graph_workers = workers, graph_workers
        self.workers = []
        self.graphs = {}
        self._graph_candidates = {}
        self._graph_request = 0
        self._independent_graphs = True
        self._worker_shapes = set()
        self._graphs_stale = False
        self._recent_camera_counts = {}
        try:
            self._add_workers(workers)
        except Exception:
            self.close()
            raise

    def _add_workers(self, count):
        for _ in range(len(self.workers), count):
            stream = wp.Stream(self.device)
            with wp.ScopedStream(stream, sync_enter=False):
                self.workers.append((stream, Denoiser(device=self.device, quality=self.quality)))

    def camera_capacity(self, count, width, height, limit):
        """Reuse graphs across nearby counts when a capture repeatedly varies in size."""
        # Full batches already reuse their graph. Track only the changing final batch sizes.
        if not self.graph_workers or count < 8 or count == limit:
            return count
        resolution = (width, height)
        recent = self._recent_camera_counts.get(resolution)
        if recent is None:
            recent = self._recent_camera_counts[resolution] = deque(maxlen=12)
        recent.append(count)
        if len(set(recent)) < 6:
            return count
        capacity = min(limit, (count + 3) // 4 * 4)
        if capacity < 2 * self.graph_workers and capacity * width * height > SMALL_GRAPH_PIXEL_BUDGET:
            return count
        return capacity

    def __call__(self, color, albedo, normal, output):
        n, h, w = color.shape
        images = ((b"color", color), (b"albedo", albedo), (b"normal", normal), (b"output", output))
        main = wp.get_stream(color.device)
        # Larger graphs can keep twice as many workers busy with at least two views each.
        graph_workers = self.graph_workers
        if n >= 4 * graph_workers:
            graph_workers *= 2
        elif 8 <= n < 2 * graph_workers and n * h * w <= SMALL_GRAPH_PIXEL_BUDGET:
            # Replay short workloads without creating extra workers on the first capture.
            graph_workers = min(self.worker_count, graph_workers)
        capturing = main.is_capturing
        if graph_workers and n >= 2 * graph_workers and not capturing:
            if n >= 24 and h * w <= SMALL_OIDN_IMAGE_PIXELS:
                # Small images leave GPU capacity for more independent filters.
                graph_workers = max(graph_workers, min(n, 32 if n <= 64 else 48))
            key = (main.cuda_stream, color.shape, *(array.ptr for _, array in images))
            self._add_workers(graph_workers)
            self._run_graph(main, key, images, self._submit, (images, n, h, w, graph_workers))
            return output
        worker_count = self.worker_count
        if not capturing and n >= 2 * (self.graph_workers or len(self.workers)):
            # A graph cache miss can still use the workers already warmed by other shapes.
            worker_count = max(worker_count, min(len(self.workers), n // 2))
        self._submit(main, images, n, h, w, worker_count)
        return output

    def _clear_graphs(self):
        for stream in {entry[2] for entry in self.graphs.values()}:
            wp.synchronize_stream(stream)
        self.graphs.clear()
        self._graph_candidates.clear()
        self._graphs_stale = False

    def _prepare_worker_shapes(self, main, shapes):
        if shapes - self._worker_shapes:
            self._worker_shapes.update(shapes)
            # A new image size can resize OIDN worker scratch used by captured launches.
            self._graphs_stale = True
        if self._graphs_stale and not main.is_capturing:
            self._clear_graphs()

    def _run_graph(self, main, key, buffers, submit, args, *, independent=False):
        if self._graphs_stale:
            self._clear_graphs()
        self._graph_request += 1
        if key in self.graphs:
            entry = self.graphs.pop(key)
            self.graphs[key] = entry
            wp.capture_launch(entry[0], stream=main)
            return
        last_use = self._graph_candidates.pop(key, None)
        full = len(self.graphs) == 16
        # At capacity, wait for recent reuse so cycling layouts do not keep evicting graphs.
        if last_use is None or (full and self._graph_request - last_use > len(self.graphs)):
            submit(main, *args)
            if len(self._graph_candidates) == 32:
                del self._graph_candidates[next(iter(self._graph_candidates))]
            self._graph_candidates[key] = self._graph_request
            return
        # The previous use already committed these filters and allocated their scratch.
        wp.synchronize_stream(main)
        try:
            with wp.ScopedCapture(stream=main, force_module_load=False) as capture:
                submit(main, *args)
        except RuntimeError:
            if independent:
                self._independent_graphs = False
            else:
                self.graph_workers = 0
                self._graph_candidates.clear()
            submit(main, *args)
            return
        if full:
            oldest = next(iter(self.graphs))
            old_stream = self.graphs[oldest][2]
            if old_stream != main:
                wp.synchronize_stream(old_stream)
            del self.graphs[oldest]
        # Captured filters reference these exact buffer addresses.
        self.graphs[key] = capture.graph, buffers, main
        wp.capture_launch(capture.graph, stream=main)

    def _submit(self, main, images, n, h, w, worker_count):
        workers = self.workers[: min(n, worker_count)]
        self._prepare_worker_shapes(main, {(i, h, w) for i in range(len(workers))})
        ready = main.record_event()
        for stream, worker in workers:
            stream.wait_event(ready)
            worker._check()
        for cam in range(n):
            _, worker = workers[cam % len(workers)]
            worker.lib.oidnExecuteFilterAsync(worker._filter(images, cam, w, h))
        for stream, _ in workers:
            main.wait_stream(stream)

    def denoise_independent(self, inputs):
        """Distribute independent images across the workers, allowing different sizes."""
        main = wp.get_stream(self.device)
        if (
            self.graph_workers
            and self._independent_graphs
            and len(inputs) >= 2 * self.worker_count
            and not main.is_capturing
        ):
            # Keep large batches concurrent when there are at least two images per worker.
            worker_count = max(self.worker_count, self.graph_workers)
            if len(inputs) < 2 * worker_count:
                worker_count = self.worker_count
            self._add_workers(worker_count)
            key = (
                main.cuda_stream,
                worker_count,
                tuple((row[0].shape, *(array.ptr for array in row)) for row in inputs),
            )
            self._run_graph(main, key, inputs, self._submit_independent, (inputs, worker_count), independent=True)
        else:
            self._submit_independent(main, inputs, self.worker_count)

    def _submit_independent(self, main, inputs, worker_count):
        workers = self.workers[: min(worker_count, len(inputs))]
        self._prepare_worker_shapes(main, {(i % len(workers), *row[0].shape[1:]) for i, row in enumerate(inputs)})
        ready = main.record_event()
        try:
            for stream, worker in workers:
                stream.wait_event(ready)
                worker._check()
            for i, arrays in enumerate(inputs):
                _, worker = workers[i % len(workers)]
                _, height, width = arrays[0].shape
                images = tuple(zip((b"color", b"albedo", b"normal", b"output"), arrays, strict=True))
                worker.lib.oidnExecuteFilterAsync(worker._filter(images, 0, width, height))
        finally:
            for stream, _ in workers:
                main.wait_stream(stream)

    def close(self):
        for stream in {entry[2] for entry in self.graphs.values()}:
            wp.synchronize_stream(stream)
        for stream, worker in self.workers:
            wp.synchronize_stream(stream)
        self.graphs.clear()
        self._graph_candidates.clear()
        for _, worker in self.workers:
            worker.close()
        self.workers.clear()


def parse_preset(name):
    """``pt<N>_oidn`` / ``probe_oidn`` -> (warp preset, overrides).

    pt<N>: the path tracer at N spp. probe: baked probes for indirect light, with stochastic soft shadows and
    GGX-sampled glossy reflections (the noise OIDN removes).
    """
    base = name.removesuffix("_oidn")
    if base == "probe":
        return "probe_soft", dict(soft_shadows=1, glossy_sampling=1)
    return "pt4", dict(spp=int(base[2:]))


def warp_with_oidn(
    renderer,
    denoiser,
    cameras,
    width,
    height,
    preset,
    exposure,
    seed=0,
    *,
    rgba=False,
    postprocess=None,
    preserve_albedo_detail=False,
    camera_capacity=None,
    mixed_ray_batch=None,
    **overrides,
):
    """Return tonemapped pixels or a pending job for denoising with other cameras."""
    _, aovs = renderer.render(
        cameras,
        width,
        height,
        preset=preset,
        exposure=exposure,
        seed=seed,
        return_aovs=True,
        tonemap=False,
        denoise=0,
        camera_capacity=camera_capacity,
        mixed_ray_batch=mixed_ray_batch,
        **overrides,
    )
    shape = (len(cameras), height, width)
    filter_shape = aovs["radiance"].shape
    out = renderer._buffer("oidn", filter_shape, wp.vec3)
    color = aovs["radiance"]
    normal = aovs.get("filter_normal", aovs["normal"])
    scale = None
    if preserve_albedo_detail and "gloss" in aovs:
        from omnigibson.render_backends.warp_renderer.material_detail import remove_albedo_detail

        demodulated = renderer._buffer("demodulated", filter_shape, wp.vec3)
        scale = renderer._buffer("demodulated_scale", shape, wp.vec3)
        launch = wp.launch if mixed_ray_batch is None else mixed_ray_batch.after_trace
        launch(
            remove_albedo_detail,
            shape,
            inputs=[
                color,
                aovs["albedo"],
                aovs["reflection_id"],
                aovs["depth"],
                aovs["gloss"],
                renderer.mats.base.shape[0] ** 2,
            ],
            outputs=[demodulated, scale],
            device=renderer.device,
        )
        color = demodulated
    inputs = (color, aovs["albedo"], normal, out)
    if denoiser is None:
        return _DenoiseJob(inputs, aovs, scale, exposure, rgba)
    denoiser(*inputs)
    if filter_shape != shape:
        out = out[: shape[0]]
        aovs = {name: array[: shape[0]] if array.shape[0] != shape[0] else array for name, array in aovs.items()}
    return _finish_oidn(renderer, aovs, out, scale, postprocess, exposure, rgba)


def _finish_oidn(renderer, aovs, out, scale, postprocess, exposure, rgba):
    shape = out.shape
    if scale is not None:
        from omnigibson.render_backends.warp_renderer.material_detail import restore_albedo_detail

        wp.launch(restore_albedo_detail, shape, inputs=[out, scale], device=renderer.device)
    if postprocess is not None:
        out = postprocess(out, aovs)
    # An RGB sensor observation can outlive the next frame.
    ldr = (
        wp.empty((*shape, 4), dtype=wp.uint8, device=renderer.device)
        if rgba
        else renderer._buffer("ldr", (*shape, 3), wp.uint8)
    )
    # The ray tracer only writes nonzero gloss guides for materials with gloss textures.
    if "gloss" in aovs and renderer.has_gloss_textures:
        from omnigibson.render_backends.warp_renderer.material_detail import tonemap_gloss_detail

        tonemap_gloss_detail(renderer, out, aovs, exposure, ldr)
    elif "marker_glint" in aovs:
        from omnigibson.render_backends.warp_renderer.ray_tracer import tonemap_with_marker_glint

        wp.launch(
            tonemap_with_marker_glint,
            dim=shape,
            inputs=[out, aovs["marker_glint"], float(exposure)],
            outputs=[ldr],
            device=renderer.device,
        )
    else:
        wp.launch(tonemap_kernel, dim=shape, inputs=[out, float(exposure)], outputs=[ldr], device=renderer.device)
    return ldr


class _DenoiseJob(NamedTuple):
    inputs: tuple
    aovs: dict
    scale: wp.array | None
    exposure: float
    rgba: bool

    def views(self):
        """Split a trace batch into camera-local buffers for independent filters."""
        count = self.inputs[0].shape[0]
        if count == 1:
            return (self,)

        def select(array, index):
            return array[index : index + 1] if array is not None and array.shape[0] == count else array

        return tuple(
            self._replace(
                inputs=tuple(select(array, index) for array in self.inputs),
                aovs={name: select(array, index) for name, array in self.aovs.items()},
                scale=select(self.scale, index),
            )
            for index in range(count)
        )


@wp.struct
class _MixedRGBImage:
    color: wp.array3d(dtype=wp.vec3)
    depth: wp.array3d(dtype=float)
    normal: wp.array3d(dtype=wp.vec3)
    identity: wp.array3d(dtype=wp.int32)
    scale: wp.array3d(dtype=wp.vec3)
    glint: wp.array3d(dtype=wp.vec3)
    pixels: wp.array4d(dtype=wp.uint8)


# RGB and geometry use different group sizes, so each keeps its own cached layouts.
_mixed_rgb_layout = lru_cache(maxsize=8)(build_mixed_camera_layout)


@wp.kernel(enable_backward=False)
def _restore_mixed_albedo(
    images: wp.array(dtype=_MixedRGBImage), layout: wp.array(dtype=wp.vec3i), tiles: wp.array(dtype=wp.vec3i)
):
    index, lane = wp.tid()
    tile = tiles[index]
    image, size = images[tile[0]], layout[tile[0]]
    xy = mixed_camera_pixel(tile, lane)
    x, y = xy[0], xy[1]
    if x < size[0] and y < size[1] and image.scale.shape[0] > 0:
        image.color[0, y, x] = wp.cw_mul(image.color[0, y, x], image.scale[0, y, x])


@wp.kernel(enable_backward=False)
def _accumulate_mixed_reflections(
    images: wp.array(dtype=_MixedRGBImage),
    layout: wp.array(dtype=wp.vec3i),
    tiles: wp.array(dtype=wp.vec3i),
    records: wp.array(dtype=_HistoryView),
    first_opaque_id: int,
):
    index, lane = wp.tid()
    tile = tiles[index]
    view = tile[0]
    image, size = images[view], layout[view]
    xy = mixed_camera_pixel(tile, lane)
    x, y = xy[0], xy[1]
    if x < size[0] and y < size[1]:
        accumulate_reflection_pixel(
            image.color,
            image.depth,
            image.normal,
            image.identity,
            records[view],
            size[1],
            size[0],
            first_opaque_id,
            0,
            y,
            x,
        )


@cache
def _mixed_finish_kernel(tonemap):
    @wp.kernel(enable_backward=False, module="unique")
    def finish(
        images: wp.array(dtype=_MixedRGBImage),
        layout: wp.array(dtype=wp.vec3i),
        tiles: wp.array(dtype=wp.vec3i),
        records: wp.array(dtype=_HistoryView),
        track_reflections: bool,
        exposure: float,
    ):
        index, lane = wp.tid()
        tile = tiles[index]
        view = tile[0]
        image, size = images[view], layout[view]
        xy = mixed_camera_pixel(tile, lane)
        x, y = xy[0], xy[1]
        if x >= size[0] or y >= size[1]:
            return
        rgb = image.color[0, y, x]
        if track_reflections:
            record = records[view]
            save_reflection_pixel(image.depth, image.normal, image.identity, record, 0, y, x)
            rgb = record.output[0, y, x]
            if wp.static(not tonemap):
                image.color[0, y, x] = rgb
        if wp.static(tonemap):
            if image.glint.shape[0] > 0:
                rgb += image.glint[0, y, x]
            write_tonemapped_rgb(rgb * exposure, 0, y, x, image.pixels)

    wp.set_module_options({"fast_math": True}, module=finish.module)
    return finish


def finish_mixed_rgb(renderer, jobs, resolutions, histories, cameras, body_q):
    """Restore material detail, reproject history and tone map cameras at their own image sizes."""
    device = renderer.device
    layout, tiles, pixel_count = _mixed_rgb_layout(resolutions, str(device))
    dim = (len(tiles), MIXED_CAMERA_TILE_PIXELS)
    channels = 4 if jobs[0].rgba else 3
    # Gloss features need a neighborhood fit after reprojection.
    fuse_tonemap = not (renderer.has_gloss_textures and "gloss" in jobs[0].aovs)
    pixels = wp.empty(channels * pixel_count, dtype=wp.uint8, device=device) if fuse_tonemap else None
    views = []
    images = []
    offset = 0
    for job in jobs:
        image = _MixedRGBImage()
        image.color = job.inputs[-1]
        image.depth, image.normal = job.aovs["depth"], job.aovs["normal"]
        image.identity, image.glint = job.aovs.get("reflection_id"), job.aovs.get("marker_glint")
        image.scale = job.scale
        if pixels is not None:
            shape = (*image.color.shape, channels)
            end = offset + shape[1] * shape[2] * channels
            image.pixels = pixels[offset:end].reshape(shape)
            views.append(image.pixels)
            offset = end
        images.append(image)

    inputs = [wp.array(images, dtype=_MixedRGBImage, device=device), layout, tiles]
    if any(job.scale is not None for job in jobs):
        wp.launch(_restore_mixed_albedo, dim, inputs=inputs, device=device)
    records = None
    if histories:
        has_water = renderer.w_mesh is not None
        history_poses, records = prepare_reflection_history(
            histories, cameras, device, preserve_water_radiance=has_water
        )
        if has_water:
            # Each water gain still uses the original reduction order for that image.
            for i, job in enumerate(jobs):
                apply_water_radiance(job.inputs[-1], job.aovs, records[i : i + 1])
        wp.launch(
            _accumulate_mixed_reflections, dim, inputs=[*inputs, records, histories[0].first_opaque_id], device=device
        )
    if fuse_tonemap or histories:
        wp.launch(
            _mixed_finish_kernel(fuse_tonemap),
            dim,
            inputs=[*inputs, records, bool(histories), jobs[0].exposure],
            device=device,
        )
    if histories:
        advance_reflection_history(histories, history_poses, body_q)
    if fuse_tonemap:
        return views
    return [_finish_oidn(renderer, job.aovs, job.inputs[-1], None, None, job.exposure, job.rgba) for job in jobs]
