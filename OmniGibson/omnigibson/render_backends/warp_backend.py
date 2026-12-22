"""CUDA Warp path tracing with OIDN, RGB sensors, and an optional standalone viewer.

Supports Newton rigid geometry and reconstructed water surfaces. Materials and lights are extracted when the model is
rebuilt. Registered toggle markers also track their authored display colors during capture.
"""

import math
import time
from collections import defaultdict
from contextlib import contextmanager
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch as th
import warp as wp
from scipy.spatial import cKDTree

import omnigibson.lazy as lazy
from omnigibson.macros import create_module_macros, gm
from omnigibson.object_states.toggle import ToggledOn
from omnigibson.render_backends.null_backend import NullRenderBackend
from omnigibson.render_backends.warp_renderer import camera_geometry, ray_tracer
from omnigibson.render_backends.warp_renderer.camera_geometry import (
    MODALITIES,
    SEGMENTATION,
    SEMANTIC,
    CameraLabels,
)
from omnigibson.render_backends.warp_renderer.oidn_denoising import (
    BatchDenoiser,
    Denoiser,
    finish_mixed_rgb,
    warp_with_oidn,
)
from omnigibson.render_backends.warp_renderer.rgb_reconstruction import Reconstruction
from omnigibson.render_backends.warp_renderer.temporal_accumulation import (
    ReflectionHistory,
    SettledHistory,
    body_motion_masks,
    device_body_motion_masks,
    update_reflection_history,
)
from omnigibson.render_backends.warp_renderer.viewer.modality_preview import modality_preview
from omnigibson.render_backends.warp_renderer.viewer.selection import ViewerSelection
from omnigibson.sensors.vision_sensor import VisionSensor
from omnigibson.utils.transform_utils import mat2quat, quat2mat
from omnigibson.utils.ui_utils import PygletKeyboard
from omnigibson.utils.usd_utils import get_world_pose

m = create_module_macros(module_path=__file__)
_SENSOR_NAMES = {raw: name for name, raw in VisionSensor.RAW_SENSOR_TYPES.items()}

# Camera sampling and denoising.
m.ADAPTIVE_RGB = False
# Output pixels per traced pixel along each axis. Use 2.0 for finer detail or 2.5 for higher throughput.
m.ADAPTIVE_RGB_SCALE = 2.5
m.SAMPLES_PER_PIXEL = 1
m.OIDN_QUALITY = "fast"
m.REFLECTION_HISTORY = True
m.SETTLED_ACCUMULATION = False
m.KIT_REFLECTION_BUDGET = True
m.GLOSSY_DIRECT_RESAMPLING = True
m.MAX_OPAQUE_BOUNCES = 3
m.WATER_MAX_PATH_DEPTH = 16
m.CAMERA_BATCH_SIZE = 12
m.CAMERA_BATCH_PIXEL_BUDGET = 2_800_000

# The CPU is cheaper for a shared snapshot or a small set of pose comparisons.
_GPU_MOTION_MASK_MIN_PAIRS = 32_768

# Lighting calibration and material defaults.
m.EXPOSURE = 0.0007717915155850135
m.AMBIENT_FILL = 252.41887257095584
m.AMBIENT_FALLBACK = 160.0
m.WATER_ROUGHNESS = 0.12
m.APPROXIMATE_PANE_SHADOWS = True


class _CameraLayoutTrial:
    """Compare RGB layouts using events from ordinary captures."""

    def __init__(self, pack_sizes=(1, 4, 8), *, warmup_layout=None):
        self.pack_sizes = pack_sizes
        self.warmup_layout = pack_sizes[0] if warmup_layout is None else warmup_layout
        self.frames = 0
        self.observations = 0
        self.samples = {size: [] for size in self.pack_sizes}
        self.pack_size = None
        self.pending = None

    def begin(self, stream):
        baseline = self.pack_sizes[0]
        if stream.is_capturing:
            return baseline, None
        self.frames += 1
        # Warm the batch before trying its candidate layouts.
        if self.frames <= 16:
            return self.warmup_layout, None
        if self.pending is not None:
            pack_size, start, end = self.pending
            if not end.is_complete:
                return self.warmup_layout, None
            self.pending = None
            self.observations += 1
            # Warm each layout and its input buffers before collecting timings.
            if self.observations > 2 * len(self.pack_sizes):
                self.samples[pack_size].append(wp.get_event_elapsed_time(start, end, synchronize=False))
                if min(map(len, self.samples.values())) == 6:
                    timings = {size: median(samples) for size, samples in self.samples.items()}
                    self.pack_size = baseline
                    for size in self.pack_sizes[1:]:
                        if timings[size] < 0.97 * timings[self.pack_size]:
                            self.pack_size = size
        if self.pack_size is not None:
            return self.pack_size, None
        pack_size = self.pack_sizes[self.observations % len(self.pack_sizes)]
        return pack_size, stream.record_event(wp.Event(stream.device, enable_timing=True))

    def end(self, stream, pack_size, start):
        if start is not None:
            self.pending = pack_size, start, stream.record_event(wp.Event(stream.device, enable_timing=True))


def _packed_batch_candidate(camera_count, batch_size, pack_size):
    tail = camera_count % batch_size
    wider = batch_size + (-batch_size) % pack_size
    # A wider wave can replace a full and a partial scratch shape without increasing their combined size.
    if (
        tail
        and batch_size < wider <= batch_size + batch_size // 3
        and wider + camera_count % wider <= batch_size + tail
        and (camera_count + wider - 1) // wider < (camera_count + batch_size - 1) // batch_size
    ):
        return wider
    return batch_size


def _group_nearby_cameras(
    positions, directions, order, *, rotations=None, fields_of_view=None, aspect=1.0, pack_size=4
):
    if fields_of_view is not None and np.ptp(fields_of_view) > 0:
        # Group cameras with similar projected footprints. The scaled axes summarize the spread of a
        # 4-by-4 grid on the frustum plane and account for the image aspect ratio.
        distance = 3.0
        spread = (distance * math.sqrt(5.0) / 4.0) * np.tan(np.deg2rad(fields_of_view) * 0.5)
        views = np.column_stack(
            (
                positions,
                2.0 * directions,
                positions + distance * directions,
                (aspect * spread[:, None]) * rotations[:, :, 0],
                spread[:, None] * rotations[:, :, 1],
            )
        )
        neighbor_count = 20
    else:
        views = np.column_stack((positions, positions + 2.0 * directions))
        neighbor_count = 16
    neighbor_count = min(len(order), max(neighbor_count, 2 * pack_size))
    tree = cKDTree(views)
    # A full warp uses few pack leaders, so query only those cameras.
    neighbors = None if pack_size == 32 else tree.query(views, k=neighbor_count)[1]
    peers = pack_size - 1
    grouped = []
    used = np.zeros(len(order), dtype=bool)
    for camera in order:
        if used[camera]:
            continue
        used[camera] = True
        nearby = tree.query(views[camera], k=neighbor_count)[1] if neighbors is None else neighbors[camera]
        nearby = nearby[~used[nearby]][:peers]
        if len(nearby) < peers:
            available = np.flatnonzero(~used)
            nearby = available
            if len(available) > peers:
                offsets = views[available] - views[camera]
                distances = np.einsum("ij,ij->i", offsets, offsets)
                nearby = available[np.argpartition(distances, peers - 1)[:peers]]
        grouped.append(camera)
        grouped.extend(nearby)
        used[nearby] = True
    return grouped


class WarpRenderBackend(NullRenderBackend):
    supports_camera_capture = True
    requires_physics_visual_shapes = False

    def __init__(self, sim=None):
        super().__init__(sim)
        if gm.PHYSICS_BACKEND != "newton":
            raise ValueError("Warp rendering currently requires the Newton physics backend.")
        self._model = self._renderer = self._denoiser = self._viewer = None
        self._batch_denoiser = None
        self._rgb_trace_graphs = None
        self._camera_layout_trials = {}
        self._history_write_buffers = defaultdict(list)
        self._geometry_stream = None
        self._batched_rgb = None
        self._batched_geometry = None
        self._selection = self._selected_path = None
        self._selection_bounds = None
        self._last_frame_time = None
        self._viewer_resource = SimpleNamespace(history=None)
        self._keyboard = PygletKeyboard()
        self._auto_viewer_cameras = True
        self._viewer_cameras = {}
        self._viewer_camera_frames = {}
        self._closed = False
        self._view_distance = 3.0
        self.adaptive_rgb = m.ADAPTIVE_RGB
        self.adaptive_rgb_scale = m.ADAPTIVE_RGB_SCALE
        self.reflection_history = m.REFLECTION_HISTORY
        self.settled_accumulation = m.SETTLED_ACCUMULATION
        self.kit_reflection_budget = m.KIT_REFLECTION_BUDGET
        self.glossy_direct_resampling = m.GLOSSY_DIRECT_RESAMPLING
        self._history_epoch = 0
        self._body_q = None
        self._water_surface_revision = None
        self._water_body_q = None
        self._water_spans = ()
        self._camera_labels = None
        self._camera_optics = {}
        self._camera_optics_listener = None
        self._marker_colors = {}

    def setup_viewer_camera(self, viewer_width, viewer_height):
        # A real VisionSensor keeps existing examples' viewer-camera pose API working.
        super().setup_viewer_camera(viewer_width, viewer_height)
        # Widen only the navigation camera to a 60-degree vertical field of view.
        self.sim.viewer_camera.focal_length = (
            self.sim.viewer_camera.horizontal_aperture * viewer_height / viewer_width / (2 * math.tan(math.radians(30)))
        )

    def focus_viewer_camera(self, target):
        """Aim the navigation camera at a world-space target and use it as the orbit pivot."""
        sensor = self.sim.viewer_camera
        position, _ = sensor.get_position_orientation()
        target = th.as_tensor(target, dtype=position.dtype, device=position.device)
        self._view_distance = float(th.linalg.vector_norm(position - target))
        rotation = ray_tracer.look_at_rotation(position.cpu().numpy(), target.cpu().numpy())
        sensor.set_position_orientation(
            position=position,
            orientation=mat2quat(th.as_tensor(rotation, dtype=position.dtype, device=position.device)),
        )

    def _ensure_renderer(self):
        # USD extraction imports pxr, which must wait until Kit has selected its USD runtime.
        from omnigibson.render_backends.warp_renderer.usd_scene_extraction import extract_scene

        physics = self.sim.physics_backend
        model = physics._model
        state = physics._state_0
        if model is None or state is None:
            return False
        if model is not self._model:
            if self._denoiser is not None:
                self._denoiser.close()
            if self._batch_denoiser is not None:
                self._batch_denoiser.close()
                self._batch_denoiser = None
            self._renderer = self._denoiser = None
            self._rgb_trace_graphs = None
            self._camera_layout_trials.clear()
            self._history_write_buffers.clear()
            self._selection = None
            self._selection_bounds = None
            self._camera_labels = None
            labels = [""] * model.body_count
            for path, index in physics._path_body_map.items():
                labels[index] = path
            marker_paths = {
                marker.prim_path for row in (ToggledOn.visual_markers or ()) for marker in row if marker is not None
            }
            scene = extract_scene(self.sim.stage, labels, marker_paths=marker_paths)
            # Rendering stays on CUDA even if an example runs its physics on the CPU.
            device = model.device
            device = device if device.is_cuda else "cuda:0"
            self._renderer = ray_tracer.WarpRenderer(
                scene,
                device=device,
                ambient=m.AMBIENT_FALLBACK,
                scene_paths=tuple(scene.prim_path for scene in self.sim.scenes),
                water_roughness=m.WATER_ROUGHNESS,
                approximate_pane_shadows=m.APPROXIMATE_PANE_SHADOWS,
            )
            self._marker_colors = {
                index: (
                    self.sim.stage.GetPrimAtPath(path).GetAttribute("primvars:displayColor"),
                    scene.materials[index].base_color,
                )
                for path, index in scene.marker_materials.items()
            }
            self._model = model
            self._water_surface_revision = None
            self._water_body_q = None
            self._water_spans = ()
            self._history_epoch += 1
        self._body_q = state.body_q.numpy() if state.body_q is not None else np.empty((0, 7), dtype=np.float32)
        self._renderer.set_body_q(self._body_q)
        self._sync_marker_colors()
        return True

    def _sync_water_surface(self, water_mesh):
        if self.sim is None:
            return
        physics = self.sim.physics_backend
        if not physics._mpm_in_place and physics._fluid_solver is None and self._renderer.w_mesh is None:
            return
        revision = physics._fluid_surface_revision
        spans = ()
        if water_mesh is None:
            # Newton also clips the isosurface against moving rigid colliders.
            if revision == self._water_surface_revision and np.array_equal(self._body_q, self._water_body_q):
                return
            # TODO: Reconstruct other fluid systems with their own materials and segmentation labels.
            surfaces = {
                path: mesh
                for path, mesh in physics.get_fluid_surface_meshes(system="water").items()
                if mesh is not None
            }
            spans = tuple((path, mesh[1].size // 3) for path, mesh in surfaces.items())
            if len(surfaces) == 1:
                water_mesh = next(iter(surfaces.values()))
            elif surfaces:
                points, indices, normals = [], [], []
                offset = 0
                for vertices, triangles, vertex_normals in surfaces.values():
                    points.append(vertices.numpy())
                    indices.append(triangles.numpy().ravel() + offset)
                    normals.append(vertex_normals.numpy())
                    offset += len(vertices)
                water_mesh = tuple(np.concatenate(arrays) for arrays in (points, indices, normals))
        had_water = self._renderer.w_mesh is not None
        if water_mesh is not None:
            self._renderer.set_water(*water_mesh, spans=spans)
        elif had_water:
            self._renderer.set_water(None, None)
        if had_water != (self._renderer.w_mesh is not None):
            self._history_epoch += 1
        self._water_spans = (spans or ((None, len(self._renderer.geo.w_idx) // 3),)) if self._renderer.w_mesh else ()
        self._water_surface_revision = revision
        self._water_body_q = self._body_q.copy()

    def _sync_marker_colors(self):
        updates = {}
        for index, (attribute, previous) in self._marker_colors.items():
            display = attribute.Get()
            if display:
                color = tuple(display[0])
                if color != previous:
                    self._marker_colors[index] = (attribute, color)
                    updates[index] = color
        if updates:
            self._renderer.set_material_colors(updates)
            self._history_epoch += 1

    def _camera_parameters(self, path, width, height):
        position, orientation = get_world_pose(path)
        rotation = quat2mat(orientation).cpu().numpy()
        position = position.cpu().numpy()
        prim = self.sim.stage.GetPrimAtPath(path)
        return self._camera_description(
            path,
            position,
            position - rotation[:, 2],
            rotation[:, 1],
            width,
            height,
            prim.GetAttribute("focalLength").Get(),
            prim.GetAttribute("horizontalAperture").Get(),
        )

    @staticmethod
    def _camera_description(path, position, target, up, width, height, focal, aperture):
        return dict(
            prim_path=path,
            pos=position,
            look_at=target,
            up=up,
            fov=math.degrees(2 * math.atan(aperture / (2 * focal) * height / width)),
        )

    def _on_camera_optics_changed(self, notice, stage):
        if not self._camera_optics:
            return
        names = {"focalLength", "horizontalAperture", "clippingRange"}
        for path in notice.GetResyncedPaths():
            if not path.IsPropertyPath():
                self._camera_optics.clear()
                return
            if path.name in names:
                self._camera_optics.pop(path.GetPrimPath().pathString, None)
        for path in notice.GetChangedInfoOnlyPaths():
            if path.IsPropertyPath() and path.name in names:
                self._camera_optics.pop(path.GetPrimPath().pathString, None)

    def _cached_camera_optics(self, resource):
        # Lens and clipping settings usually persist while the camera pose changes each frame.
        if self._camera_optics_listener is None:
            self._camera_optics_listener = lazy.pxr.Tf.Notice.Register(
                lazy.pxr.Usd.Notice.ObjectsChanged, self._on_camera_optics_changed, self.sim.stage
            )
        path = resource.prim_path
        if path not in self._camera_optics:
            self._camera_optics[path] = resource.focal.Get(), resource.aperture.Get(), tuple(resource.clipping.Get())
        return self._camera_optics[path]

    def _batch_camera_parameters(self, resources, body_q):
        for resource in resources:
            if resource.prim is None:
                prim = self.sim.stage.GetPrimAtPath(resource.prim_path)
                resource.prim = prim
                # Keep the USD handles and read current values on each capture.
                resource.focal = prim.GetAttribute("focalLength")
                resource.aperture = prim.GetAttribute("horizontalAperture")
                resource.clipping = prim.GetAttribute("clippingRange")
        if th.device(self.sim.device).type != "cuda":
            return {id(r): self._camera_parameters(r.prim_path, *r.resolution) for r in resources}
        prims = [r.prim for r in resources]
        matrices = self.sim.physics_backend.get_world_transforms_with_scale(prims, body_q)
        # Use the same USD scale removal and quaternion order as get_world_pose.
        positions = np.asarray([matrix.ExtractTranslation() for matrix in matrices], dtype=np.float32)
        quaternions = [matrix.RemoveScaleShear().ExtractRotationQuat() for matrix in matrices]
        orientations = th.tensor(
            [(*q.GetImaginary(), q.GetReal()) for q in quaternions], dtype=th.float32, device=self.sim.device
        )
        rotations = quat2mat(orientations, scalar_norm=True).cpu().numpy()
        targets = positions - rotations[:, :, 2]
        up_vectors = rotations[:, :, 1]
        return {
            id(resource): self._camera_description(
                resource.prim_path,
                position,
                target,
                up,
                *resource.resolution,
                *self._cached_camera_optics(resource)[:2],
            )
            for resource, position, target, up in zip(resources, positions, targets, up_vectors, strict=True)
        }

    def _capture(self, camera, width, height, *, water_mesh=None):
        if not self.reflection_history and not self.adaptive_rgb:
            self._viewer_resource.history = None
        pixels = self._render_pixels(camera, width, height, resource=self._viewer_resource, water_mesh=water_mesh)
        return np.zeros((height, width, 3), dtype=np.uint8) if pixels is None else pixels.numpy()[0]

    def _prepare_camera_geometry(self, resource, water_mesh=None):
        observation = getattr(resource, "observation", None)
        if observation is not None and observation.ready is not None:
            return observation.ready
        ready = self._ensure_renderer()
        if ready:
            self._sync_water_surface(water_mesh)
        if observation is not None:
            observation.ready = ready
        return ready

    def _render_pixels(self, camera, width, height, *, rgba=False, resource=None, water_mesh=None):
        if not self._prepare_camera_geometry(resource, water_mesh):
            return None
        if self.adaptive_rgb:
            return self._reconstruct_rgb([resource], [camera], width, height, rgba)
        if self._denoiser is None:
            self._denoiser = Denoiser(device=self._renderer.device, quality=m.OIDN_QUALITY)
        options = {}
        has_water = self._renderer.w_mesh is not None
        if resource is not None and self.reflection_history:
            history = self._camera_history(resource, width, height)
            options["reflection_history_bodies"] = history.moved_bodies(self._body_q)
            options["postprocess"] = lambda color, aovs: history.update(
                color, aovs, camera, self._body_q, preserve_water_radiance=has_water
            )
        seed = 0
        if resource is not None:
            if self.settled_accumulation and not has_water:
                shape = (1, height, width)
                settled = getattr(resource, "settled_history", None)
                if settled is None or settled.shape != shape or settled.epoch != self._history_epoch:
                    settled = resource.settled_history = SettledHistory(
                        self._renderer.device, shape, self._history_epoch
                    )
                seed = settled.seed(camera, self._body_q)
                if seed:
                    if self.reflection_history:
                        # A moving frame always starts a fresh reprojection history after accumulation.
                        resource.history.pose = resource.history.body_q = None
                    options["postprocess"] = settled.update
            else:
                resource.settled_history = None
        return self._render_camera_rgb([camera], width, height, self._denoiser, seed=seed, rgba=rgba, **options)

    def _camera_history(self, resource, width, height):
        shape = (1, height, width)
        history = resource.history
        if history is None or history.shape != shape or history.epoch != self._history_epoch:
            material_count = self._renderer.mats.base.shape[0]
            history = resource.history = ReflectionHistory(
                self._renderer.device, shape, self._history_epoch, first_opaque_id=material_count**2
            )
        return history

    def _render_camera_rgb(self, cameras, width, height, denoiser, *, seed=0, rgba=True, **options):
        if self._renderer.w_mesh is not None:
            # Fluid geometry can require more interfaces before a ray reaches an opaque surface.
            options.update(
                max_depth=m.WATER_MAX_PATH_DEPTH,
                clear_surface_guides=True,
                water_receiver_guides=True,
                split_primary_water=True,
                filter_water_fireflies=True,
            )
        return warp_with_oidn(
            self._renderer,
            denoiser,
            cameras,
            width,
            height,
            preset="pt4",
            exposure=m.EXPOSURE,
            seed=seed,
            spp=m.SAMPLES_PER_PIXEL,
            max_opaque_bounces=m.MAX_OPAQUE_BOUNCES,
            preserve_albedo_detail=True,
            early_roulette=True,
            polished_light_hits=True,
            rgba=rgba,
            ambient_fill=m.AMBIENT_FILL,
            kit_reflection_budget=self.kit_reflection_budget,
            glossy_direct_resampling=self.glossy_direct_resampling,
            third_bounce_survival=0.14,
            optical_bounce_survival=0.66,
            marker_reflections=True,
            **options,
        )

    @contextmanager
    def camera_batch_observation(self, sensors):
        if self._batched_rgb is not None or self.settled_accumulation:
            yield
            return
        rgb_resources = {}
        groups = defaultdict(dict)
        resources = {}
        for sensor in sensors:
            if not isinstance(sensor, VisionSensor) or not sensor.initialized:
                continue
            resource = sensor._render_product
            key = id(resource)
            modalities = sensor.modalities
            if "rgb" in modalities:
                rgb_resources[key] = resource
                resources[key] = resource
                if len(modalities) == 1:
                    continue
            geometry = frozenset(MODALITIES.intersection(sensor.raw_sensor_types[m] for m in modalities))
            if geometry:
                groups[resource.resolution, geometry][key] = resource
                resources[key] = resource
        if len(resources) < 2 or not self._prepare_camera_geometry(None):
            yield
            return
        body_q = self._body_q.copy()
        camera_parameters = self._batch_camera_parameters(resources.values(), body_q)
        cameras = tuple(camera_parameters.values())
        positions, targets, up_vectors = ([camera[key] for camera in cameras] for key in ("pos", "look_at", "up"))
        # RGB rays, temporal history, and geometry rays share the capture's camera basis.
        rotations = ray_tracer.look_at_rotation(positions, targets, up_vectors).astype(np.float32)
        for camera, rotation in zip(cameras, rotations, strict=True):
            camera["ray_rotation"] = rotation
        device = self._renderer.device
        reads_visibility = any(modalities.intersection(SEGMENTATION) for _, modalities in groups)
        overlap = (rgb_resources or not reads_visibility) and wp.get_device(self.sim.device) == device
        main_stream = wp.get_stream(device) if overlap else None
        geometry_stream = None
        try:
            if main_stream is not None:
                if groups and rgb_resources:
                    if self._geometry_stream is None or self._geometry_stream.device != device:
                        self._geometry_stream = wp.Stream(device)
                    geometry_stream = self._geometry_stream
                    # Both streams consume the scene updates already queued on the RGB stream.
                    geometry_stream.wait_stream(main_stream)
                self._batched_rgb = self._capture_rgb_batches(
                    rgb_resources.values(), camera_parameters, body_q, wait=False
                )
                if geometry_stream is None:
                    self._batched_geometry = self._capture_geometry_batches(groups, camera_parameters) if groups else {}
                else:
                    with wp.ScopedStream(geometry_stream, sync_enter=False, sync_exit=False):
                        self._batched_geometry = self._capture_geometry_batches(groups, camera_parameters)
                # Only segmentation visibility needs to reach the CPU before observation collection.
                if geometry_stream is not None and reads_visibility:
                    wp.synchronize_stream(geometry_stream)
                    geometry_stream = None
                torch_stream = th.cuda.current_stream(self.sim.device)
                for stream in (main_stream, geometry_stream):
                    if stream is not None:
                        warp_stream = wp.stream_to_torch(stream)
                        if torch_stream != warp_stream:
                            torch_stream.wait_stream(warp_stream)
            else:
                self._batched_geometry = self._capture_geometry_batches(groups, camera_parameters) if groups else {}
                self._batched_rgb = self._capture_rgb_batches(rgb_resources.values(), camera_parameters, body_q)
                if self._batched_geometry and not self._batched_rgb:
                    wp.synchronize_stream(device)
            yield
        finally:
            try:
                if geometry_stream is not None:
                    wp.synchronize_stream(geometry_stream)
                if main_stream is not None:
                    wp.synchronize_stream(main_stream)
            finally:
                self._batched_rgb = self._batched_geometry = None

    @staticmethod
    def _camera_batch_size(width, height, *, camera_limit=None):
        # Amortize launches over more small images within a bounded amount of scratch space.
        camera_limit = 8 * m.CAMERA_BATCH_SIZE if camera_limit is None else camera_limit
        return max(1, min(camera_limit, m.CAMERA_BATCH_PIXEL_BUDGET // (width * height)))

    def _capture_geometry_batches(self, groups, camera_parameters):
        stage = self.sim.stage
        meters_per_unit = lazy.pxr.UsdGeom.GetStageMetersPerUnit(stage)
        torch_output = wp.get_device(self.sim.device) == self._renderer.device
        mixed = defaultdict(list)
        if torch_output:
            for (_, modalities), group in groups.items():
                if len(group) == 1:
                    mixed[modalities].extend(group.values())
        observations = {}
        for (resolution, modalities), group in groups.items():
            if len(group) == 1 and len(mixed.get(modalities, ())) > 1:
                continue
            labels = self._geometry_labels(modalities)
            resources = list(group.values())
            batch_size = self._camera_batch_size(*resolution)
            visibility = (
                camera_geometry.CameraVisibility(labels, modalities, len(resources), self._renderer.device)
                if labels is not None and len(resources) > 1
                else None
            )
            for start in range(0, len(resources), batch_size):
                batch = resources[start : start + batch_size]
                cameras = [camera_parameters[id(resource)] for resource in batch]
                clipping = [self._cached_camera_optics(resource)[2] for resource in batch]
                buffers = camera_geometry.capture_geometry_batch(
                    self._renderer,
                    cameras,
                    resolution,
                    modalities,
                    clipping,
                    meters_per_unit,
                    labels.faces if labels is not None else None,
                )
                if visibility is not None:
                    visibility.record(buffers, start)
                views = buffers
                segmentation_batch = None
                if torch_output:
                    # The observation scope synchronizes the renderer before any view is read.
                    # Match VisionSensor's signed GPU representation for raw segmentation IDs.
                    tensors = {
                        name: wp.to_torch(buffers[name].view(wp.int32) if name in SEGMENTATION else buffers[name])
                        for name in modalities
                    }
                    views = {name: tensor.unbind() for name, tensor in tensors.items()}
                    if visibility is not None and len(batch) > 1:
                        segmentation_batch = SimpleNamespace(
                            images={name: tensors[name] for name in SEGMENTATION if name in tensors},
                            scenes=tuple(VisionSensor.SENSORS[resource.prim_path].scene for resource in batch),
                            remapped={},
                        )
                for i, resource in enumerate(batch):
                    geometry = {name: views[name][i] for name in modalities}
                    observations[id(resource)] = SimpleNamespace(
                        modalities=modalities,
                        ready=True,
                        geometry=geometry,
                        labels=labels,
                        batched=True,
                        visibility=visibility,
                        visibility_index=start + i,
                        batch_index=i,
                        segmentation_batch=segmentation_batch,
                    )
            if visibility is not None:
                visibility.copy_to_host()
        for modalities, resources in mixed.items():
            if len(resources) > 1:
                self._capture_mixed_geometry(resources, modalities, camera_parameters, meters_per_unit, observations)
        return observations

    def _capture_mixed_geometry(self, resources, modalities, camera_parameters, meters_per_unit, observations):
        """Share one first-hit launch across cameras that have different image sizes."""
        labels = self._geometry_labels(modalities)
        batches = [[]]
        pixels = 0
        for resource in resources:
            width, height = resource.resolution
            if batches[-1] and pixels + width * height > m.CAMERA_BATCH_PIXEL_BUDGET:
                batches.append([])
                pixels = 0
            batches[-1].append(resource)
            pixels += width * height
        for batch in batches:
            buffers = camera_geometry.capture_geometry_mixed(
                self._renderer,
                [camera_parameters[id(resource)] for resource in batch],
                tuple(resource.resolution for resource in batch),
                modalities,
                [self._cached_camera_optics(resource)[2] for resource in batch],
                meters_per_unit,
                labels.faces if labels is not None else None,
            )
            tensors = {
                name: wp.to_torch(buffers[name].view(wp.int32) if name in SEGMENTATION else buffers[name])
                for name in modalities
            }
            offset = 0
            for resource in batch:
                width, height = resource.resolution
                end = offset + width * height
                images = {
                    name: tensor[offset:end].view(height, width, *tensor.shape[1:]) for name, tensor in tensors.items()
                }
                observations[id(resource)] = SimpleNamespace(
                    modalities=modalities,
                    ready=True,
                    geometry=images,
                    labels=labels,
                    batched=True,
                    visibility=None,
                    visibility_index=0,
                    batch_index=0,
                    segmentation_batch=None,
                )
                offset = end

    def _rgb_trace_settings(self):
        return (
            self.kit_reflection_budget,
            self.glossy_direct_resampling,
            m.EXPOSURE,
            m.SAMPLES_PER_PIXEL,
            m.MAX_OPAQUE_BOUNCES,
            m.AMBIENT_FILL,
        )

    def _trace_adaptive_rgb(self, cameras, width, height, camera_inputs):
        """Replay a warmed ray graph with the current camera poses. Water rebuilds its geometry each frame."""
        record_bodies = self._renderer.body_poses is not None and m.SAMPLES_PER_PIXEL == 1

        def trace(inputs, masks):
            return self._render_camera_rgb(
                cameras,
                width,
                height,
                None,
                share_camera_seed=True,
                camera_inputs=inputs,
                record_bodies=record_bodies,
                mirror_guides=True,
            )

        if camera_inputs is None:
            return trace(camera_inputs, ())
        if self._rgb_trace_graphs is None:
            self._rgb_trace_graphs = ray_tracer.CameraTraceGraphCache()
        signature = (width, height, len(cameras), record_bodies, self._rgb_trace_settings())
        return self._rgb_trace_graphs.launch(
            self._renderer, signature, camera_inputs, (), trace, lambda: trace(camera_inputs, ())
        )

    def _reconstruct_rgb(self, batch, cameras, width, height, rgba):
        if self._batch_denoiser is None:
            self._batch_denoiser = BatchDenoiser(self._renderer.device, m.OIDN_QUALITY, graph_workers=64)
        key = (self._history_epoch, width, height, self.adaptive_rgb_scale, tuple(id(r) for r in batch))
        history = batch[0].history if batch[0] is not None else None
        if (
            not isinstance(history, Reconstruction)
            or history.key != key
            or any(r.history is not history for r in batch)
        ):
            history = Reconstruction(key, self.adaptive_rgb_scale)
            for resource in batch:
                if resource is not None:
                    resource.history = history
        return history.render(
            self._renderer, self._trace_adaptive_rgb, self._batch_denoiser, cameras, width, height, rgba
        )

    def _capture_rgb_batches(self, resources, camera_parameters, body_q, *, wait=True):
        if self.adaptive_rgb:
            if len(resources) < 2:
                return {}
            by_size = defaultdict(list)
            for resource in resources:
                by_size[resource.resolution].append(resource)
            rendered = []
            for (width, height), group in by_size.items():
                size = self._camera_batch_size(
                    *Reconstruction.trace_size(width, height, self.adaptive_rgb_scale),
                    camera_limit=32 * m.CAMERA_BATCH_SIZE,
                )
                for start in range(0, len(group), size):
                    batch = group[start : start + size]
                    cameras = [camera_parameters[id(r)] for r in batch]
                    rendered.append((batch, self._reconstruct_rgb(batch, cameras, width, height, True)))
            return self._rgb_frames(rendered, wait=wait)

        # Cameras can skip captures independently and still share a render batch.
        snapshots = {}
        device_snapshots = {}
        groups = defaultdict(list)
        for resource in resources:
            key = None
            if self.reflection_history:
                history = self._camera_history(resource, *resource.resolution)
                if history.body_q is not None:
                    key = id(history.body_q)
                    cached = history.device_body_q
                    if cached is not None and cached[0] is history.body_q:
                        device_snapshots[key] = cached[1]
                snapshots[key] = history.body_q
            else:
                resource.history = None
            groups[resource.resolution].append((resource, key))

        singletons = [group[0] for group in groups.values() if len(group) == 1]
        if len(resources) < 2:
            return {}
        if self._batch_denoiser is None:
            self._batch_denoiser = BatchDenoiser(self._renderer.device, m.OIDN_QUALITY, graph_workers=64)
        mixed_layout = mixed_timing = mixed_stream = None
        group_sizes = tuple((size, len(group)) for size, group in groups.items())
        if (
            len(group_sizes) > 1
            and 1 < max(count for _, count in group_sizes) < 16
            and all(width * height * count <= m.CAMERA_BATCH_PIXEL_BUDGET for (width, height), count in group_sizes)
        ):
            # Large resolution groups already use the packed ray scheduler.
            mixed_key = ("rgb_groups", group_sizes, self._renderer.w_mesh is not None)
            mixed_layout = self._camera_layout_trials.get(mixed_key)
            if mixed_layout is None:
                mixed_layout = self._camera_layout_trials[mixed_key] = _CameraLayoutTrial(
                    ("separate", "shared_denoise", "shared_trace")
                )
            mixed_stream = wp.get_stream(self._renderer.device)
            mixed_mode, mixed_timing = mixed_layout.begin(mixed_stream)
            if mixed_mode != "separate":
                masks = body_motion_masks(body_q, snapshots)
                rendered = self._capture_mixed_rgb_groups(
                    groups, camera_parameters, masks, body_q, share_trace=mixed_mode == "shared_trace"
                )
                mixed_layout.end(mixed_stream, mixed_mode, mixed_timing)
                return self._rgb_frames(rendered, wait=wait)
        device_body_q = None
        use_device_masks = False
        device = self._renderer.device
        if self.reflection_history and len(body_q) * len(resources) >= _GPU_MOTION_MASK_MIN_PAIRS:
            # All cameras in this capture share one immutable device copy of the current poses.
            device_body_q = wp.array(body_q, dtype=wp.transform, device=device)
            batch_keys = {key for group in groups.values() if len(group) > 1 for _, key in group if key is not None}
            use_device_masks = len(batch_keys) > 1 and len(batch_keys) * len(body_q) >= _GPU_MOTION_MASK_MIN_PAIRS
            if use_device_masks:
                for key in batch_keys.difference(device_snapshots):
                    device_snapshots[key] = wp.array(snapshots[key], dtype=wp.transform, device=device)
                # The mixed-resolution graph path still consumes CPU masks.
                snapshots = {key: snapshots[key] for _, key in singletons}
        motion_masks = body_motion_masks(body_q, snapshots)
        rendered_batches = []
        for (width, height), group in groups.items():
            if len(group) < 2:
                continue
            shared_motion = None
            mask = None if use_device_masks else motion_masks.get(group[0][1])
            if mask is not None and all(motion_masks[key] == mask for _, key in group):
                shared_motion = wp.array(
                    np.frombuffer(mask, dtype=np.bool_), dtype=wp.bool, device=self._renderer.device
                )
            # RGB can amortize denoising and history launches across more views within the same scratch pixel budget.
            batch_size = self._camera_batch_size(width, height, camera_limit=32 * m.CAMERA_BATCH_SIZE)
            pack_size, timing, layout, stream = 1, None, None, None
            if len(group) >= 16 and batch_size >= 8:
                # Keep the layout decision when the same number of cameras returns.
                key = (width, height, self._renderer.w_mesh is not None, len(group))
                layout = self._camera_layout_trials.get(key)
                if layout is None:
                    # Try a full-warp group only when there are several groups and a batch can hold one.
                    pack_sizes = (1, 4, 8, 32) if len(group) >= 128 and batch_size >= 32 else (1, 4, 8)
                    choices = [(pack, batch_size, False) for pack in pack_sizes]
                    # Even without ray packing, a wider batch can avoid a small final batch.
                    wider = _packed_batch_candidate(len(group), batch_size, 32)
                    if wider != batch_size:
                        choices.insert(0, (1, wider, False))
                    # Larger groups already align their batch size with the pack below.
                    if len(group) < 256:
                        for pack in pack_sizes:
                            wider = _packed_batch_candidate(len(group), batch_size, pack)
                            if wider != batch_size:
                                choices.append((pack, wider, False))
                        if batch_size < len(group):
                            # Group nearby camera positions across waves without requiring scene labels.
                            choices.extend((pack, size, True) for pack, size, _ in tuple(choices) if pack > 1)
                    warmup_layout = None
                    count = len(group)
                    if count >= 256 and batch_size >= 32:
                        # Reuse a measured full-warp layout while a nearby camera count warms up.
                        full_warp = (32, batch_size, False)
                        nearby = count // 8
                        for previous_count in range(max(256, count - nearby), count + nearby + 1):
                            previous = self._camera_layout_trials.get((*key[:3], previous_count))
                            if previous is not None and previous.pack_size == full_warp:
                                warmup_layout = full_warp
                                break
                    layout = self._camera_layout_trials[key] = _CameraLayoutTrial(
                        tuple(choices), warmup_layout=warmup_layout
                    )
                stream = wp.get_stream(self._renderer.device)
                choice, timing = layout.begin(stream)
                pack_size, batch_size, position_order = choice
                if pack_size > 1:
                    cameras = [camera_parameters[id(resource)] for resource, _ in group]
                    positions = np.asarray([camera["pos"] for camera in cameras], dtype=np.float32)
                    if position_order:
                        axes = np.argsort(np.ptp(positions, axis=0))
                        order = np.lexsort(positions[:, axes].T)
                    else:
                        rotations = np.asarray([camera["ray_rotation"] for camera in cameras])
                        directions = -rotations[:, :, 2]
                        order = np.lexsort((*positions.T[::-1], *np.floor(directions.T[::-1] * 10)))
                        if len(group) >= 256 and batch_size >= pack_size:
                            order = _group_nearby_cameras(
                                positions,
                                directions,
                                order,
                                rotations=rotations,
                                fields_of_view=np.asarray([camera["fov"] for camera in cameras]),
                                aspect=width / height,
                                pack_size=pack_size,
                            )
                            # Keep packs together without dropping nearly a full warp from a batch.
                            rounded_up = batch_size + (-batch_size) % pack_size
                            if pack_size == 32 and rounded_up <= 1.2 * batch_size:
                                batch_size = rounded_up
                            else:
                                batch_size -= batch_size % pack_size
                    group = [group[i] for i in order]
            scratch_shape = self._renderer.camera_wave_scratch_shape(width, height, min(len(group), batch_size))
            for start in range(0, len(group), batch_size):
                batch, keys = zip(*group[start : start + batch_size], strict=True)
                cameras = [camera_parameters[id(resource)] for resource in batch]
                capacity = self._batch_denoiser.camera_capacity(len(batch), width, height, batch_size)
                options = {
                    "share_camera_seed": True,
                    "camera_capacity": capacity,
                    "pack_camera_rays": pack_size > 1,
                    "cameras_per_warp": pack_size,
                }
                if use_device_masks or mask is not None:
                    if use_device_masks:
                        rows = dict.fromkeys(keys)
                        if 1 < len(rows) < len(keys):
                            # Reuse the same comparison for cameras that last rendered together.
                            row_offsets = {key: row * len(body_q) for row, key in enumerate(rows)}
                            options["reflection_history_body_offsets"] = wp.array(
                                [row_offsets[key] for key in keys], dtype=wp.int32, device=self._renderer.device
                            )
                        elif len(rows) > 1:
                            options["reflection_history_body_stride"] = len(body_q)
                        previous = [device_snapshots.get(key) for key in rows]
                        options["reflection_history_bodies"] = device_body_motion_masks(device_body_q, previous)
                    elif shared_motion is None:
                        options["reflection_history_bodies"] = wp.array(
                            np.frombuffer(b"".join(motion_masks[key] for key in keys), dtype=np.bool_),
                            dtype=wp.bool,
                            device=self._renderer.device,
                        )
                        options["reflection_history_body_stride"] = len(mask)
                    else:
                        options["reflection_history_bodies"] = shared_motion
                    options["postprocess"] = self._batch_history(
                        batch, cameras, body_q, preserve_water_radiance=self._renderer.w_mesh is not None
                    )
                if len(batch) < scratch_shape[0]:
                    with self._renderer.camera_wave_scratch(scratch_shape):
                        pixels = self._render_camera_rgb(cameras, width, height, self._batch_denoiser, **options)
                else:
                    pixels = self._render_camera_rgb(cameras, width, height, self._batch_denoiser, **options)
                rendered_batches.append((batch, pixels))
            if layout is not None:
                layout.end(stream, choice, timing)
        if len(singletons) > 1:
            rendered_batches.extend(self._capture_singleton_rgb(singletons, camera_parameters, motion_masks, body_q))
        if device_body_q is not None:
            for batch, _ in rendered_batches:
                for resource in batch:
                    history = resource.history
                    if history.body_q is body_q:
                        history.device_body_q = (body_q, device_body_q)
        if mixed_layout is not None:
            mixed_layout.end(mixed_stream, mixed_mode, mixed_timing)
        return self._rgb_frames(rendered_batches, wait=wait)

    def _rgb_frames(self, rendered_batches, *, wait):
        # Each RGBA batch owns its storage. Torch views keep it alive after the observation scope ends.
        torch_output = wp.get_device(self.sim.device) == self._renderer.device
        frames = {}
        for batch, pixels in rendered_batches:
            views = wp.to_torch(pixels).unbind() if torch_output else (pixels[i] for i in range(len(batch)))
            frames.update((id(resource), view) for resource, view in zip(batch, views, strict=True))
        # Build views while the GPU finishes rendering. No pixels are read above.
        if wait:
            wp.synchronize_stream(self._renderer.device)
        return frames

    def _capture_mixed_rgb_groups(self, groups, camera_parameters, motion_masks, body_q, *, share_trace):
        """Render small groups of equal-size views in waves that can share GPU work."""
        waves = [[]]
        pixels = view_count = 0
        max_views = 8 * m.CAMERA_BATCH_SIZE
        for (width, height), group in groups.items():
            group_pixels = width * height * len(group)
            if waves[-1] and (
                pixels + group_pixels > m.CAMERA_BATCH_PIXEL_BUDGET or view_count + len(group) > max_views
            ):
                waves.append([])
                pixels = view_count = 0
            waves[-1].append((width, height, group))
            pixels += group_pixels
            view_count += len(group)

        rendered = []
        device = self._renderer.device
        for wave in waves:
            resources = [resource for _, _, group in wave for resource, _ in group]
            cameras = [camera_parameters[id(resource)] for resource in resources]
            camera_inputs = self._renderer.prepare_camera_inputs(cameras, nested_media=True)
            trace_batch = ray_tracer.MixedRayBatch() if share_trace and len(wave) > 1 else None
            jobs = []
            start = 0
            for width, height, group in wave:
                end = start + len(group)
                options = {
                    "camera_inputs": tuple(array[start:end] for array in camera_inputs),
                    "mixed_ray_batch": trace_batch,
                    "share_camera_seed": True,
                }
                mask = motion_masks.get(group[0][1])
                if mask is not None:
                    masks = [motion_masks[key] for _, key in group]
                    if any(other != mask for other in masks):
                        options["reflection_history_body_stride"] = len(mask)
                        mask = b"".join(masks)
                    options["reflection_history_bodies"] = wp.array(
                        np.frombuffer(mask, dtype=np.bool_), dtype=wp.bool, device=device
                    )
                job = self._render_camera_rgb(cameras[start:end], width, height, None, **options)
                jobs.extend(job.views())
                start = end
            if trace_batch is not None:
                trace_batch.launch(self._renderer)
            self._batch_denoiser.denoise_independent([job.inputs for job in jobs])
            resolutions = tuple(resource.resolution for resource in resources)
            histories = [resource.history for resource in resources] if self.reflection_history else ()
            images = finish_mixed_rgb(self._renderer, jobs, resolutions, histories, cameras, body_q)
            rendered.extend(((resource,), image) for resource, image in zip(resources, images, strict=True))
        return rendered

    def _capture_singleton_rgb(self, singletons, camera_parameters, motion_masks, body_q):
        # Distinct resolutions have distinct scratch buffers. Submit their OIDN work together.
        groups = [[]]
        pixels = 0
        max_views = 8 * m.CAMERA_BATCH_SIZE
        for resource, key in singletons:
            width, height = resource.resolution
            view_pixels = width * height
            if groups[-1] and (pixels + view_pixels > m.CAMERA_BATCH_PIXEL_BUDGET or len(groups[-1]) >= max_views):
                groups.append([])
                pixels = 0
            groups[-1].append((resource, key))
            pixels += view_pixels

        denoiser = self._batch_denoiser
        if self._rgb_trace_graphs is None:
            self._rgb_trace_graphs = ray_tracer.CameraTraceGraphCache()
        trace_settings = self._rgb_trace_settings()
        rendered = []
        stream = wp.get_stream(self._renderer.device)
        for group in groups:
            # Keep each image at its own resolution while sharing the ray launch.
            resources, keys = zip(*group, strict=True)
            cameras = [camera_parameters[id(resource)] for resource in resources]
            resolutions = tuple(resource.resolution for resource in resources)
            camera_inputs = self._renderer.prepare_camera_inputs(cameras, nested_media=True)
            masks = tuple(motion_masks.get(key) for key in keys)
            layout = None
            mixed_ray_batch = None
            if len(group) > 1:
                key = (resolutions, trace_settings, self._renderer.w_mesh is not None)
                layout = self._camera_layout_trials.get(key)
                if layout is None:
                    layout = self._camera_layout_trials[key] = _CameraLayoutTrial(("separate", "mixed"))
                mode, timing = layout.begin(stream)
                if mode == "mixed":
                    mixed_ray_batch = ray_tracer.MixedRayBatch()
            for resource in resources:
                resource.settled_history = None

            def trace(inputs, mask_views):
                jobs = []
                for i, (camera, resolution, mask) in enumerate(zip(cameras, resolutions, mask_views, strict=True)):
                    options = {
                        "camera_inputs": tuple(array[i : i + 1] for array in inputs),
                        "mixed_ray_batch": mixed_ray_batch,
                    }
                    if mask is not None:
                        options["reflection_history_bodies"] = mask
                    jobs.append(self._render_camera_rgb([camera], *resolution, None, **options))
                return jobs

            def direct_trace():
                unique = dict.fromkeys(mask for mask in masks if mask is not None)
                if unique:
                    stride = len(next(iter(unique)))
                    packed_masks = wp.array(
                        np.frombuffer(b"".join(unique), dtype=np.bool_), dtype=wp.bool, device=self._renderer.device
                    )
                    unique = {
                        mask: packed_masks[i * stride : (i + 1) * stride] if stride else packed_masks
                        for i, mask in enumerate(unique)
                    }
                return trace(camera_inputs, [unique.get(mask) for mask in masks])

            if mixed_ray_batch is not None:
                jobs = direct_trace()
                mixed_ray_batch.launch(self._renderer)
            else:
                jobs = self._rgb_trace_graphs.launch(
                    self._renderer, (resolutions, trace_settings), camera_inputs, masks, trace, direct_trace
                )
            denoiser.denoise_independent([job.inputs for job in jobs])
            histories = [resource.history for resource in resources] if self.reflection_history else ()
            pixels = finish_mixed_rgb(self._renderer, jobs, resolutions, histories, cameras, body_q)
            if layout is not None:
                layout.end(stream, mode, timing)
            rendered.extend(((resource,), image) for resource, image in zip(resources, pixels, strict=True))
        return rendered

    def _batch_history(self, resources, cameras, body_q, *, preserve_water_radiance):
        histories = [resource.history for resource in resources]

        def postprocess(color, aovs):
            stream = wp.get_stream(color.device)
            return update_reflection_history(
                color,
                aovs,
                histories,
                cameras,
                body_q,
                preserve_water_radiance=preserve_water_radiance,
                write_buffers=self._history_write_buffers[stream, histories[0].shape],
            )

        return postprocess

    @property
    def viewer_window(self):
        """Return the open Pyglet window for keyboard input."""
        return None if self._viewer is None else self._viewer.window

    def set_keyboard_callback(self, callback):
        self._keyboard.callback = callback

    def set_viewer_cameras(self, named_cameras):
        auto = named_cameras == "all"
        cameras = {} if auto else {camera.prim_path: label for label, camera in named_cameras}
        self._auto_viewer_cameras = auto
        self._viewer_cameras.clear()
        self._viewer_cameras.update(cameras)
        self._viewer_camera_frames.clear()

    def _register_viewer_camera(self, path):
        if self._auto_viewer_cameras and path not in self._viewer_cameras:
            camera = VisionSensor.SENSORS.get(path)
            if camera is not None and camera is not self.sim.viewer_camera:
                # Robot sensor names use robot:link:sensor_type:index.
                parts = camera.name.split(":")
                label = (parts[1] if len(parts) == 4 else camera.name).replace("_", " ").title()
                if len(self.sim.scenes) > 1 and camera.scene is not None:
                    label = f"Scene {camera.scene.idx} · {label}"
                self._viewer_cameras[path] = label

    def _update_viewer_selection(self, camera, frame):
        height, width = frame.shape[:2]
        viewer = self._viewer
        if self._selection is None:
            object_paths = {obj.prim_path for scene in self.sim.scenes for obj in scene.objects}
            self._selection = ViewerSelection(self._renderer, object_paths)
        if viewer.pick_position is not None:
            pixel = viewer.take_pick_pixel(width, height)
            picked_path = None if pixel is None else self._selection.pick(camera, width, height, *pixel)
            if picked_path and not self.sim.stage.GetPrimAtPath(picked_path):
                picked_path = None
            self._selected_path = None if picked_path == self._selected_path else picked_path
            viewer.stage_browser.select(self._selected_path, reveal=True, height=viewer.ui_height)
        if self._selected_path is not None:
            self._selection.outline(camera, frame, self._selected_path)

    def _selected_prim_transform(self, *, refresh_bounds=False):
        path = self._selected_path
        if refresh_bounds or self._selection_bounds is None or self._selection_bounds[0] != path:
            geom = lazy.pxr.UsdGeom
            bounds = geom.BBoxCache(lazy.pxr.Usd.TimeCode.Default(), [geom.Tokens.default_, geom.Tokens.render])
            prim = self.sim.stage.GetPrimAtPath(path)
            local = bounds.ComputeUntransformedBound(prim)
            anchor_path = path
            obj = self.sim.get_obj_at_prim_path(path)
            if obj is not None and obj.root_link.prim_path != path:
                # Newton moves an object's root link while its parent USD prim can stay fixed.
                anchor_path = obj.root_link.prim_path
                transforms = geom.XformCache()
                prim_world = transforms.GetLocalToWorldTransform(prim)
                link_world = transforms.GetLocalToWorldTransform(obj.root_prim)
                local.Transform(prim_world * link_world.GetInverse())
            self._selection_bounds = (path, anchor_path, local.ComputeAlignedRange())
        _, anchor_path, local = self._selection_bounds
        return self.sim.physics_backend.get_world_transform_with_scale(anchor_path), local

    def _frame_selected_prim(self, viewer):
        matrix, local = self._selected_prim_transform(refresh_bounds=True)
        world = lazy.pxr.Gf.BBox3d(local, matrix).ComputeAlignedRange()
        viewer._remember_starting_view()
        camera = viewer.camera
        offset = np.asarray(camera["pos"]) - camera["look_at"]
        distance = np.linalg.norm(offset)
        if world.IsEmpty():
            center = np.array(matrix.ExtractTranslation())
        else:
            center = np.array(world.GetMidpoint())
            radius = np.linalg.norm(world.GetSize()) / 2
            half_fov = math.atan(math.tan(math.radians(camera["fov"]) / 2) * min(1, viewer.aspect))
            offset = offset / distance * max(0.1, 1.1 * radius / math.sin(half_fov))
        camera.update(pos=center + offset, look_at=center)

    def render(self):
        if self._closed or gm.HEADLESS or self.sim.viewer_camera is None:
            return
        # Initialization also ticks rendering before a scene/model is ready.
        if not any(scene.initialized for scene in self.sim.scenes):
            return
        # Import Pyglet widgets only for interactive rendering.
        from omnigibson.render_backends.warp_renderer.viewer.stage_browser import StageBrowser
        from omnigibson.render_backends.warp_renderer.viewer.window import _WarpViewer

        sensor = self.sim.viewer_camera
        width, height = sensor.image_width, sensor.image_height
        camera = self._camera_parameters(sensor.prim_path, width, height)
        camera["look_at"] = camera["pos"] + (camera["look_at"] - camera["pos"]) * self._view_distance
        if self._viewer is None:
            self._viewer = _WarpViewer(camera, width, height, self._viewer_cameras)
            self._keyboard.bind(self._viewer.window)
        else:
            # Respect camera changes made through the public VisionSensor API.
            self._viewer.camera.update(camera)
        viewer = self._viewer
        stage = self.sim.stage
        if viewer.stage_browser is None or viewer.stage_browser.stage != stage:
            if viewer.stage_browser is not None:
                viewer.stage_browser.close()
            self._selected_path = None
            self._selection_bounds = None
            viewer.window.switch_to()
            viewer.stage_browser = StageBrowser(stage, viewer)
        browser = viewer.stage_browser
        window = viewer.window
        before_pos = np.array(camera["pos"])
        before_target = np.array(camera["look_at"])
        window.dispatch_events()
        if window.has_exit or self._keyboard.exit_requested:
            self.close()
        if self._closed:
            raise SystemExit(0)
        camera = viewer.camera
        if browser.pending_selection is not None:
            self._selected_path = browser.pending_selection
            browser.pending_selection = None
        if self._selected_path and not stage.GetPrimAtPath(self._selected_path):
            self._selected_path = None
        browser.select(self._selected_path)
        reset_view = viewer.reset_requested
        frame_selection = window.frame_requested and self._selected_path is not None
        window.frame_requested = False
        if frame_selection:
            self._frame_selected_prim(viewer)
        if reset_view:
            camera.update(viewer.starting_view)
            viewer.reset_requested = False
        self._view_distance = float(np.linalg.norm(np.asarray(camera["pos"]) - camera["look_at"]))
        if reset_view or not (
            np.array_equal(before_pos, camera["pos"]) and np.array_equal(before_target, camera["look_at"])
        ):
            up = camera["up"] if reset_view or frame_selection else (0, 0, 1)
            rotation = ray_tracer.look_at_rotation(camera["pos"], camera["look_at"], up)
            sensor.set_position_orientation(
                position=th.as_tensor(camera["pos"], dtype=th.float32, device=self.sim.device),
                orientation=mat2quat(th.as_tensor(rotation, dtype=th.float32, device=self.sim.device)),
            )
            camera["up"] = rotation[:, 1]
        if viewer.modality == "rgb":
            frame = self._capture(camera, width, height)
        else:
            resource = self.create_camera_resource(sensor.prim_path, (width, height))
            data = self._get_camera_geometry(resource, viewer.modality, device=None, camera=camera)
            frame = modality_preview(viewer.modality, data, camera)
            # RGB accumulation should start fresh when returning from a geometry preview.
            self._viewer_resource.history = self._viewer_resource.settled_history = None
        if self._renderer is not None and (viewer.pick_position is not None or self._selected_path is not None):
            self._update_viewer_selection(camera, frame)
        selection = None
        if self._selected_path is not None:
            matrix, bounds = self._selected_prim_transform()
            center = matrix.ExtractTranslation() if bounds.IsEmpty() else matrix.Transform(bounds.GetMidpoint())
            selection = (np.asarray(center), np.asarray(matrix)[:3, :3])
        now = time.monotonic()
        fps = 0 if self._last_frame_time is None else 1 / max(now - self._last_frame_time, 1e-6)
        self._last_frame_time = now
        # Keep a frame slot only for cameras currently visible in the dock.
        self._viewer_camera_frames = {
            path: self._viewer_camera_frames.get(path) for path in viewer.visible_camera_paths()
        }
        viewer.draw(
            frame,
            fps,
            self.sim.physics_backend._model,
            selection,
            scene_count=len(self.sim.scenes),
            camera_frames=self._viewer_camera_frames,
        )

    def create_camera_resource(self, prim_path, resolution, force_new=False):
        return SimpleNamespace(prim_path=prim_path, resolution=resolution, history=None, observation=None, prim=None)

    def destroy_camera_resource(self, camera_resource):
        camera_resource.history = None
        self._camera_optics.pop(camera_resource.prim_path, None)
        self._viewer_camera_frames.pop(camera_resource.prim_path, None)
        if self._auto_viewer_cameras:
            self._viewer_cameras.pop(camera_resource.prim_path, None)

    def create_annotator(self, raw_modality_name):
        if raw_modality_name != "rgb" and raw_modality_name not in MODALITIES:
            raise NotImplementedError(f"Warp camera capture does not support {raw_modality_name!r}.")
        return SimpleNamespace(camera_resource=None, modality=raw_modality_name)

    def add_semantic_labels(self, prim, label, instance_name="class"):
        api = lazy.pxr.UsdSemantics.LabelsAPI.Apply(prim, instance_name)
        attribute = api.CreateLabelsAttr()
        labels = attribute.Get() or ()
        if label not in labels:
            attribute.Set([*labels, label])

    def _take_batched_observation(self, resource, modalities):
        """Consume a complete camera observation only when all requested tensors are ready."""
        if self._batched_rgb is None:
            return None
        # Subclasses may need custom preprocessing in the normal annotator loop.
        sensor = VisionSensor.SENSORS.get(resource.prim_path)
        if type(sensor) is not VisionSensor:
            return None

        key = id(resource)
        if "rgb" in modalities and not isinstance(self._batched_rgb.get(key), th.Tensor):
            return None
        geometry_names = set(modalities) - {"rgb"}
        batch = self._batched_geometry.get(key) if geometry_names else None
        obs, info = {}, {}
        if geometry_names:
            if batch is None or batch.modalities != geometry_names:
                return None
            if not isinstance(next(iter(batch.geometry.values())), th.Tensor):
                return None
            if batch.visibility is None and geometry_names.intersection(SEGMENTATION):
                return None
            del self._batched_geometry[key]
        for raw in modalities:
            name = _SENSOR_NAMES[raw]
            if raw == "rgb":
                obs[name] = self._batched_rgb.pop(key)
                self._update_camera_dock(resource.prim_path, obs[name])
            elif raw in SEGMENTATION:
                obs[name], info[name] = batch.labels.remap(sensor, raw, batch)
            else:
                obs[name] = batch.geometry[raw]
        return obs, info

    @contextmanager
    def camera_observation(self, camera_resource, raw_modalities):
        requested = tuple(raw_modalities)
        ready = self._take_batched_observation(camera_resource, requested)
        if ready is not None:
            yield ready
            return
        modalities = MODALITIES.intersection(requested)
        if not modalities:
            yield
            return
        previous = camera_resource.observation
        captured = self._batched_geometry.get(id(camera_resource)) if self._batched_geometry is not None else None
        if captured is not None and captured.modalities == modalities:
            camera_resource.observation = self._batched_geometry.pop(id(camera_resource))
        else:
            camera_resource.observation = SimpleNamespace(
                modalities=modalities,
                ready=None,
                geometry=None,
                labels=None,
                batched=False,
                visibility=None,
            )
        try:
            yield
        finally:
            camera_resource.observation = previous

    def attach_modality(self, annotator, camera_resource):
        annotator.camera_resource = camera_resource

    def detach_modality(self, annotator, camera_resource):
        if annotator.modality == "rgb":
            self._viewer_camera_frames.pop(camera_resource.prim_path, None)
            if self._auto_viewer_cameras:
                self._viewer_cameras.pop(camera_resource.prim_path, None)
        annotator.camera_resource = None

    def _geometry_labels(self, modalities):
        if not modalities.intersection(SEGMENTATION):
            return None
        water_paths = tuple(path for path, _ in self._water_spans)
        key = (VisionSensor._SEMANTIC_LABELS_VERSION, water_paths)
        if self._camera_labels is None or self._camera_labels[0] != key:
            self._camera_labels = (key, CameraLabels(self.sim, self._renderer, water_paths))
        labels = self._camera_labels[1]
        labels.update_water(self._water_spans)
        return labels

    def _get_camera_geometry(self, resource, modality, device, *, camera=None):
        if resource.observation is None:
            with self.camera_observation(resource, (modality,)):
                return self._get_camera_geometry(resource, modality, device, camera=camera)

        observation = resource.observation
        if observation.geometry is None:
            stage = self.sim.stage
            prim = stage.GetPrimAtPath(resource.prim_path)
            if camera is None:
                camera = self._camera_parameters(resource.prim_path, *resource.resolution)
            ready = self._prepare_camera_geometry(resource)
            labels = self._geometry_labels(observation.modalities) if ready else None
            observation.labels = labels
            observation.geometry = camera_geometry.capture_geometry(
                self._renderer if ready else None,
                camera,
                resource.resolution,
                observation.modalities,
                tuple(prim.GetAttribute("clippingRange").Get()),
                lazy.pxr.UsdGeom.GetStageMetersPerUnit(stage),
                labels.faces if labels is not None else None,
            )
        frame = observation.geometry[modality]
        if isinstance(frame, th.Tensor):
            data = frame if device == self.sim.device else self._read_camera_buffer(frame, device)
        elif observation.batched and device is not None and wp.get_device(device) == frame.device:
            data = frame
        else:
            data = self._read_camera_buffer(frame, device)
        if modality in SEGMENTATION:
            if isinstance(frame, th.Tensor) and isinstance(data, np.ndarray):
                data = data.view(np.uint32)
            if observation.labels is not None:
                mapping = observation.labels.info[modality].copy()
            else:
                mapping = {"0": {"class": "background"}} if modality == SEMANTIC else {"0": "BACKGROUND"}
            return {"data": data, "info": {"idToLabels": mapping}}
        return data

    def get_modality_data(self, annotator, device=None):
        resource = annotator.camera_resource
        if resource is None:
            raise RuntimeError("Camera annotator is not attached.")
        if annotator.modality != "rgb":
            return self._get_camera_geometry(resource, annotator.modality, device)
        path = resource.prim_path
        frame = self._batched_rgb.pop(id(resource), None) if self._batched_rgb is not None else None
        if frame is None:
            width, height = resource.resolution
            camera = self._camera_parameters(path, width, height)
            if not self.reflection_history and not self.adaptive_rgb:
                resource.history = None
            pixels = self._render_pixels(camera, width, height, rgba=True, resource=resource)
            if pixels is None:
                if path in self._viewer_camera_frames:
                    self._viewer_camera_frames[path] = None
                rgba = np.zeros((height, width, 4), dtype=np.uint8)
                rgba[..., 3] = 255
                if device is None or str(device) == "cpu":
                    return rgba
                return wp.array(rgba, dtype=wp.uint8, device=device)
            frame = pixels[0]
            data = self._read_camera_buffer(frame, device)
        elif isinstance(frame, th.Tensor):
            data = frame if device == self.sim.device else self._read_camera_buffer(frame, device)
        else:
            data = (
                frame
                if device is not None and wp.get_device(device) == frame.device
                else self._read_camera_buffer(frame, device)
            )
        self._update_camera_dock(path, data)
        return data

    def _update_camera_dock(self, path, frame):
        if not gm.HEADLESS and self._viewer is not None:
            self._register_viewer_camera(path)
            if path in self._viewer_camera_frames:
                self._viewer_camera_frames[path] = (
                    frame if isinstance(frame, np.ndarray) else self._read_camera_buffer(frame, None)
                )

    @staticmethod
    def _read_camera_buffer(pixels, device):
        if isinstance(pixels, th.Tensor):
            if device is None or str(device) == "cpu":
                return pixels.cpu().numpy()
            target = th.device(str(wp.get_device(device)))
            if pixels.device != target:
                pixels = pixels.to(target)
                th.cuda.current_stream(target).synchronize()
            return pixels
        if device is None or str(device) == "cpu":
            return pixels.numpy()
        # PyTorch may consume the observation on a different CUDA stream.
        if pixels.device.is_cuda:
            wp.synchronize_stream(pixels.device)
        if pixels.device != wp.get_device(device):
            pixels = pixels.to(device)
            wp.synchronize_stream(device)
        return pixels

    def close(self):
        self._closed = True
        if self._camera_optics_listener is not None:
            self._camera_optics_listener.Revoke()
            self._camera_optics_listener = None
        self._camera_optics.clear()
        self._keyboard.bind(None)
        self._keyboard.callback = None
        if self._viewer is not None:
            if self._viewer.stage_browser is not None:
                self._viewer.stage_browser.close()
            self._viewer.window.close()
        self._viewer_resource.history = self._viewer_resource.settled_history = None
        self._viewer_cameras.clear()
        self._viewer_camera_frames.clear()
        if self._denoiser is not None:
            self._denoiser.close()
        if self._batch_denoiser is not None:
            self._batch_denoiser.close()
        self._batch_denoiser = self._batched_rgb = self._batched_geometry = None
        self._rgb_trace_graphs = None
        self._camera_layout_trials.clear()
        self._history_write_buffers.clear()
        self._geometry_stream = None
        self._viewer = self._denoiser = self._renderer = self._model = self._body_q = None
        self._selection = self._selected_path = None
        self._selection_bounds = None
        self._water_body_q = self._water_surface_revision = None
        self._water_spans = ()
        self._camera_labels = None
        self._marker_colors.clear()
