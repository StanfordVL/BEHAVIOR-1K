"""CUDA Warp path tracing with OIDN, RGB sensors, and an optional standalone viewer.

Supports Newton rigid geometry and reconstructed water surfaces. Materials and lights are extracted when the model is
rebuilt. Registered toggle markers also track their authored display colors during capture.
"""

import math
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch as th
import warp as wp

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
from omnigibson.render_backends.warp_renderer.oidn_denoising import Denoiser, warp_with_oidn
from omnigibson.render_backends.warp_renderer.temporal_accumulation import ReflectionHistory, SettledHistory
from omnigibson.render_backends.warp_renderer.viewer.modality_preview import modality_preview
from omnigibson.render_backends.warp_renderer.viewer.selection import ViewerSelection
from omnigibson.sensors.vision_sensor import VisionSensor
from omnigibson.utils.transform_utils import mat2quat, quat2mat
from omnigibson.utils.ui_utils import PygletKeyboard
from omnigibson.utils.usd_utils import get_world_pose

m = create_module_macros(module_path=__file__)

# Camera sampling and denoising.
m.SAMPLES_PER_PIXEL = 1
m.OIDN_QUALITY = "fast"
m.REFLECTION_HISTORY = True
m.SETTLED_ACCUMULATION = False
m.KIT_REFLECTION_BUDGET = True
m.GLOSSY_DIRECT_RESAMPLING = True
m.MAX_OPAQUE_BOUNCES = 3
m.WATER_MAX_PATH_DEPTH = 16

# Lighting calibration and material defaults.
m.EXPOSURE = 0.0007717915155850135
m.AMBIENT_FILL = 252.41887257095584
m.AMBIENT_FALLBACK = 160.0
m.WATER_ROUGHNESS = 0.12
m.APPROXIMATE_PANE_SHADOWS = True


class WarpRenderBackend(NullRenderBackend):
    supports_camera_capture = True
    requires_physics_visual_shapes = False

    def __init__(self, sim=None):
        super().__init__(sim)
        if gm.PHYSICS_BACKEND != "newton":
            raise ValueError("Warp rendering currently requires the Newton physics backend.")
        self._model = self._renderer = self._denoiser = self._viewer = None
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
            self._renderer = self._denoiser = None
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
            self._renderer.set_water(*water_mesh)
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
        focal = prim.GetAttribute("focalLength").Get()
        aperture = prim.GetAttribute("horizontalAperture").Get()
        return dict(
            pos=position,
            look_at=position - rotation[:, 2],
            up=rotation[:, 1],
            fov=math.degrees(2 * math.atan(aperture / (2 * focal) * height / width)),
        )

    def _capture(self, camera, width, height, *, water_mesh=None):
        if not self.reflection_history:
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
        if self._denoiser is None:
            self._denoiser = Denoiser(device=self._renderer.device, quality=m.OIDN_QUALITY)
        # Match Kit's measured default diffuse ambient in Warp's light units.
        options = {
            "ambient_fill": m.AMBIENT_FILL,
            "kit_reflection_budget": self.kit_reflection_budget,
            "glossy_direct_resampling": self.glossy_direct_resampling,
            "third_bounce_survival": 0.14,
            "optical_bounce_survival": 0.66,
            "marker_reflections": True,
        }
        has_water = self._renderer.w_mesh is not None
        if has_water:
            # Fluid geometry can require more interfaces before a ray reaches an opaque surface.
            options["max_depth"] = m.WATER_MAX_PATH_DEPTH
            options["clear_surface_guides"] = True
            options["water_receiver_guides"] = True
            options["split_primary_water"] = True
            options["filter_water_fireflies"] = True
        if resource is not None and self.reflection_history:
            shape = (1, height, width)
            if (
                resource.history is None
                or resource.history.shape != shape
                or resource.history.epoch != self._history_epoch
            ):
                material_count = self._renderer.mats.base.shape[0]
                resource.history = ReflectionHistory(
                    self._renderer.device, shape, self._history_epoch, first_opaque_id=material_count**2
                )
            history = resource.history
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
        return warp_with_oidn(
            self._renderer,
            self._denoiser,
            [camera],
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
            **options,
        )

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
        return SimpleNamespace(prim_path=prim_path, resolution=resolution, history=None, observation=None)

    def destroy_camera_resource(self, camera_resource):
        camera_resource.history = None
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

    @contextmanager
    def camera_observation(self, camera_resource, raw_modalities):
        modalities = MODALITIES.intersection(raw_modalities)
        if not modalities:
            yield
            return
        previous = camera_resource.observation
        camera_resource.observation = SimpleNamespace(modalities=modalities, ready=None, geometry=None, labels=None)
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
            labels = None
            if ready and observation.modalities.intersection(SEGMENTATION):
                water_paths = tuple(path for path, _ in self._water_spans)
                key = (VisionSensor._SEMANTIC_LABELS_VERSION, water_paths)
                if self._camera_labels is None or self._camera_labels[0] != key:
                    self._camera_labels = (key, CameraLabels(self.sim, self._renderer, water_paths))
                labels = self._camera_labels[1]
                labels.update_water(self._water_spans)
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
        data = self._read_camera_buffer(observation.geometry[modality], device)
        if modality in SEGMENTATION:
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
        width, height = resource.resolution
        camera = self._camera_parameters(resource.prim_path, width, height)
        if not self.reflection_history:
            resource.history = None
        pixels = self._render_pixels(camera, width, height, rgba=True, resource=resource)
        path = resource.prim_path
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
        if not gm.HEADLESS and self._viewer is not None:
            self._register_viewer_camera(path)
            if path in self._viewer_camera_frames:
                self._viewer_camera_frames[path] = data if isinstance(data, np.ndarray) else frame.numpy()
        return data

    @staticmethod
    def _read_camera_buffer(pixels, device):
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
        self._viewer = self._denoiser = self._renderer = self._model = self._body_q = None
        self._selection = self._selected_path = None
        self._selection_bounds = None
        self._water_body_q = self._water_surface_revision = None
        self._water_spans = ()
        self._camera_labels = None
        self._marker_colors.clear()
