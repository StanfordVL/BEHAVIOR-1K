"""
Shared base for render backends built on Newton's standalone viewers, for Newton physics without Kit:

- ``GLRenderBackend`` (``gm.RENDER_BACKEND = "gl"``, gl_backend.py): rasterized, through ``newton.viewer.ViewerGL``
- ``OVRTXRenderBackend`` (``gm.RENDER_BACKEND = "ovrtx"``, ovrtx_backend.py): ray-traced, through
  ``newton.viewer.ViewerRTX`` (ovrtx)

Both give VisionSensor ``rgb`` capture through headless viewers shared between camera resources, synced to a camera
prim's world pose on capture.
Windowed runs also have a separate native viewer for navigation and keyboard input.

Only ``rgb`` is supported: neither viewer has an equivalent to Replicator's
depth/segmentation/bbox/optical-flow/pointcloud annotators, so ``create_annotator()`` raises for any
other raw modality name.
"""

import math

import numpy as np
import torch as th
import warp as wp

import omnigibson as og
import omnigibson.lazy as lazy
import omnigibson.utils.transform_utils as T
from omnigibson.macros import gm
from omnigibson.render_backends.base import RenderBackend
from omnigibson.utils.ui_utils import PygletKeyboard, create_module_logger
from omnigibson.utils.usd_utils import get_world_pose

log = create_module_logger(module_name=__name__)

_SUPPORTED_RAW_MODALITIES = {"rgb"}
# UsdGeom.Camera's universal convention: a camera looks down its own local -Z axis, +Y up.
_LOCAL_FORWARD = th.tensor([0.0, 0.0, -1.0])


class _NewtonCameraResource:
    """Track a USD camera prim for sensor capture or the interactive viewer."""

    def __init__(self, backend, prim_path, resolution):
        self.backend = backend
        self.sim = backend.sim
        self.prim_path = prim_path
        self.width, self.height = resolution
        self._viewer = None

    def _ensure_viewer(self):
        # Re-fetched every capture since the backend rebinds the shared viewer when the physics model is rebuilt.
        self._viewer = self.backend._get_viewer(self.width, self.height, self._vertical_fov())

    def _vertical_fov(self):
        """
        Returns:
            None or float: vertical FOV in degrees matching the prim's authored intrinsics, or None if unauthored
        """
        # Best-effort FOV match against the tracked prim's camera attributes. This is an
        # approximation since Newton's Camera takes one scalar `fov`, not separate horizontal/vertical/
        # aperture-based intrinsics like a real USD camera.
        usd_camera = lazy.pxr.UsdGeom.Camera(og.sim.stage.GetPrimAtPath(self.prim_path))
        focal_length = usd_camera.GetFocalLengthAttr().Get()
        horizontal_aperture = usd_camera.GetHorizontalApertureAttr().Get()
        if focal_length and horizontal_aperture:
            # Newton's `fov` is the VERTICAL field of view , while the horizontal aperture is the
            # authoritative one on the USD side -- OmniGibson only ever authors horizontalAperture and
            # lets the vertical extent follow the output aspect ratio.
            horizontal_fov = 2.0 * math.atan(horizontal_aperture / (2.0 * focal_length))
            aspect = self.width / self.height
            return math.degrees(2.0 * math.atan(math.tan(horizontal_fov / 2.0) / aspect))
        return None

    def _sync_camera(self, pose=None):
        pos, quat = get_world_pose(self.prim_path) if pose is None else pose
        forward = T.quat_apply(quat, _LOCAL_FORWARD.to(quat.device))
        self._viewer.camera.pos = lazy.pyglet.math.Vec3(*pos.tolist())
        self._viewer.camera.look_at((pos + forward).tolist())
        # ViewerRTX only pushes the camera to the renderer when it is flagged dirty
        self._viewer._camera_dirty = True

        fov = self._vertical_fov()
        if not self.backend.fov_fixed_at_build and fov is not None:
            self._viewer.camera.fov = fov

    def capture_rgb(self, device):
        self._ensure_viewer()
        self._sync_camera()

        backend = self.sim.physics_backend
        self._viewer.begin_frame(0.0)
        self._viewer.log_state(backend._state_0)
        _log_fluid_surfaces(self._viewer, backend)
        self._viewer.end_frame()

        # (H, W, 3) uint8, host copy regardless of the viewer's own rendering device.
        rgb = self.backend._read_viewer_rgb(self._viewer)
        # Match Replicator's "rgb" annotator convention (RGBA, not RGB). The end frame is always opaque in Newton.
        h, w, _ = rgb.shape
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255

        if device is None or device == "cpu":
            return rgba
        return lazy.warp.array(rgba, dtype=lazy.warp.uint8, device=device)

    def destroy(self):
        self._viewer = None


def _log_fluid_surfaces(viewer, backend):
    """
    Draws each fluid system as its reconstructed surface instead of as particles. Call after ``viewer.log_state()``.

    MPM particles are ~2 cm beads at the default radius, so log_state()'s particle spheres read as a pile of marbles.
    """
    meshes = backend.get_fluid_surface_meshes()
    # A system with no reconstructable surface (e.g. a few isolated droplets) still needs drawing as particles
    bare = {instancer_path for instancer_path, mesh in meshes.items() if mesh is None}
    if backend._path_cloth_particle_map:
        # Cloth is drawn as its mesh (its particles would show as beads all over it), so draw only these particles
        viewer.show_particles = False
        for instancer_path in getattr(viewer, "_og_fluid_points", set()) - bare:
            viewer.log_points(f"/fluid_points{instancer_path}", None, hidden=True)
        for instancer_path in bare:
            system = backend.get_fluid_system(instancer_path)
            positions = wp.from_torch(backend._get_fluid_positions(instancer_path).contiguous(), dtype=wp.vec3)
            # A color array: the GL viewer can't take a single color here
            colors = wp.full(len(positions), wp.vec3(*_fluid_look(system)[0]), device=positions.device)
            viewer.log_points(f"/fluid_points{instancer_path}", positions, radii=system.particle_radius, colors=colors)
        viewer._og_fluid_points = bare
    else:
        viewer.show_particles = not meshes or bool(bare)
    # Last mesh logged per system, re-logged hidden when its surface goes away: the GL viewer can't take an empty mesh
    logged = getattr(viewer, "_og_fluid_surfaces", {})
    for instancer_path, last_mesh in logged.items():
        if meshes.get(instancer_path) is None:
            viewer.log_mesh(f"/fluid{instancer_path}", *last_mesh, hidden=True, dynamic=True)
    for instancer_path, mesh in meshes.items():
        if mesh is None:
            continue
        color, opacity = _fluid_look(backend.get_fluid_system(instancer_path))
        viewer.log_mesh(
            f"/fluid{instancer_path}",
            *mesh,
            dynamic=True,
            color=color,
            roughness=0.15,
            metallic=0.0,
            opacity=opacity,
        )
        logged[instancer_path] = mesh
    viewer._og_fluid_surfaces = logged


def _fluid_look(system):
    """The fluid system's (color, opacity), or a translucent water blue if its material preset is unknown."""
    if getattr(system, "render_opacity", None) is not None:
        return tuple(float(c) for c in system.color), system.render_opacity
    return (0.12, 0.42, 0.8), 0.6


class _NewtonAnnotator:
    """Trivial stand-in for a Replicator annotator: just tracks which modality and which camera
    resource it's attached to."""

    def __init__(self, modality):
        self.modality = modality
        self.camera_resource = None


class NewtonViewerRenderBackend(RenderBackend):
    """
    Shared base for render backends built on a Newton viewer. Only supports ``rgb``, and requires Newton physics.
    """

    supports_camera_capture = True
    requires_physics_visual_shapes = True
    # Whether the viewer's FOV is fixed when it is built, so viewers can only be shared between cameras with one FOV
    fov_fixed_at_build = False

    def __init__(self, sim=None):
        super().__init__(sim=sim)
        # Offscreen viewers shared between camera resources, keyed by _get_viewer()'s viewer key.
        self._shared_viewers = {}
        self._interactive_camera = None
        self._interactive_pose = None
        self._keyboard = PygletKeyboard()
        self._closed = False

    def _get_viewer(self, width, height, fov=None):
        """
        The headless viewer shared by every camera resource of this size (and, under RTX, this FOV), built on
        first use and rebound when the physics model is rebuilt.

        Shared rather than one-per-camera because a ViewerGL owns its own GL context and uploads a
        private copy of every visual mesh in the scene into it: up to ~5 GB on house_double_floor_lower).
        Every caller re-points the camera at its own prim (_sync_camera) immediately before rendering.

        Args:
            width (int): Viewer width in pixels
            height (int): Viewer height in pixels
            fov (None or float): Vertical FOV in degrees. Fixed at build time under RTX, so part of the key there

        Returns:
            ViewerGL or ViewerRTX: Shared viewer for this key, bound to the current Newton model
        """
        key = (width, height, None if fov is None else round(fov, 3)) if self.fov_fixed_at_build else (width, height)
        viewer = self._ensure_model_viewer(self._shared_viewers.get(key), width, height, fov, headless=True)
        self._shared_viewers[key] = viewer
        return viewer

    def _ensure_model_viewer(self, viewer, width, height, fov, *, headless):
        """Create or rebind a viewer for the current Newton model."""
        model = self.sim.physics_backend._model
        if viewer is not None and viewer.model is not model:
            # Model was rebuilt (dynamic object add/remove): a viewer still bound to the
            # old one renders stale geometry.
            if not headless:
                self._keyboard.bind(None)
            viewer = self._rebind_viewer(viewer, model)
            if viewer is not None:
                # set_model() destroyed the meshes _log_fluid_surfaces() logged
                viewer._og_fluid_surfaces = {}
        if viewer is None:
            viewer = self._create_viewer(width=width, height=height, headless=headless)
            viewer.set_model(model)
            # Render the model's baked-in visual shapes (physics_backends/newton_visuals.py), not its collision shapes
            viewer.show_collision = False
            viewer.show_visual = True
            if fov is not None:
                # ViewerRTX reads this once, when it initializes on the first end_frame()
                viewer.camera.fov = fov
        return viewer

    def _create_viewer(self, width, height, *, headless=True):
        """
        Args:
            width (int): Viewer width in pixels
            height (int): Viewer height in pixels
            headless (bool): Whether to create an offscreen viewer

        Returns:
            ViewerGL or ViewerRTX: New viewer, not yet bound to a model
        """
        raise NotImplementedError()

    def _rebind_viewer(self, viewer, model):
        """
        Args:
            viewer (ViewerGL or ViewerRTX): Shared viewer still bound to an old Newton model
            model (newton.Model): The rebuilt model

        Returns:
            None or ViewerGL or ViewerRTX: @viewer bound to @model, or None if it was closed and must be rebuilt
        """
        raise NotImplementedError()

    @property
    def viewer_window(self):
        return self._keyboard.window

    def set_keyboard_callback(self, callback):
        self._keyboard.callback = callback

    def _window_for_viewer(self, viewer):
        raise NotImplementedError()

    def _read_viewer_rgb(self, viewer):
        return viewer.get_frame().numpy()

    def render(self):
        """
        Draw the interactive window and handle its input in windowed runs.
        Camera observations are rendered on demand through offscreen viewers in both modes.
        """
        if self._closed or gm.HEADLESS:
            return
        sensor = self.sim.viewer_camera
        physics = self.sim.physics_backend
        if sensor is None or physics._model is None or not any(s.initialized for s in self.sim.scenes):
            return

        # Keep a dedicated viewer so sensor captures cannot move the interactive camera.
        if self._interactive_camera is None:
            self._interactive_camera = _NewtonCameraResource(
                self, sensor.prim_path, (sensor.image_width, sensor.image_height)
            )
        camera = self._interactive_camera
        viewer = camera._viewer
        if viewer is None or viewer.model is not physics._model:
            camera._viewer = self._ensure_model_viewer(
                viewer, camera.width, camera.height, camera._vertical_fov(), headless=False
            )
            if camera._viewer is not viewer:
                self._interactive_pose = None
            viewer = camera._viewer

        # Apply changes to the USD camera pose and preserve mouse navigation between them.
        pose = get_world_pose(camera.prim_path)
        values = (tuple(pose[0].tolist()), tuple(pose[1].tolist()))
        if values != self._interactive_pose:
            camera._sync_camera(pose)
            self._interactive_pose = values

        # OpenGL has a window before drawing. OVRTX creates it during the first frame.
        self._keyboard.bind(self._window_for_viewer(viewer))
        viewer.begin_frame(self.sim.current_time)
        viewer.log_state(physics._state_0)
        _log_fluid_surfaces(viewer, physics)
        viewer.end_frame()
        self._keyboard.bind(self._window_for_viewer(viewer))
        if self._keyboard.exit_requested or not viewer.is_running():
            self.close()
            raise SystemExit(0)

    def close(self):
        # Clearing the scene can still trigger render calls after this window is closed.
        self._closed = True
        window = self._keyboard.window
        self._keyboard.bind(None)
        self._keyboard.callback = None
        if self._interactive_camera is not None:
            if self._interactive_camera._viewer is not None:
                if window is not None and window.context is not None:
                    window.switch_to()
                self._interactive_camera._viewer.close()
            self._interactive_camera = None
            self._interactive_pose = None

    def create_camera_resource(self, prim_path, resolution, force_new=False):
        return _NewtonCameraResource(self, prim_path, resolution)

    def destroy_camera_resource(self, camera_resource):
        camera_resource.destroy()

    def create_annotator(self, raw_modality_name):
        if raw_modality_name not in _SUPPORTED_RAW_MODALITIES:
            raise NotImplementedError(
                f"{type(self).__name__} only supports {sorted(_SUPPORTED_RAW_MODALITIES)} modalities, got "
                f"{raw_modality_name!r}."
            )
        return _NewtonAnnotator(raw_modality_name)

    def attach_modality(self, annotator, camera_resource):
        annotator.camera_resource = camera_resource

    def detach_modality(self, annotator, camera_resource):
        annotator.camera_resource = None

    def get_modality_data(self, annotator, device=None):
        if annotator.camera_resource is None:
            raise RuntimeError("Annotator is not attached to a camera resource.")
        return annotator.camera_resource.capture_rgb(device)
