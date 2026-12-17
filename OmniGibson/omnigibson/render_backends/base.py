"""
Abstract interface for a pluggable render backend.

The Simulator constructs exactly one RenderBackend instance (exposed as og.sim.render_backend),
chosen via gm.RENDER_BACKEND. This is the sibling abstraction to physics_backends.PhysicsBackend.

The interface covers application and Simulator-setup lifecycle, the render-graph "tick" primitive,
and camera/modality capture. Viewport/GUI management and material authoring are still only partly
relocated here; the remaining Kit-specific call sites are being moved behind this interface
incrementally.
"""

import contextlib
from abc import ABC, abstractmethod

from omnigibson.utils.usd_utils import (
    _create_mesh_prim_standalone,
    compute_path_world_aabb,
    copy_mesh_prim_to_path,
    copy_prim_tree_to_path,
)


class RenderBackend(ABC):
    """
    Abstract base class for a render backend.
    """

    supports_camera_capture = False
    supports_viewport = False
    supports_materials = False
    # Whether a physics backend must push its body poses through update_rendered_poses() for this backend to draw
    # bodies where they are, because it doesn't read the physics backend's state itself
    needs_pose_updates = False
    # Controls whether Newton imports USD render meshes into its physics
    # model as visual-only shapes.
    requires_physics_visual_shapes = False

    def __init__(self, sim=None):
        self.sim = sim

    # ---- Application lifecycle ----

    def enable_extensions(self):
        """
        One-time, process-level setup performed once before any Simulator/Kit app exists.
        """

    def before_play(self, sim):
        """
        Hook called every time `Simulator.play()` transitions from stopped to playing.
        """

    def close(self):
        """Release standalone windows and rendering resources on clear or shutdown."""

    @property
    def viewer_window(self):
        """Return the backend's open Pyglet window for keyboard input, if available."""
        return None

    def set_keyboard_callback(self, callback):
        """
        Install a callback taking (event_type, key_name) and returning True for handled keys.
        """
        raise NotImplementedError("This render backend does not provide keyboard input.")

    def set_viewer_cameras(self, named_cameras):
        """
        Choose dock feeds using (label, VisionSensor) pairs. Pass "all" for automatic selection
        or [] to hide the dock.
        """
        raise NotImplementedError("This render backend does not support camera dock selection.")

    # ---- Simulator setup hooks ----

    def setup_viewer_camera(self, viewer_width, viewer_height):
        self.sim._set_viewer_camera(viewer_width=viewer_width, viewer_height=viewer_height)

    def apply_renderer_settings(self):
        """
        Applies this backend's renderer/lighting settings. Called once from `Simulator.__init__`.
        """

    def create_fabric_hierarchy(self):
        """
        Creates the Fabric/usdrt stage mirror and hierarchy interface this backend reads poses
        through, if it has one.

        Returns:
            2-tuple: (usdrt_stage, fabric_hierarchy), both None if this backend has no Fabric mirror
                (pose reads then go through raw pxr / the physics backend's own state instead).
        """
        return None, None

    # ---- Stage / application services ----

    def create_default_pbr_material(self, scope_path, material_path, target_prim_path):
        """
        Creates a default PBR material at @material_path (under a Scope authored at @scope_path) and
        binds it to @target_prim_path.
        """
        pass

    def get_stage(self):
        """
        Returns:
            pxr.Usd.Stage: The stage this backend renders from.
        """
        return self.sim.stage

    def copy_prim(self, source_prim_path, dest_prim_path):
        """Copies the prim at @source_prim_path, and its whole subtree, to @dest_prim_path."""
        copy_prim_tree_to_path(source_prim_path, dest_prim_path)

    def copy_mesh_prim(self, source_prim_path, dest_prim_path):
        """
        Copies the single, childless Mesh prim at @source_prim_path to @dest_prim_path. Narrower than
        copy_prim(); the caller guarantees there is no subtree to carry along.
        """
        copy_mesh_prim_to_path(source_prim_path, dest_prim_path)

    def deactivate_prim(self, prim):
        """Removes @prim from the scene as far as anything reading the stage is concerned."""
        prim.SetActive(False)

    def delete_prim(self, prim_path, destructive=True):
        """
        Deletes the prim at @prim_path. @destructive=False deactivates it instead of removing it,
        which is all that is possible for a prim whose definition comes from a reference arc.
        """
        if destructive:
            self.sim.stage.RemovePrim(prim_path)
        else:
            self.sim.stage.GetPrimAtPath(prim_path).SetActive(False)

    def is_prim_ancestral(self, prim):
        """
        Returns:
            bool: Whether @prim's own definition was introduced via a reference arc (e.g. a link
                inside a dataset object's referenced USD), as opposed to being authored directly on
                the live stage. Such a prim can only be deactivated, never removed.
        """
        prim_stack = prim.GetPrimStack()
        prim_stage = prim.GetStage()
        own_layers = {prim_stage.GetRootLayer(), prim_stage.GetSessionLayer()}
        return bool(prim_stack) and prim_stack[0].layer not in own_layers

    def add_reference_to_stage(self, asset_path, prim_path):
        """
        References the USD at @asset_path in at @prim_path.

        Returns:
            Usd.Prim: The referencing prim.
        """
        prim = self.sim.stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            prim = self.sim.stage.DefinePrim(prim_path, "Xform")
        prim.GetReferences().AddReference(asset_path)
        return prim

    def create_primitive_mesh(self, primitive_type, prim_path, u_patches=None, v_patches=None, stage=None):
        """
        Authors a @primitive_type mesh (one of `PRIMITIVE_MESH_TYPES`) at @prim_path, optionally
        tessellated to @u_patches x @v_patches.
        """
        _create_mesh_prim_standalone(primitive_type, prim_path, u_patches=u_patches, v_patches=v_patches, stage=stage)

    def compute_world_aabb(self, prim_path):
        """
        Returns:
            2-tuple: (aabb_min, aabb_max) world-frame axis-aligned bounds of @prim_path, each a
                3-tuple of floats.
        """
        return compute_path_world_aabb(prim_path)

    def recompute_extents(self, prim):
        """Re-syncs @prim's authored extent attribute to its actual geometry."""
        pass

    def add_semantic_labels(self, prim, label, instance_name="class"):
        """Tags @prim with semantic @label under @instance_name, for segmentation rendering."""
        pass

    def suppress_log(self, channels=None):
        """
        Returns:
            contextmanager: Suppresses @channels (or all logging, if None) for its duration.
        """
        return contextlib.nullcontext()

    # ---- Render-graph lifecycle ----

    @abstractmethod
    def render(self):
        """
        Advance/tick the render graph by one frame (a Kit app-update + RTX draw, or equivalent). Does
        NOT itself return pixel data -- that is a later phase's `capture_modality()`-style method.
        """

    def update_rendered_poses(self, prim_paths, positions, orientations):
        """
        Draws the rigid bodies at @prim_paths at the given world poses, for a physics backend whose simulated poses
        don't live on the stage. Only called if `needs_pose_updates` is True.

        Args:
            prim_paths (tuple of str): Prim paths of the bodies. The same tuple object is passed until the set of
                bodies changes, so implementations may cache per-body data keyed on its identity
            positions (th.Tensor): (N, 3) world positions
            orientations (th.Tensor): (N, 4) world quaternions in (x, y, z, w) order
        """
        raise NotImplementedError

    # ---- Camera capture pipeline ----

    def camera_batch_observation(self, sensors):
        """Scope camera captures from the same environment observation."""
        return contextlib.nullcontext()

    def take_batched_camera_observation(self, camera_resource, raw_modalities):
        """Return ready tensors and label metadata by raw modality if the whole camera was captured."""
        return None

    def camera_observation(self, camera_resource, raw_modalities):
        """Scope work shared by the annotators of one camera observation."""
        return contextlib.nullcontext()

    @abstractmethod
    def create_camera_resource(self, prim_path, resolution, force_new=False):
        """
        Creates a backend-specific rendering resource (e.g. a Replicator render product) for the camera
        prim at @prim_path, sized to @resolution = (width, height). @force_new forces creation of a new
        resource even if the backend has a stale cached one at the same @prim_path (needed when
        recreating a resource right after destroying the previous one at the same path).

        Returns:
            object: Opaque handle to be passed to attach_modality/destroy_camera_resource.
        """

    @abstractmethod
    def destroy_camera_resource(self, camera_resource):
        """Destroys a camera resource previously returned by create_camera_resource."""

    @abstractmethod
    def create_annotator(self, raw_modality_name):
        """
        Creates (but does not yet attach) a backend-specific annotator for @raw_modality_name (one of
        VisionSensor.RAW_SENSOR_TYPES' values).

        Returns:
            object: Opaque handle to be passed to attach_modality/detach_modality/get_modality_data.
        """

    @abstractmethod
    def attach_modality(self, annotator, camera_resource):
        """Attaches @annotator (from create_annotator) to @camera_resource so it starts collecting data."""

    @abstractmethod
    def detach_modality(self, annotator, camera_resource):
        """Detaches @annotator from @camera_resource. Tolerates backend-specific teardown quirks."""

    @abstractmethod
    def get_modality_data(self, annotator, device=None):
        """
        Returns:
            dict or array: The current raw observation for @annotator -- either a dict with "data"/"info"
                keys or a direct array/tensor, depending on modality (mirrors the underlying annotator's
                own return convention). @device, if given, requests data placed on that device.
        """
