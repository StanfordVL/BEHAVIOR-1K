from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
import omnigibson.utils.transform_utils as T
from omnigibson.entities.state import EntityState
from omnigibson.usd.entity import UsdProperties
from omnigibson.usd import NATIVE_ASSETS, get_asset_importer
from omnigibson.usd.authoring import TransformEditor
from omnigibson.usd.stage import (
    StageReference,
    stage_reference,
    validate_relative_prim_path,
    resolve_for_load,
    set_prim_attribute,
)
from omnigibson.utils.transform_utils import quat2euler
from omnigibson.utils.python_utils import Recreatable
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import (
    absolute_prim_path_to_scene_relative,
    delete_or_deactivate_prim,
    scene_relative_prim_path_to_absolute,
    get_world_pose_with_scale,
    get_world_pose,
    get_local_pose,
    ensure_usd_api,
    is_prim_path_valid,
)

PoseFrame = Literal["world", "parent", "scene"]

logger = create_module_logger(module_name=__name__)


def _create_transform(path):
    sim = og.require_simulator()
    with sim.editing_usd():
        return sim.stage.DefinePrim(path, "Xform")


def set_prim_scale(prim, name, scale):
    """Apply the same scale conversion and positivity check for authored data and public handles."""
    if not isinstance(scale, th.Tensor):
        if isinstance(scale, Iterable):
            scale = th.tensor(scale, dtype=th.float32)
        else:
            scale = th.ones(3, dtype=th.float32) * scale
    assert th.all(scale > 0), f"Scale {scale} must consist of positive numbers."
    value = lazy.pxr.Gf.Vec3d(*scale.tolist())
    if "xformOp:scale" not in prim.GetPropertyNames():
        logger.error("Scale property needs to be set for {} before setting its scale".format(name))
    set_prim_attribute(prim, "xformOp:scale", value)


def has_bound_material(prim):
    binding = ensure_usd_api(prim, lazy.pxr.UsdShade.MaterialBindingAPI)
    path = binding.GetDirectBinding().GetMaterialPath().pathString
    return path != "" and is_prim_path_valid(path)


def filter_collision_pair(first, second):
    """Author reciprocal collision filters on two USD prims in one edit."""
    first_api = ensure_usd_api(first, lazy.pxr.UsdPhysics.FilteredPairsAPI)
    second_api = ensure_usd_api(second, lazy.pxr.UsdPhysics.FilteredPairsAPI)
    with og.require_simulator().editing_usd():
        first_api.GetFilteredPairsRel().AddTarget(second.GetPath())
        second_api.GetFilteredPairsRel().AddTarget(first.GetPath())
        importer = get_asset_importer(first.GetStage())
        if importer is not None:
            importer.filter_pair(str(first.GetPath()), str(second.GetPath()), True)


class TransformAPI(UsdProperties, EntityState, Recreatable):
    """Share pose, scale and transform editing across spatial objects and USD handles.

    The concrete binding supplies the scene path and access to the composed node.

    Args:
        relative_prim_path (str): USD path relative to the scene.
        name (str): Unique name within the scene.
        load_config (dict or None): Optional transform settings. A scalar scale applies to all axes.
            A three-element scale applies per axis.
    """

    # The concrete binding initializes the configuration before the load hooks run.
    _load_config: dict

    def __init__(
        self,
        relative_prim_path,
        name,
        load_config=None,
    ):
        # Other values that will be filled in at runtime
        self._material = None
        self.original_scale = None
        self._cached_scale = None

        # Run super method
        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            load_config=load_config,
        )
        self._xform_props_pre_loaded = self._load_config.get("xform_props_pre_loaded", False)

    def _load(self):
        return _create_transform(self.prim_path)

    def _post_load(self):
        # run super first
        super()._post_load()

        self.original_scale = TransformEditor(self.prim, self.prim_path).import_scale(
            self.get_position_orientation, prepared=self._xform_props_pre_loaded
        )

        # Material users only exist on rendering backends.
        if og.require_simulator().render_backend.supports_materials and self.has_material():
            from omnigibson.usd.material import MaterialPrim

            material_prim_path = self._binding_api.GetDirectBinding().GetMaterialPath().pathString
            material_name = f"{self.name}:material"
            material = MaterialPrim.get_material(scene=self.scene, prim_path=material_prim_path, name=material_name)
            assert material.loaded, f"Material prim path {material_prim_path} doesn't exist on stage."
            material.add_user(self)
            self._material = material

        # Optionally set the scale, which is specified with respect to the original scale
        if "scale" in self._load_config and self._load_config["scale"] is not None:
            self.scale = self._load_config["scale"] * self.original_scale

    def remove(self) -> None:
        # Remove the material prim if one exists
        if self._material is not None:
            self._material.remove_user(self)

        # Remove the prim
        super().remove()

    @property
    def _collision_filter_api(self):
        return ensure_usd_api(self.prim, lazy.pxr.UsdPhysics.FilteredPairsAPI)

    @property
    def _binding_api(self):
        return ensure_usd_api(self.prim, lazy.pxr.UsdShade.MaterialBindingAPI)

    def has_material(self):
        """
        Returns:
            bool: True if there is a visual material bound to this prim. False otherwise
        """
        return has_bound_material(self.prim)

    def set_position_orientation(self, position=None, orientation=None, frame: PoseFrame = "world"):
        """
        Sets prim's pose with respect to the specified frame

        Args:
            position (None or 3-array): if specified, (x,y,z) position in the world frame
                Default is None, which means left unchanged.
            orientation (None or 4-array): if specified, (x,y,z,w) quaternion orientation in the world frame.
                Default is None, which means left unchanged.
            frame (Literal): frame to set the pose with respect to, defaults to "world". parent frame
                set position relative to the object parent. scene frame set position relative to the scene.
        """
        assert frame in ["world", "parent", "scene"], f"Invalid frame '{frame}'. Must be 'world', 'parent', or 'scene'."

        # If no position or no orientation are given, get the current position and orientation of the object
        if position is None or orientation is None:
            current_position, current_orientation = self.get_position_orientation(frame=frame)
            position = current_position if position is None else position
            orientation = current_orientation if orientation is None else orientation

        # Convert to th.Tensor if necessary. Must land on og.sim.device explicitly (not whatever device
        # the caller happened to pass, nor bare th.as_tensor's default of CPU) -- get_position_orientation()
        # above already returns og.sim.device-consistent tensors, but a caller supplying only one of
        # position/orientation explicitly (a bare, device-less th.tensor(...), a common and otherwise
        # reasonable pattern) would otherwise combine that with the other, fetched value on a
        # potentially different device below.
        sim = og.require_simulator()
        position = th.as_tensor(position, dtype=th.float32, device=sim.device)
        orientation = th.as_tensor(orientation, dtype=th.float32, device=sim.device)

        # Convert to from scene-relative to world if necessary
        if frame == "scene":
            assert self.scene is not None, "cannot set position and orientation relative to scene without a scene"
            position, orientation = self.scene.convert_scene_relative_pose_to_world(position, orientation)

        TransformEditor(self.prim, self.prim_path).set_pose(position, orientation, parent_frame=frame == "parent")

    def get_position_orientation(self, frame: PoseFrame = "world", clone=True):
        """
        Gets prim's pose with respect to the specified frame.

        Args:
            frame (Literal): frame to get the pose with respect to. Default to world.
                parent frame: get position relative to the object parent.
                scene frame: get position relative to the scene.
            clone (bool): Whether to clone the internal buffer or not when grabbing data

        Returns:
            2-tuple:
                - th.Tensor: (x,y,z) position in the specified frame
                - th.Tensor: (x,y,z,w) quaternion orientation in the specified frame
        """
        assert frame in ["world", "parent", "scene"], f"Invalid frame '{frame}'. Must be 'world', 'parent', or 'scene'."
        if frame == "world":
            return get_world_pose(self._stage_path)
        elif frame == "scene":
            assert self.scene is not None, "Cannot get position and orientation relative to scene without a scene"
            return self.scene.convert_world_pose_to_scene_relative(*get_world_pose(self._stage_path))
        else:
            return get_local_pose(self._stage_path)

    def set_position(self, position):
        """
        Set this prim's position with respect to the world frame

        Args:
            position (3-array): (x,y,z) global cartesian position to set
        """
        logger.warning(
            "set_position is deprecated and will be removed in a future release. Use set_position_orientation(position=position) instead"
        )
        return self.set_position_orientation(position=position)

    def get_position(self):
        """
        Get this prim's position with respect to the world frame

        Returns:
            3-array: (x,y,z) global cartesian position of this prim
        """
        logger.warning(
            "get_position is deprecated and will be removed in a future release. Use get_position_orientation()[0] instead."
        )
        return self.get_position_orientation()[0]

    def set_orientation(self, orientation):
        """
        Set this prim's orientation with respect to the world frame

        Args:
            orientation (4-array): (x,y,z,w) global quaternion orientation to set
        """
        logger.warning(
            "set_orientation is deprecated and will be removed in a future release. Use set_position_orientation(orientation=orientation) instead"
        )
        self.set_position_orientation(orientation=orientation)

    def get_orientation(self):
        """
        Get this prim's orientation with respect to the world frame

        Returns:
            4-array: (x,y,z,w) global quaternion orientation of this prim
        """
        logger.warning(
            "get_orientation is deprecated and will be removed in a future release. Use get_position_orientation()[1] instead"
        )
        return self.get_position_orientation()[1]

    def get_rpy(self):
        """
        Get this prim's orientation with respect to the world frame

        Returns:
            3-array: (roll, pitch, yaw) global euler orientation of this prim
        """
        return quat2euler(self.get_position_orientation()[1])

    def get_xy_orientation(self):
        """
        Get this prim's orientation on the XY plane of the world frame. This is obtained by
        projecting the forward vector onto the XY plane and then computing the angle.
        """
        return T.z_angle_from_quat(self.get_position_orientation()[1])

    def get_local_pose(self):
        """
        Gets prim's pose with respect to the prim's local frame (its parent frame)

        Returns:
            2-tuple:
                - 3-array: (x,y,z) position in the local frame
                - 4-array: (x,y,z,w) quaternion orientation in the local frame
        """
        logger.warning(
            'get_local_pose is deprecated and will be removed in a future release. Use get_position_orientation(frame="parent") instead'
        )
        return self.get_position_orientation(frame="parent")

    def set_local_pose(self, position=None, orientation=None):
        """
        Sets prim's pose with respect to the local frame (the prim's parent frame).

        Args:
            position (None or 3-array): if specified, (x,y,z) position in the local frame of the prim
                (with respect to its parent prim). Default is None, which means left unchanged.
            orientation (None or 4-array): if specified, (x,y,z,w) quaternion orientation in the local frame of the prim
                (with respect to its parent prim). Default is None, which means left unchanged.
        """
        logger.warning(
            'set_local_pose is deprecated and will be removed in a future release. Use set_position_orientation(position=position, orientation=orientation, frame="parent") instead'
        )
        return self.set_position_orientation(position, orientation, frame="parent")

    @property
    def aabb(self):
        aabb_min, aabb_max = og.require_simulator().render_backend.compute_world_aabb(self._stage_path)
        logger.warning(
            "Computing AABB of an XFormPrim using the USD context is slow and unreliable, especially when fabric is enabled. "
            "This is provided as a convenience for USD editing use cases and should generally not be used for physical objects."
        )
        return th.tensor(aabb_min), th.tensor(aabb_max)

    @property
    def aabb_center(self):
        min_corner, max_corner = self.aabb
        return (min_corner + max_corner) / 2

    @property
    def aabb_extent(self):
        min_corner, max_corner = self.aabb
        return max_corner - min_corner

    @property
    def scaled_transform(self):
        """
        Returns the scaled transform of this prim.
        """
        return get_world_pose_with_scale(self._stage_path)

    def transform_local_points_to_world(self, points):
        # Authored points are on CPU. Read the live pose once and keep the result on its device.
        transform = self.scaled_transform
        return T.transform_points(points.to(transform.device), transform)

    @property
    def scale(self):
        """
        Gets prim's scale with respect to the local frame (the parent's frame).

        Returns:
            th.tensor: scale applied to the prim's dimensions in the local frame. shape is (3, ).
        """
        if self._cached_scale is not None:
            return self._cached_scale
        scale = self.get_attribute("xformOp:scale")
        assert scale is not None, "Attribute 'xformOp:scale' is None for prim {}".format(self.name)
        # Must match og.sim.device explicitly, like position/orientation -- callers routinely combine
        # this with get_position_orientation()'s result (e.g. mesh.scale * com + local_pos style
        # computations throughout rigid_prim.py/geom_prim.py).
        return th.tensor(scale, device=og.require_simulator().device)

    @scale.setter
    def scale(self, scale):
        """
        Sets prim's scale with respect to the local frame (the prim's parent frame).

        Args:
            scale (float or th.tensor): scale to be applied to the prim's dimensions. shape is (3, ).
                                          Defaults to None, which means left unchanged.
        """
        set_prim_scale(self.prim, self.name, scale)
        self._cached_scale = None

    @property
    def material(self):
        """
        Returns:
            None or MaterialPrim: The bound material to this prim, if there is one
        """
        return self._material

    @material.setter
    def material(self, material):
        """
        Set the material @material for this prim. This will also bind the material to this prim

        Args:
            material (MaterialPrim): Material to bind to this prim
        """
        binding_api = self._binding_api
        with og.require_simulator().editing_usd():
            binding_api.Bind(
                lazy.pxr.UsdShade.Material(material.prim),
                bindingStrength=lazy.pxr.UsdShade.Tokens.weakerThanDescendants,
            )
        self._material = material

    def add_filtered_collision_pair(self, prim):
        """
        Adds a collision filter pair with another prim

        Args:
            prim (XFormPrim): Another prim to filter collisions with
        """
        filter_collision_pair(self.prim, prim.prim)

    def remove_filtered_collision_pair(self, prim):
        """
        Removes a collision filter pair with another prim

        Args:
            prim (XFormPrim): Another prim to remove filter collisions with
        """
        self_api = self._collision_filter_api
        other_api = prim._collision_filter_api
        with og.require_simulator().editing_usd():
            self_api.GetFilteredPairsRel().RemoveTarget(prim.prim_path)
            other_api.GetFilteredPairsRel().RemoveTarget(self.prim_path)
            importer = get_asset_importer(self_api.GetPrim().GetStage())
            if importer is not None:
                importer.filter_pair(self.prim_path, prim.prim_path, False)

    def _dump_state(self):
        pos, ori = self.get_position_orientation()
        return dict(pos=pos, ori=ori)

    def _load_state(self, state):
        pos, orn = state["pos"], state["ori"]
        self.set_position_orientation(pos, orn)

    def serialize(self, state):
        return th.cat([state["pos"], state["ori"]])

    def deserialize(self, state) -> tuple[dict, int]:
        # We deserialize deterministically by knowing the order of values -- pos, ori
        return dict(pos=state[0:3], ori=state[3:7]), 7


@dataclass(slots=True, eq=False, weakref_slot=True)
class AuthoredFrame:
    """World-space anchor for a scene root, light or floor. The stage owns its transform."""

    prim_path: str
    _stage_ref: StageReference | None
    original_scale: th.Tensor

    def _detach(self):
        self._stage_ref = None

    def _current_stage(self):
        stage = self._stage_ref.current() if self._stage_ref is not None else None
        if stage is None:
            raise ValueError(f"Detached frame at {self.prim_path}")
        return stage

    @property
    def prim(self):
        return self._current_stage().GetPrimAtPath(self.prim_path)

    def get_position_orientation(self):
        self._current_stage()
        return get_world_pose(self.prim_path)

    def set_position_orientation(self, position=None, orientation=None):
        if position is None or orientation is None:
            xyz, xyzw = self.get_position_orientation()
            position = xyz if position is None else position
            orientation = xyzw if orientation is None else orientation
        sim = og.require_simulator()
        TransformEditor(self.prim, self.prim_path).set_pose(
            th.as_tensor(position, dtype=th.float32, device=sim.device),
            th.as_tensor(orientation, dtype=th.float32, device=sim.device),
            parent_frame=False,
        )


def editable_frame(data, scene, name, *, initialized):
    """Publish a user-requested transform without rerunning the USD import."""
    relative_prim_path = absolute_prim_path_to_scene_relative(scene, data.prim_path)
    from omnigibson.usd.handles import XFormPrim

    frame = XFormPrim(relative_prim_path=relative_prim_path, name=name)
    frame._adopt_transform(scene, data)
    if initialized:
        frame.initialize()
    return frame


def remove_frame(frame):
    """Release a public frame's material users or remove the private anchor directly."""
    if not isinstance(frame, AuthoredFrame):
        frame.remove()
        return
    frame._current_stage()
    if delete_or_deactivate_prim(frame.prim_path):
        frame._detach()
    else:
        logger.warning(f"Could not delete or deactivate {frame.prim_path}")


def import_frame(scene, relative_prim_path, name, *, geometry=False):
    """Load a world-space anchor, retaining a handle for renderers with material users."""
    if not NATIVE_ASSETS or og.require_simulator().render_backend.supports_materials:
        from omnigibson.usd.handles import GeomPrim, XFormPrim

        handle_type = GeomPrim if geometry else XFormPrim
        frame = handle_type(relative_prim_path=relative_prim_path, name=name)
        frame.load(scene)
        return frame

    validate_relative_prim_path(relative_prim_path)
    path = scene_relative_prim_path_to_absolute(scene, relative_prim_path)
    prim = resolve_for_load(path, lambda: _create_transform(path))
    original_scale = TransformEditor(prim, path).import_scale(lambda: get_world_pose(path))
    return AuthoredFrame(path, stage_reference(prim), original_scale)
