import math
from collections.abc import Iterable
from typing import Literal

import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
import omnigibson.utils.transform_utils as T
from omnigibson.prims.material_prim import MaterialPrim
from omnigibson.prims.prim_base import BasePrim
from omnigibson.utils.transform_utils import quat2euler
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import (
    get_world_pose_with_scale,
    get_world_pose,
    get_local_pose,
    ensure_usd_api,
    is_prim_path_valid,
)

# Create module logger
logger = create_module_logger(module_name=__name__)

# Parent-frame poses computed by _set_xform_properties(), keyed by the exact world pose and parent world transform they
# came from: the scenes of a vector env load the same objects at the same temporary pose, so the same inputs repeat
_PARENT_POSES = dict()
_PARENT_POSES_MAX = 10000


class XFormPrim(BasePrim):
    """
    Provides high level functions to deal with an Xform prim and its attributes/ properties.
    If there is an Xform prim present at the path, it will use it. Otherwise, a new XForm prim at
    the specified prim path will be created when self.load(...) is called.

    Note: the prim will have "xformOp:orient", "xformOp:translate" and "xformOp:scale" only post init,
        unless it is a non-root articulation link.

    Args:
        relative_prim_path (str): Scene-local prim path of the Prim to encapsulate or create.
        name (str): Name for the object. Names need to be unique per scene.
        load_config (None or dict): If specified, should contain keyword-mapped values that are relevant for
            loading this prim at runtime. For this xform prim, the below values can be specified:

            scale (None or float or 3-array): If specified, sets the scale for this object. A single number corresponds
                to uniform scaling along the x,y,z axes, whereas a 3-array specifies per-axis scaling.
    """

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

    def _load(self):
        with og.sim.editing_usd():
            return og.sim.stage.DefinePrim(self.prim_path, "Xform")

    def _post_load(self):
        # run super first
        super()._post_load()

        # Make sure all xforms have pose and scaling info
        # These only need to be done if we are creating this prim from scratch AND it is not an instanceable / proxy prim.
        # Pre-created OG objects' prims always have these things set up ahead of time.
        # Note that if this is an instanceable prim, we also don't need write these properties
        # TODO: This still breaks things downstream so we assert here to make sure we have backwards-compatibility with the expected prim types
        assert not self._prim.IsInstanceable() and not self._prim.IsInstanceProxy(), (
            "Support for instanceable prims has not been implemented yet!"
        )
        if not self._xform_props_pre_loaded and not self._prim.IsInstanceable() and not self._prim.IsInstanceProxy():
            self._set_xform_properties()

        # Cache the original scale from the USD so that when EntityPrim sets the scale for each link (Rigid/ClothPrim),
        # the new scale is with respect to the original scale. XFormPrim's scale always matches the scale in the USD.
        # Must match og.sim.device explicitly, like the scale property itself.
        self.original_scale = th.tensor(self.get_attribute("xformOp:scale"), device=og.sim.device)

        # Grab the attached material if it exists. Materials are a rendering-only concern (no physics
        if og.sim.render_backend.supports_materials and self.has_material():
            material_prim_path = self._binding_api.GetDirectBinding().GetMaterialPath().pathString
            material_name = f"{self.name}:material"
            material = MaterialPrim.get_material(scene=self.scene, prim_path=material_prim_path, name=material_name)
            assert material.loaded, f"Material prim path {material_prim_path} doesn't exist on stage."
            material.add_user(self)
            self._material = material

        # Optionally set the scale, which is specified with respect to the original scale
        if "scale" in self._load_config and self._load_config["scale"] is not None:
            self.scale = self._load_config["scale"] * self.original_scale

    def remove(self):
        # Remove the material prim if one exists
        if self._material is not None:
            self._material.remove_user(self)

        # Remove the prim
        super().remove()

    def _set_xform_properties(self):
        current_position, current_orientation = self.get_position_orientation()
        properties_to_remove = [
            "xformOp:rotateX",
            "xformOp:rotateXZY",
            "xformOp:rotateY",
            "xformOp:rotateYXZ",
            "xformOp:rotateYZX",
            "xformOp:rotateZ",
            "xformOp:rotateZYX",
            "xformOp:rotateZXY",
            "xformOp:rotateXYZ",
            "xformOp:transform",
        ]
        prop_names = self.prim.GetPropertyNames()
        xformable = lazy.pxr.UsdGeom.Xformable(self.prim)

        with og.sim.editing_usd():
            xformable.ClearXformOpOrder()
            # TODO: wont be able to delete props for non root links on articulated objects
            for prop_name in prop_names:
                if prop_name in properties_to_remove:
                    self.prim.RemoveProperty(prop_name)
            if "xformOp:scale" not in prop_names:
                xform_op_scale = xformable.AddXformOp(
                    lazy.pxr.UsdGeom.XformOp.TypeScale, lazy.pxr.UsdGeom.XformOp.PrecisionDouble, ""
                )
                xform_op_scale.Set(lazy.pxr.Gf.Vec3d([1.0, 1.0, 1.0]))
            else:
                xform_op_scale = lazy.pxr.UsdGeom.XformOp(self._prim.GetAttribute("xformOp:scale"))

            if "xformOp:translate" not in prop_names:
                xform_op_translate = xformable.AddXformOp(
                    lazy.pxr.UsdGeom.XformOp.TypeTranslate, lazy.pxr.UsdGeom.XformOp.PrecisionDouble, ""
                )
            else:
                xform_op_translate = lazy.pxr.UsdGeom.XformOp(self._prim.GetAttribute("xformOp:translate"))

            if "xformOp:orient" not in prop_names:
                xform_op_rot = xformable.AddXformOp(
                    lazy.pxr.UsdGeom.XformOp.TypeOrient, lazy.pxr.UsdGeom.XformOp.PrecisionDouble, ""
                )
            else:
                xform_op_rot = lazy.pxr.UsdGeom.XformOp(self._prim.GetAttribute("xformOp:orient"))
            xformable.SetXformOpOrder([xform_op_translate, xform_op_rot, xform_op_scale])

        # Same as XFormPrim.set_position_orientation(self, current_position, current_orientation), with the parent-frame
        # pose looked up when these exact inputs were seen before. This creates its own editing_usd context.
        parent_world_transform = get_world_pose_with_scale(str(self._prim.GetParent().GetPath()))
        key = (
            str(current_position.device),
            th.cat([current_position, current_orientation, parent_world_transform.flatten()]).cpu().numpy().tobytes(),
        )
        parent_pose = _PARENT_POSES.get(key)
        if parent_pose is None:
            parent_pose = self._world_to_parent_pose(current_position, current_orientation, parent_world_transform)
            if len(_PARENT_POSES) >= _PARENT_POSES_MAX:
                _PARENT_POSES.clear()
            # Kept on the CPU: only their values are written (via tolist())
            _PARENT_POSES[key] = tuple(x.cpu() for x in parent_pose)
        self._set_parent_pose_attributes(*parent_pose)
        new_position, new_orientation = self.get_position_orientation()
        r1 = T.quat2mat(current_orientation)
        r2 = T.quat2mat(new_orientation)
        # Make sure setting is done correctly. Position check now also uses rtol (not just atol) -- this
        # round trip goes through a world->local matrix inverse (in set_position_orientation) and back
        # (in get_position_orientation's fallback path for a not-yet-live-tracked body), and CUDA's
        # matmul/inverse execution order can differ slightly from CPU's, producing small but real
        # floating-point divergence that SCALES WITH the coordinate's own magnitude (confirmed
        # empirically under Newton+CUDA: ~2e-4 absolute for a meta-link at ~0.93, ~2e-2 absolute for a
        # deeper-nested visual mesh at ~150 -- a fixed atol that covers one under-covers the other,
        # since deeper parent chains compound the per-level rounding difference). This exact code path
        # always ran on CPU before, where the same divergence doesn't occur.
        assert th.allclose(new_position, current_position, atol=1e-4, rtol=1e-3) and th.allclose(r1, r2, atol=1e-3), (
            f"{self.prim_path}: old_pos: {current_position}, new_pos: {new_position}, "
            f"old_orn: {current_orientation}, new_orn: {new_orientation}"
        )

    @property
    def _collision_filter_api(self):
        return ensure_usd_api(self._prim, lazy.pxr.UsdPhysics.FilteredPairsAPI)

    @property
    def _binding_api(self):
        return ensure_usd_api(self.prim, lazy.pxr.UsdShade.MaterialBindingAPI)

    def has_material(self):
        """
        Returns:
            bool: True if there is a visual material bound to this prim. False otherwise
        """
        material_path = self._binding_api.GetDirectBinding().GetMaterialPath().pathString
        return material_path != "" and is_prim_path_valid(material_path)

    def set_position_orientation(
        self, position=None, orientation=None, frame: Literal["world", "parent", "scene"] = "world"
    ):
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
        position = th.as_tensor(position, dtype=th.float32, device=og.sim.device)
        orientation = th.as_tensor(orientation, dtype=th.float32, device=og.sim.device)

        # Convert to from scene-relative to world if necessary
        if frame == "scene":
            assert self.scene is not None, "cannot set position and orientation relative to scene without a scene"
            position, orientation = self.scene.convert_scene_relative_pose_to_world(position, orientation)

        # If the current pose is not in parent frame, convert to parent frame since that's what we can set.
        if frame != "parent":
            parent_world_transform = get_world_pose_with_scale(str(self._prim.GetParent().GetPath()))
            position, orientation = self._world_to_parent_pose(position, orientation, parent_world_transform)

        self._set_parent_pose_attributes(position, orientation)

    def _world_to_parent_pose(self, position, orientation, parent_world_transform):
        """
        Converts a world-frame pose of this prim into its parent's frame.

        Args:
            position (th.tensor): (x,y,z) world position, float32 on og.sim.device
            orientation (th.tensor): (x,y,z,w) world quaternion, float32 on og.sim.device
            parent_world_transform (th.tensor): (4, 4) world transform of the parent, with scale

        Returns:
            2-tuple:
                - th.tensor: (x,y,z) position in the parent frame
                - th.tensor: (x,y,z,w) quaternion orientation in the parent frame
        """
        world_transform = T.pose2mat((position, orientation))
        local_transform = th.linalg.inv_ex(parent_world_transform).inverse @ world_transform
        local_transform[:3, :3] /= th.linalg.norm(local_transform[:3, :3], dim=0)  # unscale local transform's rotation

        # Check that the local transform consists only of a position, scale and rotation
        product = local_transform[:3, :3] @ local_transform[:3, :3].T
        assert th.allclose(product, th.diag(th.diag(product)), atol=1e-3), (
            f"{self._prim.GetPath()} local transform is not orthogonal."
        )

        # Return the local pose
        return T.mat2pose(local_transform)

    def _set_parent_pose_attributes(self, position, orientation):
        """
        Writes this prim's parent-frame pose to its translate and orient xform ops.

        Args:
            position (th.tensor): (x,y,z) position in the parent frame
            orientation (th.tensor): (x,y,z,w) quaternion orientation in the parent frame
        """
        # Assert validity of the orientation
        assert math.isclose(th.norm(orientation).item(), 1, abs_tol=1e-3), (
            f"{self.prim_path} desired orientation {orientation} is not a unit quaternion."
        )

        # Actually set the local pose now.
        properties = self.prim.GetPropertyNames()
        position = lazy.pxr.Gf.Vec3d(*position.tolist())
        if "xformOp:translate" not in properties:
            logger.error("Translate property needs to be set for {} before setting its position".format(self.name))
        self.set_attribute("xformOp:translate", position)
        orientation = orientation[[3, 0, 1, 2]].tolist()
        if "xformOp:orient" not in properties:
            logger.error("Orient property needs to be set for {} before setting its orientation".format(self.name))
        xform_op = self._prim.GetAttribute("xformOp:orient")
        if xform_op.GetTypeName() == "quatf":
            rotq = lazy.pxr.Gf.Quatf(*orientation)
        else:
            rotq = lazy.pxr.Gf.Quatd(*orientation)
        with og.sim.editing_usd():
            xform_op.Set(rotq)

        if og.sim.fabric_hierarchy is not None:
            og.sim.fabric_hierarchy.update_world_xforms()

        # Tensorized state caches (AABB / Touching / Adjacency / ...) read from pose tensors
        # that are now one frame behind. Flag them as stale so the next state read forces a
        # refresh via the lazy-refresh gate in TensorizedState._get_value.
        from omnigibson.object_states.tensorized_state import TensorizedState

        TensorizedState.caches_dirty = True

    def get_position_orientation(self, frame: Literal["world", "scene", "parent"] = "world", clone=True):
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
            return get_world_pose(self.prim_path)
        elif frame == "scene":
            assert self.scene is not None, "Cannot get position and orientation relative to scene without a scene"
            return self.scene.convert_world_pose_to_scene_relative(*get_world_pose(self.prim_path))
        else:
            return get_local_pose(self.prim_path)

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
        return T.calculate_xy_plane_angle(self.get_position_orientation()[1])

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
        aabb_min, aabb_max = og.sim.render_backend.compute_world_aabb(self.prim_path)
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
        return get_world_pose_with_scale(self.prim_path)

    def transform_local_points_to_world(self, points):
        # points are always CPU (authored USD mesh geometry), but scaled_transform can be CUDA-resident
        # (e.g. a Newton-tracked link's live world pose on a CUDA device). Move points to match the
        # transform's device, not the reverse -- callers (e.g. aabb/aabb_center) combine the result with
        # other pose-derived quantities like get_position_orientation(), which live on whatever device
        # physics state is actually on, so the result must track that device, not points' authoring device.
        return T.transform_points(points.to(self.scaled_transform.device), self.scaled_transform)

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
        return th.tensor(scale, device=og.sim.device)

    @scale.setter
    def scale(self, scale):
        """
        Sets prim's scale with respect to the local frame (the prim's parent frame).

        Args:
            scale (float or th.tensor): scale to be applied to the prim's dimensions. shape is (3, ).
                                          Defaults to None, which means left unchanged.
        """
        if isinstance(scale, th.Tensor):
            scale = scale
        elif isinstance(scale, Iterable):
            scale = th.tensor(scale, dtype=th.float32)
        else:
            scale = th.ones(3, dtype=th.float32) * scale
        assert th.all(scale > 0), f"Scale {scale} must consist of positive numbers."
        # Invalidate the cached scale
        self._cached_scale = None
        scale = lazy.pxr.Gf.Vec3d(*scale.tolist())
        properties = self.prim.GetPropertyNames()
        if "xformOp:scale" not in properties:
            logger.error("Scale property needs to be set for {} before setting its scale".format(self.name))
        self.set_attribute("xformOp:scale", scale)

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
        with og.sim.editing_usd():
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
        self_api = self._collision_filter_api
        other_api = prim._collision_filter_api
        with og.sim.editing_usd():
            # Add to both this prim's and the other prim's filtered pair
            self_api.GetFilteredPairsRel().AddTarget(prim.prim_path)
            other_api.GetFilteredPairsRel().AddTarget(self.prim_path)

    def remove_filtered_collision_pair(self, prim):
        """
        Removes a collision filter pair with another prim

        Args:
            prim (XFormPrim): Another prim to remove filter collisions with
        """
        self_api = self._collision_filter_api
        other_api = prim._collision_filter_api
        with og.sim.editing_usd():
            self_api.GetFilteredPairsRel().RemoveTarget(prim.prim_path)
            other_api.GetFilteredPairsRel().RemoveTarget(self.prim_path)

    def _dump_state(self):
        pos, ori = self.get_position_orientation()
        return dict(pos=pos, ori=ori)

    def _load_state(self, state):
        pos, orn = state["pos"], state["ori"]
        self.set_position_orientation(pos, orn)

    def serialize(self, state):
        return th.cat([state["pos"], state["ori"]])

    def deserialize(self, state):
        # We deserialize deterministically by knowing the order of values -- pos, ori
        return dict(pos=state[0:3], ori=state[3:7]), 7
