"""Loss-checked USD transform edits shared by asset import and explicit pose writes."""

import math
import struct

import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
import omnigibson.utils.transform_utils as T
from omnigibson.usd.stage import set_prim_attribute
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import _world_pose_tensors, _world_pose_values, get_world_pose_with_scale

logger = create_module_logger(module_name=__name__)

# Parent-frame poses computed by normalize(), keyed by the exact world pose and parent world transform they
# came from: the scenes of a vector env load the same objects at the same temporary pose, so the same inputs repeat
_PARENT_POSES = dict()
_PARENT_POSES_MAX = 10000


def clear_pose_cache():
    """Release cached parent-frame poses when the owning simulation is cleared."""
    _PARENT_POSES.clear()


def _world_pose_bytes(translation, quaternion):
    # Scale is already removed by get_world_pose. Compare all seven values before
    # the float32 cast, including the sign of zero. Parent scale is keyed separately.
    return struct.pack("=7d", *translation, *quaternion)


def get_prim_scale(prim):
    return th.tensor(prim.GetAttribute("xformOp:scale").Get(), device=og.require_simulator().device)


class TransformEditor:
    """Borrow one USD prim during an edit. No object lifecycle or physics state."""

    __slots__ = ("prim", "prim_path")

    def __init__(self, prim, prim_path):
        self.prim = prim
        self.prim_path = prim_path

    def import_scale(self, read_pose, *, prepared=False, verified_poses=None):
        """Validate transform support before touching the authored operation order."""
        assert not self.prim.IsInstanceable() and not self.prim.IsInstanceProxy(), (
            "Support for instanceable prims has not been implemented yet!"
        )
        if not prepared:
            if verified_poses is None:
                self.normalize(read_pose)
            else:
                self.normalize_mesh(verified_poses)
        return get_prim_scale(self.prim)

    def normalize(self, read_pose):
        """Rewrite xform ops and check the actual pose using the caller's frame convention."""
        current_position, current_orientation = read_pose()
        self._reset_xform_ops()
        parent_world_transform = get_world_pose_with_scale(str(self.prim.GetParent().GetPath()))
        _, parent_pose = self._parent_pose_for_authoring(current_position, current_orientation, parent_world_transform)
        self._set_parent_pose_attributes(*parent_pose)
        self._verify_world_pose(current_position, current_orientation, *read_pose())

    def normalize_mesh(self, verified):
        """Share only exact, already verified round trips within one stopped link import."""
        sim = og.require_simulator()
        read_matrix = sim.physics_backend.get_world_transform_with_scale
        before = _world_pose_values(read_matrix(self.prim_path))
        self._reset_xform_ops()
        parent = read_matrix(str(self.prim.GetParent().GetPath()))
        inputs = (str(sim.device), _world_pose_bytes(*before), memoryview(parent).tobytes())
        previous = verified.get(inputs)
        if previous is not None:
            key, cached_pose, expected = previous
            # Follow the same cache eviction policy as regular XFormPrims.
            if _PARENT_POSES.get(key) is cached_pose:
                self._set_parent_pose_attributes(*cached_pose)
                actual = _world_pose_values(read_matrix(self.prim_path))
                if _world_pose_bytes(*actual) != expected:
                    self._verify_world_pose(*_world_pose_tensors(*before), *_world_pose_tensors(*actual))
                return

        world_pose = _world_pose_tensors(*before)
        parent_world_transform = th.tensor(parent, dtype=th.float32, device=sim.device).T
        key, parent_pose = self._parent_pose_for_authoring(*world_pose, parent_world_transform)
        self._set_parent_pose_attributes(*parent_pose)
        actual = _world_pose_values(read_matrix(self.prim_path))
        self._verify_world_pose(*world_pose, *_world_pose_tensors(*actual))
        if key in _PARENT_POSES:
            verified[inputs] = (key, _PARENT_POSES[key], _world_pose_bytes(*actual))

    def _reset_xform_ops(self):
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

        with og.require_simulator().editing_usd():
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
                xform_op_scale = lazy.pxr.UsdGeom.XformOp(self.prim.GetAttribute("xformOp:scale"))

            if "xformOp:translate" not in prop_names:
                xform_op_translate = xformable.AddXformOp(
                    lazy.pxr.UsdGeom.XformOp.TypeTranslate, lazy.pxr.UsdGeom.XformOp.PrecisionDouble, ""
                )
            else:
                xform_op_translate = lazy.pxr.UsdGeom.XformOp(self.prim.GetAttribute("xformOp:translate"))

            if "xformOp:orient" not in prop_names:
                xform_op_rot = xformable.AddXformOp(
                    lazy.pxr.UsdGeom.XformOp.TypeOrient, lazy.pxr.UsdGeom.XformOp.PrecisionDouble, ""
                )
            else:
                xform_op_rot = lazy.pxr.UsdGeom.XformOp(self.prim.GetAttribute("xformOp:orient"))
            xformable.SetXformOpOrder([xform_op_translate, xform_op_rot, xform_op_scale])

    def _parent_pose_for_authoring(self, current_position, current_orientation, parent_world_transform):
        # Same as XFormPrim.set_position_orientation(self, current_position, current_orientation), with the parent-frame
        # pose looked up when these exact inputs were seen before. This creates its own editing_usd context.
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
        return key, parent_pose

    def _verify_world_pose(self, current_position, current_orientation, new_position, new_orientation):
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

    def set_pose(self, position, orientation, *, parent_frame):
        if not parent_frame:
            parent = get_world_pose_with_scale(str(self.prim.GetParent().GetPath()))
            position, orientation = self._world_to_parent_pose(position, orientation, parent)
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
            f"{self.prim.GetPath()} local transform is not orthogonal."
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
            logger.error("Translate property needs to be set for {} before setting its position".format(self.prim_path))
        set_prim_attribute(self.prim, "xformOp:translate", position)
        orientation = orientation[[3, 0, 1, 2]].tolist()
        if "xformOp:orient" not in properties:
            logger.error("Orient property needs to be set for {} before setting its orientation".format(self.prim_path))
        xform_op = self.prim.GetAttribute("xformOp:orient")
        if xform_op.GetTypeName() == "quatf":
            rotq = lazy.pxr.Gf.Quatf(*orientation)
        else:
            rotq = lazy.pxr.Gf.Quatd(*orientation)
        sim = og.require_simulator()
        with sim.editing_usd():
            xform_op.Set(rotq)

        hierarchy = sim.fabric_hierarchy
        if hierarchy is not None:
            hierarchy.update_world_xforms()

        # Tensorized state caches (AABB / Touching / Adjacency / ...) read from pose tensors
        # that are now one frame behind. Flag them as stale so the next state read forces a
        # refresh via the lazy-refresh gate in TensorizedState._get_value.
        from omnigibson.object_states.tensorized_state import TensorizedState

        TensorizedState.caches_dirty = True
