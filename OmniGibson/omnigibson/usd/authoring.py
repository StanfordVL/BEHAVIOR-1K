"""Loss-checked USD transform edits shared by asset import and explicit pose writes."""

from contextlib import contextmanager
from contextvars import ContextVar
import math
import struct

import numpy as np
import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
import omnigibson.utils.transform_utils as T
from omnigibson.usd import NATIVE_ASSETS
from omnigibson.usd.stage import set_prim_attribute
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import (
    _transform_tensor,
    _pose_tensors,
    _pose_values,
    get_world_pose_with_scale,
)

logger = create_module_logger(module_name=__name__)

# Parent-frame poses computed by normalize(), keyed by the exact world pose and parent world transform they
# came from: the scenes of a vector env load the same objects at the same temporary pose, so the same inputs repeat
_PARENT_POSES = dict()
_PARENT_POSES_MAX = 10000
_VERIFIED_ROUND_TRIPS = set()
_IMPORT_ROTATIONS: ContextVar[dict[tuple[str, th.device, bytes], th.Tensor] | None] = ContextVar(
    "import_rotations", default=None
)


@contextmanager
def reuse_import_rotations():
    """Share validated rotations during one scene import, without retaining device tensors after load."""
    rotations = {}
    token = _IMPORT_ROTATIONS.set(rotations)
    try:
        yield
    finally:
        _IMPORT_ROTATIONS.reset(token)
        rotations.clear()


def import_rotation_matrix(orientation, *, device=None):
    """Return a read-only rotation for one float32 quaternion during scene import."""
    rotations = _IMPORT_ROTATIONS.get()
    target = orientation.device if device is None else th.device(device)
    if (
        rotations is None
        or orientation.dtype != th.float32
        or orientation.shape != (4,)
        or orientation.requires_grad
        or not orientation.is_contiguous()
    ):
        return T.quat2mat(orientation.to(target))
    key = "quaternion", target, orientation.cpu().numpy().tobytes()
    matrix = rotations.get(key)
    if matrix is None:
        matrix = T.quat2mat(orientation.to(target, non_blocking=True))
        rotations[key] = matrix
    return matrix


def clear_pose_cache():
    """Release cached parent-frame poses when the owning simulation is cleared."""
    _PARENT_POSES.clear()
    _VERIFIED_ROUND_TRIPS.clear()


def _round_trip_key(before, after):
    """All inputs of the position and rotation checks, including signed zeros."""
    if not NATIVE_ASSETS or not og.require_simulator().is_stopped():
        return None
    values = (*before, *after)
    device = values[0].device
    if any(
        t.dtype != th.float32 or t.device != device or t.shape != (n,) or t.requires_grad
        for t, n in zip(values, (3, 4, 3, 4), strict=True)
    ):
        return None
    return device, th.cat(values).cpu().numpy().tobytes()


def _world_pose_bytes(translation, quaternion):
    # Scale is already removed by get_world_pose. Compare all seven values before
    # the float32 cast, including the sign of zero. Parent scale is keyed separately.
    return struct.pack("=7d", *translation, *quaternion)


def get_prim_scale(prim):
    scale = prim.GetAttribute("xformOp:scale").Get()
    device = og.require_simulator().device
    if NATIVE_ASSETS and th.device(device).type == "cuda" and th.get_default_dtype() == th.float32:
        # Gf indexes its floating vectors as Python floats, so torch uses the
        # default dtype even for double USD attributes. Keep that conversion.
        if isinstance(scale, (lazy.pxr.Gf.Vec3d, lazy.pxr.Gf.Vec3f, lazy.pxr.Gf.Vec3h)):
            return th.from_numpy(np.asarray(scale, dtype=np.float32)).to(device, non_blocking=True)
    return th.tensor(scale, device=device)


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
        # Always read back this write. Only reuse a successful numerical check
        # when the caller provided exactly the same four vectors on this device.
        before = current_position, current_orientation
        after = read_pose()
        key = _round_trip_key(before, after)
        if key is not None and key in _VERIFIED_ROUND_TRIPS:
            return
        self._verify_world_pose(*before, *after)
        if key is not None:
            if len(_VERIFIED_ROUND_TRIPS) >= _PARENT_POSES_MAX:
                _VERIFIED_ROUND_TRIPS.clear()
            _VERIFIED_ROUND_TRIPS.add(key)

    def normalize_mesh(self, verified):
        """Reuse verified round trips for stopped meshes, still checking each authored result."""
        sim = og.require_simulator()
        read_matrix = sim.physics_backend.get_world_transform_with_scale
        before = _pose_values(read_matrix(self.prim_path))
        self._reset_xform_ops()
        parent = read_matrix(str(self.prim.GetParent().GetPath()))
        inputs = (str(sim.device), _world_pose_bytes(*before), memoryview(parent).tobytes())
        previous = verified.get(inputs)
        if previous is not None:
            key, cached_pose, expected = previous
            # Follow the same cache eviction policy as regular XFormPrims.
            if _PARENT_POSES.get(key) is cached_pose:
                self._set_parent_pose_attributes(*cached_pose)
                actual = _pose_values(read_matrix(self.prim_path))
                if _world_pose_bytes(*actual) != expected:
                    self._verify_world_pose(*_pose_tensors(*before), *_pose_tensors(*actual))
                return

        world_pose = _pose_tensors(*before)
        parent_world_transform = _transform_tensor(parent, sim.device)
        key, parent_pose = self._parent_pose_for_authoring(*world_pose, parent_world_transform)
        self._set_parent_pose_attributes(*parent_pose)
        actual = _pose_values(read_matrix(self.prim_path))
        self._verify_world_pose(*world_pose, *_pose_tensors(*actual))
        if key in _PARENT_POSES:
            if len(verified) >= _PARENT_POSES_MAX:
                verified.clear()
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
        r1 = import_rotation_matrix(current_orientation)
        r2 = import_rotation_matrix(new_orientation)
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
        world_transform = T.pose2mat((position, orientation))
        inverse = th.linalg.inv_ex(parent_world_transform).inverse
        local_transform = inverse @ world_transform
        # Keep the single-matrix multiply above. Batched GEMM can change its reduction order.
        # With homogeneous weight one, mat2pose copies xyz unchanged. All validation and
        # rotation inputs are then in the first three columns, including scale and signed zeros.
        # Object import and scene restores can use the same validated orientation.
        rotations = _IMPORT_ROTATIONS.get()
        key = None
        if rotations is not None and local_transform.dtype == th.float32 and not local_transform.requires_grad:
            matrix = local_transform.cpu().numpy()
            if matrix[3, 3] == 1.0:
                key = ("matrix", local_transform.device, matrix[:, :3].tobytes())
                cached = rotations.get(key)
                if cached is not None:
                    return local_transform[:3, 3], cached

        local_transform[:3, :3] /= th.linalg.norm(local_transform[:3, :3], dim=0)  # unscale local transform's rotation

        # Check that the local transform consists only of a position, scale and rotation
        product = local_transform[:3, :3] @ local_transform[:3, :3].T
        assert th.allclose(product, th.diag(th.diag(product)), atol=1e-3), (
            f"{self.prim.GetPath()} local transform is not orthogonal."
        )

        position, orientation = T.mat2pose(local_transform)
        if key is not None and rotations is not None:
            rotations[key] = orientation
        return position, orientation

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

        sim = og.require_simulator()
        position = lazy.pxr.Gf.Vec3d(*position.tolist())
        translate = self.prim.GetAttribute("xformOp:translate")
        if not translate:
            logger.error("Translate property needs to be set for {} before setting its position".format(self.prim_path))
        set_prim_attribute(self.prim, "xformOp:translate", position)
        with sim.editing_usd():
            orient = self.prim.GetAttribute("xformOp:orient")
            if not orient:
                logger.error(
                    "Orient property needs to be set for {} before setting its orientation".format(self.prim_path)
                )
            x, y, z, w = orientation.tolist()
            quat = lazy.pxr.Gf.Quatf if orient.GetTypeName() == "quatf" else lazy.pxr.Gf.Quatd
            orient.Set(quat(w, x, y, z))

        hierarchy = sim.fabric_hierarchy
        if hierarchy is not None:
            hierarchy.update_world_xforms()

        # Tensorized state caches (AABB / Touching / Adjacency / ...) read from pose tensors
        # that are now one frame behind. Flag them as stale so the next state read forces a
        # refresh via the lazy-refresh gate in TensorizedState._get_value.
        from omnigibson.object_states.tensorized_state import TensorizedState

        TensorizedState.caches_dirty = True
