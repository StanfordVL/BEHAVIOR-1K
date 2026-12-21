import math
from collections import deque

import numpy as np
import torch as th
from packaging.version import Version

import omnigibson.lazy as lazy
from omnigibson.macros import gm
from omnigibson.physics_backends import newton_raycast
from omnigibson.physics_backends.base import ParticleInstancer, PhysicsBackend
from omnigibson.physics_backends.standalone_sim_context import StandaloneSimulationContext
import omnigibson.utils.transform_utils as T
from omnigibson.utils.constants import GROUND_CATEGORIES, PrimType
from omnigibson.utils.numpy_utils import vtarray_to_torch
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import _apply_live_pose, _live_matrix_from_pose

log = create_module_logger(module_name=__name__)


def raw_world_transform(prim):
    from pxr import Gf, UsdGeom

    stage = prim.GetStage()
    pseudo_root_path = stage.GetPseudoRoot().GetPath()
    world = Gf.Matrix4d(1.0)
    p = prim
    while p and p.GetPath() != pseudo_root_path:
        xformable = UsdGeom.Xformable(p)
        if xformable:
            world = world * xformable.GetLocalTransformation()
        p = p.GetParent()
    return world


def _wp_to_torch(array):
    import warp as wp

    if array.size == 0:
        return th.from_numpy(array.numpy())
    return wp.to_torch(array)


def _physx_schema_resolver():
    """Stock SchemaResolverPhysx has no joint friction entry, so rebuilds would reset joint friction to 0."""
    import newton
    from newton._src.usd.schema_resolver import SchemaAttribute

    base = newton.usd.SchemaResolverPhysx
    joint_type = newton.usd.PrimType.JOINT

    class _SchemaResolverPhysx(base):
        mapping = {
            **base.mapping,
            joint_type: {**base.mapping[joint_type], "friction": SchemaAttribute("physxJoint:jointFriction", 0.0)},
        }

    return _SchemaResolverPhysx()


_SPHERE_SHAPE_OVERLAP_KERNEL = None


def _sphere_shape_overlap_kernel():
    global _SPHERE_SHAPE_OVERLAP_KERNEL
    if _SPHERE_SHAPE_OVERLAP_KERNEL is not None:
        return _SPHERE_SHAPE_OVERLAP_KERNEL

    import warp as wp
    from newton import GeoType
    from newton._src.geometry.kernels import sdf_box, sdf_capsule, sdf_cone, sdf_cylinder, sdf_sphere
    from newton._src.core.types import Axis

    @wp.kernel
    def kernel(
        center: wp.vec3,
        radius: float,
        cand_shape: wp.array(dtype=wp.int32),
        body_q: wp.array(dtype=wp.transform),
        shape_body: wp.array(dtype=wp.int32),
        shape_transform: wp.array(dtype=wp.transform),
        shape_type: wp.array(dtype=wp.int32),
        shape_scale: wp.array(dtype=wp.vec3),
        shape_source_ptr: wp.array(dtype=wp.uint64),
        out: wp.array(dtype=wp.int32),
    ):
        k = wp.tid()
        s = cand_shape[k]
        X_ws = shape_transform[s]
        b = shape_body[s]
        if b >= 0:
            X_ws = wp.transform_multiply(body_q[b], X_ws)
        x = wp.transform_point(wp.transform_inverse(X_ws), center)
        geo_type = shape_type[s]
        scale = shape_scale[s]
        d = float(-1.0e6)
        if geo_type == GeoType.SPHERE:
            d = sdf_sphere(x, scale[0])
        elif geo_type == GeoType.BOX:
            d = sdf_box(x, scale[0], scale[1], scale[2])
        elif geo_type == GeoType.CAPSULE:
            d = sdf_capsule(x, scale[0], scale[1], int(Axis.Z))
        elif geo_type == GeoType.CYLINDER:
            d = sdf_cylinder(x, scale[0], scale[1], int(Axis.Z))
        elif geo_type == GeoType.CONE:
            d = sdf_cone(x, scale[0], scale[1], int(Axis.Z))
        elif (geo_type == GeoType.MESH or geo_type == GeoType.CONVEX_MESH) and shape_source_ptr[s] != wp.uint64(0):
            mesh = shape_source_ptr[s]
            q = wp.mesh_query_point_sign_normal(mesh, wp.cw_div(x, scale), 1.0e6)
            if q.result:
                closest = wp.cw_mul(wp.mesh_eval_position(mesh, q.face, q.u, q.v), scale)
                d = wp.length(x - closest) * q.sign
        if d <= radius:
            out[k] = 1

    _SPHERE_SHAPE_OVERLAP_KERNEL = kernel
    return kernel


def _assign(wp_array, idx, value):
    target = _wp_to_torch(wp_array)
    target[idx] = th.as_tensor(value).reshape(-1).to(device=target.device, dtype=target.dtype)


_GATHER_BODY_STATES_KERNEL = None
_CLAMP_PROXY_FORCES_KERNEL = None


def _clamp_proxy_forces_kernel():
    """Warp kernel capping each proxy body's lagged force/torque at @max_accel x its mass, built lazily."""
    global _CLAMP_PROXY_FORCES_KERNEL
    if _CLAMP_PROXY_FORCES_KERNEL is not None:
        return _CLAMP_PROXY_FORCES_KERNEL

    import warp as wp

    @wp.kernel
    def clamp_proxy_forces(
        proxy_ids: wp.array(dtype=wp.int32),
        body_ids: wp.array(dtype=wp.int32),
        body_mass: wp.array(dtype=wp.float32),
        max_accel: float,
        max_lever: float,
        forces: wp.array(dtype=wp.spatial_vector),
    ):
        i = wp.tid()
        pid = proxy_ids[i]
        f = forces[pid]
        lin = wp.vec3(f[0], f[1], f[2])
        ang = wp.vec3(f[3], f[4], f[5])
        f_max = max_accel * body_mass[body_ids[i]]
        s_lin = wp.min(1.0, f_max / wp.max(wp.length(lin), 1.0e-12))
        s_ang = wp.min(1.0, f_max * max_lever / wp.max(wp.length(ang), 1.0e-12))
        lin = lin * s_lin
        ang = ang * s_ang
        forces[pid] = wp.spatial_vector(lin[0], lin[1], lin[2], ang[0], ang[1], ang[2])

    _CLAMP_PROXY_FORCES_KERNEL = clamp_proxy_forces
    return clamp_proxy_forces


def _gather_body_states_kernel():
    """Warp kernel copying body poses and velocities @ids of @src_q/@src_qd to @out_q/@out_qd, built lazily."""
    global _GATHER_BODY_STATES_KERNEL
    if _GATHER_BODY_STATES_KERNEL is not None:
        return _GATHER_BODY_STATES_KERNEL

    import warp as wp

    @wp.kernel
    def gather_body_states(
        ids: wp.array(dtype=wp.int32),
        src_q: wp.array(dtype=wp.transform),
        src_qd: wp.array(dtype=wp.spatial_vector),
        out_q: wp.array(dtype=wp.transform),
        out_qd: wp.array(dtype=wp.spatial_vector),
    ):
        i = wp.tid()
        out_q[i] = src_q[ids[i]]
        out_qd[i] = src_qd[ids[i]]

    _GATHER_BODY_STATES_KERNEL = gather_body_states
    return gather_body_states


def _reset_mpm_grid(mpm, particle_q):
    """
    Reallocates @mpm's fixed grid around @particle_q. Newton 1.8+ allocates the grid and the fields sized to it only in
    its constructor, so redo that allocation; 1.7 rebuilds a cleared scratchpad on its next step.
    """
    import newton
    import warp as wp
    from packaging.version import Version

    if mpm._scratchpad is None or Version(newton.__version__).release < (1, 8):
        mpm._scratchpad = None
        return
    from newton._src.solvers.implicit_mpm.solver_implicit_mpm import ImplicitMPMScratchpad, LastStepData

    mpm._last_step_data = LastStepData()
    with wp.ScopedDevice(mpm.model.device):
        mpm._scratchpad = ImplicitMPMScratchpad()
        mpm._rebuild_scratchpad(mpm._particles_to_cells(particle_q))
        mpm._require_velocity_space_fields(mpm._scratchpad, mpm._mpm_model.has_compliant_particles)
        mpm._require_collision_space_fields(mpm._scratchpad, mpm._last_step_data)
        mpm._require_strain_space_fields(mpm._scratchpad, mpm._last_step_data)
        if mpm._sparse_rebuildable and mpm.collider_basis[:3] != "pic":
            mpm._last_step_data.require_keyed_impulses(mpm._scratchpad.collider_node_count, mpm.model.device)
    mpm._velocity_nodes_per_strain_sample = (
        mpm._scratchpad.velocity_nodes_per_element if mpm.strain_basis != "Q1" and mpm.velocity_basis == "Q1" else -1
    )


def _mpm_grid_allocated(mpm):
    """Whether @mpm has a fixed grid allocated."""
    scratch = mpm._scratchpad
    return scratch is not None and scratch.grid is not None


def _skip_shapeless_body_excludes(newton):
    """
    Speeds up building SolverMuJoCo on newton < 1.9.

    Older newton adds useless contact excludes for bodies with no colliding shapes, ~300k in a house scene, which take
    over an hour to build. Newton 1.9 skips them, so remove this once we upgrade.
    """
    solver_cls = newton.solvers.SolverMuJoCo
    find = solver_cls._find_body_collision_filter_pairs
    if Version(newton.__version__) >= Version("1.9.0rc1") or getattr(find, "_og_patched", False):
        return

    def find_skipping_shapeless(model, selected_bodies, colliding_shapes):
        with_shapes = set(model.shape_body.numpy()[np.asarray(colliding_shapes, dtype=np.int64)].tolist())
        selected_bodies = np.asarray(selected_bodies)
        return find(model, selected_bodies[[int(body) in with_shapes for body in selected_bodies]], colliding_shapes)

    find_skipping_shapeless._og_patched = True
    solver_cls._find_body_collision_filter_pairs = staticmethod(find_skipping_shapeless)


def _interpolate_body_poses(body_q_a, body_q_b, t):
    """(N, 7) body poses @t of the way from @body_q_a to @body_q_b (rotations normalized-linearly)."""
    if t == 0.0:
        return body_q_a.clone()
    if t == 1.0:
        return body_q_b.clone()
    quat_a, quat_b = body_q_a[:, 3:7], body_q_b[:, 3:7]
    # The shorter way around
    quat_b = th.where((quat_a * quat_b).sum(dim=1, keepdim=True) < 0, -quat_b, quat_b)
    quat = th.nn.functional.normalize(quat_a + (quat_b - quat_a) * t, dim=1)
    return th.cat([body_q_a[:, :3] + (body_q_b[:, :3] - body_q_a[:, :3]) * t, quat], dim=1)


def _quat_rotate_batch(q, v):
    """Elementwise batched rotate v (N, 3) by q (N, 4) xyzw."""
    qxyz = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * th.linalg.cross(qxyz, v, dim=-1)
    return v + qw * t + th.linalg.cross(qxyz, t, dim=-1)


class _SceneQueryHit:
    __slots__ = ("rigid_body", "collision", "position", "normal", "distance")

    def __init__(self, rigid_body, position=None, normal=None, distance=None):
        self.rigid_body = rigid_body
        self.collision = rigid_body
        self.position = position
        self.normal = normal
        self.distance = distance


class _NewtonJointBreakEvent:
    __slots__ = ("joint_path",)

    def __init__(self, joint_path):
        self.joint_path = joint_path


class _AppliedActions:
    def __init__(self, joint_positions, joint_velocities):
        self.joint_positions = joint_positions
        self.joint_velocities = joint_velocities


def _native_to_handle_dof_cols(handle, dof_start, dof_count):
    handle_cols = [int(g) - dof_start for g in handle._global_qd_idx.tolist()]
    return sorted(set(range(dof_count)) - set(handle_cols)) + handle_cols


def _breadth_first_joint_order(model, global_joint_idx):
    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    by_parent = {}
    for j in global_joint_idx:
        by_parent.setdefault(int(joint_parent[j]), []).append(j)
    child_bodies = {int(joint_child[j]) for j in global_joint_idx}
    queue = deque(sorted(set(by_parent) - child_bodies))
    ordered, seen_joints, seen_bodies = [], set(), set(queue)
    while queue:
        body = queue.popleft()
        for j in by_parent.get(body, ()):
            if j in seen_joints:
                continue
            seen_joints.add(j)
            ordered.append(j)
            child = int(joint_child[j])
            if child not in seen_bodies:
                seen_bodies.add(child)
                queue.append(child)
    ordered.extend(j for j in global_joint_idx if j not in seen_joints)
    assert sorted(ordered) == sorted(global_joint_idx), "joint reordering dropped or duplicated a joint"
    return ordered


class NewtonArticulationHandle:
    def __init__(self, backend, prim_path):
        self._backend = backend
        self.prim_path = prim_path
        self._root_link_prim_path = prim_path
        self._valid = False
        self._global_joint_idx = []
        self._joint_dof_counts = []
        self._joint_dof_offsets = []
        self._joint_names = []
        self._local_dof_to_path = []
        self._global_qd_idx = None
        self._global_q_idx = None
        self._root_free_joint_q_start = None

    def initialize(self, physics_sim_view):
        model = self._backend._model
        path_body_map = self._backend._path_body_map
        path_joint_map = self._backend._path_joint_map

        if model is None:
            self._valid = False
            return

        root_body_idx = path_body_map.get(self._root_link_prim_path)
        if root_body_idx is None:
            self._valid = False
            return

        entity_prefix = self._root_link_prim_path.rsplit("/", 1)[0] + "/"
        body_idx_set = {root_body_idx} | {idx for path, idx in path_body_map.items() if path.startswith(entity_prefix)}

        joint_child = model.joint_child.numpy()
        joint_type = model.joint_type.numpy()
        import newton

        JOINT_FREE = int(newton.JointType.FREE)
        root_free_joint = next(
            (j for j in range(model.joint_count) if joint_child[j] == root_body_idx and joint_type[j] == JOINT_FREE),
            None,
        )
        has_free_joint = root_free_joint is not None
        self.prim_path = entity_prefix[:-1] if not has_free_joint else self._root_link_prim_path
        self._root_free_joint_q_start = int(model.joint_q_start.numpy()[root_free_joint]) if has_free_joint else None

        joint_child = model.joint_child.numpy()
        joint_q_start = model.joint_q_start.numpy()
        joint_qd_start = model.joint_qd_start.numpy()
        n_joints_total = model.joint_count
        path_by_joint_idx = {idx: path for path, idx in path_joint_map.items()}

        def qd_count_at(j):
            return (model.joint_dof_count if j == n_joints_total - 1 else joint_qd_start[j + 1]) - joint_qd_start[j]

        global_joint_idx = sorted(
            i for i in range(n_joints_total) if joint_child[i] in body_idx_set and i in path_by_joint_idx
        )
        # Re-emit joints in PhysX's DOF order so indices and serialized state are backend-independent.
        global_joint_idx = _breadth_first_joint_order(model, global_joint_idx)

        self._global_joint_idx = global_joint_idx
        self._joint_dof_counts = []
        self._joint_dof_offsets = []
        self._joint_names = []
        self._local_dof_to_path = []
        global_qd_idx = []
        global_q_idx = []
        offset = 0
        for j in global_joint_idx:
            n_dof = int(qd_count_at(j))
            path = path_by_joint_idx[j]
            name = path.split("/")[-1]
            self._joint_dof_counts.append(n_dof)
            self._joint_dof_offsets.append(offset)
            self._joint_names.append(name)
            for k in range(n_dof):
                global_qd_idx.append(int(joint_qd_start[j]) + k)
                global_q_idx.append(int(joint_q_start[j]) + k)
                self._local_dof_to_path.append(path)
            offset += n_dof

        self._global_qd_idx = th.as_tensor(global_qd_idx, dtype=th.long, device=self._backend.sim.device)
        self._global_q_idx = th.as_tensor(global_q_idx, dtype=th.long, device=self._backend.sim.device)
        self._valid = True

    @property
    def is_valid(self):
        return True

    def is_physics_handle_valid(self):
        return self._valid

    @property
    def has_dof_metadata(self):
        return self._valid

    @property
    def num_dof(self):
        return int(self._global_qd_idx.numel())

    @property
    def joint_count(self):
        return len(self._global_joint_idx)

    @property
    def joint_dof_counts(self):
        return self._joint_dof_counts

    @property
    def joint_names(self):
        return self._joint_names

    @property
    def joint_dof_offsets(self):
        return self._joint_dof_offsets

    def dof_path(self, dof_index, articulation_index=0):
        return self._local_dof_to_path[dof_index]

    def dof_index_of_path(self, prim_path, articulation_index=0):
        return self._local_dof_to_path.index(prim_path)

    def _idx(self, joint_indices=None):
        return self._global_qd_idx if joint_indices is None else self._global_qd_idx[joint_indices]

    def _idx_q(self, joint_indices=None):
        return self._global_q_idx if joint_indices is None else self._global_q_idx[joint_indices]

    def get_joint_positions(self, joint_indices=None, clone=True):
        return _wp_to_torch(self._backend._state_0.joint_q)[self._idx_q(joint_indices)].unsqueeze(0)

    def get_joint_velocities(self, joint_indices=None, clone=True):
        return _wp_to_torch(self._backend._state_0.joint_qd)[self._idx(joint_indices)].unsqueeze(0)

    def get_measured_joint_efforts(self, joint_indices=None, clone=True):
        idx = self._idx(joint_indices)
        effort = _wp_to_torch(self._backend._control.joint_f)[idx]
        qfrc_actuator = getattr(getattr(self._backend._state_0, "mujoco", None), "qfrc_actuator", None)
        if qfrc_actuator is not None:
            effort = effort + _wp_to_torch(qfrc_actuator)[idx]
        return effort.unsqueeze(0)

    def set_joint_positions(self, positions, joint_indices=None, indices=None):
        idx = self._idx_q(joint_indices)
        model = self._backend._model
        qd_idx = self._idx(joint_indices)
        lower = _wp_to_torch(model.joint_limit_lower)[qd_idx]
        upper = _wp_to_torch(model.joint_limit_upper)[qd_idx]
        positions = th.as_tensor(positions).reshape(-1).to(lower.device).clamp(min=lower, max=upper)
        _assign(self._backend._state_0.joint_q, idx, positions)
        _assign(self._backend._state_1.joint_q, idx, positions)
        self._backend._sync_fk()

    def set_joint_velocities(self, velocities, joint_indices=None, indices=None):
        idx = self._idx(joint_indices)
        _assign(self._backend._state_0.joint_qd, idx, velocities)
        _assign(self._backend._state_1.joint_qd, idx, velocities)
        self._backend._sync_fk()

    def set_joint_efforts(self, efforts, joint_indices=None, indices=None):
        idx = self._idx(joint_indices)
        _assign(self._backend._control.joint_f, idx, efforts)

    def get_joint_position_targets(self, joint_indices=None, clone=True):
        # Position targets are coordinate-indexed, as joint_q (newton 1.9 dropped the DOF-indexed layout)
        return _wp_to_torch(self._backend._control.joint_target_q)[self._idx_q(joint_indices)].unsqueeze(0)

    def get_joint_velocity_targets(self, joint_indices=None, clone=True):
        return _wp_to_torch(self._backend._control.joint_target_qd)[self._idx(joint_indices)].unsqueeze(0)

    def set_joint_position_targets(self, positions, joint_indices=None, indices=None):
        idx = self._idx_q(joint_indices)
        _assign(self._backend._control.joint_target_q, idx, positions)

    def set_joint_velocity_targets(self, velocities, joint_indices=None, indices=None):
        idx = self._idx(joint_indices)
        _assign(self._backend._control.joint_target_qd, idx, velocities)

    def get_applied_actions(self):
        pos = _wp_to_torch(self._backend._control.joint_target_q)[self._global_q_idx].unsqueeze(0)
        vel = _wp_to_torch(self._backend._control.joint_target_qd)[self._global_qd_idx].unsqueeze(0)
        return _AppliedActions(pos, vel)

    def get_dof_is_rotational(self):
        import newton

        joint_type = self._backend._model.joint_type.numpy()
        revolute = int(newton.JointType.REVOLUTE)
        is_rotational = []
        for j, n_dof in zip(self._global_joint_idx, self._joint_dof_counts):
            is_rotational.extend([joint_type[j] == revolute] * n_dof)
        return is_rotational

    def get_gains(self, joint_indices=None):
        idx = self._idx(joint_indices)
        model = self._backend._model
        ke = _wp_to_torch(model.joint_target_ke)[idx].unsqueeze(0)
        kd = _wp_to_torch(model.joint_target_kd)[idx].unsqueeze(0)
        return ke, kd

    def set_gains(self, kps=None, kds=None, joint_indices=None):
        idx = self._idx(joint_indices)
        model = self._backend._model
        if kps is not None:
            _assign(model.joint_target_ke, idx, kps)
        if kds is not None:
            _assign(model.joint_target_kd, idx, kds)
        self._backend._apply_robot_effort_limits(idx)
        self._backend._notify_dof_properties_changed()

    def get_max_velocities(self, joint_indices=None):
        idx = self._idx(joint_indices)
        return th.full(
            (1, len(idx) if hasattr(idx, "__len__") else idx.numel()), float("inf"), device=self._backend.sim.device
        )

    def set_max_velocities(self, values, joint_indices=None):
        pass

    def get_max_efforts(self, joint_indices=None):
        idx = self._idx(joint_indices)
        return th.full(
            (1, len(idx) if hasattr(idx, "__len__") else idx.numel()), float("inf"), device=self._backend.sim.device
        )

    def set_max_efforts(self, values, joint_indices=None):
        pass

    def get_friction_coefficients(self, joint_indices=None):
        idx = self._idx(joint_indices)
        model = self._backend._model
        return _wp_to_torch(model.joint_friction)[idx].unsqueeze(0)

    def set_friction_coefficients(self, values, joint_indices=None):
        idx = self._idx(joint_indices)
        _assign(self._backend._model.joint_friction, idx, values)
        self._backend._notify_dof_properties_changed()

    def get_joint_limits(self, joint_indices=None):
        idx = self._idx(joint_indices)
        model = self._backend._model
        lower = _wp_to_torch(model.joint_limit_lower)[idx].unsqueeze(0)
        upper = _wp_to_torch(model.joint_limit_upper)[idx].unsqueeze(0)
        return th.stack([lower, upper], dim=-1)

    def set_joint_limits(self, limits, joint_indices=None):
        idx = self._idx(joint_indices)
        model = self._backend._model
        limits = th.as_tensor(limits)
        _assign(model.joint_limit_lower, idx, limits[..., 0])
        _assign(model.joint_limit_upper, idx, limits[..., 1])
        self._backend._notify_dof_properties_changed()

    def set_world_poses(self, positions, orientations):
        root_body_idx = self._backend._path_body_map[self._root_link_prim_path]
        body_q = _wp_to_torch(self._backend._state_0.body_q)
        positions = th.as_tensor(positions).reshape(-1).to(device=body_q.device, dtype=body_q.dtype)
        orientations = T.convert_quat(th.as_tensor(orientations).reshape(-1), to="xyzw").to(
            device=body_q.device, dtype=body_q.dtype
        )
        body_q[root_body_idx, :3] = positions
        body_q[root_body_idx, 3:7] = orientations
        if self._root_free_joint_q_start is not None:
            q_start = self._root_free_joint_q_start
            joint_q = _wp_to_torch(self._backend._state_0.joint_q)
            joint_q[q_start : q_start + 3] = positions
            joint_q[q_start + 3 : q_start + 7] = orientations
        self._backend._sync_fk()

    def get_coriolis_and_centrifugal_forces(self, clone=True):
        raise NotImplementedError("Coriolis/centrifugal forces are not implemented for the Newton backend.")

    def get_generalized_gravity_forces(self, clone=True):
        raise NotImplementedError("Generalized gravity forces are not implemented for the Newton backend.")

    def get_mass_matrices(self, clone=True):
        raise NotImplementedError("Mass matrices are not implemented for the Newton backend.")

    def get_jacobians(self, clone=True):
        return self._backend._compute_jacobian(self).unsqueeze(0)


class _AlwaysValidPhysicsView:
    def check(self):
        return True


class NewtonRigidBodyHandle:
    def __init__(self, backend, prim_path):
        self._backend = backend
        self.prim_path = prim_path
        self._body_idx = None
        self._valid = False
        self._physics_view = _AlwaysValidPhysicsView()
        self._root_free_joint_q_start = None
        self._root_free_joint_qd_start = None

    def initialize(self, physics_sim_view):
        self._body_idx = self._backend._path_body_map.get(self.prim_path)
        self._valid = self._body_idx is not None
        self._root_free_joint_q_start = None
        self._root_free_joint_qd_start = None
        if self._valid:
            import newton

            model = self._backend._model
            joint_child = model.joint_child.numpy()
            joint_type = model.joint_type.numpy()
            JOINT_FREE = int(newton.JointType.FREE)
            for j in range(model.joint_count):
                if joint_child[j] == self._body_idx and joint_type[j] == JOINT_FREE:
                    self._root_free_joint_q_start = int(model.joint_q_start.numpy()[j])
                    self._root_free_joint_qd_start = int(model.joint_qd_start.numpy()[j])
                    break

    @property
    def is_valid(self):
        return True

    def is_physics_handle_valid(self):
        return self._valid

    def get_world_poses(self, clone=True):
        # Stopped: poses are set on USD and the Newton state is stale until the next play() rebuilds it from USD
        if not self._valid or self._backend.is_stopped():
            from omnigibson.utils.usd_utils import get_world_pose

            pos, quat_wxyz_from_xyzw = get_world_pose(self.prim_path)
            return pos.unsqueeze(0), T.convert_quat(quat_wxyz_from_xyzw, to="wxyz").unsqueeze(0)
        body_q = _wp_to_torch(self._backend._state_0.body_q)
        pos = body_q[self._body_idx, :3].unsqueeze(0)
        # body_q stores (x, y, z, w); reorder to (w, x, y, z) with one gather (same values as T.convert_quat, without
        # its torch.compile dispatch, which costs more than the copy for a single pose)
        quat_wxyz = body_q[self._body_idx, [6, 3, 4, 5]].unsqueeze(0)
        # Always copy: an int index gives a live view of body_q, and callers rely on fresh tensors like PhysX's.
        return pos.clone(), quat_wxyz.clone()

    def set_world_poses(self, positions, orientations):
        if not self._valid:
            return
        body_q = _wp_to_torch(self._backend._state_0.body_q)
        positions = th.as_tensor(positions).reshape(-1).to(device=body_q.device, dtype=body_q.dtype)
        orientations = T.convert_quat(th.as_tensor(orientations).reshape(-1), to="xyzw").to(
            device=body_q.device, dtype=body_q.dtype
        )
        body_q[self._body_idx, :3] = positions
        body_q[self._body_idx, 3:7] = orientations
        if self._root_free_joint_q_start is not None:
            q_start = self._root_free_joint_q_start
            joint_q = _wp_to_torch(self._backend._state_0.joint_q)
            joint_q[q_start : q_start + 3] = positions
            joint_q[q_start + 3 : q_start + 7] = orientations
            self._backend._sync_fk()
        self._backend._bvh_dirty = True

    def get_linear_velocities(self, clone=True):
        if not self._valid:
            return th.zeros(1, 3, device=self._backend.sim.device)
        return _wp_to_torch(self._backend._state_0.body_qd)[self._body_idx, :3].unsqueeze(0).clone()

    def _set_root_free_joint_qd(self, offset, values):
        if self._root_free_joint_qd_start is None:
            return
        qd_start = self._root_free_joint_qd_start + offset
        joint_qd = _wp_to_torch(self._backend._state_0.joint_qd)
        joint_qd[qd_start : qd_start + 3] = (
            th.as_tensor(values).reshape(-1).to(device=joint_qd.device, dtype=joint_qd.dtype)
        )

    def set_linear_velocities(self, velocities):
        if not self._valid:
            return
        _assign(self._backend._state_0.body_qd, (self._body_idx, slice(0, 3)), velocities)
        self._set_root_free_joint_qd(0, velocities)

    def get_angular_velocities(self, clone=True):
        if not self._valid:
            return th.zeros(1, 3, device=self._backend.sim.device)
        return _wp_to_torch(self._backend._state_0.body_qd)[self._body_idx, 3:6].unsqueeze(0).clone()

    def set_angular_velocities(self, velocities):
        if not self._valid:
            return
        _assign(self._backend._state_0.body_qd, (self._body_idx, slice(3, 6)), velocities)
        self._set_root_free_joint_qd(3, velocities)

    def get_coms(self, clone=True):
        com = _wp_to_torch(self._backend._model.body_com)[self._body_idx].reshape(1, 1, 3).clone()
        return com, th.tensor([[[1.0, 0.0, 0.0, 0.0]]], device=com.device)

    def set_coms(self, positions):
        _assign(self._backend._model.body_com, self._body_idx, th.as_tensor(positions).reshape(-1)[:3])
        self._backend._notify_inertial_properties_changed()

    def _mass_api(self, apply=False):
        prim = self._backend.sim.stage.GetPrimAtPath(self.prim_path)
        return lazy.pxr.UsdPhysics.MassAPI.Apply(prim) if apply else lazy.pxr.UsdPhysics.MassAPI(prim)

    def get_masses(self):
        if self._valid:
            return _wp_to_torch(self._backend._model.body_mass)[self._body_idx].unsqueeze(0).clone()
        mass = self._mass_api().GetMassAttr().Get()
        return th.tensor([0.0 if mass is None else float(mass)], device=self._backend.sim.device)

    def set_masses(self, masses):
        mass = float(th.as_tensor(masses).reshape(-1)[0])
        self._mass_api(apply=True).CreateMassAttr().Set(mass)
        if not self._valid:
            return
        if mass <= 0.0:
            self._backend._mass_properties_dirty = True
            return
        self._backend._scale_body_mass(self._body_idx, mass)

    def get_densities(self):
        density = self._mass_api().GetDensityAttr().Get()
        return th.tensor([0.0 if density is None else float(density)], device=self._backend.sim.device)

    def set_densities(self, densities):
        self._mass_api(apply=True).CreateDensityAttr().Set(float(th.as_tensor(densities).reshape(-1)[0]))
        if self._valid:
            self._backend._mass_properties_dirty = True

    def _set_gravcomp(self, value):
        prim = self._backend.sim.stage.GetPrimAtPath(self.prim_path)
        prim.CreateAttribute("mjc:gravcomp", lazy.pxr.Sdf.ValueTypeNames.Float).Set(value)
        if self._valid:
            self._backend._mass_properties_dirty = True

    def enable_gravities(self):
        self._set_gravcomp(0.0)

    def disable_gravities(self):
        self._set_gravcomp(1.0)


class _NewtonBatchArticulationView:
    def __init__(self, backend, handles):
        self._backend = backend
        self._handles = handles
        self._link_paths_per_robot = []
        self._body_idx_per_robot = []
        for h in handles:
            entity_prefix = (
                h.prim_path + "/" if h.prim_path not in backend._path_body_map else h.prim_path.rsplit("/", 1)[0] + "/"
            )
            items = sorted(
                (
                    (p, idx)
                    for p, idx in backend._path_body_map.items()
                    if p == h.prim_path or p.startswith(entity_prefix)
                ),
                key=lambda kv: kv[1],
            )
            self._link_paths_per_robot.append([p for p, _ in items])
            self._body_idx_per_robot.append([idx for _, idx in items])
        self._body_idx_matrix = None
        self._dof_idx_cache = {}
        self._rows_tensor_cache = {}

    @property
    def prim_paths(self):
        return [h.prim_path for h in self._handles]

    @property
    def link_paths(self):
        return self._link_paths_per_robot

    def _stack_dof(self, getter):
        per_handle = [getter(h)[0] for h in self._handles]
        max_dof = max((t.numel() for t in per_handle), default=0)
        padded = [t if t.numel() == max_dof else th.cat([t, t.new_zeros(max_dof - t.numel())]) for t in per_handle]
        return th.stack(padded, dim=0)

    def _dof_index_matrix(self, attr):
        """
        (n_robots, n_dof) index of every handle's @attr ("_global_q_idx" / "_global_qd_idx"), for one gather instead
        of one indexing op per robot; None when the robots' dof counts differ. Rebuilt whenever a handle's index
        tensor is replaced (handles re-resolve their indices on a model rebuild).
        """
        idxs = [getattr(h, attr) for h in self._handles]
        cached = self._dof_idx_cache.get(attr)
        if cached is not None and len(cached[0]) == len(idxs) and all(a is b for a, b in zip(cached[0], idxs)):
            return cached[1]
        if not idxs or any(i is None for i in idxs) or len({int(i.numel()) for i in idxs}) != 1:
            mat = None
        else:
            mat = th.stack(idxs, dim=0)
        self._dof_idx_cache[attr] = (idxs, mat)
        return mat

    def _padded_dof_index_matrix(self, attr):
        """
        (n_robots, max_dof) index of every handle's @attr padded with 0, and the (n_robots, max_dof) mask of the real
        entries (None when every robot has max_dof dofs); None if a handle has no index. Cached like
        _dof_index_matrix.
        """
        idxs = [getattr(h, attr) for h in self._handles]
        key = ("padded", attr)
        cached = self._dof_idx_cache.get(key)
        if cached is not None and len(cached[0]) == len(idxs) and all(a is b for a, b in zip(cached[0], idxs)):
            return cached[1]
        if not idxs or any(i is None for i in idxs):
            result = None
        else:
            counts = [int(i.numel()) for i in idxs]
            max_dof = max(counts)
            if len(set(counts)) == 1:
                result = (th.stack(idxs, dim=0), None)
            else:
                device = idxs[0].device
                mat = th.zeros((len(idxs), max_dof), dtype=th.long, device=device)
                mask = th.zeros((len(idxs), max_dof), dtype=th.bool, device=device)
                for row, (i, n) in enumerate(zip(idxs, counts)):
                    mat[row, :n] = i
                    mask[row, :n] = True
                result = (mat, mask)
        self._dof_idx_cache[key] = (idxs, result)
        return result

    def _gather_dof(self, source, attr, getter):
        """Same as _stack_dof(@getter) (zero-padded to the largest dof count), as one gather from @source."""
        padded = self._padded_dof_index_matrix(attr)
        if padded is None:
            return self._stack_dof(getter)
        mat, mask = padded
        values = _wp_to_torch(source)[mat]
        return (
            values if mask is None else th.where(mask, values, th.zeros((), dtype=values.dtype, device=values.device))
        )

    def get_dof_positions(self):
        return self._gather_dof(self._backend._state_0.joint_q, "_global_q_idx", lambda h: h.get_joint_positions())

    def get_dof_velocities(self):
        return self._gather_dof(self._backend._state_0.joint_qd, "_global_qd_idx", lambda h: h.get_joint_velocities())

    def get_dof_position_targets(self):
        return self._gather_dof(
            self._backend._control.joint_target_q, "_global_q_idx", lambda h: h.get_joint_position_targets()
        )

    def get_dof_velocity_targets(self):
        return self._gather_dof(
            self._backend._control.joint_target_qd, "_global_qd_idx", lambda h: h.get_joint_velocity_targets()
        )

    def get_dof_actuation_forces(self):
        return self._stack_dof(lambda h: h.get_measured_joint_efforts())

    def _body_index_matrix(self, device):
        """(n_robots, n_links) body indices on @device (one gather for all robots and links), cached."""
        if self._body_idx_matrix is None or self._body_idx_matrix.device != device:
            self._body_idx_matrix = th.tensor(self._body_idx_per_robot, dtype=th.long, device=device)
        return self._body_idx_matrix

    def get_root_transforms(self):
        body_q = _wp_to_torch(self._backend._state_0.body_q)
        return body_q[self._body_index_matrix(body_q.device)[:, 0], :7]

    def get_root_velocities(self):
        body_qd = _wp_to_torch(self._backend._state_0.body_qd)
        return body_qd[self._body_index_matrix(body_qd.device)[:, 0]]

    def get_link_transforms(self):
        body_q = _wp_to_torch(self._backend._state_0.body_q)
        return body_q[self._body_index_matrix(body_q.device), :7]

    def get_link_velocities(self):
        body_qd = _wp_to_torch(self._backend._state_0.body_qd)
        return body_qd[self._body_index_matrix(body_qd.device)]

    def get_generalized_mass_matrices(self):
        return th.stack([self._backend._compute_mass_matrix(h) for h in self._handles], dim=0)

    def get_gravity_compensation_forces(self):
        raise NotImplementedError("Gravity compensation forces are not implemented for the Newton backend.")

    def get_coriolis_and_centrifugal_compensation_forces(self):
        raise NotImplementedError(
            "Coriolis/centrifugal compensation forces are not implemented for the Newton backend."
        )

    def get_jacobians(self):
        return th.stack([self._backend._compute_jacobian(h) for h in self._handles], dim=0)

    def get_dof_projected_joint_forces(self):
        raise NotImplementedError("Projected joint forces are not implemented for the Newton backend.")

    def _scatter_dof(self, target, data, indices, attr="_global_qd_idx"):
        """
        target[robot's dofs] = data[row] for each row in @indices, as one scatter when the dof counts match. @attr is
        the handles' index into @target: "_global_qd_idx" (DOF-indexed arrays) or "_global_q_idx" (position targets).
        """
        # Index arrays from BatchControlViewAPI carry their rows as a list (reading a device array back waits for the GPU)
        rows = getattr(indices, "_host_rows", None)
        if rows is None:
            rows = indices.tolist() if hasattr(indices, "tolist") else list(indices)
        mat = self._dof_index_matrix(attr)
        if mat is None or not rows or data.dim() != 2 or data.shape[1] != mat.shape[1]:
            for row in rows:
                target[getattr(self._handles[row], attr)] = data[row]
            return
        if data.shape == mat.shape and rows == list(range(mat.shape[0])):
            # All robots are driven, in view order. No row gathers needed for either indices or targets.
            target[mat] = data
            return
        target[mat[self._rows_tensor(rows, mat.device)]] = data[self._rows_tensor(rows, data.device)]

    def _rows_tensor(self, rows, device):
        """@rows (list of int) as a long tensor on @device, cached (copying it to the device waits for the GPU)."""
        key = (tuple(rows), str(device))
        rows_t = self._rows_tensor_cache.get(key)
        if rows_t is None:
            if len(self._rows_tensor_cache) > 64:
                self._rows_tensor_cache.clear()
            rows_t = th.as_tensor(rows, dtype=th.long).to(device)
            self._rows_tensor_cache[key] = rows_t
        return rows_t

    def set_dof_position_targets_fast(self, data, indices):
        target = _wp_to_torch(self._backend._control.joint_target_q)
        data = th.as_tensor(data).to(device=target.device, dtype=target.dtype)
        # Position targets are coordinate-indexed, as joint_q (newton 1.9 dropped the DOF-indexed layout)
        self._scatter_dof(target, data, indices, attr="_global_q_idx")

    def set_dof_velocity_targets_fast(self, data, indices):
        target = _wp_to_torch(self._backend._control.joint_target_qd)
        data = th.as_tensor(data).to(device=target.device, dtype=target.dtype)
        self._scatter_dof(target, data, indices)

    def set_dof_actuation_forces_fast(self, data, indices):
        target = _wp_to_torch(self._backend._control.joint_f)
        data = th.as_tensor(data).to(device=target.device, dtype=target.dtype)
        self._scatter_dof(target, data, indices)


class NewtonParticleInstancer(ParticleInstancer):
    """
    ParticleInstancer for a MicroPhysicalParticleSystem's particles in the Newton model; see
    NewtonBackend.create_particle_instancer(). Newton simulates positions and velocities; orientations, scales and
    prototype ids have no physical meaning for its pointlike particles, so they are only kept for state round-trips.
    """

    def __init__(self, backend, system, instancer_path, idn, particle_group):
        self._backend = backend
        self.system = system
        self.instancer_path = instancer_path
        self._idn = idn
        self._particle_group = particle_group
        device = backend.sim.device
        self._orientations = th.zeros((0, 4), device=device)
        self._scales = th.zeros((0, 3), device=device)
        self._prototype_ids = th.zeros(0, dtype=th.int32, device=device)

    @property
    def scene(self):
        return self.system.scene

    @property
    def idn(self):
        return self._idn

    @property
    def particle_group(self):
        return self._particle_group

    @particle_group.setter
    def particle_group(self, group):
        self._particle_group = group

    def add_particles(self, positions, velocities=None, orientations=None, scales=None, prototype_indices=None):
        positions = th.as_tensor(positions, dtype=th.float32, device=self._backend.sim.device).reshape(-1, 3)
        n_new = len(positions)
        if orientations is None:
            orientations = th.zeros((n_new, 4), device=positions.device)
            orientations[:, -1] = 1.0
        scales = th.ones((n_new, 3), device=positions.device) if scales is None else scales
        prototype_indices = th.zeros(n_new, dtype=th.int32) if prototype_indices is None else prototype_indices
        self._orientations = th.cat([self._orientations, th.as_tensor(orientations).to(positions).reshape(-1, 4)])
        self._scales = th.cat([self._scales, th.as_tensor(scales).to(positions).reshape(-1, 3)])
        self._prototype_ids = th.cat(
            [self._prototype_ids, th.as_tensor(prototype_indices).to(self._prototype_ids).reshape(-1)]
        )
        self._backend._add_fluid_particles(self.instancer_path, positions, velocities=velocities)

    def remove_particles(self, idxs):
        if len(idxs) == 0:
            return
        keep = th.ones(len(self._orientations), dtype=th.bool, device=self._orientations.device)
        keep[th.as_tensor(idxs, dtype=th.long, device=keep.device)] = False
        self._orientations, self._scales, self._prototype_ids = (
            self._orientations[keep],
            self._scales[keep],
            self._prototype_ids[keep],
        )
        self._backend._remove_fluid_particles(self.instancer_path, idxs)

    def remove(self):
        self._backend._remove_fluid_system(self.instancer_path)

    @property
    def particle_positions(self):
        return self._backend._get_fluid_positions(self.instancer_path)

    @particle_positions.setter
    def particle_positions(self, pos):
        if self.n_particles > 0 or len(pos) > 0:
            self._backend._set_fluid_positions(self.instancer_path, self._checked(pos, 3))

    @property
    def particle_velocities(self):
        return self._backend._get_fluid_velocities(self.instancer_path)

    @particle_velocities.setter
    def particle_velocities(self, vel):
        if self.n_particles > 0 or len(vel) > 0:
            self._backend._set_fluid_velocities(self.instancer_path, self._checked(vel, 3))

    @property
    def particle_orientations(self):
        return self._orientations

    @particle_orientations.setter
    def particle_orientations(self, quat):
        self._orientations = self._checked(quat, 4)

    @property
    def particle_scales(self):
        return self._scales

    @particle_scales.setter
    def particle_scales(self, scales):
        self._scales = self._checked(scales, 3)

    @property
    def particle_prototype_ids(self):
        return self._prototype_ids

    @particle_prototype_ids.setter
    def particle_prototype_ids(self, prototype_ids):
        self._prototype_ids = self._checked(prototype_ids, None).to(th.int32)

    def _checked(self, values, width):
        values = th.as_tensor(values, dtype=th.float32, device=self._backend.sim.device)
        values = values.reshape(-1) if width is None else values.reshape(-1, width)
        assert len(values) == self.n_particles, (
            f"Got mismatch in particle setting size: {len(values)}, vs. number of particles {self.n_particles}!"
        )
        return values


class _ParticleImportRoot:
    """
    Stands in for a scene object in _rebuild_impl()'s import loop, for a macro particle system. Imported from the
    system prim while ignoring every other child, e.g. the particle template.
    """

    prim_type = PrimType.RIGID
    fixed_base = False
    is_particle_root = True

    def __init__(self, system_prim):
        self.prim_path = str(system_prim.GetPath())
        self.ignore_paths = [
            str(child.GetPath())
            for child in system_prim.GetChildren()
            if child.GetName() != "particles" and not child.IsA(lazy.pxr.UsdShade.Material)
        ]


def _match_body_paths(backend, pattern):
    matched = set(_match_paths(pattern, backend._path_body_map))
    matched = [(path, idx) for path, idx in backend._path_body_map.items() if path in matched]
    return [path for path, _ in matched], [idx for _, idx in matched]


def _match_paths(pattern, paths):
    import re

    regex = re.compile(re.escape(pattern).replace(r"\*", "[^/]*"))
    return [path for path in paths if regex.fullmatch(path)]


class _NewtonRigidBodyBatchView:
    def __init__(self, backend, body_indices, prim_paths, pattern=None):
        self._backend = backend
        self._pattern = pattern
        self._generation = backend._model_generation
        self._set_bodies(body_indices, prim_paths)

    def _set_bodies(self, body_indices, prim_paths):
        backend = self._backend
        self._body_indices = th.as_tensor(body_indices, dtype=th.long, device=backend.sim.device)
        self._prim_paths = list(prim_paths)
        self._root_free_joint_q_start = self._compute_root_free_joint_starts(qd=False)
        self._root_free_joint_qd_start = self._compute_root_free_joint_starts(qd=True)

    def _refresh_if_stale(self):
        if self._pattern is None:
            return
        backend = self._backend
        if backend._macro_particles_dirty and _match_paths(self._pattern, backend._macro_particle_roots()):
            backend.ensure_model_current()
        if self._generation != backend._model_generation:
            self._generation = self._backend._model_generation
            paths, idxs = _match_body_paths(self._backend, self._pattern)
            self._set_bodies(idxs, paths)

    def _compute_root_free_joint_starts(self, qd):
        model = self._backend._model
        if model is None or model.joint_count == 0:
            return {}
        import newton

        joint_child = model.joint_child.numpy()
        joint_type = model.joint_type.numpy()
        joint_start = (model.joint_qd_start if qd else model.joint_q_start).numpy()
        free_joint = int(newton.JointType.FREE)
        body_set = {int(b) for b in self._body_indices.tolist()}
        return {
            int(joint_child[j]): int(joint_start[j])
            for j in range(model.joint_count)
            if joint_type[j] == free_joint and int(joint_child[j]) in body_set
        }

    @property
    def prim_paths(self):
        self._refresh_if_stale()
        return self._prim_paths

    @property
    def count(self):
        self._refresh_if_stale()
        return len(self._prim_paths)

    def get_transforms(self):
        self._refresh_if_stale()
        if self.count == 0:
            return th.zeros((0, 7), device=self._backend.sim.device)
        return _wp_to_torch(self._backend._state_0.body_q)[self._body_indices]  # an index tensor: already a copy

    def set_transforms(self, data, indices=None):
        if self.count == 0:
            return
        idx = (
            self._body_indices
            if indices is None
            else self._body_indices[th.as_tensor(indices, device=self._body_indices.device)]
        )
        body_q = _wp_to_torch(self._backend._state_0.body_q)
        data = th.as_tensor(data).to(device=body_q.device, dtype=body_q.dtype)
        body_q[idx] = data
        if self._root_free_joint_q_start:
            joint_q = _wp_to_torch(self._backend._state_0.joint_q)
            for row, body_idx in enumerate(idx.tolist()):
                q_start = self._root_free_joint_q_start.get(body_idx)
                if q_start is not None:
                    joint_q[q_start : q_start + 7] = data[row]
            self._backend._sync_fk()
        self._backend._bvh_dirty = True

    def get_velocities(self):
        if self.count == 0:
            return th.zeros((0, 6), device=self._backend.sim.device)
        return _wp_to_torch(self._backend._state_0.body_qd)[self._body_indices]  # an index tensor: already a copy

    def set_velocities(self, data, indices=None):
        if self.count == 0:
            return
        idx = (
            self._body_indices
            if indices is None
            else self._body_indices[th.as_tensor(indices, device=self._body_indices.device)]
        )
        body_qd = _wp_to_torch(self._backend._state_0.body_qd)
        data = th.as_tensor(data).to(device=body_qd.device, dtype=body_qd.dtype)
        body_qd[idx] = data
        if self._root_free_joint_qd_start:
            joint_qd = _wp_to_torch(self._backend._state_0.joint_qd)
            for row, body_idx in enumerate(idx.tolist()):
                qd_start = self._root_free_joint_qd_start.get(body_idx)
                if qd_start is not None:
                    joint_qd[qd_start : qd_start + 6] = data[row]


class _NewtonRigidContactView:
    def __init__(self, backend, sensor_paths, sensor_body_idx, filter_paths, filter_body_idx, max_contact_data_count):
        self._backend = backend
        self._sensor_paths = list(sensor_paths)
        self._filter_paths = list(filter_paths)
        self._body_to_row = {int(b): i for i, b in enumerate(sensor_body_idx) if int(b) >= 0}
        self._body_to_col = {int(b): i for i, b in enumerate(filter_body_idx) if int(b) >= 0}
        self._max_contact_data_count = max_contact_data_count

        n_slots = (backend._model.body_count if backend._model is not None else 0) + 1
        row_lookup = th.full((n_slots,), -1, dtype=th.long, device=backend.sim.device)
        col_lookup = th.full((n_slots,), -1, dtype=th.long, device=backend.sim.device)
        for b, i in self._body_to_row.items():
            row_lookup[b + 1] = i
        for b, i in self._body_to_col.items():
            col_lookup[b + 1] = i
        self._row_lookup = row_lookup
        self._col_lookup = col_lookup

    @property
    def sensor_paths(self):
        return self._sensor_paths

    @property
    def filter_paths(self):
        return self._filter_paths

    @property
    def sensor_count(self):
        return len(self._sensor_paths)

    @property
    def filter_count(self):
        return len(self._filter_paths)

    @property
    def max_contact_data_count(self):
        return self._max_contact_data_count

    def get_contact_force_matrix(self, dt):
        R, C = self.sensor_count, self.filter_count
        if R == 0 or C == 0:
            return th.zeros((R, C, 3), device=self._backend.sim.device)
        data = self._backend._contact_body_data()
        if data is None:
            return th.zeros((R, C, 3), device=self._backend.sim.device)
        return self._backend._batched_contact_result(self, "matrix").clone()

    def get_net_contact_forces(self, dt):
        R = self.sensor_count
        if R == 0:
            return th.zeros((0, 3), device=self._backend.sim.device)
        data = self._backend._contact_body_data()
        if data is None:
            return th.zeros((R, 3), device=self._backend.sim.device)
        return self._backend._batched_contact_result(self, "net").clone()

    def get_contact_data(self, dt):
        device = self._backend.sim.device
        contact_counts = th.zeros((self.sensor_count, self.filter_count), dtype=th.int64, device=device)
        start_indices = th.zeros((self.sensor_count, self.filter_count), dtype=th.int64, device=device)
        empty = (
            th.zeros((0, 1), device=device),
            th.zeros((0, 3), device=device),
            th.zeros((0, 3), device=device),
            th.zeros((0, 1), device=device),
            contact_counts,
            start_indices,
        )
        if self.sensor_count == 0 or self.filter_count == 0:
            return empty
        data = self._backend._contact_matrix_data()
        if data is None:
            return empty
        shape0, shape1, force = data
        if len(shape0) == 0:
            return empty

        body0, body1 = self._contact_bodies(shape0, shape1)
        body_q = _wp_to_torch(self._backend._state_0.body_q)
        point0_local = _wp_to_torch(self._backend._contact_report_contacts.rigid_contact_point0)[: len(shape0)]
        point1_local = _wp_to_torch(self._backend._contact_report_contacts.rigid_contact_point1)[: len(shape0)]
        normal = _wp_to_torch(self._backend._contact_report_contacts.rigid_contact_normal)[: len(shape0)]
        world_point0 = body_q[body0, :3] + T.quat_apply_batch(body_q[body0, 3:7], point0_local)
        world_point1 = body_q[body1, :3] + T.quat_apply_batch(body_q[body1, 3:7], point1_local)
        force_mag = force.norm(dim=-1)

        groups = {}
        for i in range(len(shape0)):
            b0, b1 = int(body0[i]), int(body1[i])
            r0, c1 = self._body_to_row.get(b0), self._body_to_col.get(b1)
            if r0 is not None and c1 is not None:
                groups.setdefault((r0, c1), []).append((world_point0[i], normal[i], force_mag[i]))
            r1, c0 = self._body_to_row.get(b1), self._body_to_col.get(b0)
            if r1 is not None and c0 is not None and (r1, c0) != (r0, c1):
                groups.setdefault((r1, c0), []).append((world_point1[i], -normal[i], force_mag[i]))

        if not groups:
            return empty
        points_list, normals_list, forces_list = [], [], []
        for (r, c), entries in groups.items():
            start_indices[r, c] = len(points_list)
            contact_counts[r, c] = len(entries)
            for pt, n, f in entries:
                points_list.append(pt)
                normals_list.append(n)
                forces_list.append(f)
        points = th.stack(points_list)
        normals = th.stack(normals_list)
        forces = th.stack(forces_list).reshape(-1, 1)
        separations = th.zeros((len(points_list), 1), device=device)
        return forces, points, normals, separations, contact_counts, start_indices

    def _contact_bodies(self, shape0, shape1):
        shape_body = _wp_to_torch(self._backend._model.shape_body)
        return shape_body[shape0], shape_body[shape1]


class _NewtonPhysicsSimView:
    def __init__(self, backend):
        self._backend = backend

    def create_articulation_view(self, pattern):
        import re

        if isinstance(pattern, (list, tuple, set)):
            path_set = set(pattern)

            def is_match(prim_path):
                return prim_path in path_set
        else:
            regex = pattern.replace("*", ".*")

            def is_match(prim_path):
                return re.fullmatch(regex, prim_path) is not None

        matched = [
            h
            for h in self._backend._articulation_handles.values()
            if h.is_physics_handle_valid() and is_match(h.prim_path)
        ]
        return _NewtonBatchArticulationView(self._backend, matched)

    def create_rigid_contact_view(self, pattern, filter_patterns, max_contact_data_count):
        import newton

        matching = set(_match_paths(pattern, self._backend._path_body_map))
        body_flags = _wp_to_torch(self._backend._model.body_flags) if self._backend._model is not None else None

        sensor_paths, sensor_body_idx = [], []
        for path, idx in self._backend._path_body_map.items():
            if path not in matching or path not in self._backend._contact_reporting_paths:
                continue
            if body_flags is not None and not bool(int(body_flags[idx]) & int(newton.BodyFlags.DYNAMIC)):
                continue
            sensor_paths.append(path)
            sensor_body_idx.append(idx)

        filter_paths = list(filter_patterns)
        filter_body_idx = [self._backend._path_body_map.get(path, -1) for path in filter_paths]

        return _NewtonRigidContactView(
            self._backend, sensor_paths, sensor_body_idx, filter_paths, filter_body_idx, max_contact_data_count
        )

    def create_rigid_body_view(self, pattern):
        paths, idxs = _match_body_paths(self._backend, pattern)
        return _NewtonRigidBodyBatchView(self._backend, body_indices=idxs, prim_paths=paths, pattern=pattern)


class NewtonBackend(PhysicsBackend):
    supports_contact_reporting = True
    merges_control_targets_on_device = True

    # Imported object joints are zero-gain DOFs that drift under contact/gravity without passive damping.
    _PASSIVE_OBJECT_JOINT_KD = 5.0
    _FLOOR_CONTACT_FRICTION = 0.02
    _JOINT_ARMATURE_FLOOR = 1.0e-2
    # Arm joints need more: 1e-2 let held objects slip in the hand and go NaN.
    _ARM_JOINT_ARMATURE_FLOOR = 1.0e-1
    _JOINT_FRICTION_FLOOR = 2.0e-1
    # Disabled WELD equality slots preallocated on every rebuild for create_attachment_constraint() (by default two
    # arms' worth of assisted grasps for two robots). Can be increased but requires a rebuild of the graph.
    _MIN_ATTACHMENT_SLOTS = 4

    def __init__(self, sim=None):
        super().__init__(sim)
        self._sim_context = None
        self._model = None
        # Per-DOF authored drive effort limit for robot DOFs (NaN elsewhere), see _apply_robot_effort_limits()
        self._robot_authored_effort_limit = None
        self._state_0 = None
        self._state_1 = None
        self._control = None
        self._contacts = None
        self._solver = None
        self._collision_pipeline = None
        self._mpm_in_place = False
        # Body index tensors of get_world_poses_batched(), by body indices and device
        self._pose_rows_cache = {}
        self._proprio_graphs = {}
        # Fluid solver stepped after the cloth substeps when a scene has both
        self._fluid_solver = None
        # SolverCoupledProxy stepping it against the rigid bodies
        self._fluid_coupled = None
        # Rigid body poses and velocities at the end of each fluid substep, which it replays
        self._fluid_rigid_end = None
        # Fluid substep CUDA graph, its key, and the key of the next capture
        self._fluid_graph = None
        self._fluid_graph_key = None
        self._fluid_graph_pending_key = None
        self._fluid_graph_disabled = False
        # The fluid's collider for the cloth
        self._fluid_cloth_collider = None
        # The fluid's push on each body over the last step
        self._fluid_body_wrench = None
        self._pre_step_cb = None
        self._post_step_cb = None
        self._joint_break_cb = None
        self._path_body_map = {}
        self._world_transform_attachments = (0, {})
        self._world_transform_cache = None
        self._body_path_map = {}
        # Prim paths opted into contact reporting; RigidContactAPI rows are exactly these bodies, as on PhysX
        self._contact_reporting_paths = set()
        self._bvh_dirty = True
        self._contact_report_contacts = None
        self._contacts_dirty = True
        self._contact_data_cache = None
        self._contact_batch = {}
        self._contact_batch_now = {"matrix": [], "net": []}
        self._contact_batch_prev = {"matrix": [], "net": []}
        self._contact_group_cache = {}
        # Per-physics-step snapshots of the contact report and body poses (see snapshot_contacts)
        self._contact_snaps = None
        self._rebuilding = False
        self._path_joint_map = {}
        self._path_cloth_particle_map = {}  # cloth entity prim_path -> (particle_start, particle_end)
        self._cloth_stiffness_scale = {}  # cloth prim_path -> k its stiffness defaults were scaled by
        # Cloth particles placed by set_cloth_particle_positions(), held there through the next og.sim.step()
        self._held_cloth_particles = None
        self._held_cloth_steps_left = 0
        # Cloth prim paths whose particle velocities were set since the last step
        self._cloth_velocities_set = set()
        # body index -> its FIXED world joint
        self._kinematic_world_joints = None
        # Kinematic moves pending for the next step
        self._kinematic_moves = {}
        # Whether the model was stepped since its last rebuild
        self._stepped_since_rebuild = False
        # Fluid/granular particles, keyed by instancer path (system prim path + instancer name, unique per scene)
        self._fluid_systems = {}  # instancer_path -> {"pos": (N, 3) tensor, "vel": (N, 3) tensor}
        self._fluid_instancers = {}  # instancer_path -> NewtonParticleInstancer
        self._path_fluid_particle_map = {}  # instancer_path -> (particle_start, particle_end) in the CURRENT model
        # instancer_path -> end of its preallocated particle slots
        self._fluid_particle_capacity = {}
        # MPM state of a fresh particle
        self._fluid_mpm_state_defaults = {}
        # Fluid particle bounds the fixed MPM grid was last allocated around
        self._fluid_grid_bounds = None
        self._fluid_surface_cache = {}  # see get_fluid_surface_meshes()
        self._fluid_surface_revision = 0
        self._articulation_handles = {}
        self._rigid_body_handles = {}
        self._gravity = 9.81
        self._known_object_paths = frozenset()
        self._joints_dirty = False
        self._joint_change_listener = None
        self._step_graphs = {}
        self._step_graph_substeps = 0
        self._step_graph_disabled = False
        self._rigid_collide_graph_disabled = False
        self._breakable_joints = {}
        self._already_broken_joints = set()
        self._joints_settle_steps_remaining = 0
        self._attachment_constraints = {}
        self._attachment_slots = []
        self._mass_properties_dirty = False
        # Joint gains / limits / friction and body masses / COMs written since the last step, for the solver to pick up
        # (one notify for all)
        self._dof_properties_dirty = False
        self._inertial_properties_dirty = False
        # Joints whose friction was authored on the stage while playing, checked against the model before the next step
        self._joints_friction_authored = set()
        # MacroPhysicalParticleSystem particles are individual rigid-body prims under their system (not scene
        # objects), imported by _rebuild_impl() after every object so object body indices stay stable.
        self._known_macro_particle_paths = frozenset()
        self._macro_particles_dirty = False
        # A fluid particle-set change waiting for the next rebuild; see ensure_model_current()
        self._fluid_particles_dirty = False
        self._ensuring_model_current = False
        self._model_generation = 0
        # sync_to_render_layer()'s per-body cache, rebuilt whenever the model generation changes
        self._render_sync_cache = None
        self._render_sync_generation = None
        self._attachment_slot_count = self._MIN_ATTACHMENT_SLOTS
        self._warned_cpu_device = False

    def enable_contact_reporting(self, prim):
        self._contact_reporting_paths.add(str(prim.GetPath()))

    def contact_reporting_enabled(self, prim, visual_only):
        return str(prim.GetPath()) in self._contact_reporting_paths

    @classmethod
    def create_app(cls):
        if gm.RENDER_BACKEND != "kit":
            from omnigibson.simulator import _StandaloneApp

            return _StandaloneApp()

        from omnigibson.render_backends.kit_backend import launch_kit_app

        app = launch_kit_app()
        # Kit's own physics engine (PhysX) would otherwise attach to the shared stage, simulate every rigid body
        # alongside Newton once the timeline plays and overwrite the poses Newton renders. Stop Kit simulating on play
        # (also keeps Isaac's SimulationManager from building a PhysX tensor view), and deactivate its engines the way
        # SimulationManager.switch_physics_engine() deactivates the engines it switches away from.
        lazy.carb.settings.get_settings().set_bool("/app/player/playSimulations", False)
        physics = lazy.omni.physics.core.get_physics_interface()
        for sim_id in physics.get_simulation_ids():
            if physics.is_simulation_active(sim_id):
                simulation = physics.get_simulation(sim_id)
                if simulation and simulation.stage_update_fns and simulation.stage_update_fns.on_detach:
                    simulation.stage_update_fns.on_detach()
                physics.deactivate_simulation(sim_id)
                log.info(f"Deactivated Kit physics engine {physics.get_simulation_name(sim_id)} for Newton")
        return app

    def add_ground_plane(self, prim_path, visible=True, color=None):
        # Newton's own ground is the collision plane _rebuild_impl() adds to the model
        with self.sim.editing_usd():
            if gm.RENDER_BACKEND == "kit":
                # Kit renders the stage, so author the same plane PhysX gets. Newton ignores its collision schema,
                # since it only imports registered objects.
                lazy.isaacsim.core.api.objects.ground_plane.GroundPlane(
                    prim_path=prim_path,
                    name="ground_plane",
                    z_position=0,
                    size=None,
                    color=None if color is None else th.tensor(color),
                    visible=visible,
                )
            else:
                self.sim.stage.DefinePrim(prim_path, "Xform")

    def create_physics_context(self, physics_dt, rendering_dt, device):
        self._world_transform_cache = None
        self._sim_context = StandaloneSimulationContext(
            backend=self,
            physics_dt=physics_dt,
            rendering_dt=rendering_dt,
            device=device,
            use_kit_stage=gm.RENDER_BACKEND == "kit",
        )
        self._joint_change_listener = lazy.pxr.Tf.Notice.Register(
            lazy.pxr.Usd.Notice.ObjectsChanged, self._on_usd_joint_changed, self._sim_context.stage
        )
        return self._sim_context

    def start_step_callbacks(self, pre_step_fn, post_step_fn, joint_break_fn):
        self._pre_step_cb = pre_step_fn
        self._post_step_cb = post_step_fn
        self._joint_break_cb = joint_break_fn

    def stop_step_callbacks(self):
        self._pre_step_cb = None
        self._post_step_cb = None
        self._joint_break_cb = None

    def apply_engine_settings(
        self,
        gravity,
        enable_ccd,
        use_gpu_dynamics,
        gpu_pairs_capacity,
        gpu_aggr_pairs_capacity,
        gpu_max_particle_contacts,
        gpu_max_rigid_contact_count,
        gpu_max_rigid_patch_count,
    ):
        self._gravity = gravity

    def get_physics_context(self):
        raise NotImplementedError("No physics-scene-prim concept exists for the Newton backend.")

    @property
    def stage(self):
        return self._sim_context.stage

    @property
    def current_time(self):
        return self._sim_context.current_time

    @property
    def current_time_step_index(self):
        return self._sim_context.current_time_step_index

    @property
    def initial_physics_dt(self):
        return self._sim_context._initial_physics_dt

    @property
    def initial_rendering_dt(self):
        return self._sim_context._initial_rendering_dt

    def is_playing(self):
        return self._sim_context.is_playing()

    def is_stopped(self):
        return self._sim_context.is_stopped()

    def get_physics_dt(self):
        return self._sim_context.get_physics_dt()

    def get_rendering_dt(self):
        return self._sim_context.get_rendering_dt()

    def set_simulation_dt(self, physics_dt=None, rendering_dt=None):
        self._sim_context.set_simulation_dt(physics_dt=physics_dt, rendering_dt=rendering_dt)

    def get_device(self):
        return self._sim_context.device

    def set_device(self, device):
        self._sim_context.device = device

    def play(self):
        self._sim_context.play()

    def pause(self):
        self._sim_context.pause()

    def stop(self):
        self._sim_context.stop()
        # Stopped, cloth lives in its USD points as on PhysX, and the next play() rebuilds from them
        cloth_positions = {path: self.get_cloth_particle_positions(path) for path in self._path_cloth_particle_map}
        self._path_cloth_particle_map = {}
        for path, positions in cloth_positions.items():
            self.set_cloth_particle_positions(path, positions)

    def render(self):
        self.sync_to_render_layer()
        self.sim.render_backend.render()

    def step(self, render):
        # Apply any deferred particle-set change before physics runs.
        self.ensure_model_current()
        self._sim_context.step(render=render)
        if render:
            self.render()

    @staticmethod
    def _bake_nonuniform_mesh_scales(builder):
        """Bakes non-uniform mesh scales into the meshes: particle contacts use the unscaled mesh."""
        from newton import GeoType, Mesh

        scaled_meshes = {}
        for i, (geo_type, scale, src) in enumerate(zip(builder.shape_type, builder.shape_scale, builder.shape_source)):
            if geo_type not in (GeoType.MESH, GeoType.CONVEX_MESH) or not isinstance(src, Mesh):
                continue
            magnitudes = [abs(x) for x in scale]
            if max(magnitudes) - min(magnitudes) <= 1e-6 * max(magnitudes):
                continue
            key = (id(src), tuple(scale))
            if key not in scaled_meshes:
                indices = src.indices
                if scale[0] * scale[1] * scale[2] < 0:
                    # A mirroring scale flips the triangle winding
                    indices = indices.reshape(-1, 3)[:, ::-1].reshape(-1)
                scaled_meshes[key] = src.copy(vertices=src.vertices * scale, indices=indices)
            builder.shape_source[i] = scaled_meshes[key]
            builder.shape_scale[i] = (1.0, 1.0, 1.0)

    # MuJoCo rejects even a -1e-10 deficit, so this margin only has to cover float32 rounding.
    _INERTIA_BALANCE_MARGIN = 1e-6

    @staticmethod
    def _dof_effective_inertia(builder, joint_idx, qd_start, is_revolute):
        import numpy as np

        child = builder.joint_child[joint_idx]
        mass = float(builder.body_mass[child])
        if not is_revolute:
            return mass
        x_c = builder.joint_X_c[joint_idx]
        q = np.array(x_c[3:7], dtype=np.float64)
        v = np.array(builder.joint_axis[qd_start], dtype=np.float64)
        t = 2.0 * np.cross(q[:3], v)
        axis = v + q[3] * t + np.cross(q[:3], t)
        axis /= np.linalg.norm(axis)
        r = np.array(builder.body_com[child], dtype=np.float64) - np.array(x_c[0:3], dtype=np.float64)
        r_perp = r - (r @ axis) * axis
        inertia = np.array(builder.body_inertia[child], dtype=np.float64).reshape(3, 3)
        return float(axis @ inertia @ axis + mass * (r_perp @ r_perp))

    def _balance_body_inertia(self):
        """Fix MuJoCo's A + B >= C inertia check; one failing body leaves the whole scene without a solver."""
        import numpy as np

        inertia = self._model.body_inertia.numpy()
        if inertia.size == 0:
            return

        moments = np.linalg.eigvalsh(inertia.astype(np.float64))
        largest = moments[:, 2]
        deficit = largest - moments[:, 0] - moments[:, 1]
        needs_fix = (deficit > -self._INERTIA_BALANCE_MARGIN * largest) & (largest > 0.0)
        if not needs_fix.any():
            return

        shift = (deficit + self._INERTIA_BALANCE_MARGIN * largest)[needs_fix]
        fixed = inertia.copy()
        idx = np.flatnonzero(needs_fix)
        fixed[idx] += np.eye(3, dtype=fixed.dtype) * shift[:, None, None].astype(fixed.dtype)
        self._model.body_inertia.assign(fixed)

        inv = self._model.body_inv_inertia.numpy().copy()
        inv[idx] = np.linalg.inv(fixed[idx].astype(np.float64)).astype(inv.dtype)
        self._model.body_inv_inertia.assign(inv)

        log.debug(
            f"Balanced inertia for {len(idx)} body(ies) violating MuJoCo's A + B >= C "
            f"(worst deficit {deficit[needs_fix].max():.3e})"
        )

    # Warp forbids kernel-module loads during capture, and SolverMuJoCo loads its modules lazily.
    _STEP_GRAPH_WARMUP_SUBSTEPS = 3

    def _step_graph(self, dt, collide=False, rigid_collide=False):
        """
        With @collide, the graph replays a cloth substep: the collision pipeline and the coupled solver step.
        With @rigid_collide, it replays a rigid step: the collision pipeline, then the solver step (the same kernels
        in the same order as launching them one by one, without their per-launch host cost).
        """
        if self._step_graph_disabled or not gm.USE_NEWTON_STEP_GRAPH:
            return None
        if self._solver is None or self._model is None or self._model.device.is_cpu:
            return None

        key = (id(self._state_0), id(self._state_1), dt, collide, rigid_collide)
        graph = self._step_graphs.get(key)
        if graph is not None:
            return graph

        if self._step_graph_substeps < self._STEP_GRAPH_WARMUP_SUBSTEPS:
            self._step_graph_substeps += 1
            return None

        import warp as wp

        try:
            with wp.ScopedCapture() as capture:
                if collide or rigid_collide:
                    self._collision_pipeline.collide(self._state_0, self._contacts)
                self._solver.step(self._state_0, self._state_1, self._control, self._contacts, dt)
                if collide:
                    self._clamp_cloth_proxy_forces()
            graph = capture.graph
        except Exception as e:
            if rigid_collide:
                # Keep the solver-only graph: the caller collides eagerly and asks again without the pipeline
                self._rigid_collide_graph_disabled = True
                log.warning(f"Capturing the collision pipeline in the step graph failed ({e}); launching it eagerly.")
                return None
            self._step_graph_disabled = True
            log.warning(f"Newton physics step graph capture failed ({e}); falling back to uncaptured steps.")
            return None

        self._step_graphs[key] = graph
        return graph

    def _can_capture_rigid_collision(self):
        # Newton 1.9 checks a pinned flag for invalid texture SDF scaling only outside capture.
        # Keep its host check for these pipelines and any we do not recognize.
        return (
            not self._rigid_collide_graph_disabled
            and gm.RENDER_BACKEND == "none"
            and getattr(self._collision_pipeline, "_unit_scale_sdf_rescaled_host", True) is None
        )

    def step_physics_once(self, current_time):
        if self._mass_properties_dirty or self._macro_particles_dirty or self._fluid_particles_dirty:
            self._mass_properties_dirty = False
            self._macro_particles_dirty = False
            self._fluid_particles_dirty = False
            self._joints_dirty = True
        if self._joints_friction_authored:
            self._joints_dirty |= not self._authored_joint_friction_in_model()
            self._joints_friction_authored = set()
        if self._joints_dirty:
            self._joints_dirty = False
            self._rebuild()
        self._flush_model_notifications()

        if self._pre_step_cb is not None:
            self._pre_step_cb()

        self._flush_model_notifications()
        if self._solver is not None:
            if self._mpm_in_place:
                self._keep_fluid_grid_around_particles()
                applied_body_f = self._applied_body_forces()
                self._state_0.clear_forces()
                self._restore_applied_body_forces(applied_body_f)
                if self._collision_pipeline is not None:
                    self._collision_pipeline.collide(self._state_0, self._contacts)
                self._solver.step(self._state_0, self._state_0, self._control, self._contacts, self.get_physics_dt())
                self._project_fluid_outside_colliders(self.get_physics_dt())
            elif self._path_cloth_particle_map:
                substep_dt = self.get_physics_dt() / self._PARTICLE_SUBSTEPS
                # Hold applied forces through every substep, so they deliver a full step's impulse
                applied_body_f = self._applied_body_forces()
                if self._fluid_body_wrench is not None and applied_body_f is not None:
                    # Plus the fluid's push over the previous step
                    applied_body_f += self._fluid_body_wrench
                body_q_begin = _wp_to_torch(self._state_0.body_q).clone() if self._fluid_coupled is not None else None
                held_flags = self._freeze_held_cloth_particles()
                for i in range(self._PARTICLE_SUBSTEPS):
                    if self._kinematic_moves:
                        self._apply_kinematic_moves((i + 1) / self._PARTICLE_SUBSTEPS)
                    if self._held_cloth_particles is not None:
                        self._hold_cloth_particles()
                    self._state_0.clear_forces()
                    self._restore_applied_body_forces(applied_body_f)
                    # Replay the collision and solver step from a CUDA graph too
                    graph = self._step_graph(substep_dt, collide=True)
                    if graph is not None:
                        import warp as wp

                        wp.capture_launch(graph)
                    else:
                        self._collision_pipeline.collide(self._state_0, self._contacts)
                        self._solver.step(self._state_0, self._state_1, self._control, self._contacts, substep_dt)
                        self._clamp_cloth_proxy_forces()
                    self._state_0, self._state_1 = self._state_1, self._state_0
                self._kinematic_moves = {}
                if self._held_cloth_particles is not None:
                    _wp_to_torch(self._vbd_solver().model.particle_flags)[self._held_cloth_particles[0]] = held_flags
                    self._held_cloth_steps_left -= 1
                    if self._held_cloth_steps_left > 0:
                        self._hold_cloth_particles()
                    else:
                        self._hold_cloth_particles(release=True)
                        self._held_cloth_particles = None
                self._cloth_velocities_set = set()
                self._stepped_since_rebuild = True
                if self._fluid_solver is not None:
                    # Then the fluid, against the cloth's new pose
                    self._keep_fluid_grid_around_particles()
                    self._sync_fluid_cloth_collider()
                    # SolverImplicitMPM zeroes every particle's velocity, the cloth's too
                    particle_qd = _wp_to_torch(self._state_0.particle_qd)
                    cloth_ids = self._fluid_cloth_collider[1]
                    cloth_qd = particle_qd[cloth_ids].clone()
                    if self._fluid_coupled is not None:
                        # Each substep against the bodies' poses partway through the step
                        body_q, body_qd = _wp_to_torch(self._state_0.body_q), _wp_to_torch(self._state_0.body_qd)
                        body_q_end, body_qd_end = body_q.clone(), body_qd.clone()
                        step_body_qd = self._step_body_velocities(body_q_begin)
                        n_sub = self._FLUID_SUBSTEPS
                        wrench = None
                        applied_wrench = self._fluid_body_wrench
                        for k in range(n_sub):
                            if applied_wrench is not None:
                                # It rewinds the push the bodies got over this step: the last step's mean push
                                self._set_coupled_fluid_body_wrenches(applied_wrench)
                            _wp_to_torch(self._fluid_rigid_end[0]).copy_(
                                _interpolate_body_poses(body_q_begin, body_q_end, (k + 1) / n_sub)
                            )
                            _wp_to_torch(self._fluid_rigid_end[1]).copy_(step_body_qd)
                            body_q.copy_(_interpolate_body_poses(body_q_begin, body_q_end, k / n_sub))
                            self._step_fluid(self.get_physics_dt() / n_sub)
                            self._project_cloth_path_fluid(self.get_physics_dt() / n_sub)
                            sub_wrench = self._coupled_fluid_body_wrenches()
                            wrench = sub_wrench if wrench is None else wrench + sub_wrench
                        body_q.copy_(body_q_end)
                        body_qd.copy_(body_qd_end)
                        # Their mean push over the step
                        self._fluid_body_wrench = wrench / n_sub
                    else:
                        self._fluid_solver.step(
                            self._state_0, self._state_0, self._control, None, self.get_physics_dt()
                        )
                        self._project_cloth_path_fluid(self.get_physics_dt())
                    particle_qd[cloth_ids] = cloth_qd
            else:
                # Replay this substep from a CUDA graph when one is available.
                step_dt = self.get_physics_dt()
                rigid_collide = self._can_capture_rigid_collision()
                graph = self._step_graph(step_dt, rigid_collide=rigid_collide)
                if graph is None and rigid_collide and self._rigid_collide_graph_disabled:
                    # Capturing the collision pipeline failed just now: capture the solver step alone
                    rigid_collide = False
                    graph = self._step_graph(step_dt)
                # Launch the collision pipeline eagerly unless the graph replays it
                if self._collision_pipeline is not None and (graph is None or not rigid_collide):
                    self._collision_pipeline.collide(self._state_0, self._contacts)
                if graph is not None:
                    import warp as wp

                    wp.capture_launch(graph)
                else:
                    self._solver.step(self._state_0, self._state_1, self._control, self._contacts, step_dt)
                self._state_0, self._state_1 = self._state_1, self._state_0
            if self._mpm_in_place or self._fluid_solver is not None:
                self._fluid_surface_revision += 1
            self._state_0.clear_forces()

            self._bvh_dirty = True
            self._contacts_dirty = True
            self._check_joint_breaks()

        if self._post_step_cb is not None:
            self._post_step_cb()

    def _applied_body_forces(self):
        """Copy of the apply_force_at_pos()/apply_torque() wrenches pending on state_0, or None."""
        body_f = self._state_0.body_f
        return None if body_f is None else _wp_to_torch(body_f).clone()

    def _restore_applied_body_forces(self, applied_body_f):
        if applied_body_f is not None:
            _wp_to_torch(self._state_0.body_f).copy_(applied_body_f)

    def _compute_mass_matrix(self, handle):
        import newton

        model = self._model
        H_all = _wp_to_torch(newton.eval_mass_matrix(model, self._state_0))

        art_idx = int(_wp_to_torch(model.joint_articulation)[handle._global_joint_idx[0]].item())
        joint_qd_start = _wp_to_torch(model.joint_qd_start)
        art_start = int(_wp_to_torch(model.articulation_start)[art_idx].item())
        art_end = int(_wp_to_torch(model.articulation_end)[art_idx].item())
        dof_start = int(joint_qd_start[art_start].item())
        dof_end = int(joint_qd_start[art_end].item())
        dof_count = dof_end - dof_start

        cols = _native_to_handle_dof_cols(handle, dof_start, dof_count)
        H = H_all[art_idx, :dof_count, :dof_count]
        return H[cols][:, cols]

    def _compute_jacobian(self, handle):
        import newton

        model = self._model
        J_all = _wp_to_torch(newton.eval_jacobian(model, self._state_0))

        art_idx = int(_wp_to_torch(model.joint_articulation)[handle._global_joint_idx[0]].item())
        joint_qd_start = _wp_to_torch(model.joint_qd_start)
        art_start = int(_wp_to_torch(model.articulation_start)[art_idx].item())
        art_end = int(_wp_to_torch(model.articulation_end)[art_idx].item())
        link_count = art_end - art_start
        dof_start = int(joint_qd_start[art_start].item())
        dof_end = int(joint_qd_start[art_end].item())
        dof_count = dof_end - dof_start

        max_links = model.max_joints_per_articulation
        max_dofs = model.max_dofs_per_articulation
        J = J_all[art_idx].reshape(max_links, 6, max_dofs)[1:link_count, :, :dof_count]
        return J[:, :, _native_to_handle_dof_cols(handle, dof_start, dof_count)]

    @property
    def physics_sim_view(self):
        return _NewtonPhysicsSimView(self)

    def _macro_particle_roots(self):
        """{particle prim path: owning system} for every live MacroPhysicalParticleSystem particle."""
        from omnigibson.systems.macro_particle_system import MacroPhysicalParticleSystem

        paths = {}
        for scene in self.sim.scenes:
            for system in scene.active_systems.values():
                if not isinstance(system, MacroPhysicalParticleSystem) or not system.initialized:
                    continue
                root = self.sim.stage.GetPrimAtPath(f"{system.prim_path}/particles")
                if not root.IsValid():
                    continue
                for child in root.GetChildren():
                    if child.IsActive() and child.HasAPI(lazy.pxr.UsdPhysics.RigidBodyAPI):
                        paths[str(child.GetPath())] = system
        return paths

    def ensure_model_current(self):
        """
        Applies a lazily-deferred model change (e.g. new macro particles) now, if one is pending and it's safe to.
        """
        if (
            not (self._macro_particles_dirty or self._fluid_particles_dirty)
            or self._rebuilding
            or self._ensuring_model_current
            or self.sim.currently_stepping
        ):
            return
        self._ensuring_model_current = True
        try:
            self._macro_particles_dirty = False
            self._fluid_particles_dirty = False
            self._rebuild()
            self.sim.update_handles()
        finally:
            self._ensuring_model_current = False

    def refresh_physics_sim_view(self):
        if self._model is None or not self.is_playing():
            return
        if frozenset(self._macro_particle_roots()) != self._known_macro_particle_paths:
            self._macro_particles_dirty = True
        current_paths = frozenset(obj.prim_path for scene in self.sim.scenes for obj in scene.objects)
        if current_paths != self._known_object_paths:
            self._rebuild()

    def invalidate_physics_sim_view(self):
        pass

    def flush_changes(self):
        pass

    def sync_to_render_layer(self):
        # Newton's own viewers read the model state directly, so only push poses to a backend that asks for them
        render_backend = self.sim.render_backend
        if not render_backend.needs_pose_updates or self._rebuilding or self._state_0 is None:
            return
        if self._state_0.body_q is not None:
            if self._render_sync_generation != self._model_generation:
                self._build_render_sync_cache()
            prim_paths, body_idx = self._render_sync_cache
            if prim_paths:
                body_q = _wp_to_torch(self._state_0.body_q)
                body_q = body_q[body_idx.to(body_q.device)].cpu().double()
                render_backend.update_rendered_poses(prim_paths, body_q[:, :3], body_q[:, 3:7])

    def _build_render_sync_cache(self):
        """Caches each simulated body's prim path and Newton body index for sync_to_render_layer()."""
        prim_paths, body_idx = [], []
        n_bodies = self._state_0.body_q.shape[0]
        for prim_path, idx in self._path_body_map.items():
            if idx < n_bodies and self.sim.stage.GetPrimAtPath(prim_path).IsValid():
                prim_paths.append(prim_path)
                body_idx.append(idx)
        # A new tuple per rebuild, so the render backend can key its own per-body caches on its identity
        self._render_sync_cache = (tuple(prim_paths), th.tensor(body_idx, dtype=th.long))
        self._render_sync_generation = self._model_generation

    def set_dof_position_targets(self, view, data, indices, cast=False):
        view.set_dof_position_targets_fast(data, indices)

    def set_dof_velocity_targets(self, view, data, indices, cast=False):
        view.set_dof_velocity_targets_fast(data, indices)

    def set_dof_actuation_forces(self, view, data, indices, cast=False):
        view.set_dof_actuation_forces_fast(data, indices)

    def get_world_transform_with_scale(self, prim_path):
        prim = self.sim.stage.GetPrimAtPath(prim_path)
        raw_matrix = lazy.pxr.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(lazy.pxr.Usd.TimeCode.Default())
        live_pose = self.get_live_world_pose(prim_path)
        if live_pose is not None:
            return _live_matrix_from_pose(raw_matrix, live_pose)

        ancestor_prim = prim.GetParent()
        while ancestor_prim and ancestor_prim.IsValid():
            ancestor_live_pose = self.get_live_world_pose(str(ancestor_prim.GetPath()))
            if ancestor_live_pose is not None:
                ancestor_raw_matrix = lazy.pxr.UsdGeom.Xformable(ancestor_prim).ComputeLocalToWorldTransform(
                    lazy.pxr.Usd.TimeCode.Default()
                )
                local_to_ancestor = raw_matrix * ancestor_raw_matrix.GetInverse()
                return local_to_ancestor * _live_matrix_from_pose(ancestor_raw_matrix, ancestor_live_pose)
            ancestor_prim = ancestor_prim.GetParent()
        return raw_matrix

    def get_world_transforms_with_scale(self, prims, body_q):
        """Read world transforms from one Newton pose snapshot and USD transform cache."""
        if self._rebuilding or self.is_stopped():
            cache = lazy.pxr.UsdGeom.XformCache(lazy.pxr.Usd.TimeCode.Default())
            return [cache.GetLocalToWorldTransform(prim) for prim in prims]

        if self._world_transform_cache is None:
            self._world_transform_cache = lazy.pxr.UsdGeom.XformCache(lazy.pxr.Usd.TimeCode.Default()), {}, {}, None
        cache, authored_mounts, camera_offsets, batch = self._world_transform_cache
        prims = tuple(prims)
        body_count = len(body_q)
        if batch is None or batch[0] != body_count or batch[1] != prims:
            mounts, views = self._prepare_world_transform_batch(
                prims, body_count, cache, authored_mounts, camera_offsets
            )
            batch = body_count, prims, mounts, views
            self._world_transform_cache = cache, authored_mounts, camera_offsets, batch

        _, _, mounts, views = batch
        live_mounts = [
            _apply_live_pose(transform, (body_q[index, :3], body_q[index, 3:])) for index, transform in mounts
        ]
        copy_matrix = lazy.pxr.Gf.Matrix4d
        matrices = []
        for mount, local in views:
            if mount is None:
                matrices.append(copy_matrix(local))
            elif local is None:
                matrices.append(live_mounts[mount])
            else:
                matrices.append(local * live_mounts[mount])
        return matrices

    def _prepare_world_transform_batch(self, prims, body_count, cache, authored_mounts, camera_offsets):
        # Resolve mounts and camera offsets once per camera set and USD cache lifetime.
        previous_count, previous_attachments = self._world_transform_attachments
        if previous_count != body_count:
            previous_attachments = {}
        attachments = {}
        stage = self.sim.stage
        mount_slots = {}
        mounts, views = [], []
        for prim in prims:
            path = prim.GetPath()
            if path in previous_attachments:
                attachment = previous_attachments[path]
            else:
                attachment = None
                ancestor = prim
                while ancestor and ancestor.IsValid():
                    ancestor_path = ancestor.GetPath()
                    index = self._path_body_map.get(ancestor_path.pathString)
                    if index is not None and index < body_count:
                        attachment = ancestor_path, index
                        break
                    ancestor = ancestor.GetParent()
            attachments[path] = attachment
            if attachment is None:
                views.append((None, cache.GetLocalToWorldTransform(prim)))
                continue

            ancestor_path, index = attachment
            if ancestor_path not in authored_mounts:
                authored = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ancestor_path))
                authored_mounts[ancestor_path] = authored.GetInverse(), lazy.pxr.Gf.Transform(authored)
            inverse, transform = authored_mounts[ancestor_path]
            if ancestor_path not in mount_slots:
                mount_slots[ancestor_path] = len(mounts)
                mounts.append((index, transform))
            local = None
            if path != ancestor_path:
                offset_key = path, ancestor_path
                if offset_key not in camera_offsets:
                    camera_offsets[offset_key] = cache.GetLocalToWorldTransform(prim) * inverse
                local = camera_offsets[offset_key]
            views.append((mount_slots[ancestor_path], local))
        self._world_transform_attachments = body_count, attachments
        return mounts, views

    def get_local_transform_with_scale(self, prim_path):
        prim = self.sim.stage.GetPrimAtPath(prim_path)
        return lazy.pxr.UsdGeom.Xformable(prim).GetLocalTransformation(lazy.pxr.Usd.TimeCode.Default())

    def get_live_world_pose(self, prim_path):
        if self._rebuilding or self.is_stopped() or self._state_0 is None or self._state_0.body_q is None:
            return None
        body_idx = self._path_body_map.get(prim_path)
        if body_idx is None or body_idx >= self._state_0.body_q.shape[0]:
            return None
        body_q = _wp_to_torch(self._state_0.body_q)
        return body_q[body_idx, :3].clone(), body_q[body_idx, 3:7].clone()

    def set_kinematic_world_pose(self, prim):
        # Rewrite the body's FIXED world joint, spreading the move over the cloth substeps like a PhysX kinematic target
        if self._rebuilding or self.is_stopped() or self._state_0 is None or self._solver is None:
            return
        body_idx = self._path_body_map.get(prim.GetPath().pathString)
        if body_idx is None:
            return
        import newton

        model = self._model
        if self._kinematic_world_joints is None:
            joint_parent, joint_child = model.joint_parent.numpy(), model.joint_child.numpy()
            fixed = model.joint_type.numpy() == int(newton.JointType.FIXED)
            self._kinematic_world_joints = {
                int(joint_child[j]): j for j in range(model.joint_count) if fixed[j] and joint_parent[j] == -1
            }
        joint_idx = self._kinematic_world_joints.get(body_idx)
        if joint_idx is None:
            return
        # The USD world pose, not the live one, which hasn't moved yet
        world = lazy.pxr.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(lazy.pxr.Usd.TimeCode.Default())
        world = world.RemoveScaleShear()
        quat = world.ExtractRotationQuat()
        body_q = _wp_to_torch(self._state_0.body_q)
        target = th.tensor([*world.ExtractTranslation(), *quat.GetImaginary(), quat.GetReal()], dtype=th.float32)
        target = target.to(body_q.device)
        # Keep the pose this step started from
        start = self._kinematic_moves[body_idx][1] if body_idx in self._kinematic_moves else body_q[body_idx].clone()
        self._kinematic_moves[body_idx] = (joint_idx, start, target)
        # Readers see the target right away, as on PhysX
        body_q[body_idx] = target
        self._bvh_dirty = True
        self._contacts_dirty = True
        # Teleport bodies placed before the first step after a rebuild
        if not self._substeps_particles() or not self._stepped_since_rebuild:
            self._apply_kinematic_moves(1.0)
            self._kinematic_moves = {}

    def _substeps_particles(self):
        """Whether step_physics_once() splits each step into substeps (the cloth path)."""
        return bool(self._path_cloth_particle_map)

    def _apply_kinematic_moves(self, frac):
        """Places every body moved by set_kinematic_world_pose() @frac of the way to its target pose."""
        import newton

        body_idx = list(self._kinematic_moves)
        joint_idx, start, target = zip(*(self._kinematic_moves[b] for b in body_idx))
        start, target = th.stack(start), th.stack(target)
        pos = start[:, :3] + frac * (target[:, :3] - start[:, :3])
        quat = T.quat_slerp(start[:, 3:], target[:, 3:], th.full((len(body_idx), 1), frac, device=start.device))
        joint_X_c = _wp_to_torch(self._model.joint_X_c)[list(joint_idx)]
        # A fixed joint places its child at X_p * inv(X_c), so X_p = pose * X_c
        u, w, v = quat[:, :3], quat[:, 3:], joint_X_c[:, :3]
        uv = th.linalg.cross(u, v)
        joint_X_p = _wp_to_torch(self._model.joint_X_p)
        joint_X_p[list(joint_idx), :3] = pos + v + 2.0 * (w * uv + th.linalg.cross(u, uv))
        joint_X_p[list(joint_idx), 3:] = T.quat_multiply(quat.T, joint_X_c[:, 3:].T).T
        _wp_to_torch(self._state_0.body_q)[body_idx] = th.cat([pos, quat], dim=1)
        self._flush_model_notifications()
        self._solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
        self._bvh_dirty = True

    def before_play(self, sim):
        self._rebuild()

    def on_subtree_moved(self, prim_path, delta_pos, delta_quat):
        # Stopped: the next play() rebuilds from USD, which already has the new pose
        if self._model is None or self._model.joint_count == 0 or self.is_stopped():
            return
        import newton

        prefix = prim_path.rstrip("/") + "/"
        moved_bodies = {idx for path, idx in self._path_body_map.items() if path.startswith(prefix)}
        if not moved_bodies:
            return

        joint_parent = self._model.joint_parent.numpy()
        joint_child = self._model.joint_child.numpy()
        joint_type = self._model.joint_type.numpy()
        joint_q_start = self._model.joint_q_start.numpy()
        joint_qd_start = self._model.joint_qd_start.numpy()
        joint_q = _wp_to_torch(self._state_0.joint_q)
        joint_qd = _wp_to_torch(self._state_0.joint_qd)
        joint_X_p = _wp_to_torch(self._model.joint_X_p)
        delta_pos = th.as_tensor(delta_pos, dtype=th.float32, device=joint_q.device)
        delta_quat = th.as_tensor(delta_quat, dtype=th.float32, device=joint_q.device)
        delta_rot = T.quat2mat(delta_quat)

        def moved(pose):
            return th.cat([delta_rot @ pose[:3] + delta_pos, T.quat_multiply(delta_quat, pose[3:7])])

        # Moving the world-attached root joint of every articulation and body under @prim_path moves the whole subtree
        JOINT_FREE = int(newton.JointType.FREE)
        moved_fixed_root = False
        for j in range(self._model.joint_count):
            if int(joint_parent[j]) != -1 or int(joint_child[j]) not in moved_bodies:
                continue
            if joint_type[j] == JOINT_FREE:
                q_start, qd_start = int(joint_q_start[j]), int(joint_qd_start[j])
                joint_q[q_start : q_start + 7] = moved(joint_q[q_start : q_start + 7]).to(joint_q.dtype)
                for offset in (0, 3):
                    vel = joint_qd[qd_start + offset : qd_start + offset + 3]
                    joint_qd[qd_start + offset : qd_start + offset + 3] = (delta_rot @ vel.float()).to(joint_qd.dtype)
            else:
                joint_X_p[j] = moved(joint_X_p[j].float()).to(joint_X_p.dtype)
                moved_fixed_root = True

        if moved_fixed_root and self._solver is not None:
            self._flush_model_notifications()
            self._solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
        self._step_graphs = {}
        self._sync_fk()

    def _rebuild(self):
        import newton
        import warp as wp

        # Contact snapshots of this render step index the current model: process them before it changes
        from omnigibson.utils.usd_utils import RigidContactAPI

        RigidContactAPI.process_snapshots()
        self._flush_model_notifications()
        _skip_shapeless_body_excludes(newton)
        self._joints_dirty = False
        self._step_graphs = {}
        self._step_graph_substeps = 0
        self._rebuilding = True
        try:
            self._rebuild_impl(newton, wp)
        finally:
            self._rebuilding = False

    def _on_usd_joint_changed(self, notice, stage):
        # USD's transform cache does not invalidate itself when the stage changes.
        self._world_transform_cache = None
        if self._joints_dirty or self._rebuilding:
            return
        for path in notice.GetResyncedPaths():
            # Joint friction authored for the first time while playing (objects initializing) resyncs, but its setter
            # writes the model too: rebuild only if the model doesn't have it by the next step
            if path.IsPropertyPath() and path.name == "physxJoint:jointFriction" and not self.is_stopped():
                self._joints_friction_authored.add(str(path.GetPrimPath()))
                continue
            prim = stage.GetPrimAtPath(path.GetPrimPath())
            # Removed visual particles (e.g. wiped-off dust) have no physics, and rebuilding for them reset the cloth
            if (not prim or not prim.IsValid()) and self._is_visual_particle_path(path.GetPrimPath()):
                continue
            if not prim or not prim.IsValid() or prim.IsA(lazy.pxr.UsdPhysics.Joint):
                self._joints_dirty = True
                return

    def _authored_joint_friction_in_model(self):
        """Whether every joint in _joints_friction_authored has its stage friction in the model already."""
        model = self._model
        friction = _wp_to_torch(model.joint_friction)
        qd_start = model.joint_qd_start.numpy()
        for path in self._joints_friction_authored:
            j = self._path_joint_map.get(path)
            value = self.sim.stage.GetPrimAtPath(path).GetAttribute("physxJoint:jointFriction").Get()
            if j is None or value is None:
                return False
            stop = qd_start[j + 1] if j + 1 < model.joint_count else model.joint_dof_count
            if not th.allclose(friction[qd_start[j] : stop], th.tensor(float(value), device=friction.device)):
                return False
        return True

    def _is_visual_particle_path(self, path):
        """Whether @path (an Sdf.Path) names a particle of an active visual particle system."""
        from omnigibson.systems.macro_particle_system import MacroVisualParticleSystem

        name = path.name
        for scene in self.sim.scenes:
            for system in scene.active_systems.values():
                if isinstance(system, MacroVisualParticleSystem) and system.particle_name_prefix in name:
                    return True
        return False

    def _apply_floor_contact_friction(self, builder, robot, robot_path_body_map):
        # Holonomic only: a differential-drive robot needs friction at these links for traction.
        if not getattr(robot, "is_holonomic_base", False):
            return set()
        link_names = getattr(robot, "floor_touching_base_link_names", None) or []
        if not link_names:
            return set()

        body_idx = set()
        for link_name in link_names:
            idx = robot_path_body_map.get(f"{robot.prim_path}/{link_name}")
            if idx is not None:
                body_idx.add(int(idx))
        if not body_idx:
            log.warning(
                f"Robot {robot.name} declares floor_touching_base_link_names={link_names}, but none "
                f"resolved to an imported Newton body -- leaving their contact friction at the default."
            )
            return set()

        for shape_idx, shape_body in enumerate(builder.shape_body):
            if int(shape_body) in body_idx and shape_idx < len(builder.shape_material_mu):
                builder.shape_material_mu[shape_idx] = self._FLOOR_CONTACT_FRICTION
        return body_idx

    def _elevate_low_friction_geom_priority(self, body_idx):
        """MuJoCo uses the larger geom friction at equal priority, so the low-friction pads need higher priority."""
        if not body_idx:
            return
        solver = self._get_mujoco_solver()
        if solver is None or getattr(solver, "mj_model", None) is None:
            return
        mj_model = solver.mj_model
        mjc_body_to_newton = _wp_to_torch(solver.mjc_body_to_newton)[0]
        changed = False
        for geom_idx in range(mj_model.ngeom):
            mjc_body = int(mj_model.geom_bodyid[geom_idx])
            if not (0 <= mjc_body < len(mjc_body_to_newton)):
                continue
            if int(mjc_body_to_newton[mjc_body]) in body_idx:
                mj_model.geom_priority[geom_idx] = 1
                changed = True
        if changed and getattr(solver, "mjw_model", None) is not None:
            solver.mjw_model.geom_priority.assign(mj_model.geom_priority)

    def _find_cross_object_joints(self, objects):
        prefixes = [(obj.prim_path + "/", obj) for obj in objects]

        def owning_object(path):
            for prefix, obj in prefixes:
                if path == prefix[:-1] or path.startswith(prefix):
                    return obj
            return None

        cross_joints = {}
        for obj in objects:
            if obj.prim_type == PrimType.CLOTH:
                continue
            root_prim = self.sim.stage.GetPrimAtPath(obj.prim_path)
            if not root_prim.IsValid():
                continue
            for prim in lazy.pxr.Usd.PrimRange(root_prim):
                if not prim.IsA(lazy.pxr.UsdPhysics.Joint):
                    continue
                joint_api = lazy.pxr.UsdPhysics.Joint(prim)
                body0_targets = joint_api.GetBody0Rel().GetTargets()
                body1_targets = joint_api.GetBody1Rel().GetTargets()
                body0_path = str(body0_targets[0]) if body0_targets else None
                body1_path = str(body1_targets[0]) if body1_targets else None
                owner0 = owning_object(body0_path) if body0_path else None
                owner1 = owning_object(body1_path) if body1_path else None
                if owner0 is not None and owner1 is not None and owner0 is not owner1:
                    cross_joints.setdefault(obj, []).append((prim, body0_path, body1_path))
        return cross_joints

    def _read_joint_local_frames(self, prim, wp):
        def read_xform(pos_attr, rot_attr):
            pos = prim.GetAttribute(pos_attr).Get()
            rot = prim.GetAttribute(rot_attr).Get()
            pos = (0.0, 0.0, 0.0) if pos is None else tuple(pos)
            if rot is None:
                quat = (0.0, 0.0, 0.0, 1.0)
            else:
                imag = rot.GetImaginary()
                quat = (imag[0], imag[1], imag[2], rot.GetReal())
            return wp.transform(pos, quat)

        parent_xform = read_xform("physics:localPos0", "physics:localRot0")
        child_xform = read_xform("physics:localPos1", "physics:localRot1")
        return parent_xform, child_xform

    def _read_joint_break_thresholds(self, prim):
        break_force = prim.GetAttribute("physics:breakForce").Get()
        break_torque = prim.GetAttribute("physics:breakTorque").Get()
        break_force = None if break_force is None or math.isinf(break_force) else float(break_force)
        break_torque = None if break_torque is None or math.isinf(break_torque) else float(break_torque)
        return break_force, break_torque

    def _rebuild_impl(self, newton, wp):
        from pxr import Gf

        from omnigibson.physics_backends.newton_visuals import add_usd_visual_shapes

        for instancer_path in list(self._path_fluid_particle_map):
            self._sync_fluid_system_from_model(instancer_path)
        captured_state = self._capture_state()
        self._already_broken_joints = set()

        builder = newton.ModelBuilder(gravity=[0.0, 0.0, -self._gravity])
        builder.default_shape_cfg.ke = 2.5e3
        builder.default_shape_cfg.kd = 1.0e2
        builder.default_shape_cfg.mu = 1.0
        builder.default_shape_cfg.margin = 0.0
        builder.default_shape_cfg.gap = 0.01
        ground_shape = builder.add_ground_plane()
        builder.shape_flags[ground_shape] = int(builder.shape_flags[ground_shape]) & ~int(newton.ShapeFlags.VISIBLE)

        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)

        # An instancer with no particles gets no MPM solver, so it must not change how colliders are imported
        has_fluid_particles = any(len(particles["pos"]) > 0 for particles in self._fluid_systems.values())
        if self._fluid_systems:
            # Must be registered before any particles referencing "mpm:*" custom attributes are added.
            from newton.solvers import SolverImplicitMPM

            SolverImplicitMPM.register_custom_attributes(builder)

        objects = [obj for scene in self.sim.scenes for obj in scene.objects]
        if any(
            obj.category in GROUND_CATEGORIES and obj.prim_type != PrimType.CLOTH and obj.fixed_base for obj in objects
        ):
            # The ground plane coincides with the floors' tops and took their contacts and rays, so collide with
            # the floors only (rigid fixed ones: a lone cloth carpet fell through)
            builder.shape_flags[ground_shape] = int(builder.shape_flags[ground_shape]) & ~int(
                newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES
            )

        from omnigibson.robots import Robot

        objects.sort(key=lambda obj: 0 if isinstance(obj, Robot) else 1)

        cross_object_joints = self._find_cross_object_joints(objects)
        ignore_paths_by_obj = {
            obj: [str(prim.GetPath()) for prim, _, _ in joints] for obj, joints in cross_object_joints.items()
        }

        path_body_map = {}
        path_joint_map = {}
        path_cloth_particle_map = {}
        robot_joint_paths = set()
        arm_joint_paths = set()
        low_friction_body_idx = set()
        # Macro-particle roots go last, so object body indices are unaffected by particle changes
        macro_particle_paths = self._macro_particle_roots()
        particle_systems = sorted({system.prim_path for system in macro_particle_paths.values()})
        import_roots = objects + [_ParticleImportRoot(self.sim.stage.GetPrimAtPath(path)) for path in particle_systems]
        for obj in import_roots:
            is_particle_root = getattr(obj, "is_particle_root", False)
            if obj.prim_type == PrimType.CLOTH:
                self._add_cloth_object(builder, obj, path_cloth_particle_map)
                continue

            joint_count_before = len(builder.joint_articulation)
            info = builder.add_usd(
                self.sim.stage,
                root_path=obj.prim_path,
                floating=not obj.fixed_base,
                enable_self_collisions=False,
                collapse_fixed_joints=False,
                # Scenes with fluid keep the raw meshes:
                # SolverImplicitMPM cannot build a collider from a convex mesh.
                skip_mesh_approximation=has_fluid_particles,
                load_visual_shapes=False,
                schema_resolvers=[
                    newton.usd.SchemaResolverNewton(),
                    _physx_schema_resolver(),
                    newton.usd.SchemaResolverMjc(),
                ],
                hide_collision_shapes=True,
                ignore_paths=getattr(obj, "ignore_paths", None) or ignore_paths_by_obj.get(obj),
            )
            if has_fluid_particles:
                # Keep bounding sphere/box approximations (e.g. R1Pro's wheels), which the MPM collider supports
                bounding = {"boundingsphere": [], "boundingcube": []}
                for path, shape_id in info["path_shape_map"].items():
                    approximation = self.sim.stage.GetPrimAtPath(path).GetAttribute("physics:approximation").Get()
                    if approximation is not None and str(approximation).lower() in bounding:
                        bounding[str(approximation).lower()].append(shape_id)
                for approximation, method in (("boundingsphere", "bounding_sphere"), ("boundingcube", "bounding_box")):
                    if bounding[approximation]:
                        builder.approximate_meshes(method, shape_indices=bounding[approximation])

            if self.sim.render_backend.requires_physics_visual_shapes:
                # Main's Kit backend and Warp read scene visuals directly from USD.
                add_usd_visual_shapes(newton, builder, self.sim.stage, obj.prim_path, info["path_body_map"])

            path_body_map.update(info["path_body_map"])
            path_joint_map.update(info["path_joint_map"])
            if isinstance(obj, Robot):
                robot_joint_paths.update(info["path_joint_map"].keys())
                low_friction_body_idx |= self._apply_floor_contact_friction(builder, obj, info["path_body_map"])
                if obj.is_manipulation:
                    arm_names = {name for names in obj.arm_joint_names.values() for name in names}
                    arm_joint_paths.update(p for p in info["path_joint_map"] if p.rsplit("/", 1)[-1] in arm_names)

            # add_usd() only wraps joints into an articulation when ArticulationRootAPI is authored, so
            # give remaining bodies a fixed or free joint to the world root.
            object_body_idx = set(info["path_body_map"].values())
            connected_bodies = set(builder.joint_child[joint_count_before:])
            for body_idx in sorted(object_body_idx - connected_bodies):
                if obj.fixed_base:
                    builder.add_joint_fixed(parent=-1, child=body_idx)
                else:
                    builder.add_joint_free(parent=-1, child=body_idx)

            unassigned = sorted(
                idx
                for idx in range(joint_count_before, len(builder.joint_articulation))
                if builder.joint_articulation[idx] < 0
            )
            if is_particle_root:
                # Each particle is its own free body, not one articulation
                for idx in unassigned:
                    builder.add_articulation([idx], label=f"{obj.prim_path}_{idx}")
                continue
            run_start = None
            for i, idx in enumerate(unassigned):
                if run_start is None:
                    run_start = idx
                if i + 1 == len(unassigned) or unassigned[i + 1] != idx + 1:
                    builder.add_articulation(list(range(run_start, idx + 1)), label=f"{obj.prim_path}_meta_links")
                    run_start = None

        self._breakable_joints = {}
        self._cross_object_constraints = []
        for joints in cross_object_joints.values():
            for prim, body0_path, body1_path in joints:
                body0_idx = path_body_map.get(body0_path)
                body1_idx = path_body_map.get(body1_path)
                if body0_idx is None or body1_idx is None:
                    continue
                parent_xform, child_xform = self._read_joint_local_frames(prim, wp)
                joint_kwargs = dict(
                    parent=body0_idx,
                    child=body1_idx,
                    parent_xform=parent_xform,
                    child_xform=child_xform,
                    collision_filter_parent=True,
                )
                is_spherical = prim.IsA(lazy.pxr.UsdPhysics.SphericalJoint)
                if is_spherical:
                    joint_idx = builder.add_joint_ball(**joint_kwargs)
                else:
                    joint_idx = builder.add_joint_fixed(**joint_kwargs)
                # USD joint frames live in each body's *scaled* local frame; MuJoCo anchors are unscaled
                self._cross_object_constraints.append(
                    (
                        body0_idx,
                        body1_idx,
                        is_spherical,
                        th.tensor(tuple(parent_xform.p)) * self._body_scale(body0_path),
                        th.tensor(tuple(parent_xform.q)),
                        th.tensor(tuple(child_xform.p)) * self._body_scale(body1_path),
                        th.tensor(tuple(child_xform.q)),
                    )
                )
                joint_path = str(prim.GetPath())
                path_joint_map[joint_path] = joint_idx
                break_force, break_torque = self._read_joint_break_thresholds(prim)
                if break_force is not None or break_torque is not None:
                    self._breakable_joints[joint_path] = (break_force, break_torque, body0_idx, body1_idx)
        if self._breakable_joints:
            self._joints_settle_steps_remaining = 1

        # Drop attachments whose bodies are gone (e.g. the robot was removed mid-grasp), so that they neither hold a
        # slot nor weld whatever is later added at the same prim paths.
        for handle in [
            h
            for h, spec in self._attachment_constraints.items()
            if spec["body0"] not in path_body_map or spec["body1"] not in path_body_map
        ]:
            log.warning(f"Dropping attachment constraint {handle}: its bodies are no longer in the scene.")
            del self._attachment_constraints[handle]

        # Allocate slots for create_attachment_constraint() so that we don't require a rebuild later. Grow
        # geometrically so that each attachment past the pool doesn't cost another rebuild.
        if len(self._attachment_constraints) > self._attachment_slot_count:
            self._attachment_slot_count = max(2 * self._attachment_slot_count, len(self._attachment_constraints))
        self._attachment_slots = []
        if builder.body_count > 0:
            for _ in range(self._attachment_slot_count):
                slot = builder.add_custom_values(
                    **{
                        "mujoco:equality_constraint_type": int(newton.solvers.SolverMuJoCo.EqType.WELD),
                        "mujoco:equality_constraint_body1": -1,
                        "mujoco:equality_constraint_body2": 0,
                        "mujoco:equality_constraint_enabled": False,
                        "mujoco:equality_constraint_label": "og_attachment_slot",
                    }
                )
                self._attachment_slots.append(slot["mujoco:equality_constraint_type"])

        self._path_body_map = path_body_map
        self._world_transform_attachments = (0, {})
        self._world_transform_cache = None
        self._body_path_map = {idx: path for path, idx in path_body_map.items()}
        self._path_joint_map = path_joint_map
        self._path_cloth_particle_map = path_cloth_particle_map
        self._held_cloth_particles = None
        self._kinematic_world_joints = None
        self._kinematic_moves = {}
        self._stepped_since_rebuild = False

        path_fluid_particle_map = {}
        self._fluid_particle_capacity = {}
        for instancer_path, particles in self._fluid_systems.items():
            particle_start = builder.particle_count
            pos = particles["pos"]
            vel = particles["vel"]
            system = self._fluid_instancers[instancer_path].system
            # SolverImplicitMPM treats each particle as a (2r)^3 cube of material
            radius = system.particle_radius
            n_particles = len(pos)
            if n_particles > 0:
                # Inactive slots, so particles can be added without a rebuild
                n_free = max(n_particles, self._FLUID_MIN_FREE_PARTICLES)
                builder.add_particles(
                    pos=[wp.vec3(*p) for p in pos.tolist()] + [wp.vec3(*pos[0].tolist())] * n_free,
                    vel=[wp.vec3(*v) for v in vel.tolist()] + [wp.vec3(0.0, 0.0, 0.0)] * n_free,
                    mass=[system.particle_density * (2 * radius) ** 3] * (n_particles + n_free),
                    radius=[radius] * (n_particles + n_free),
                    flags=[int(newton.ParticleFlags.ACTIVE)] * n_particles + [0] * n_free,
                    custom_attributes=self._fluid_material(system),
                )
            path_fluid_particle_map[instancer_path] = (particle_start, particle_start + n_particles)
            self._fluid_particle_capacity[instancer_path] = builder.particle_count
        self._path_fluid_particle_map = path_fluid_particle_map
        self._fluid_grid_bounds = None

        joint_qd_start = builder.joint_qd_start
        robot_authored_effort = {}
        for joint_path, joint_idx in path_joint_map.items():
            qd_start = joint_qd_start[joint_idx]
            next_qd_start = (
                joint_qd_start[joint_idx + 1] if joint_idx + 1 < len(joint_qd_start) else builder.joint_dof_count
            )
            if next_qd_start - qd_start <= 0 or qd_start >= len(builder.joint_target_ke):
                continue
            prim = self.sim.stage.GetPrimAtPath(joint_path)
            drive = lazy.pxr.UsdPhysics.DriveAPI.Get(prim, "angular") or lazy.pxr.UsdPhysics.DriveAPI.Get(
                prim, "linear"
            )
            stiffness = drive.GetStiffnessAttr().Get() if drive else 0.0
            damping = drive.GetDampingAttr().Get() if drive else 0.0
            builder.joint_target_ke[qd_start] = stiffness if stiffness is not None else 0.0
            builder.joint_target_kd[qd_start] = damping if damping is not None else 0.0
            # Passive damping is authored as a PhysX acceleration drive (per degree); MuJoCo kd is a torque.
            if (
                drive
                and damping
                and joint_path not in robot_joint_paths
                and drive.GetTypeAttr().Get() == "acceleration"
            ):
                is_revolute = builder.joint_type[joint_idx] == int(newton.JointType.REVOLUTE)
                builder.joint_target_kd[qd_start] = (
                    damping
                    * (180.0 / math.pi if is_revolute else 1.0)
                    * self._dof_effective_inertia(builder, joint_idx, qd_start, is_revolute)
                )
            if joint_path not in robot_joint_paths and builder.joint_type[joint_idx] in (
                int(newton.JointType.REVOLUTE),
                int(newton.JointType.PRISMATIC),
            ):
                builder.joint_limit_kd[qd_start] = max(
                    float(builder.joint_limit_kd[qd_start]), 2.0 * math.sqrt(float(builder.joint_limit_ke[qd_start]))
                )
            builder.joint_target_mode[qd_start] = int(newton.JointTargetMode.POSITION_VELOCITY)

            if joint_path in robot_joint_paths:
                robot_authored_effort[qd_start] = float(builder.joint_effort_limit[qd_start])
                builder.joint_effort_limit[qd_start] = float("inf")

            if (
                joint_path not in robot_joint_paths
                and builder.joint_target_ke[qd_start] == 0.0
                and builder.joint_target_kd[qd_start] == 0.0
                and builder.joint_type[joint_idx] not in (int(newton.JointType.FIXED), int(newton.JointType.FREE))
            ):
                builder.joint_target_kd[qd_start] = self._PASSIVE_OBJECT_JOINT_KD

        if self._JOINT_ARMATURE_FLOOR or self._JOINT_FRICTION_FLOOR:
            robot_joint_idxs = {path_joint_map[p] for p in robot_joint_paths if p in path_joint_map}
            arm_joint_idxs = {path_joint_map[p] for p in arm_joint_paths if p in path_joint_map}
            skipped = (int(newton.JointType.FIXED), int(newton.JointType.FREE))
            n_dofs = len(builder.joint_qd)
            for joint_idx, joint_type in enumerate(builder.joint_type):
                if int(joint_type) in skipped or joint_idx not in robot_joint_idxs:
                    continue
                qd_start = builder.joint_qd_start[joint_idx]
                qd_stop = (
                    builder.joint_qd_start[joint_idx + 1] if joint_idx + 1 < len(builder.joint_qd_start) else n_dofs
                )
                armature = self._ARM_JOINT_ARMATURE_FLOOR if joint_idx in arm_joint_idxs else self._JOINT_ARMATURE_FLOOR
                for dof_idx in range(qd_start, qd_stop):
                    if dof_idx < len(builder.joint_armature):
                        builder.joint_armature[dof_idx] = max(float(builder.joint_armature[dof_idx]), armature)
                    if dof_idx < len(builder.joint_friction):
                        builder.joint_friction[dof_idx] = max(
                            float(builder.joint_friction[dof_idx]), self._JOINT_FRICTION_FLOOR
                        )

        if path_cloth_particle_map:
            # Only with cloth: the baked meshes made the MPM colliders leak
            self._bake_nonuniform_mesh_scales(builder)
        if builder.particle_count > 0 and builder.tri_count > 0:
            # SolverVBD solves the cloth particles in parallel by color
            builder.color(include_bending=True)
        self._model = builder.finalize(device=self._sim_context.device or "cpu")
        self._robot_authored_effort_limit = th.full(
            (self._model.joint_dof_count,), float("nan"), device=_wp_to_torch(self._model.joint_effort_limit).device
        )
        for dof_idx, effort in robot_authored_effort.items():
            self._robot_authored_effort_limit[dof_idx] = effort
        if self._model.device.is_cpu and wp.is_cuda_available() and not self._warned_cpu_device:
            self._warned_cpu_device = True
            log.warning(
                "Newton is simulating on CPU although CUDA is available; pass device='cuda' to og.launch() / "
                "the env config to run it on the GPU."
            )

        self._balance_body_inertia()

        joint_q = _wp_to_torch(self._model.joint_q)
        joint_q_start = self._model.joint_q_start.numpy()
        joint_X_p = _wp_to_torch(self._model.joint_X_p)
        joint_type = self._model.joint_type.numpy()
        joint_parent = self._model.joint_parent.numpy()
        joint_child = self._model.joint_child.numpy()
        body_idx_to_path = {idx: path for path, idx in path_body_map.items()}
        JOINT_FREE = int(newton.JointType.FREE)

        def _raw_root_pose(body_path):
            prim = self.sim.stage.GetPrimAtPath(body_path)
            gf_xf = Gf.Transform(raw_world_transform(prim))
            t = gf_xf.GetTranslation()
            q = gf_xf.GetRotation().GetQuat()
            position = th.tensor([t[0], t[1], t[2]], dtype=th.float32)
            orientation = th.tensor([*q.GetImaginary(), q.GetReal()], dtype=th.float32)
            return position, orientation

        for j in range(self._model.joint_count):
            if int(joint_parent[j]) != -1:
                continue
            body_path = body_idx_to_path.get(int(joint_child[j]))
            if joint_type[j] == JOINT_FREE:
                q_start = int(joint_q_start[j])
                if body_path is not None:
                    position, orientation = _raw_root_pose(body_path)
                    joint_q[q_start : q_start + 3] = position.to(device=joint_q.device, dtype=joint_q.dtype)
                    joint_q[q_start + 3 : q_start + 7] = orientation.to(device=joint_q.device, dtype=joint_q.dtype)
                else:
                    joint_q[q_start + 3 : q_start + 7] = th.tensor(
                        [0.0, 0.0, 0.0, 1.0], dtype=joint_q.dtype, device=joint_q.device
                    )
            elif body_path is not None:
                position, orientation = _raw_root_pose(body_path)
                joint_X_p[j, :3] = position.to(device=joint_X_p.device, dtype=joint_X_p.dtype)
                joint_X_p[j, 3:7] = orientation.to(device=joint_X_p.device, dtype=joint_X_p.dtype)

        body_mass = _wp_to_torch(self._model.body_mass)
        body_inertia = _wp_to_torch(self._model.body_inertia)
        body_inv_mass = _wp_to_torch(self._model.body_inv_mass)
        body_inv_inertia = _wp_to_torch(self._model.body_inv_inertia)
        JOINT_FIXED = int(newton.JointType.FIXED)
        MIN_MASS = 1e-4
        MIN_INERTIA = 1e-8
        for j in range(self._model.joint_count):
            if joint_type[j] == JOINT_FIXED:
                continue
            body_idx = int(joint_child[j])
            if body_mass[body_idx].item() <= 0:
                body_mass[body_idx] = MIN_MASS
                body_inertia[body_idx] = th.eye(3, dtype=body_inertia.dtype, device=body_inertia.device) * MIN_INERTIA
                body_inv_mass[body_idx] = 1.0 / MIN_MASS
                body_inv_inertia[body_idx] = th.eye(3, dtype=body_inv_inertia.dtype, device=body_inv_inertia.device) * (
                    1.0 / MIN_INERTIA
                )

        joint_limit_lower = _wp_to_torch(self._model.joint_limit_lower)
        joint_limit_upper = _wp_to_torch(self._model.joint_limit_upper)
        joint_qd_start_np = self._model.joint_qd_start.numpy()
        JOINT_BALL = int(newton.JointType.BALL)
        for j in range(self._model.joint_count):
            if joint_type[j] in (JOINT_FREE, JOINT_BALL):
                continue
            q_start = int(joint_q_start[j])
            qd_start = int(joint_qd_start_np[j])
            n_dof = (
                self._model.joint_dof_count if j == self._model.joint_count - 1 else int(joint_qd_start_np[j + 1])
            ) - qd_start
            for k in range(n_dof):
                lower = joint_limit_lower[qd_start + k]
                upper = joint_limit_upper[qd_start + k]
                joint_q[q_start + k] = joint_q[q_start + k].clamp(min=lower.item(), max=upper.item())

        CHARACTERISTIC_VIOLATION_RAD = 0.05
        LIMIT_FORCE_SAFETY_FACTOR = 10.0
        joint_limit_ke = _wp_to_torch(self._model.joint_limit_ke)
        joint_limit_kd = _wp_to_torch(self._model.joint_limit_kd)
        joint_effort_limit = _wp_to_torch(self._model.joint_effort_limit)
        for j in range(self._model.joint_count):
            if joint_type[j] in (JOINT_FREE, JOINT_BALL):
                continue
            qd_start = int(joint_qd_start_np[j])
            n_dof = (
                self._model.joint_dof_count if j == self._model.joint_count - 1 else int(joint_qd_start_np[j + 1])
            ) - qd_start
            for k in range(n_dof):
                idx = qd_start + k
                effort_limit = joint_effort_limit[idx].item()
                ke = joint_limit_ke[idx].item()
                if not (0 < effort_limit < float("inf")) or ke <= 0:
                    continue
                capped_ke = min(ke, LIMIT_FORCE_SAFETY_FACTOR * effort_limit / CHARACTERISTIC_VIOLATION_RAD)
                if capped_ke < ke:
                    ratio = capped_ke / ke
                    joint_limit_ke[idx] = capped_ke
                    joint_limit_kd[idx] = joint_limit_kd[idx] * ratio

        joint_qd_start = joint_qd_start_np
        default_target_q = th.zeros_like(_wp_to_torch(self._model.joint_target_q))
        for j in range(self._model.joint_count):
            if joint_type[j] in (JOINT_FREE, JOINT_BALL):
                continue
            q_start = int(joint_q_start[j])
            qd_start = int(joint_qd_start[j])
            n_dof = (
                self._model.joint_dof_count if j == self._model.joint_count - 1 else int(joint_qd_start[j + 1])
            ) - qd_start
            default_target_q[q_start : q_start + n_dof] = joint_q[q_start : q_start + n_dof]
        _wp_to_torch(self._model.joint_target_q).copy_(default_target_q)

        if self._model.joint_dof_count > 0:
            if hasattr(self._model, "request_state_attributes"):  # removed in Newton 1.9 (solver observables)
                self._model.request_state_attributes("mujoco:qfrc_actuator")
        self._state_0 = self._model.state()
        self._state_1 = self._model.state()
        mpm_state = getattr(self._state_0, "mpm", None)
        self._fluid_mpm_state_defaults = (
            {}
            if mpm_state is None or self._model.particle_count == 0
            else {
                name: wp.to_torch(arr)[0].clone()
                for name, arr in vars(mpm_state).items()
                if isinstance(arr, wp.array) and arr.shape[0] == self._model.particle_count
            }
        )
        self._control = self._model.control()
        self._model.rigid_contact_max = self._RIGID_CONTACT_MAX
        # Model.contacts() was removed in Newton 1.9
        if hasattr(self._model, "contacts"):
            self._contacts = self._model.contacts()
        else:
            self._contacts = newton.Contacts(
                self._model.rigid_contact_max,
                getattr(self._model, "soft_contact_max", 0) or 0,
                device=self._model.device,
            )

        if self._model.joint_count > 0:
            _wp_to_torch(self._state_0.joint_q).copy_(joint_q)
            _wp_to_torch(self._state_1.joint_q).copy_(joint_q)
            _wp_to_torch(self._state_0.joint_qd).copy_(_wp_to_torch(self._model.joint_qd))
            _wp_to_torch(self._state_1.joint_qd).copy_(_wp_to_torch(self._model.joint_qd))
            newton.eval_fk(self._model, self._model.joint_q, self._model.joint_qd, self._state_0)
            newton.eval_fk(self._model, self._model.joint_q, self._model.joint_qd, self._state_1)

        if self._model.shape_count > 0:
            self._model.bvh_build_shapes(self._state_0, shape_flags=newton.ShapeFlags.COLLIDE_SHAPES)
        self._bvh_dirty = False

        self._mpm_in_place = False
        self._fluid_solver = None
        self._fluid_coupled = None
        self._fluid_cloth_collider = None
        self._fluid_body_wrench = None
        has_cloth = bool(path_cloth_particle_map)
        has_fluid = any(end > start for start, end in path_fluid_particle_map.values())
        has_rigid = self._model.joint_count > 0
        self._collision_pipeline = None
        # With both, the cloth path steps the cloth and rigid bodies, and a separate MPM solver the fluid
        cloth_with_fluid = has_cloth and has_fluid
        cloth_particles = (
            [i for start, end in path_cloth_particle_map.values() for i in range(start, end)]
            if cloth_with_fluid
            else None
        )
        if has_fluid and has_rigid and not cloth_with_fluid:
            from newton.solvers.experimental.coupled import SolverCoupledProxy

            rigid_body_indices = list(range(self._model.body_count))
            body_flags = self._model.body_flags.numpy()
            kinematic = int(newton.BodyFlags.KINEMATIC)
            kinematic_body_indices = [i for i in rigid_body_indices if body_flags[i] & kinematic]
            dynamic_body_indices = [i for i in rigid_body_indices if not body_flags[i] & kinematic]
            # One shared factory: SolverCoupledProxy requires every mjc->mpm proxy to use the same one
            no_proxy_collisions = lambda _model: None
            mpm_config = self._make_mpm_config()
            self._solver = SolverCoupledProxy(
                model=self._model,
                entries=[
                    SolverCoupledProxy.Entry(
                        name="mpm",
                        solver=lambda v: self._make_mpm_solver(v, mpm_config),
                        particles=list(range(self._model.particle_count)),
                        in_place=True,
                    ),
                    SolverCoupledProxy.Entry(
                        name="mjc",
                        solver=lambda v: newton.solvers.SolverMuJoCo(model=v, **self._mujoco_solver_kwargs()),
                        bodies=rigid_body_indices,
                        joints=list(range(self._model.joint_count)),
                    ),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="mjc",
                            destination="mpm",
                            bodies=bodies,
                            mass_scale=1.0,
                            mode=mode,
                            collision_pipeline=no_proxy_collisions,
                        )
                        for bodies, mode in ((dynamic_body_indices, "lagged"), (kinematic_body_indices, "staggered"))
                        if bodies
                    ],
                    iterations=1,
                ),
            )
            # The coupled MuJoCo entry uses the same nconmax (_RIGID_CONTACT_MAX)
            self._collision_pipeline = self._make_collision_pipeline(newton, self._RIGID_CONTACT_MAX)
            self._contacts = self._collision_pipeline.contacts()
            self._mpm_in_place = True
        elif has_fluid and not cloth_with_fluid:
            # Fluid but no rigid bodies.
            mpm_config = self._make_mpm_config()
            self._solver = self._make_mpm_solver(self._model, mpm_config)
            self._mpm_in_place = True
        elif self._model.particle_count > 0 and has_rigid:
            # Cloth/particle and rigid bodies
            from newton.solvers.experimental.coupled import SolverCoupledProxy

            self._model.soft_contact_ke = self._CLOTH_SOFT_CONTACT_KE
            self._model.soft_contact_kd = self._CLOTH_SOFT_CONTACT_KD
            rigid_body_indices = list(range(self._model.body_count))
            self._solver = SolverCoupledProxy(
                model=self._model,
                entries=[
                    SolverCoupledProxy.Entry(
                        name="vbd",
                        solver=lambda v: self._make_vbd_solver(v),
                        particles=cloth_particles or list(range(self._model.particle_count)),
                    ),
                    SolverCoupledProxy.Entry(
                        name="mjc",
                        solver=lambda v: newton.solvers.SolverMuJoCo(model=v, **self._mujoco_solver_kwargs()),
                        bodies=rigid_body_indices,
                        joints=list(range(self._model.joint_count)),
                    ),
                ],
                coupling=SolverCoupledProxy.Config(
                    proxies=[
                        SolverCoupledProxy.Proxy(
                            source="mjc",
                            destination="vbd",
                            bodies=rigid_body_indices,
                            mass_scale=1.0,
                        )
                    ],
                    iterations=1,
                ),
            )
            self._collision_pipeline = self._make_particle_collision_pipeline(cloth_particles)
            self._contacts = self._collision_pipeline.contacts()
            self._mpm_in_place = False
        elif self._model.particle_count > 0:
            # Particles/cloth but no rigid bodies
            self._model.soft_contact_ke = self._CLOTH_SOFT_CONTACT_KE
            self._model.soft_contact_kd = self._CLOTH_SOFT_CONTACT_KD
            if cloth_with_fluid:
                from newton.solvers.experimental.coupled import SolverCoupled

                # SolverCoupled so VBD steps only the cloth particles
                self._solver = SolverCoupled(
                    model=self._model,
                    entries=[
                        SolverCoupled.Entry(
                            name="vbd",
                            solver=lambda v: self._make_vbd_solver(v),
                            particles=cloth_particles,
                        )
                    ],
                )
            else:
                self._solver = self._make_vbd_solver(self._model)
            self._collision_pipeline = self._make_particle_collision_pipeline(cloth_particles)
            self._contacts = self._collision_pipeline.contacts()
            self._mpm_in_place = False
        elif self._model.joint_count > 0:
            try:
                self._solver = newton.solvers.SolverMuJoCo(self._model, **self._mujoco_solver_kwargs())
                self._collision_pipeline = self._make_collision_pipeline(
                    newton, max(self._RIGID_CONTACT_MAX, self._solver.get_max_contact_count())
                )
                self._contacts = self._collision_pipeline.contacts()
            except ValueError as e:
                if "joint" in str(e).lower():
                    log.warning(f"No Newton solver created (model has no joints yet): {e}")
                else:
                    log.error(
                        f"Newton solver could NOT be created -- physics will not run until the next "
                        f"successful rebuild: {e}"
                    )
                self._solver = None
        else:
            self._solver = None
        if cloth_with_fluid and has_rigid:
            self._fluid_coupled = self._make_coupled_fluid_solver(cloth_particles)
            self._fluid_solver = self._fluid_coupled.solver("mpm")
        elif cloth_with_fluid:
            self._fluid_solver = self._make_mpm_solver(
                self._model, self._make_mpm_config(), cloth_particles=cloth_particles
            )

        self._elevate_low_friction_geom_priority(low_friction_body_idx)
        # Re-apply any attachment constraints that were live before this rebuild onto the fresh pool.
        self._sync_attachment_slots()
        self._fix_cross_object_constraint_frames()

        for handle in self._articulation_handles.values():
            handle.initialize(None)
        for handle in self._rigid_body_handles.values():
            handle.initialize(None)

        self._contact_report_contacts = None
        if has_rigid:
            try:
                self._contact_report_contacts = newton.Contacts(
                    self._RIGID_CONTACT_MAX,
                    0,
                    device=self._model.device,
                    requested_attributes={"force"},
                )
            except TypeError:  # Newton 1.9: Contacts has no force attribute; the force array is allocated here
                self._contact_report_contacts = newton.Contacts(self._RIGID_CONTACT_MAX, 0, device=self._model.device)
                self._contact_report_contacts.force = wp.zeros(
                    self._RIGID_CONTACT_MAX, dtype=wp.spatial_vector, device=self._model.device
                )
        self._contacts_dirty = True

        self._known_object_paths = frozenset(obj.prim_path for obj in objects)
        self._known_macro_particle_paths = frozenset(macro_particle_paths)
        self._macro_particles_dirty = False
        self._fluid_particles_dirty = False
        self._model_generation += 1
        self._restore_state(captured_state)

    # Cloth stiffness (as newton's VBD cloth examples). VBD rather than XPBD: XPBD caps friction by penetration, so
    # grippers couldn't drag cloth
    _CLOTH_DEFAULT_TRI_KE = 1.0e3
    _CLOTH_DEFAULT_TRI_KA = 1.0e3
    _CLOTH_DEFAULT_TRI_KD = 1.0e-1
    # Cloth-shape contact stiffness/damping
    _CLOTH_SOFT_CONTACT_KE = 1.0e4
    _CLOTH_SOFT_CONTACT_KD = 1.0e1
    _CLOTH_VBD_ITERATIONS = 10
    # Speed (m/s) below which VBD scales friction down; at newton's 1e-2, pinched cloth slipped out of grippers
    _CLOTH_FRICTION_EPSILON = 1.0e-3
    # Stiffer made folded cloth bounce
    _CLOTH_DEFAULT_EDGE_KE = 0.1
    _CLOTH_DEFAULT_EDGE_KD = 1.0e-2
    # Upper bound for the cloth particle radius
    _CLOTH_DEFAULT_PARTICLE_RADIUS = 0.01
    # Cloth particle radius as a fraction of the mesh's median edge length
    _CLOTH_PARTICLE_RADIUS_EDGE_RATIO = 0.25
    # Areal density (kg/m^2) the bending stiffness is tuned for; it scales with each cloth's density
    _CLOTH_DEFAULT_DENSITY = 200.0
    # Minimum cloth particle mass as a fraction of the median
    _CLOTH_MIN_PARTICLE_MASS_RATIO = 0.01
    # Number of cloth sub-steps per OmniGibson physics step
    _PARTICLE_SUBSTEPS = 10
    # Most acceleration (m/s^2) the cloth's push may give a rigid body
    _CLOTH_PROXY_MAX_ACCEL = 100.0

    # Fluid (SolverImplicitMPM) defaults.
    # Typical fluid particle radius (0.99 * the 0.012 contact offset every fluid uses), for surface reconstruction
    _FLUID_TYPICAL_PARTICLE_RADIUS = 0.99 * 0.012
    # Pa*s. Water's 1e-3 is negligible at this grid resolution; viscous fluids use honey's
    _FLUID_VISCOSITY = 0.0
    _VISCOUS_FLUID_VISCOSITY = 10.0
    # Cohesionless dry grains, from newton's example_mpm_granular.py
    _GRANULAR_FRICTION = 0.68

    @classmethod
    def _fluid_material(cls, system):
        """
        MPM material for @system's particles: an inviscid or viscous liquid, like PhysX's two PBD presets, or a
        frictional, cohesionless granular material.
        """
        if not system.is_fluid:
            return {
                "mpm:friction": cls._GRANULAR_FRICTION,
                "mpm:tensile_yield_ratio": 0.0,
                "mpm:viscosity": 0.0,
            }
        return {
            "mpm:friction": 0.0,
            "mpm:tensile_yield_ratio": 1.0,
            "mpm:viscosity": cls._VISCOUS_FLUID_VISCOSITY if system.is_viscous else cls._FLUID_VISCOSITY,
        }

    # Minimum inactive particle slots per particle instancer
    _FLUID_MIN_FREE_PARTICLES = 1024
    # At 5 cm thin walls leaked and the surface was bumpy. At 2.5 cm the default "S2" collider basis let water through
    # pot bottoms, so it uses "pic"
    _FLUID_VOXEL_SIZE = 0.025
    # MPM can't resolve colliders thinner than a voxel: particles may rest up to a voxel above them
    particle_contact_slack = _FLUID_VOXEL_SIZE
    # How close (m) fluid particles may come to the fixed MPM grid's edge before it is reallocated
    _FLUID_GRID_EDGE_MARGIN = 0.5
    # Minimum MPM collider thickness (m): the "pic" collider basis rests particles a few mm inside colliders, which
    # sank them through thinner ones
    _FLUID_COLLIDER_THICKNESS = 0.011
    # How deep (m) fluid particles may sink into a collider before each step pushes them back out (newton's water
    # example uses a quarter voxel): shallower, the push squeezes the resting water down
    _FLUID_PROJECTION_THRESHOLD = 0.25 * _FLUID_VOXEL_SIZE
    # How far (m) short of a collider surface vertices pulled back through it stop: collision shapes are a bit bigger
    # than what's drawn
    _FLUID_SURFACE_CLIP_INSET = 0.01
    # Taubin smoothing iterations over the clipped surface, to iron out the creases clipping leaves
    _FLUID_SURFACE_CLIP_SMOOTH_ITERATIONS = 3

    # Must match or exceed every SolverMuJoCo construction's nconmax below.
    _RIGID_CONTACT_MAX = 250_000

    def _mujoco_solver_kwargs(self):
        """An undersized nconmax corrupts heap memory and segfaults later at an unrelated location."""
        return dict(
            solver="newton",
            integrator="implicitfast",
            iterations=100,
            ls_iterations=50,
            cone="pyramidal",
            impratio=1.0,
            tolerance=1e-6,
            use_mujoco_contacts=False,
            njmax=32_768,
            nconmax=self._RIGID_CONTACT_MAX,
        )

    def _make_collision_pipeline(self, newton, rigid_contact_max):
        """Rigid shape contacts for MuJoCo; MPM resolves particle-collider contact itself."""
        self._prepare_collision_kernels()
        return newton.CollisionPipeline(
            self._model, broad_phase="explicit", rigid_contact_max=rigid_contact_max, soft_contact_max=0
        )

    @staticmethod
    def _prepare_collision_kernels():
        """Workarounds that must be in place before Newton builds its collision kernels."""
        if gm.NEWTON_CONVEX_MANIFOLD_WORKAROUND:
            from omnigibson.physics_backends import newton_convex_manifold_fix

            newton_convex_manifold_fix.apply()

    def _make_mpm_solver(self, model, config, cloth_particles=None):
        """
        SolverImplicitMPM for @model, with its colliders at least _FLUID_COLLIDER_THICKNESS thick (it reads the shape
        margins, which are 0 here). With @cloth_particles, the cloth is a collider too.
        """
        import newton
        import warp as wp
        from newton.solvers import SolverImplicitMPM

        margin = wp.to_torch(model.shape_margin)
        original = margin.clone()
        margin.clamp_(min=self._FLUID_COLLIDER_THICKNESS)
        try:
            solver = SolverImplicitMPM(model=model, config=config)
            if cloth_particles is not None:
                # The default colliders: static shapes (body -1) and each body's shapes that collide with particles
                shape_flags = model.shape_flags.numpy()
                shape_body = model.shape_body.numpy()
                collides = (shape_flags & int(newton.ShapeFlags.COLLIDE_PARTICLES)) != 0
                body_ids = sorted({int(body) for body in shape_body[collides]})
                cloth_mesh = self._make_fluid_cloth_collider(cloth_particles)
                # MPM simulates the cloth particles as fluid unless they belong to a deformable collider: give them a
                # placeholder one, a far-away triangle (with velocities, or it crashes)
                unused_mesh = wp.Mesh(
                    points=wp.full(len(cloth_particles), wp.vec3(1.0e6), dtype=wp.vec3, device=model.device),
                    indices=wp.array([0, 1, 2], dtype=wp.int32, device=model.device),
                    velocities=wp.zeros(len(cloth_particles), dtype=wp.vec3, device=model.device),
                )
                n_bodies = len(body_ids)
                solver.setup_collider(
                    collider_meshes=[None] * n_bodies + [cloth_mesh, unused_mesh],
                    collider_body_ids=body_ids + [None, None],
                    collider_margins=[None] * n_bodies + [self._FLUID_COLLIDER_THICKNESS, 0.0],
                    collider_particle_ids=[None] * (n_bodies + 1) + [cloth_particles],
                    # Bodies keep their masses so the fluid's push accounts for how they give way
                )
                # The constructor's grid spans the cloth particles too, so reallocate it on the next step
                _reset_mpm_grid(solver, model.particle_q)
            solver._mpm_model.collider.material_projection_threshold.fill_(self._FLUID_PROJECTION_THRESHOLD)
            return solver
        finally:
            margin.copy_(original)

    # Fluid substeps per physics step with cloth in the scene; with one, particles got through a gripped beaker
    _FLUID_SUBSTEPS = 2

    # Half thickness (m) of the fluid's shell collider around the cloth
    _FLUID_CLOTH_SHELL_HALF_THICKNESS = 0.001

    def _make_fluid_cloth_collider(self, cloth_particles):
        """
        Closed thin shell around the cloth for the fluid to collide against: MPM tells a collider's inside from its face
        normals, so the open cloth mesh let water through from one side.
        """
        import warp as wp

        device = self._model.device.alias
        cloth_ids = th.tensor(cloth_particles, dtype=th.long, device=device)
        tris = th.searchsorted(cloth_ids, th.as_tensor(self._model.tri_indices.numpy(), dtype=th.long, device=device))
        n = len(cloth_ids)
        # Edges of a single triangle bound the cloth, each in its triangle's winding
        edges = th.cat([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        _, edge_ids, counts = th.unique(th.sort(edges, dim=1).values, dim=0, return_inverse=True, return_counts=True)
        a, b = edges[counts[edge_ids] == 1].T
        # Front layer at [0, n), back layer (reversed winding) at [n, 2n), and two triangles per boundary edge
        indices = th.cat(
            [tris, tris[:, [0, 2, 1]] + n, th.stack([b, a, a + n], dim=1), th.stack([b, a + n, b + n], dim=1)]
        )
        points = wp.zeros(2 * n, dtype=wp.vec3, device=self._model.device)
        velocities = wp.zeros(2 * n, dtype=wp.vec3, device=self._model.device)
        self._fluid_cloth_collider = [None, cloth_ids, tris, None]
        # Built around the cloth's pose: a BVH built on placeholder points stays slow
        self._sync_fluid_cloth_collider(points, velocities)
        mesh = wp.Mesh(
            points=points, indices=wp.from_torch(indices.flatten().to(th.int32).contiguous()), velocities=velocities
        )
        self._fluid_cloth_collider[0] = mesh
        return mesh

    def _sync_fluid_cloth_collider(self, points=None, velocities=None):
        """Moves the fluid's cloth collider to the cloth's pose, or writes @points and @velocities if given."""
        import warp as wp

        mesh, cloth_ids, tris, prev_q = self._fluid_cloth_collider
        q = _wp_to_torch(self._state_0.particle_q)[cloth_ids, :3]
        # Velocity over the whole step: the particle velocities are only the last substep's
        qd = th.zeros_like(q) if prev_q is None else (q - prev_q) / self.get_physics_dt()
        self._fluid_cloth_collider[3] = q
        # Area-weighted vertex normals
        face_normals = th.linalg.cross(q[tris[:, 1]] - q[tris[:, 0]], q[tris[:, 2]] - q[tris[:, 0]])
        normals = th.zeros_like(q).index_add_(0, tris.flatten(), face_normals.repeat_interleave(3, dim=0))
        offset = self._FLUID_CLOTH_SHELL_HALF_THICKNESS * th.nn.functional.normalize(normals, dim=1)
        wp.to_torch(mesh.points if points is None else points).copy_(th.cat([q + offset, q - offset]))
        wp.to_torch(mesh.velocities if velocities is None else velocities).copy_(th.cat([qd, qd]))
        if points is None:
            mesh.refit()

    def _step_fluid(self, dt):
        """
        Steps the fluid's SolverCoupledProxy by @dt, replaying a CUDA graph while the MPM grid and particle flags stay
        the same (uncaptured, it rebuilds its function spaces on the host).
        """
        import warp as wp

        mpm = self._fluid_solver
        key = (id(self._state_0), dt, id(mpm._scratchpad), id(mpm._mpm_model.particle_flags))
        if self._fluid_graph is not None and key == self._fluid_graph_key:
            wp.capture_launch(self._fluid_graph)
            return
        self._fluid_graph = None
        use_graph = gm.USE_NEWTON_STEP_GRAPH and not self._fluid_graph_disabled and not self._model.device.is_cpu
        if use_graph and key == self._fluid_graph_pending_key:
            try:
                with wp.ScopedCapture() as capture:
                    self._fluid_coupled.step(self._state_0, self._state_0, self._control, None, dt)
                self._fluid_graph, self._fluid_graph_key = capture.graph, key
                wp.capture_launch(self._fluid_graph)
                return
            except Exception as e:
                # Not fatal: stay on the uncaptured path, just slower
                self._fluid_graph_disabled = True
                log.warning(f"Newton fluid step graph capture failed ({e}); falling back to uncaptured steps.")
        self._fluid_coupled.step(self._state_0, self._state_0, self._control, None, dt)
        self._fluid_graph_pending_key = (id(self._state_0), dt, id(mpm._scratchpad), id(mpm._mpm_model.particle_flags))

    def _make_coupled_fluid_solver(self, cloth_particles):
        """
        SolverCoupledProxy stepping the fluid against the rigid bodies, as in the fluid-only path. The bodies step in
        the cloth path, so its "rigid" entry only replays where they ended up (_fluid_rigid_end).
        """
        import newton
        import warp as wp
        from newton.solvers.experimental.coupled import CouplingInterface, SolverCoupledProxy

        backend = self

        class _ReplayRigidSolver(newton.solvers.SolverBase, CouplingInterface):
            """Steps the rigid bodies to where the cloth path left them (_fluid_rigid_end)."""

            def __init__(self, model):
                super().__init__(model)
                self.body_local_to_global = None

            def step(self, state_in, state_out, control, contacts, dt):
                # A warp kernel on fixed buffers, so a CUDA graph can replay it
                body_q, body_qd = backend._fluid_rigid_end
                ids = self.body_local_to_global
                wp.launch(
                    _gather_body_states_kernel(),
                    dim=ids.shape[0],
                    inputs=[ids, body_q, body_qd],
                    outputs=[state_out.body_q, state_out.body_qd],
                    device=self.model.device,
                )

        bodies = list(range(self._model.body_count))
        body_flags = self._model.body_flags.numpy()
        kinematic = int(newton.BodyFlags.KINEMATIC)
        kinematic_bodies = [i for i in bodies if body_flags[i] & kinematic]
        dynamic_bodies = [i for i in bodies if not body_flags[i] & kinematic]
        no_proxy_collisions = lambda _model: None
        mpm_config = self._make_mpm_config()
        solver = SolverCoupledProxy(
            model=self._model,
            entries=[
                SolverCoupledProxy.Entry(
                    name="mpm",
                    solver=lambda v: self._make_mpm_solver(v, mpm_config, cloth_particles=cloth_particles),
                    particles=list(range(self._model.particle_count)),
                    in_place=True,
                ),
                SolverCoupledProxy.Entry(name="rigid", solver=_ReplayRigidSolver, bodies=bodies),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="rigid",
                        destination="mpm",
                        bodies=group,
                        mass_scale=1.0,
                        mode=mode,
                        collision_pipeline=no_proxy_collisions,
                    )
                    for group, mode in ((dynamic_bodies, "lagged"), (kinematic_bodies, "staggered"))
                    if group
                ],
                iterations=1,
            ),
        )
        solver.solver("rigid").body_local_to_global = wp.array(
            solver._entries["rigid"].body_local_to_global.numpy(), dtype=wp.int32, device=self._model.device
        )
        self._fluid_rigid_end = (
            wp.zeros(self._model.body_count, dtype=wp.transform, device=self._model.device),
            wp.zeros(self._model.body_count, dtype=wp.spatial_vector, device=self._model.device),
        )
        self._fluid_graph = self._fluid_graph_key = self._fluid_graph_pending_key = None
        return solver

    def _coupled_fluid_body_wrenches(self):
        """(body_count, 6) lagged push the fluid's SolverCoupledProxy harvested for each body."""
        import warp as wp

        rigid = self._fluid_coupled._entries["rigid"]
        local_to_global = wp.to_torch(rigid.body_local_to_global).long()
        wrench = th.zeros((self._model.body_count, 6), dtype=th.float32, device=local_to_global.device)
        for proxy in self._fluid_coupled._proxy_mappings:
            if proxy.src_name != "rigid":
                continue
            proxy_ids = wp.to_torch(proxy.source_local_to_proxy_global).long()
            hit = proxy_ids >= 0
            wrench[local_to_global[hit]] += wp.to_torch(proxy.coupling_forces)[proxy_ids[hit]]
        return wrench

    def _set_coupled_fluid_body_wrenches(self, wrench):
        """Sets the lagged push the fluid's SolverCoupledProxy rewinds to @wrench (body_count, 6)."""
        import warp as wp

        rigid = self._fluid_coupled._entries["rigid"]
        local_to_global = wp.to_torch(rigid.body_local_to_global).long()
        for proxy in self._fluid_coupled._proxy_mappings:
            # Lagged proxies only: staggered ones (kinematic bodies) get no push
            if proxy.src_name != "rigid" or int(proxy.mode) != 0:
                continue
            proxy_ids = wp.to_torch(proxy.source_local_to_proxy_global).long()
            hit = proxy_ids >= 0
            wp.to_torch(proxy.coupling_forces)[proxy_ids[hit]] = wrench[local_to_global[hit]].to(
                wp.to_torch(proxy.coupling_forces).dtype
            )

    def _step_body_velocities(self, body_q_begin):
        """(body_count, 6) velocities carrying the bodies from @body_q_begin to their state_0 poses over the step."""
        dt = self.get_physics_dt()
        body_q = _wp_to_torch(self._state_0.body_q)
        com = _wp_to_torch(self._model.body_com)
        quat_begin, quat_end = body_q_begin[:, 3:7], body_q[:, 3:7]
        lin = (body_q[:, :3] + _quat_rotate_batch(quat_end, com)) - (
            body_q_begin[:, :3] + _quat_rotate_batch(quat_begin, com)
        )
        rel = T.quat_multiply(quat_end.T, th.cat([-quat_begin[:, :3], quat_begin[:, 3:]], dim=1).T).T
        # The shorter way around
        rel = th.where(rel[:, 3:] < 0, -rel, rel)
        return th.cat([lin, T.quat2axisangle(rel)], dim=1) / dt

    def _clamp_cloth_proxy_forces(self):
        """
        Caps the cloth's lagged push on each rigid body at _CLOTH_PROXY_MAX_ACCEL x its mass (torque with a 10 cm
        lever): on light fingertip links it flung them off.
        """
        import warp as wp

        solver = self._solver
        if not hasattr(solver, "_proxy_mappings"):
            return
        for proxy in solver._proxy_mappings:
            if proxy.src_name != "mjc" or proxy.coupling_forces is None or proxy.src_ids is None:
                continue
            n = proxy.proxy_ids_global.shape[0]
            if n == 0:
                continue
            wp.launch(
                _clamp_proxy_forces_kernel(),
                dim=n,
                inputs=[
                    proxy.proxy_ids_global,
                    proxy.src_ids,
                    self._model.body_mass,
                    self._CLOTH_PROXY_MAX_ACCEL,
                    0.1,
                ],
                outputs=[proxy.coupling_forces],
                device=self._model.device,
            )

    def _make_particle_collision_pipeline(self, particles=None):
        """CollisionPipeline for the cloth path, with its particle-shape contacts limited to @particles if given."""
        import newton
        import warp as wp

        if particles is None:
            return newton.CollisionPipeline(self._model)
        pipeline = newton.CollisionPipeline(self._model, soft_contact_max=len(particles) * self._model.shape_count)
        pairs = pipeline.soft_rigid_contact_pairs.numpy()
        pairs = pairs[th.isin(th.from_numpy(pairs[:, 0]), th.tensor(particles)).numpy()]
        pipeline.soft_rigid_contact_pairs = wp.array(pairs, dtype=wp.vec2i, device=self._model.device)
        pipeline._soft_contact_pair_count = len(pairs)
        return pipeline

    def _make_mpm_config(self):
        """SolverImplicitMPM.Config, matches newton's own coupled-MPM example's tuning."""
        from newton.solvers import SolverImplicitMPM

        config = SolverImplicitMPM.Config()
        config.voxel_size = self._FLUID_VOXEL_SIZE
        config.grid_type = "fixed"
        config.grid_padding = 50
        config.max_active_cell_count = 1 << 15
        config.strain_basis = "P0"
        config.max_iterations = 50
        config.critical_fraction = 0.0
        config.collider_basis = "pic"
        return config

    def _make_vbd_solver(self, model):
        """SolverVBD for the cloth, with room for 4 contacts per particle (the default 256 per body overflowed)."""
        import newton

        return newton.solvers.SolverVBD(
            model=model,
            iterations=self._CLOTH_VBD_ITERATIONS,
            friction_epsilon=self._CLOTH_FRICTION_EPSILON,
            rigid_body_particle_contact_buffer_size=max(256, 4 * model.particle_count),
        )

    def _add_cloth_object(self, builder, obj, path_cloth_particle_map):
        """Imports @obj's cloth mesh into @builder and records its particle range by its mesh prim path."""
        import warp as wp

        mesh_prim = self.sim.stage.GetPrimAtPath(obj.root_link.prim_path)
        points = mesh_prim.GetAttribute("points").Get()
        face_vertex_counts = mesh_prim.GetAttribute("faceVertexCounts").Get()
        face_vertex_indices = mesh_prim.GetAttribute("faceVertexIndices").Get()

        # Fan-triangulate arbitrary polygon faces into a flat triangle index list.
        indices = []
        offset = 0
        for count in face_vertex_counts:
            face = face_vertex_indices[offset : offset + count]
            for i in range(1, count - 1):
                indices.extend([face[0], face[i], face[i + 1]])
            offset += count

        matrix = lazy.pxr.UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(lazy.pxr.Usd.TimeCode.Default())
        transform = lazy.pxr.Gf.Transform(matrix)
        pos = transform.GetTranslation()
        rot = transform.GetRotation().GetQuat()
        # add_cloth_mesh() only accepts a single uniform scale -- bake any (possibly non-uniform)
        # object scale directly into the vertices instead, and pass scale=1.0 below.
        scale = transform.GetScale()
        vertices = [(p[0] * scale[0], p[1] * scale[1], p[2] * scale[2]) for p in points]
        particle_radius = self._cloth_particle_radius(vertices, indices)

        # Use the mass authored on the mesh, as PhysX does
        density = self._CLOTH_DEFAULT_DENSITY
        mass = obj.root_link.mass
        tris = th.tensor(vertices, dtype=th.float64)[th.tensor(indices, dtype=th.int64).reshape(-1, 3)]
        area = (
            0.5 * th.linalg.norm(th.linalg.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), dim=1).sum().item()
        )
        if mass is not None and mass > 0 and area > 0:
            density = mass / area
        k = density / self._CLOTH_DEFAULT_DENSITY

        particle_start = builder.particle_count
        builder.add_cloth_mesh(
            pos=wp.vec3(pos[0], pos[1], pos[2]),
            rot=wp.quat(rot.GetImaginary()[0], rot.GetImaginary()[1], rot.GetImaginary()[2], rot.GetReal()),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=vertices,
            indices=indices,
            density=density,
            tri_ke=self._CLOTH_DEFAULT_TRI_KE,
            tri_ka=self._CLOTH_DEFAULT_TRI_KA,
            tri_kd=self._CLOTH_DEFAULT_TRI_KD,
            edge_ke=self._CLOTH_DEFAULT_EDGE_KE * k,
            edge_kd=self._CLOTH_DEFAULT_EDGE_KD * k,
            particle_radius=particle_radius,
        )
        particle_end = builder.particle_count
        masses = th.tensor(builder.particle_mass[particle_start:particle_end], dtype=th.float64)
        if len(masses) > 0:
            min_mass = self._CLOTH_MIN_PARTICLE_MASS_RATIO * masses.median().item()
            builder.particle_mass[particle_start:particle_end] = masses.clamp(min=min_mass).tolist()
            # Particle-particle contacts violently push apart overlapping pairs, so none may start overlapping
            from scipy.spatial import cKDTree

            q = [tuple(p) for p in builder.particle_q[particle_start:particle_end]]
            if len(q) > 1:
                nearest = th.tensor(cKDTree(q).query(q, k=2)[0][:, 1], dtype=th.float64)
                radii = th.tensor(builder.particle_radius[particle_start:particle_end], dtype=th.float64)
                builder.particle_radius[particle_start:particle_end] = th.minimum(radii, 0.5 * nearest).tolist()
        path_cloth_particle_map[obj.root_link.prim_path] = (particle_start, particle_end)
        self._cloth_stiffness_scale[obj.root_link.prim_path] = k

    def _cloth_particle_radius(self, vertices, indices):
        """Particle radius for one cloth mesh, from its median edge length."""
        tris = th.tensor(indices, dtype=th.int64).reshape(-1, 3)
        verts = th.tensor(vertices, dtype=th.float64)
        edges = th.cat([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        lengths = th.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], dim=1)
        lengths = lengths[lengths > 0]
        if len(lengths) == 0:
            return self._CLOTH_DEFAULT_PARTICLE_RADIUS
        return min(
            self._CLOTH_DEFAULT_PARTICLE_RADIUS, self._CLOTH_PARTICLE_RADIUS_EDGE_RATIO * lengths.median().item()
        )

    def _capture_state(self):
        if self._model is None:
            return None
        captured = {"articulations": {}, "rigid_bodies": {}, "cloth": {}, "macro_particles": {}}
        # Macro particles have no per-prim handles; snapshot their bodies directly by path
        if self._known_macro_particle_paths and self._state_0 is not None and self._state_0.body_q is not None:
            body_q = _wp_to_torch(self._state_0.body_q)
            body_qd = _wp_to_torch(self._state_0.body_qd)
            for path in self._known_macro_particle_paths:
                idx = self._path_body_map.get(path)
                if idx is not None:
                    captured["macro_particles"][path] = (body_q[idx].clone(), body_qd[idx].clone())
        for path in self._path_cloth_particle_map:
            captured["cloth"][path] = {
                "particle_q": self.get_cloth_particle_positions(path).clone(),
                "particle_qd": self.get_cloth_particle_velocities(path).clone(),
            }
        for path, handle in self._articulation_handles.items():
            if not handle.is_physics_handle_valid():
                continue
            root_body_idx = self._path_body_map.get(handle._root_link_prim_path)
            world_pos, world_quat = (None, None)
            if root_body_idx is not None:
                body_q = _wp_to_torch(self._state_0.body_q)
                world_pos = body_q[root_body_idx, :3].clone()
                world_quat = T.convert_quat(body_q[root_body_idx, 3:7], to="wxyz").clone()
            gains_ke, gains_kd = (None, None)
            if handle.num_dof > 0:
                gains_ke, gains_kd = handle.get_gains()
                gains_ke, gains_kd = gains_ke.clone(), gains_kd.clone()
            captured["articulations"][path] = {
                "joint_q": handle.get_joint_positions().clone() if handle.num_dof > 0 else None,
                "joint_qd": handle.get_joint_velocities().clone() if handle.num_dof > 0 else None,
                "gains_ke": gains_ke,
                "gains_kd": gains_kd,
                "world_pos": world_pos,
                "world_quat": world_quat,
            }
        for path, handle in self._rigid_body_handles.items():
            # Bodies removed since the last handle refresh, e.g. another scene's objects during og.clear()
            if not handle.is_physics_handle_valid() or not self.sim.stage.GetPrimAtPath(handle.prim_path).IsValid():
                continue
            pos, quat = handle.get_world_poses()
            captured["rigid_bodies"][path] = {
                "world_pos": pos.clone(),
                "world_quat": quat.clone(),
                "lin_vel": handle.get_linear_velocities().clone(),
                "ang_vel": handle.get_angular_velocities().clone(),
            }
        return captured

    def _restore_state(self, captured):
        if captured is None:
            return
        for path, data in captured["cloth"].items():
            if path not in self._path_cloth_particle_map:
                continue
            self.set_cloth_particle_positions(path, data["particle_q"])
            self.set_cloth_particle_velocities(path, data["particle_qd"])
        for path, data in captured["articulations"].items():
            handle = self._articulation_handles.get(path)
            if handle is None or not handle.is_physics_handle_valid():
                continue
            if data["joint_q"] is not None:
                handle.set_joint_positions(data["joint_q"])
                handle.set_joint_velocities(data["joint_qd"])
            if data.get("gains_ke") is not None and handle.num_dof == data["gains_ke"].shape[-1]:
                handle.set_gains(kps=data["gains_ke"], kds=data["gains_kd"])
            if data["world_pos"] is not None and self._path_body_map.get(handle._root_link_prim_path) is not None:
                handle.set_world_poses(data["world_pos"], data["world_quat"])
        particle_paths = [p for p in captured.get("macro_particles", {}) if p in self._path_body_map]
        if particle_paths:
            view = _NewtonRigidBodyBatchView(self, [self._path_body_map[p] for p in particle_paths], particle_paths)
            view.set_transforms(th.stack([captured["macro_particles"][p][0] for p in particle_paths]))
            view.set_velocities(th.stack([captured["macro_particles"][p][1] for p in particle_paths]))
        for path, data in captured["rigid_bodies"].items():
            handle = self._rigid_body_handles.get(path)
            if handle is None or not handle.is_physics_handle_valid():
                continue
            handle.set_world_poses(data["world_pos"], data["world_quat"])
            handle.set_linear_velocities(data["lin_vel"])
            handle.set_angular_velocities(data["ang_vel"])

    def _cloth_world_transform(self, prim):
        matrix = lazy.pxr.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(lazy.pxr.Usd.TimeCode.Default())
        linear = th.tensor([[matrix[i][j] for j in range(3)] for i in range(3)], dtype=th.float32)
        translation = th.tensor([matrix[3][j] for j in range(3)], dtype=th.float32)
        return linear, translation

    def _cloth_particles_live(self, prim_path):
        """Whether the cloth at @prim_path is simulated from its particles in the model rather than its USD points."""
        return prim_path in self._path_cloth_particle_map and not self.is_stopped()

    def get_cloth_local_points(self, prim_path):
        if not self._cloth_particles_live(prim_path):
            return super().get_cloth_local_points(prim_path)
        # The USD points aren't updated while simulating, so map the particles back into the mesh's local frame
        positions = self.get_cloth_particle_positions(prim_path)
        linear, translation = self._cloth_world_transform(self.sim.stage.GetPrimAtPath(prim_path))
        return (positions - translation.to(positions.device)) @ th.linalg.inv(linear).to(positions.device)

    def sync_cloth_particles_from_usd(self, prim_path):
        if not self._cloth_particles_live(prim_path):
            return
        prim = self.sim.stage.GetPrimAtPath(prim_path)
        local = vtarray_to_torch(prim.GetAttribute("points").Get(), dtype=th.float32)
        linear, translation = self._cloth_world_transform(prim)
        self.set_cloth_particle_positions(prim_path, local @ linear + translation)
        self.set_cloth_particle_velocities(prim_path, th.zeros_like(local))

    def set_cloth_pose(self, prim_path, set_pose):
        if not self._cloth_particles_live(prim_path):
            set_pose()
            return
        # Move the particles along with the mesh, as on PhysX (where they are its local-frame points)
        local = self.get_cloth_local_points(prim_path)
        set_pose()
        linear, translation = self._cloth_world_transform(self.sim.stage.GetPrimAtPath(prim_path))
        self.set_cloth_particle_positions(prim_path, local @ linear.to(local.device) + translation.to(local.device))

    def get_cloth_particle_positions(self, prim_path, idxs=None):
        if prim_path in self._path_cloth_particle_map:
            start, end = self._path_cloth_particle_map[prim_path]
            # A copy, as on PhysX
            particle_q = _wp_to_torch(self._state_0.particle_q)[start:end, :3]
            return particle_q[th.as_tensor(idxs, device=particle_q.device)] if idxs is not None else particle_q.clone()
        prim = self.sim.stage.GetPrimAtPath(prim_path)
        p_local = vtarray_to_torch(prim.GetAttribute("points").Get())
        p_local = p_local[idxs] if idxs is not None else p_local
        linear, translation = self._cloth_world_transform(prim)
        return p_local @ linear + translation

    def set_cloth_particle_positions(self, prim_path, positions, idxs=None):
        if prim_path in self._path_cloth_particle_map:
            start, end = self._path_cloth_particle_map[prim_path]
            particle_q = _wp_to_torch(self._state_0.particle_q)
            idx = (
                th.arange(start, end, device=particle_q.device)[th.as_tensor(idxs, device=particle_q.device)]
                if idxs is not None
                else th.arange(start, end, device=particle_q.device)
            )
            positions = th.as_tensor(positions, dtype=particle_q.dtype, device=particle_q.device).reshape(-1, 3)
            particle_q[idx, :3] = positions
            # Only velocities set since the last step come back after the hold: carried over, the ones VBD built up
            # pulling repeatedly placed particles back grew until they blew up
            velocities = th.zeros_like(positions)
            if prim_path in self._cloth_velocities_set:
                velocities = _wp_to_torch(self._state_0.particle_qd)[idx, :3].clone()
            if self._fluid_cloth_collider is not None:
                # A jump, not motion the fluid's cloth collider should take as velocity
                self._fluid_cloth_collider[3] = None
            # Hold them there at rest through the next step, or repeatedly placed particles blow up. Their velocities
            # come back after it
            if self._held_cloth_particles is not None:
                held_idx, held_pos, held_vel = self._held_cloth_particles
                keep = ~th.isin(held_idx, idx)
                idx = th.cat([held_idx[keep], idx])
                positions, velocities = th.cat([held_pos[keep], positions]), th.cat([held_vel[keep], velocities])
            self._held_cloth_particles = (idx, positions, velocities)
            # Through every physics step of the next og.sim.step(): freed for the rest, they sag and get yanked back
            self._held_cloth_steps_left = round(self.sim.get_sim_step_dt() / self.get_physics_dt())
            self._hold_cloth_particles()
            return
        prim = self.sim.stage.GetPrimAtPath(prim_path)
        linear, translation = self._cloth_world_transform(prim)
        p_local = (th.as_tensor(positions, dtype=th.float32, device=translation.device) - translation) @ th.linalg.inv(
            linear
        )
        if idxs is not None:
            p_local_full = vtarray_to_torch(prim.GetAttribute("points").Get())
            p_local_full[idxs] = p_local
            p_local = p_local_full
        prim.GetAttribute("points").Set(lazy.pxr.Vt.Vec3fArray(p_local.tolist()))

    def _vbd_solver(self):
        """The SolverVBD stepping the cloth: self._solver, or its entry in a coupled solver."""
        import newton

        return self._solver if isinstance(self._solver, newton.solvers.SolverVBD) else self._solver.solver("vbd")

    def _freeze_held_cloth_particles(self):
        """
        Clears ACTIVE on the held cloth particles in the model VBD reads (a coupled solver's view has its own flags), so
        VBD keeps them in place instead of the cloth dragging them between substeps. Returns their previous flags.
        """
        if self._held_cloth_particles is None:
            return None
        import newton

        flags = _wp_to_torch(self._vbd_solver().model.particle_flags)
        idx = self._held_cloth_particles[0]
        held_flags = flags[idx].clone()
        flags[idx] = held_flags & ~int(newton.ParticleFlags.ACTIVE)
        return held_flags

    def _hold_cloth_particles(self, release=False):
        """
        Puts the cloth particles placed by set_cloth_particle_positions() back where they were placed, at rest, or with
        @release, with the velocities they had when placed.
        """
        idx, positions, velocities = self._held_cloth_particles
        _wp_to_torch(self._state_0.particle_q)[idx, :3] = positions
        _wp_to_torch(self._state_0.particle_qd)[idx, :3] = velocities if release else 0.0

    def get_cloth_particle_velocities(self, prim_path):
        if prim_path in self._path_cloth_particle_map:
            start, end = self._path_cloth_particle_map[prim_path]
            return _wp_to_torch(self._state_0.particle_qd)[start:end, :3].clone()
        return th.zeros(len(self.sim.stage.GetPrimAtPath(prim_path).GetAttribute("points").Get()), 3)

    def set_cloth_particle_velocities(self, prim_path, velocities):
        if prim_path in self._path_cloth_particle_map:
            start, end = self._path_cloth_particle_map[prim_path]
            particle_qd = _wp_to_torch(self._state_0.particle_qd)
            particle_qd[start:end, :3] = th.as_tensor(
                velocities, dtype=particle_qd.dtype, device=particle_qd.device
            ).reshape(-1, 3)
            self._cloth_velocities_set.add(prim_path)
            if self._held_cloth_particles is not None:
                # Held particles get these back after the step
                held_idx, held_pos, held_vel = self._held_cloth_particles
                mine = (held_idx >= start) & (held_idx < end)
                held_vel[mine] = particle_qd[held_idx[mine], :3]

    def get_cloth_stiffness(self, prim_path):
        k = self._cloth_stiffness_scale.get(prim_path, 1.0)
        return {
            "bend": self._CLOTH_DEFAULT_EDGE_KE * k,
            "damping": self._CLOTH_DEFAULT_TRI_KD,
            "shear": None,
            "stretch": self._CLOTH_DEFAULT_TRI_KE,
        }

    def set_cloth_stiffness(self, prim_path, bend=None, damping=None, shear=None, stretch=None):
        pass

    # ---- Fluid/granular particle-system state I/O ----

    def _sync_fluid_system_from_model(self, instancer_path):
        """Write the live model's current state for `instancer_path` back into self._fluid_systems, if built."""
        if instancer_path not in self._path_fluid_particle_map:
            return
        start, end = self._path_fluid_particle_map[instancer_path]
        if end == start:
            self._fluid_systems[instancer_path] = {
                "pos": th.zeros((0, 3), dtype=th.float32, device=self.sim.device),
                "vel": th.zeros((0, 3), dtype=th.float32, device=self.sim.device),
            }
            return
        self._fluid_systems[instancer_path] = {
            "pos": _wp_to_torch(self._state_0.particle_q)[start:end, :3].clone(),
            "vel": _wp_to_torch(self._state_0.particle_qd)[start:end, :3].clone(),
        }

    def create_particle_instancer(
        self, system, name, idn, particle_group, positions, velocities, orientations, scales, prototype_indices
    ):
        instancer = NewtonParticleInstancer(
            backend=self,
            system=system,
            instancer_path=f"{system.prim_path}/{name}",
            idn=idn,
            particle_group=particle_group,
        )
        assert instancer.instancer_path not in self._fluid_systems, f"{instancer.instancer_path} already exists!"
        self._fluid_systems[instancer.instancer_path] = {
            "pos": th.zeros((0, 3), device=self.sim.device),
            "vel": th.zeros((0, 3), device=self.sim.device),
        }
        self._fluid_instancers[instancer.instancer_path] = instancer
        if len(positions) > 0:
            instancer.add_particles(
                positions=positions,
                velocities=velocities,
                orientations=orientations,
                scales=scales,
                prototype_indices=prototype_indices,
            )
        return instancer

    def get_fluid_system(self, instancer_path):
        """The particle system owning @instancer_path, a get_fluid_surface_meshes() key."""
        return self._fluid_instancers[instancer_path].system

    def _remove_fluid_system(self, instancer_path):
        n_particles = len(self._get_fluid_positions(instancer_path))
        self._fluid_surface_revision += 1
        self._fluid_instancers.pop(instancer_path)
        self._fluid_systems.pop(instancer_path)
        self._path_fluid_particle_map.pop(instancer_path, None)
        if n_particles > 0:
            self._fluid_particles_dirty = True

    def _project_fluid_outside_colliders(self, dt):
        """
        Pushes fluid particles that sank more than _FLUID_PROJECTION_THRESHOLD into a collider back out, as newton's
        MPM examples do every step: the MPM step only stops particles moving into colliders, so ones seeping through
        a pot's base kept going.
        """
        from types import SimpleNamespace

        from newton.solvers import SolverImplicitMPM

        if isinstance(self._solver, SolverImplicitMPM):
            self._solver.project_outside(self._state_0, self._state_0, dt)
            return
        import newton
        import warp as wp

        # Kinematic bodies still sit where the step began (nothing integrates them) while MPM carried the water on with
        # them: project against where their velocity took them, or water a moving wall carries is pushed out through it
        body_q = wp.clone(self._state_0.body_q)
        kinematic = (_wp_to_torch(self._model.body_flags) & int(newton.BodyFlags.KINEMATIC)) != 0
        if kinematic.any():
            pose, vel = _wp_to_torch(body_q)[kinematic], _wp_to_torch(self._state_0.body_qd)[kinematic]
            com = _wp_to_torch(self._model.body_com)[kinematic]
            quat = T.quat_multiply(T.axisangle2quat(vel[:, 3:] * dt).T, pose[:, 3:7].T).T
            pos = pose[:, :3] + _quat_rotate_batch(pose[:, 3:7], com) + vel[:, :3] * dt - _quat_rotate_batch(quat, com)
            _wp_to_torch(body_q)[kinematic] = th.cat([pos, quat], dim=1)
        # SolverCoupledProxy: its "mpm" entry holds every particle and body in order, but in its own arrays, whose
        # body velocities are the proxies' (projecting against those squeezed deep water until it blew up)
        state = SimpleNamespace(
            particle_q=self._state_0.particle_q,
            particle_qd=self._state_0.particle_qd,
            particle_count=self._state_0.particle_count,
            mpm=self._solver.entry_state("mpm", "output").mpm,
            body_q=body_q,
            body_qd=self._state_0.body_qd,
        )
        self._solver.solver("mpm").project_outside(state, state, dt)

    def _project_cloth_path_fluid(self, dt):
        """
        Pushes fluid that sank into a collider back out, like _project_fluid_outside_colliders(), when there's cloth in
        the scene. Uses the body poses at the end of the cloth step (_fluid_rigid_end) and leaves the cloth particles
        where they are.
        """
        from types import SimpleNamespace

        state = self._state_0
        if self._fluid_coupled is not None:
            body_q, body_qd = self._fluid_rigid_end
            state = SimpleNamespace(
                particle_q=self._state_0.particle_q,
                particle_qd=self._state_0.particle_qd,
                particle_count=self._state_0.particle_count,
                mpm=self._fluid_coupled.entry_state("mpm", "output").mpm,
                body_q=body_q,
                body_qd=body_qd,
            )
        cloth_ids = self._fluid_cloth_collider[1]
        particle_q, particle_qd = _wp_to_torch(self._state_0.particle_q), _wp_to_torch(self._state_0.particle_qd)
        cloth_q, cloth_qd = particle_q[cloth_ids].clone(), particle_qd[cloth_ids].clone()
        self._fluid_solver.project_outside(state, state, dt)
        particle_q[cloth_ids], particle_qd[cloth_ids] = cloth_q, cloth_qd

    def _get_live_fluid_solver(self):
        """The live SolverImplicitMPM and the models and states holding its particles, or None if unavailable."""
        from newton.solvers import SolverImplicitMPM

        if self._rebuilding or self.is_stopped():
            return None
        if self._fluid_coupled is not None:
            # As the fluid-only path's: its "mpm" entry holds every particle in order
            return (
                self._fluid_solver,
                [self._model, self._fluid_solver.model],
                [self._state_0, self._state_1, self._fluid_coupled.entry_state("mpm", "input")],
            )
        if self._fluid_solver is not None:
            return self._fluid_solver, [self._model], [self._state_0, self._state_1]
        if not self._mpm_in_place or self._solver is None:
            return None
        if isinstance(self._solver, SolverImplicitMPM):
            return self._solver, [self._model], [self._state_0, self._state_1]
        # Otherwise SolverCoupledProxy, whose "mpm" entry holds all particles in order, so indices match the model's
        mpm = self._solver.solver("mpm")
        return mpm, [self._model, mpm.model], [self._state_0, self._state_1, self._solver.entry_state("mpm", "input")]

    def _fluid_mpm_state_arrays(self, states):
        """Torch views of the per-particle MPM state arrays of every distinct state in @states."""
        import warp as wp

        arrays = []
        for state in {id(state): state for state in states}.values():
            mpm_state = getattr(state, "mpm", None)
            for name in self._fluid_mpm_state_defaults:
                arr = getattr(mpm_state, name, None)
                if isinstance(arr, wp.array):
                    arrays.append((name, wp.to_torch(arr)))
        return arrays

    def _set_fluid_particles_active(self, models, start, end, active):
        """Sets or clears the ACTIVE flag of particles [@start, @end) in each of @models."""
        import newton
        import warp as wp

        active_flag = int(newton.ParticleFlags.ACTIVE)
        for model in models:
            flags = wp.to_torch(model.particle_flags)[start:end]
            flags.copy_(flags | active_flag if active else flags & ~active_flag)

    def _keep_fluid_grid_around_particles(self):
        """
        Reallocates the fixed MPM grid around the fluid particles once they near its edge. MPM ignores particles outside
        the grid, so they would stop colliding with anything and fall through the floor.
        """
        live = self._get_live_fluid_solver()
        spans = [(start, end) for start, end in self._path_fluid_particle_map.values() if end > start]
        if live is None or not spans:
            return
        mpm = live[0]
        positions = _wp_to_torch(self._state_0.particle_q)[:, :3]
        positions = th.cat([positions[start:end] for start, end in spans])
        lower, upper = positions.min(dim=0).values, positions.max(dim=0).values
        if not _mpm_grid_allocated(mpm) or self._fluid_grid_bounds is None:
            # The grid gets allocated around the particles' current bounds on the next step
            self._fluid_grid_bounds = (lower, upper)
            return
        grid_lower, grid_upper = self._fluid_grid_bounds
        reach = mpm.grid_padding * mpm.voxel_size - self._FLUID_GRID_EDGE_MARGIN
        if bool((lower < grid_lower - reach).any() or (upper > grid_upper + reach).any()):
            _reset_mpm_grid(mpm, self._state_0.particle_q)
            self._fluid_grid_bounds = (lower, upper)

    def _notify_fluid_particles_changed(self, mpm, grid_changed):
        """Lets @mpm pick up changed particle flags; with @grid_changed, also reallocates its grid."""
        import newton

        self._flush_model_notifications()
        mpm.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)
        if grid_changed:
            # A "fixed" grid is allocated once around the active particles, so new particles may fall outside it
            _reset_mpm_grid(mpm, self._state_0.particle_q)
            self._fluid_grid_bounds = None
        # The surfaces' particle masks follow the particle flags
        self._fluid_surface_cache.get("flags", {}).clear()
        self._fluid_surface_revision += 1

    def _add_fluid_particles(self, instancer_path, positions, velocities=None):
        positions = th.as_tensor(positions, dtype=th.float32, device=self.sim.device).reshape(-1, 3)
        velocities = (
            th.zeros_like(positions)
            if velocities is None
            else th.as_tensor(velocities, dtype=th.float32, device=self.sim.device).reshape(-1, 3)
        )
        live = self._get_live_fluid_solver()
        span = self._path_fluid_particle_map.get(instancer_path)
        if (
            live is not None
            and span is not None
            and span[1] + len(positions) <= self._fluid_particle_capacity[instancer_path]
        ):
            # Activate preallocated particle slots instead of rebuilding the model
            mpm, models, states = live
            start, end = span
            new_end = end + len(positions)
            _wp_to_torch(self._state_0.particle_q)[end:new_end, :3] = positions.to(self._model.device.alias)
            _wp_to_torch(self._state_0.particle_qd)[end:new_end, :3] = velocities.to(self._model.device.alias)
            for name, arr in self._fluid_mpm_state_arrays(states):
                arr[end:new_end] = self._fluid_mpm_state_defaults[name]
            self._set_fluid_particles_active(models, end, new_end, True)
            self._path_fluid_particle_map[instancer_path] = (start, new_end)
            self._notify_fluid_particles_changed(mpm, grid_changed=True)
            return

        self._sync_fluid_system_from_model(instancer_path)
        system = self._fluid_systems[instancer_path]
        system["pos"] = th.cat([system["pos"], positions])
        system["vel"] = th.cat([system["vel"], velocities])
        # Until the deferred rebuild, the getters/setters work on the staged copy in self._fluid_systems
        self._path_fluid_particle_map.pop(instancer_path, None)
        self._fluid_particles_dirty = True

    def _remove_fluid_particles(self, instancer_path, idxs):
        live = self._get_live_fluid_solver()
        span = self._path_fluid_particle_map.get(instancer_path)
        if live is not None and span is not None:
            # Shift the remaining particles forward and deactivate the freed slots instead of rebuilding the model
            mpm, models, states = live
            start, end = span
            keep = th.ones(end - start, dtype=th.bool, device=self._model.device.alias)
            keep[th.as_tensor(idxs, dtype=th.long, device=keep.device)] = False
            new_end = start + int(keep.sum().item())
            for arr in [_wp_to_torch(self._state_0.particle_q), _wp_to_torch(self._state_0.particle_qd)]:
                arr[start:new_end] = arr[start:end][keep].clone()
            for name, arr in self._fluid_mpm_state_arrays(states):
                arr[start:new_end] = arr[start:end][keep].clone()
                arr[new_end:end] = self._fluid_mpm_state_defaults[name]
            _wp_to_torch(self._state_0.particle_qd)[new_end:end] = 0.0
            self._set_fluid_particles_active(models, new_end, end, False)
            self._path_fluid_particle_map[instancer_path] = (start, new_end)
            self._notify_fluid_particles_changed(mpm, grid_changed=False)
            return

        self._sync_fluid_system_from_model(instancer_path)
        system = self._fluid_systems[instancer_path]
        keep = th.ones(len(system["pos"]), dtype=th.bool, device=system["pos"].device)
        keep[th.as_tensor(idxs, dtype=th.long, device=system["pos"].device)] = False
        system["pos"] = system["pos"][keep]
        system["vel"] = system["vel"][keep]
        self._path_fluid_particle_map.pop(instancer_path, None)
        self._fluid_particles_dirty = True

    def _get_fluid_positions(self, instancer_path):
        if instancer_path in self._path_fluid_particle_map:
            start, end = self._path_fluid_particle_map[instancer_path]
            if end == start:
                return th.zeros((0, 3), dtype=th.float32, device=self.sim.device)
            # A copy: MPM steps _state_0 in place, so a view would change under the caller
            return _wp_to_torch(self._state_0.particle_q)[start:end, :3].clone()
        return self._fluid_systems[instancer_path]["pos"].clone()

    def _set_fluid_positions(self, instancer_path, positions, idxs=None):
        positions = th.as_tensor(positions, dtype=th.float32, device=self.sim.device).reshape(-1, 3)
        if instancer_path in self._path_fluid_particle_map:
            start, end = self._path_fluid_particle_map[instancer_path]
            if end == start:
                return
            particle_q = _wp_to_torch(self._state_0.particle_q)
            idx = (
                th.arange(start, end, device=particle_q.device)[idxs]
                if idxs is not None
                else th.arange(start, end, device=particle_q.device)
            )
            particle_q[idx, :3] = positions
        else:
            system = self._fluid_systems[instancer_path]
            if idxs is not None:
                system["pos"][idxs] = positions.to(system["pos"].device)
            else:
                system["pos"] = positions
        self._fluid_surface_revision += 1

    def _get_fluid_velocities(self, instancer_path):
        if instancer_path in self._path_fluid_particle_map:
            start, end = self._path_fluid_particle_map[instancer_path]
            if end == start:
                return th.zeros((0, 3), dtype=th.float32, device=self.sim.device)
            return _wp_to_torch(self._state_0.particle_qd)[start:end, :3].clone()
        return self._fluid_systems[instancer_path]["vel"].clone()

    def _set_fluid_velocities(self, instancer_path, velocities, idxs=None):
        velocities = th.as_tensor(velocities, dtype=th.float32, device=self.sim.device).reshape(-1, 3)
        if instancer_path in self._path_fluid_particle_map:
            start, end = self._path_fluid_particle_map[instancer_path]
            if end == start:
                return
            particle_qd = _wp_to_torch(self._state_0.particle_qd)
            idx = (
                th.arange(start, end, device=particle_qd.device)[idxs]
                if idxs is not None
                else th.arange(start, end, device=particle_qd.device)
            )
            particle_qd[idx, :3] = velocities
        else:
            system = self._fluid_systems[instancer_path]
            if idxs is not None:
                system["vel"][idxs] = velocities.to(system["vel"].device)
            else:
                system["vel"] = velocities

    # Surface reconstruction settings from newton's example_mpm_water_dam_break.py, with the voxel and kernel sized
    # to _FLUID_VOXEL_SIZE and the ~2.4 cm fluid particle spacing
    _FLUID_SURFACE_VOXEL_SIZE = 0.3 * _FLUID_VOXEL_SIZE
    # How far (m) the surface extends into colliders; past the collider thickness it shows through thin walls
    _FLUID_SURFACE_COLLIDER_DEPTH = 0.5 * _FLUID_COLLIDER_THICKNESS
    _FLUID_SURFACE_KWARGS = dict(
        # Any wider and it reaches through thin container walls
        kernel_radius=max(2.5 * _FLUID_TYPICAL_PARTICLE_RADIUS, 1.5 * _FLUID_SURFACE_VOXEL_SIZE),
        # Low enough that a puddle's sparse, spreading edge still gets a surface
        threshold=0.1,
        smooth_lambda=0.0,
        anisotropic=True,
        kernel_scale=0.6,
        anisotropy_ratio=16.0,
        anisotropy_scale=2.0,
        anisotropy_min_neighbors=4,
        anisotropy_binning=True,
        anisotropy_strength=0.95,
        field_smooth_iterations=1,
        field_smooth_radius=2,
        field_mode="sdf",
        redistance_iterations=1,
        mesh_smooth_iterations=1,
    )

    def get_fluid_surface_meshes(self, system=None):
        """
        Surface meshes reconstructed from the live MPM particles, for rendering fluid as a liquid instead of beads.

        Args:
            system (str | None): Only reconstruct this system if specified.

        Returns:
            dict: instancer_path -> (vertices, indices, normals) warp arrays, or None if the system has no surface
                (e.g. a few isolated droplets). Empty if no fluid is currently simulated.
        """
        import warp as wp

        if not self._mpm_in_place and self._fluid_solver is None:
            return {}
        from newton.solvers.experimental.coupled import SolverCoupledProxy

        if self._fluid_solver is not None:
            mpm = self._fluid_solver
        else:
            # SolverImplicitMPM has a `solver` attribute too, so check the type
            mpm = self._solver.solver("mpm") if isinstance(self._solver, SolverCoupledProxy) else self._solver
        if self._fluid_surface_cache.get("solver") is not mpm:
            # Each rebuild makes a new solver (and particle layout), so the extraction contexts are per solver
            self._fluid_surface_cache = {"solver": mpm, "surfaces": {}, "fallback": {}, "flags": {}}
        cache = self._fluid_surface_cache
        systems = {name: span for name, span in self._path_fluid_particle_map.items() if span[1] > span[0]}
        meshes = {}
        for instancer_path, (start, end) in systems.items():
            if system is not None and self.get_fluid_system(instancer_path).name != system:
                continue
            if instancer_path not in cache["surfaces"]:
                cache["surfaces"][instancer_path] = mpm.create_particle_surface(
                    voxel_size=self._FLUID_SURFACE_VOXEL_SIZE, **self._FLUID_SURFACE_KWARGS
                )
            if instancer_path not in cache["flags"]:
                flags = None
                if (start, end) != (0, self._model.particle_count):
                    # Surface only this system's particles, so separate fluids (or cloth) don't merge into one mesh
                    flags = mpm._mpm_model.particle_flags.numpy().copy()
                    flags[:start] = 0
                    flags[end:] = 0
                    flags = wp.array(flags, dtype=wp.int32, device=self._model.device)
                cache["flags"][instancer_path] = flags
            options = dict(
                extrapolate_into_colliders=True,
                collider_extrapolation_depth=self._FLUID_SURFACE_COLLIDER_DEPTH,
                particle_flags=cache["flags"][instancer_path],
            )
            vertices, indices, normals = mpm.extract_particle_surface(
                self._state_0, cache["surfaces"][instancer_path], **options
            ).to_arrays()
            if vertices is None:
                # A thin liquid sheet can disappear when smoothing the scalar field.
                # Recover its surface without changing particle positions or mesh smoothing.
                if instancer_path not in cache["fallback"]:
                    fallback = dict(self._FLUID_SURFACE_KWARGS, field_smooth_iterations=0)
                    cache["fallback"][instancer_path] = mpm.create_particle_surface(
                        voxel_size=self._FLUID_SURFACE_VOXEL_SIZE, **fallback
                    )
                vertices, indices, normals = mpm.extract_particle_surface(
                    self._state_0, cache["fallback"][instancer_path], **options
                ).to_arrays()
            if vertices is not None:
                indices = self._clip_fluid_surface(vertices, indices, normals, start, end)
            meshes[instancer_path] = None if vertices is None else (vertices, indices, normals)
        return meshes

    def _clip_fluid_surface(self, vertices, indices, normals, start, end):
        """
        Pulls the surface @vertices that a collider separates from their nearest particle in [@start, @end) back
        through it, since the surface kernel reaches through thin walls. Returns the indices of the triangles left.
        """
        import newton
        import warp as wp

        verts = wp.to_torch(vertices)
        n = len(verts)
        particles = _wp_to_torch(self._state_0.particle_q)[start:end, :3]
        nearest = th.cat([th.cdist(chunk, particles).argmin(dim=1) for chunk in verts.split(4096)])
        origins = particles[nearest]
        segments = verts - origins
        lengths = segments.norm(dim=1).clamp_min(1e-9)
        directions = segments / lengths[:, None]

        self._ensure_bvh_fresh()
        device = self._model.device
        hit_dist = wp.zeros(n, dtype=wp.float32, device=device)
        hit_shape = wp.full(n, -1, dtype=wp.int32, device=device)
        newton.intersect_ray(
            self._model,
            ray_origins=wp.from_torch(origins.contiguous(), dtype=wp.vec3),
            ray_directions=wp.from_torch(directions.contiguous(), dtype=wp.vec3),
            ray_worlds=wp.full(n, -1, dtype=wp.int32, device=device),
            out_dist=hit_dist,
            out_shape_id=hit_shape,
            out_normal=wp.zeros(n, dtype=wp.vec3, device=device),
        )
        hit_dist = wp.to_torch(hit_dist)
        blocked = (wp.to_torch(hit_shape) >= 0) & (hit_dist < lengths)
        if not blocked.any():
            return indices

        heights = verts[:, 2].clone()
        steps = (hit_dist - self._FLUID_SURFACE_CLIP_INSET).clamp_min(0.0)
        verts[blocked] = origins[blocked] + directions[blocked] * steps[blocked, None]
        # On the top surface, only pull back sideways, so the water meets walls level instead of drooping
        top = blocked & (wp.to_torch(normals)[:, 2] > 0.5)
        verts[top, 2] = heights[top]

        # Drop the triangles pressed entirely against colliders: they're hidden behind them, and their crumpled
        # shading showed through translucent water as dark streaks
        triangles = wp.to_torch(indices).reshape(-1, 3)
        triangles = triangles[~blocked[triangles.long()].all(dim=1)]

        # Taubin smoothing (Laplacian without shrinking)
        edges = triangles.long()
        edges = th.cat([edges[:, [0, 1]], edges[:, [1, 2]], edges[:, [2, 0]]])
        edges = th.cat([edges, edges.flip(1)])
        degree = th.zeros(n, device=verts.device).index_add_(0, edges[:, 0], th.ones(len(edges), device=verts.device))
        degree = degree.clamp_min(1.0)[:, None]
        smoothed = verts.clone()
        for _ in range(self._FLUID_SURFACE_CLIP_SMOOTH_ITERATIONS):
            for weight in (0.5, -0.53):
                mean = th.zeros_like(smoothed).index_add_(0, edges[:, 0], smoothed[edges[:, 1]]) / degree
                smoothed = smoothed + weight * (mean - smoothed)
        verts.copy_(smoothed)
        return wp.from_torch(triangles.reshape(-1).contiguous())

    def _sync_fk(self):
        import newton

        if self._model is not None and self._model.joint_count > 0:
            newton.eval_fk(self._model, self._state_0.joint_q, self._state_0.joint_qd, self._state_0)
        self._bvh_dirty = True

    def _scale_body_mass(self, body_idx, mass):
        model = self._model
        old_mass = float(_wp_to_torch(model.body_mass)[body_idx])
        ratio = mass / old_mass if old_mass > 0.0 else 1.0
        _wp_to_torch(model.body_mass)[body_idx] = mass
        _wp_to_torch(model.body_inv_mass)[body_idx] = 1.0 / mass
        _wp_to_torch(model.body_inertia)[body_idx] *= ratio
        _wp_to_torch(model.body_inv_inertia)[body_idx] /= ratio
        self._notify_inertial_properties_changed()

    def _notify_inertial_properties_changed(self):
        # Applied before the next step, as joint properties are: loading a robot sets each link's COM in turn
        self._inertial_properties_dirty = True

    def _apply_robot_effort_limits(self, idx):
        """
        Sets the effort limit of the robot DOFs in @idx from their current drive gains. Position-driven DOFs are
        unlimited, matching PhysX, whose position drives track like constraints. Velocity-driven DOFs (kp == 0, kd > 0,
        e.g. diff-drive wheels) keep their authored limit: unlimited, a stiff velocity servo puts ~kd * error of torque
        through the wheel contacts and launches the robot on the first drive command.

        Args:
            idx (th.Tensor): Global DOF indices whose gains just changed
        """
        authored = self._robot_authored_effort_limit
        if authored is None:
            return
        authored = authored[idx]
        is_robot = ~th.isnan(authored)
        if not is_robot.any():
            return
        model = self._model
        ke = _wp_to_torch(model.joint_target_ke)[idx]
        kd = _wp_to_torch(model.joint_target_kd)[idx]
        current = _wp_to_torch(model.joint_effort_limit)[idx]
        velocity_driven = (ke == 0) & (kd > 0)
        limit = th.where(velocity_driven, authored, th.full_like(authored, float("inf")))
        _assign(model.joint_effort_limit, idx, th.where(is_robot, limit, current))

    def _notify_dof_properties_changed(self):
        # Applied before the next step: each notify reruns MuJoCo's set_const (~1 s), and loading writes joint gains,
        # limits and friction one joint at a time
        self._dof_properties_dirty = True

    def _flush_model_notifications(self):
        """Publish pending property edits together before reading or stepping the solver, or replacing its model."""
        if self._dof_properties_dirty or self._inertial_properties_dirty:
            import newton

            flags = (newton.ModelFlags.JOINT_DOF_PROPERTIES if self._dof_properties_dirty else 0) | (
                newton.ModelFlags.BODY_INERTIAL_PROPERTIES if self._inertial_properties_dirty else 0
            )
            self._dof_properties_dirty = self._inertial_properties_dirty = False
            if self._solver is not None:
                self._solver.notify_model_changed(flags)
                self._step_graphs = {}

    def create_articulation_view(self, prim_path):
        handle = NewtonArticulationHandle(self, prim_path)
        self._articulation_handles[prim_path] = handle
        return handle

    def relative_proprio_poses(self, poses):
        """Retain per-arm rounding when replaying the two end-effector transforms."""
        if poses[0].shape[0] != 2:
            return None
        device = poses[0].device
        if device.type != "cuda" or any(
            x.device != device or x.dtype != th.float32 or x.requires_grad or not x.is_contiguous() for x in poses
        ):
            return None
        from omnigibson.physics_backends import newton_proprio

        with th.cuda.device(device):
            if th.cuda.is_current_stream_capturing():
                return None
            if not gm.USE_NEWTON_STEP_GRAPH or th.is_autocast_enabled("cuda"):
                return newton_proprio.scalar(poses)
            key = (
                device,
                th.cuda.current_stream().cuda_stream,
                th.get_float32_matmul_precision(),
                th.are_deterministic_algorithms_enabled(),
                th.is_inference_mode_enabled(),
            )
            if key not in self._proprio_graphs:
                if len(self._proprio_graphs) >= 4:
                    return newton_proprio.scalar(poses)
                try:
                    graph = newton_proprio.PoseGraph(poses)
                except RuntimeError as e:
                    log.warning(f"Newton end effector capture failed ({e}). Using scalar transforms.")
                    graph = None
                self._proprio_graphs[key] = graph
            graph = self._proprio_graphs[key]
            return graph.replay(poses) if graph is not None else newton_proprio.scalar(poses)

    def get_world_poses_batched(self, prims):
        """Every prim's body pose from one gather of body_q (the values NewtonRigidBodyHandle.get_world_poses gives)."""
        if self.is_stopped():
            return None
        idx = []
        for prim in prims:
            view = getattr(prim, "_rigid_prim_view", None)
            if not isinstance(view, NewtonRigidBodyHandle) or not view._valid:
                return None
            idx.append(view._body_idx)
        body_q = _wp_to_torch(self._state_0.body_q)
        key = (tuple(idx), str(body_q.device))
        rows = self._pose_rows_cache.get(key)
        if rows is None:
            if len(self._pose_rows_cache) > 64:
                self._pose_rows_cache.clear()
            # Copying the indices to the device waits for the GPU, so it happens once per set of prims
            rows = th.tensor(idx, dtype=th.long).to(body_q.device)
            self._pose_rows_cache[key] = rows
        q = body_q[rows]
        return q[:, :3].contiguous(), q[:, 3:7].contiguous()

    def create_rigid_body_view(self, prim_path):
        handle = NewtonRigidBodyHandle(self, prim_path)
        self._rigid_body_handles[prim_path] = handle
        return handle

    def is_asleep(self, prim_path):
        return False

    def wake(self, prim_path):
        pass

    def sleep(self, prim_path):
        pass

    def _accumulate_body_wrench(self, prim_path, force, torque):
        if self._state_0 is None or self._state_0.body_f is None:
            return
        body_idx = self._path_body_map.get(prim_path)
        if body_idx is None:
            return
        body_f = _wp_to_torch(self._state_0.body_f)
        if force is not None:
            body_f[body_idx, :3] += th.as_tensor(force, dtype=body_f.dtype, device=body_f.device)
        if torque is not None:
            body_f[body_idx, 3:6] += th.as_tensor(torque, dtype=body_f.dtype, device=body_f.device)

    def apply_force_at_pos(self, prim_path, force, pos):
        body_idx = self._path_body_map.get(prim_path)
        if body_idx is None or self._state_0 is None or self._state_0.body_f is None:
            return
        body_q = _wp_to_torch(self._state_0.body_q)
        com_local = _wp_to_torch(self._model.body_com)[body_idx]
        com_world = body_q[body_idx, :3] + T.quat_apply_batch(
            body_q[body_idx, 3:7].unsqueeze(0), com_local.unsqueeze(0)
        ).squeeze(0)
        force_t = th.as_tensor(force, dtype=com_world.dtype, device=com_world.device)
        pos_t = th.as_tensor(pos, dtype=com_world.dtype, device=com_world.device)
        torque_t = th.linalg.cross(pos_t - com_world, force_t)
        self._accumulate_body_wrench(prim_path, force_t, torque_t)

    def apply_torque(self, prim_path, torque):
        self._accumulate_body_wrench(prim_path, None, torque)

    def _resolve_body_path(self, body_idx):
        path = self._body_path_map.get(body_idx)
        if path is not None:
            return path
        if body_idx == -1 and self.sim is not None and getattr(self.sim, "floor_plane", None) is not None:
            return self.sim.floor_plane.prim_path + "/collisionPlane"
        return None

    def _shape_world_aabbs(self):
        model = self._model
        if model is None or model.shape_count == 0:
            return None
        import newton

        shape_body = _wp_to_torch(model.shape_body)
        # Only collision shapes count, not render-only visual shapes
        collides = (_wp_to_torch(model.shape_flags) & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        valid = (shape_body >= 0) & collides
        if not bool(valid.any()):
            return None
        body_q = _wp_to_torch(self._state_0.body_q)
        body_idx = shape_body.clamp(min=0).long()
        body_pos = body_q[body_idx, :3]
        body_quat = body_q[body_idx, 3:7]
        shape_tf = _wp_to_torch(model.shape_transform)
        shape_local_pos = shape_tf[:, :3]
        shape_local_quat = shape_tf[:, 3:7]

        world_quat = T.quat_multiply_batch(body_quat, shape_local_quat)
        world_pos = body_pos + T.quat_apply_batch(body_quat, shape_local_pos)

        aabb_lower_local = _wp_to_torch(model.shape_collision_aabb_lower)
        aabb_upper_local = _wp_to_torch(model.shape_collision_aabb_upper)
        c_local = (aabb_lower_local + aabb_upper_local) / 2.0
        he_local = (aabb_upper_local - aabb_lower_local) / 2.0

        r_abs = T.quat2mat(world_quat).abs()
        c_world = world_pos + T.quat_apply_batch(world_quat, c_local)
        he_world = th.einsum("nij,nj->ni", r_abs, he_local)

        return valid, c_world - he_world, c_world + he_world, shape_body

    def _overlap_shapes(self, query_lower, query_upper, sphere_center=None, sphere_radius=None):
        result = self._shape_world_aabbs()
        if result is None:
            return []
        valid, lower, upper, shape_body = result
        q_lower = th.as_tensor(query_lower, dtype=lower.dtype, device=lower.device)
        q_upper = th.as_tensor(query_upper, dtype=lower.dtype, device=lower.device)
        mask = valid & (lower <= q_upper).all(dim=-1) & (upper >= q_lower).all(dim=-1)
        idxs = mask.nonzero(as_tuple=True)[0]
        if sphere_center is not None and len(idxs) > 0:
            center = th.as_tensor(sphere_center, dtype=lower.dtype, device=lower.device)
            clamped = th.maximum(lower[idxs], th.minimum(upper[idxs], center))
            dist = (clamped - center).norm(dim=-1)
            idxs = idxs[dist <= sphere_radius]
            if len(idxs) > 0:
                idxs = idxs[self._sphere_overlaps_shapes(sphere_center, sphere_radius, idxs)]
        return shape_body[idxs].tolist()

    def _sphere_overlaps_shapes(self, center, radius, shape_idxs):
        import warp as wp

        model = self._model
        dev = model.device
        cand = wp.from_torch(shape_idxs.to(device=_wp_to_torch(model.shape_body).device, dtype=th.int32))
        out = wp.zeros(len(shape_idxs), dtype=wp.int32, device=dev)
        wp.launch(
            _sphere_shape_overlap_kernel(),
            dim=len(shape_idxs),
            inputs=[
                wp.vec3(*[float(c) for c in center]),
                float(radius),
                cand,
                self._state_0.body_q,
                model.shape_body,
                model.shape_transform,
                model.shape_type,
                model.shape_scale,
                model.shape_source_ptr,
                out,
            ],
            device=dev,
        )
        return _wp_to_torch(out).bool().to(shape_idxs.device)

    def overlap_sphere(self, radius, pos, reportFn, anyHit=False):
        query_lower = [p - radius for p in pos]
        query_upper = [p + radius for p in pos]
        for body_idx in self._overlap_shapes(query_lower, query_upper, sphere_center=pos, sphere_radius=radius):
            rigid_body = self._body_path_map.get(int(body_idx))
            if rigid_body is None:
                continue
            if not reportFn(_SceneQueryHit(rigid_body)):
                return

    def overlap_box(self, halfExtent, pos, rot, reportFn, anyHit=False):
        if tuple(rot) not in ((0, 0, 0, 1), (0.0, 0.0, 0.0, 1.0)):
            log.warning("NewtonBackend.overlap_box: non-identity `rot` is approximated via its own AABB only.")
        query_lower = [p - h for p, h in zip(pos, halfExtent)]
        query_upper = [p + h for p, h in zip(pos, halfExtent)]
        for body_idx in self._overlap_shapes(query_lower, query_upper):
            rigid_body = self._body_path_map.get(int(body_idx))
            if rigid_body is None:
                continue
            if not reportFn(_SceneQueryHit(rigid_body)):
                return

    def overlap_mesh(self, *args, **kwargs):
        raise NotImplementedError(
            "overlap_mesh is not implemented for the Newton backend -- only reachable from IK-based "
            "motion planning (utils/motion_planning_utils.py), which is itself unsupported on this "
            "backend (see NewtonArticulationHandle's Jacobian methods)."
        )

    def overlap_shape(self, *args, **kwargs):
        raise NotImplementedError(
            "overlap_shape is not implemented for the Newton backend -- only reachable from IK-based "
            "motion planning (utils/motion_planning_utils.py), which is itself unsupported on this "
            "backend (see NewtonArticulationHandle's Jacobian methods)."
        )

    def overlap_sphere_any(self, radius, pos):
        query_lower = [p - radius for p in pos]
        query_upper = [p + radius for p in pos]
        return len(self._overlap_shapes(query_lower, query_upper, sphere_center=pos, sphere_radius=radius)) > 0

    def _ensure_bvh_fresh(self):
        if self._bvh_dirty:
            self._model.bvh_refit_shapes(self._state_0)
            self._bvh_dirty = False

    def _get_mujoco_solver(self):
        """The live SolverMuJoCo instance backing this model's rigid dynamics, or None if there's no
        rigid content at all (fluid-only scenes).
        """
        self._flush_model_notifications()
        if self._solver is None:
            return None
        import newton

        if isinstance(self._solver, newton.solvers.SolverMuJoCo):
            return self._solver
        from newton.solvers.experimental.coupled import SolverCoupledProxy

        if isinstance(self._solver, SolverCoupledProxy):
            try:
                return self._solver.solver("mjc")
            except KeyError:
                return None
        return None

    def _ensure_contacts_fresh(self):
        if not self._contacts_dirty:
            return
        solver = self._get_mujoco_solver()
        if solver is not None and self._contact_report_contacts is not None:
            # Newton 1.9 removed update_contacts; its public replacement (solver observables) is marked experimental,
            # so the method behind it fills the contact geometry and forces here
            if hasattr(solver, "_populate_contact_observables"):
                solver._populate_contact_observables(self._contact_report_contacts, self._contact_report_contacts.force)
            else:
                solver.update_contacts(self._contact_report_contacts, self._state_0)
        self._mark_contacts_fresh()

    def _mark_contacts_fresh(self):
        self._contacts_dirty = False
        self._contact_data_cache = None
        # The views queried over the last step make the next step's batch
        self._contact_batch_prev = self._contact_batch_now
        self._contact_batch_now = {"matrix": [], "net": []}
        self._contact_batch = {}

    def _batched_contact_result(self, view, kind):
        """
        @view's contact force matrix (@kind "matrix") or net contact forces ("net") for the current contacts, which
        must exist (see _contact_body_data). The first query after a physics step computes the result of every
        compatible view queried over the previous step at once (one pass for all scenes instead of one per scene);
        the later queries read it from there. Each view's cells take only its own contacts, accumulated in the same
        order as computing that view alone, so every result is the same as computing it alone.
        """
        now = self._contact_batch_now[kind]
        if not any(u is view for u in now):
            now.append(view)
        results = self._contact_batch.get(kind)
        if results is None:
            shape = view._row_lookup.shape
            group = [
                u
                for u in self._contact_batch_prev[kind]
                if u._row_lookup.shape == shape and u._row_lookup.device == view._row_lookup.device
            ]
            if not any(u is view for u in group):
                group.append(view)
            results = self._contact_batch[kind] = self._compute_contact_batch(group, kind)
        result = results.get(id(view))
        if result is None:
            # A view first queried after this step's batch ran
            result = results[id(view)] = self._compute_contact_batch([view], kind)[id(view)]
        return result

    def _contact_group_layout(self, group, kind):
        """Stacked lookups and output offsets of the views in @group (cached while the group stays the same)."""
        cached = self._contact_group_cache.get(kind)
        if cached is not None and len(cached[0]) == len(group) and all(a is b for a, b in zip(cached[0], group)):
            return cached[1]
        device = group[0]._row_lookup.device
        rows = th.stack([v._row_lookup for v in group])
        cols = th.stack([v._col_lookup for v in group]) if kind == "matrix" else None
        widths = [v.filter_count for v in group] if kind == "matrix" else [1] * len(group)
        sizes = [v.sensor_count * w for v, w in zip(group, widths)]
        offsets = [sum(sizes[:i]) for i in range(len(group))]
        layout = (
            rows,
            cols,
            th.tensor(widths, dtype=th.long, device=device).unsqueeze(1),
            th.tensor(offsets, dtype=th.long, device=device).unsqueeze(1),
            offsets,
            sum(sizes),
        )
        self._contact_group_cache[kind] = (tuple(group), layout)
        return layout

    @staticmethod
    def _accumulate_contact_cells(flat, layout, kind, body0, body1, force, base, spare):
        """
        Adds every contact's @force into the output cells of the views laid out by @layout (see _contact_group_layout)
        in @flat: forward pairs (+force), then reverse pairs (-force), each cell in contact order, as computing one
        view alone does. The views' cells are disjoint. @base (int, or a (1, n_contacts) long tensor) offsets each
        contact's cells; pairs outside a view go to rows @spare onwards, one row each (instead of boolean-mask indexing,
        which waits for the GPU): @flat needs @spare + n_views * n_contacts rows (see _contact_cells_buffer). One row
        each, as the accumulation sums each row's entries serially in one thread: a shared spare row would gather
        nearly every (view, contact) pair of many views. A real cell's entries, and their order, are the same.
        """
        rows, cols, widths, offsets = layout[:4]
        b0, b1 = body0 + 1, body1 + 1
        spare = spare + th.arange(rows.shape[0] * body0.shape[-1], device=body0.device).view(rows.shape[0], -1)
        if kind == "matrix":
            r0, c1 = rows[:, b0], cols[:, b1]
            r1, c0 = rows[:, b1], cols[:, b0]
            fwd = (r0 >= 0) & (c1 >= 0)
            rev = (r1 >= 0) & (c0 >= 0) & ~((r1 == r0) & (c0 == c1))
            fwd_idx = th.where(fwd, base + offsets + r0 * widths + c1, spare)
            rev_idx = th.where(rev, base + offsets + r1 * widths + c0, spare)
        else:
            r0, r1 = rows[:, b0], rows[:, b1]
            fwd_idx = th.where(r0 >= 0, base + offsets + r0, spare)
            rev_idx = th.where(r1 >= 0, base + offsets + r1, spare)
        n_views = rows.shape[0]
        flat.index_put_((fwd_idx.reshape(-1),), force.repeat(n_views, 1), accumulate=True)
        flat.index_put_((rev_idx.reshape(-1),), (-force).repeat(n_views, 1), accumulate=True)

    @staticmethod
    def _contact_cells_buffer(n_cells, n_views, n_contacts, device):
        """Zeroed (n_cells + spare rows, 3) output of _accumulate_contact_cells for @n_views views and @n_contacts."""
        return th.zeros((n_cells + n_views * n_contacts, 3), device=device, dtype=th.float32)

    def _compute_contact_batch(self, group, kind):
        """{id(view): result} for every view in @group (see _batched_contact_result)."""
        body0, body1, force = self._contact_body_data()
        layout = self._contact_group_layout(group, kind)
        offsets_list, total = layout[4], layout[5]
        flat = self._contact_cells_buffer(total, len(group), body0.shape[0], force.device)
        self._accumulate_contact_cells(flat, layout, kind, body0, body1, force, base=0, spare=total)
        out = {}
        for v, start in zip(group, offsets_list):
            if kind == "matrix":
                out[id(v)] = flat[start : start + v.sensor_count * v.filter_count].view(
                    v.sensor_count, v.filter_count, 3
                )
            else:
                out[id(v)] = flat[start : start + v.sensor_count]
        return out

    def _contact_matrix_data(self):
        """
        (shape0, shape1, force) of the current contacts, or None without a contact report. Computed once per
        contact refresh (one GPU sync for the count) and shared by every contact view until the next physics step.
        """
        self._ensure_contacts_fresh()
        if self._contact_report_contacts is None:
            return None
        if self._contact_data_cache is None:
            contacts = self._contact_report_contacts
            n = int(_wp_to_torch(contacts.rigid_contact_count).reshape(-1)[0].item())
            shape0 = _wp_to_torch(contacts.rigid_contact_shape0)[:n].long()
            shape1 = _wp_to_torch(contacts.rigid_contact_shape1)[:n].long()
            force = _wp_to_torch(contacts.force)[:n, :3]
            shape_body = _wp_to_torch(self._model.shape_body)
            self._contact_data_cache = (shape0, shape1, force, shape_body[shape0], shape_body[shape1])
        return self._contact_data_cache[:3]

    def _contact_body_data(self):
        """(body0, body1, force) of the current contacts, or None when there are none (see _contact_matrix_data)."""
        if self._contact_matrix_data() is None:
            return None
        shape0, _, force, body0, body1 = self._contact_data_cache
        if len(shape0) == 0:
            return None
        return body0, body1, force

    # ---- Per-physics-step snapshots for RigidContactAPI ----
    #
    # RigidContactAPI needs every physics step's contact force matrices, net contact forces and body transforms, but
    # only reads them once per render step. Computing them at each physics step waits for the GPU (the contact count
    # sizes the result) and runs per scene; instead each physics step copies the raw contact report and the body poses
    # into a snapshot slot on the GPU (no wait), and snapshot_contact_results / snapshot_body_transforms compute every
    # slot's results at once later, exactly as the per-step getters would have then (same contacts, same lookups, same
    # summation order per cell).

    def snapshot_contacts(self, slot, n_slots):
        """Copies this physics step's contact report and body poses into snapshot slot @slot (of @n_slots)."""
        body_q = _wp_to_torch(self._state_0.body_q)
        contacts = self._contact_report_contacts
        cap = contacts.rigid_contact_max if contacts is not None else 0
        snap = self._contact_snaps
        if (
            snap is None
            or snap["n_slots"] != n_slots
            or snap["body_q"].shape[1:] != body_q.shape
            or snap["shape0"].shape[1] != cap
            or snap["generation"] != self._model_generation
        ):
            device = body_q.device
            snap = self._contact_snaps = {
                "n_slots": n_slots,
                "generation": self._model_generation,
                "body_q": th.empty((n_slots, *body_q.shape), dtype=body_q.dtype, device=device),
                "count": th.zeros(n_slots, dtype=th.int32, device=device),
                "shape0": th.empty((n_slots, cap), dtype=th.int32, device=device),
                "shape1": th.empty((n_slots, cap), dtype=th.int32, device=device),
                "force": th.empty((n_slots, cap, 3), dtype=th.float32, device=device),
                "counts_host": None,
                "token": object(),
            }
        if cap and self._contacts_dirty and self._step_graphs and gm.USE_NEWTON_STEP_GRAPH:
            if self._capture_contact_slot(snap, contacts, slot):
                self._mark_contacts_fresh()
                return
        self._ensure_contacts_fresh()
        snap["body_q"][slot].copy_(body_q)
        if contacts is None:
            snap["count"][slot] = 0
            return
        snap["count"][slot : slot + 1].copy_(_wp_to_torch(contacts.rigid_contact_count).reshape(-1)[:1])
        snap["shape0"][slot].copy_(_wp_to_torch(contacts.rigid_contact_shape0))
        snap["shape1"][slot].copy_(_wp_to_torch(contacts.rigid_contact_shape1))
        snap["force"][slot].copy_(_wp_to_torch(contacts.force)[:, :3])

    def _capture_contact_slot(self, snap, contacts, slot):
        """Replay contact export and snapshot writes together, with the same invalidation as the step graph."""
        import warp as wp

        from omnigibson.physics_backends import newton_contact

        key = (snap["token"], slot, id(self._state_0))
        if key not in self._step_graphs:
            solver = self._get_mujoco_solver()
            if not hasattr(solver, "_populate_contact_observables") or solver.use_mujoco_cpu:
                return False
            try:
                graph = newton_contact.capture_slot(solver, contacts, self._state_0.body_q, snap, slot)
            except Exception as e:
                log.warning(f"Newton contact export capture failed ({e}). Using eager export.")
                graph = None
            self._step_graphs[key] = graph
        graph = self._step_graphs[key]
        if graph is None:
            return False
        wp.capture_launch(graph)
        return True

    def write_contact_snapshots(self, slots, api):
        """Fill RigidContactAPI's pending buffers without a host count read on full CUDA frames.

        A rebuild can drain only part of a frame. Keep the torch path for those slots, CPU simulation,
        and disabled graphs. The snapshot allocation follows the model generation. The step-count array
        is replaced together with all view lookups and pending buffers in initialize_view().
        """
        snap = self._contact_snaps
        if (
            snap is None
            or not snap["count"].is_cuda
            or snap["shape0"].shape[1] == 0
            or not gm.USE_NEWTON_STEP_GRAPH
            or slots != list(range(snap["n_slots"]))
            or snap.get("capture_failed")
        ):
            return False
        import warp as wp

        from omnigibson.physics_backends import newton_contact

        if snap.get("views") is not api._N_STEPS_GPU:
            for scene, view in api._RIGID_BODY_VIEW.items():
                view._refresh_if_stale()
                if (
                    view.count != api._PENDING_TRANSFORMS_WP[scene].shape[1]
                    or api._CONTACT_VIEW[scene]._row_lookup.numel() != self._model.body_count + 1
                ):
                    return False
            device = self._model.device
            try:
                snap["backward"] = {i: wp.empty_like(a) for i, a in api._PENDING_IMPULSES_WP.items()}
                wp.load_module(module=newton_contact, device=device, block_dim=32)
                with wp.ScopedCapture(device=device) as capture:
                    newton_contact.launch(snap, self._model.shape_body, api)
            except Exception as e:
                snap["capture_failed"] = True
                log.warning(f"Newton contact snapshot graph capture failed ({e}); using torch.")
                return False
            snap["graph"] = capture.graph
            snap["views"] = api._N_STEPS_GPU
        wp.capture_launch(snap["graph"])
        return True

    def read_snapshot_counts(self):
        """Fetches the snapshots' contact counts to the host (the one GPU sync of snapshot processing)."""
        snap = self._contact_snaps
        snap["counts_host"] = snap["count"].tolist() if snap is not None else None

    def snapshot_contact_results(self, slots, views, kind):
        """
        {id(view): result} for every contact view in @views: its contact force matrix (@kind "matrix", (S, R, C, 3))
        or net contact forces ("net", (S, R, 3)) at each of the S snapshot @slots (read_snapshot_counts first). Same
        values as _batched_contact_result at each step: the steps' contacts go through one accumulation with the
        steps' outputs side by side, and a cell still takes only its own step's contacts, in contact order.
        """
        snap = self._contact_snaps
        S = len(slots)
        device = self.sim.device
        out = {}
        group = []
        for v in views:
            R, C = v.sensor_count, v.filter_count
            if R == 0 or (kind == "matrix" and C == 0):
                out[id(v)] = th.zeros((S, R, C, 3) if kind == "matrix" else (S, R, 3), device=device)
            else:
                group.append(v)
        if not group:
            return out
        layout = self._contact_group_layout(group, kind)
        rows, offsets_list, total = layout[0], layout[4], layout[5]
        counts = snap["counts_host"] if snap is not None else None
        cap = snap["shape0"].shape[1] if snap is not None else 0
        segs = [
            (k, slot, min(counts[slot], cap)) for k, slot in enumerate(slots) if counts is not None and counts[slot] > 0
        ]
        flat = self._contact_cells_buffer(S * total, len(group), sum(n for _, _, n in segs), rows.device)
        if segs:
            shape0 = th.cat([snap["shape0"][slot, :n] for _, slot, n in segs]).long()
            shape1 = th.cat([snap["shape1"][slot, :n] for _, slot, n in segs]).long()
            force = th.cat([snap["force"][slot, :n] for _, slot, n in segs])
            base = th.cat([th.full((n,), k * total, dtype=th.long, device=force.device) for k, _, n in segs]).unsqueeze(
                0
            )
            shape_body = _wp_to_torch(self._model.shape_body)
            # As _compute_contact_batch, each contact offset by its step's block
            self._accumulate_contact_cells(
                flat, layout, kind, shape_body[shape0], shape_body[shape1], force, base=base, spare=S * total
            )
        steps = flat[: S * total].view(S, total, 3)
        for v, start in zip(group, offsets_list):
            if kind == "matrix":
                out[id(v)] = steps[:, start : start + v.sensor_count * v.filter_count].view(
                    S, v.sensor_count, v.filter_count, 3
                )
            else:
                out[id(v)] = steps[:, start : start + v.sensor_count]
        return out

    def snapshot_body_transforms(self, slots, view):
        """(S, B, 7) poses of @view's bodies at each of the S snapshot @slots, as view.get_transforms() then."""
        view._refresh_if_stale()
        if view.count == 0:
            return th.zeros((len(slots), 0, 7), device=self.sim.device)
        body_q = self._contact_snaps["body_q"]
        # A slice when the slots are consecutive: indexing with a list copies it to the GPU, which waits for the GPU
        consecutive = slots == list(range(slots[0], slots[0] + len(slots)))
        return (body_q[slots[0] : slots[0] + len(slots)] if consecutive else body_q[slots])[:, view._body_indices]

    def create_attachment_constraint(
        self,
        prim_path,
        joint_type,
        body0,
        body1,
        joint_frame_in_parent_frame_pos,
        joint_frame_in_parent_frame_quat,
        joint_frame_in_child_frame_pos,
        joint_frame_in_child_frame_quat,
    ):
        """
        Assisted grasping attaches and detaches objects many times per episode. The base implementation's
        USD joint would trigger a full model rebuild each time (see _on_usd_joint_changed()), so instead
        this uses one of the model's preallocated slots onto (body0, body1).

        Returns @prim_path as the handle; no USD prim is created.
        """
        assert joint_type in ("FixedJoint", "SphericalJoint"), f"Unsupported attachment joint type: {joint_type}"
        # The joint frames follow USD's convention of being expressed in each body's *scaled* local frame,
        # whereas MuJoCo's weld anchors live in the unscaled body frame.
        parent_quat = th.as_tensor(joint_frame_in_parent_frame_quat, dtype=th.float32).cpu()
        child_quat = th.as_tensor(joint_frame_in_child_frame_quat, dtype=th.float32).cpu()
        self._attachment_constraints[prim_path] = {
            "body0": body0,
            "body1": body1,
            "anchor0": th.as_tensor(joint_frame_in_parent_frame_pos, dtype=th.float32).cpu() * self._body_scale(body0),
            "anchor1": th.as_tensor(joint_frame_in_child_frame_pos, dtype=th.float32).cpu() * self._body_scale(body1),
            # Orientation of body1 relative to body0 implied by both sides' joint frames coinciding.
            "rel_quat": T.quat_multiply(parent_quat, T.quat_inverse(child_quat)),
            "torquescale": 1.0 if joint_type == "FixedJoint" else 0.0,
        }
        if len(self._attachment_constraints) > len(self._attachment_slots):
            # Pool exhausted -- grow it with a rebuild, which step_physics_once() runs before the next step.
            self._joints_dirty = True
        else:
            self._sync_attachment_slots()
        return prim_path

    def remove_attachment_constraint(self, handle):
        if self._attachment_constraints.pop(handle, None) is not None:
            self._sync_attachment_slots()

    def _body_scale(self, prim_path):
        from pxr import Gf

        scale = Gf.Transform(raw_world_transform(self.sim.stage.GetPrimAtPath(prim_path))).GetScale()
        return th.tensor(tuple(scale), dtype=th.float32)

    def _mujoco_view_index_maps(self, solver):
        """
        Returns:
            None or 2-tuple: global -> local index functions (-1 if not visible) for equality-constraint rows and
                bodies in the model @solver reads, or None if they cannot be resolved
        """
        if solver.model is self._model:
            identity = lambda idx: idx
            return identity, identity
        # SolverCoupledProxy's MuJoCo entry reads a (possibly compacted) view of the model. Newton has no public
        # accessor for the entry's index maps.
        entry = getattr(self._solver, "_entries", {}).get("mjc")
        eq_local_to_global = (
            None if entry is None else entry.attribute_local_to_global.get("mujoco:equality_constraint")
        )
        if entry is None or eq_local_to_global is None:
            return None
        eq_lookup = {int(g): local for local, g in enumerate(eq_local_to_global.numpy().tolist())}
        body_lookup = entry.body_global_to_local.numpy()

        def body_global_to_local(idx):
            if not 0 <= idx < len(body_lookup):
                return idx
            # A body outside the view is missing (-2), not the world (-1)
            local = int(body_lookup[idx])
            return local if local >= 0 else -2

        return lambda idx: eq_lookup.get(int(idx), -1), body_global_to_local

    def _sync_attachment_slots(self):
        """Writes every live attachment constraint onto the current model's slot pool (in insertion order)
        and disables the rest.
        """
        solver = self._get_mujoco_solver()
        if solver is None or not self._attachment_slots or solver.mjw_model is None:
            return
        import newton

        index_maps = self._mujoco_view_index_maps(solver)
        if index_maps is None:
            if self._attachment_constraints:
                log.warning(
                    "Cannot map attachment slots into the coupled MuJoCo view; ignoring attachment constraints."
                )
            return
        eq_global_to_local, body_global_to_local = index_maps

        # The solver's maps and arrays use its own model's numbering: a coupled view's when fluid is present
        eq_map = _wp_to_torch(solver.mjc_eq_to_newton_eq)[0].tolist()
        local_to_mjc_eq = {int(n): i for i, n in enumerate(eq_map) if n >= 0}
        body_map = _wp_to_torch(solver.mjc_body_to_newton)[0].tolist()
        local_to_mjc_body = {int(n): i for i, n in enumerate(body_map)}
        local_to_mjc_body[-1] = 0

        def mjc_body(prim_path):
            return local_to_mjc_body.get(body_global_to_local(self._path_body_map.get(prim_path, -2)))

        # The arrays SolverMuJoCo reads; a coupled view holds its own copies of the parent model's
        attrs = solver.model.mujoco
        eq_obj1id = solver.mjw_model.eq_obj1id.numpy()
        eq_obj2id = solver.mjw_model.eq_obj2id.numpy()
        anchor = attrs.equality_constraint_anchor.numpy()
        relpose = attrs.equality_constraint_relpose.numpy()
        torquescale = attrs.equality_constraint_torquescale.numpy()
        enabled = attrs.equality_constraint_enabled.numpy()

        specs = list(self._attachment_constraints.items())
        for i, global_slot in enumerate(self._attachment_slots):
            slot = eq_global_to_local(global_slot)
            if slot < 0:
                continue
            enabled[slot] = False
            mjc_eq = local_to_mjc_eq.get(slot)
            if mjc_eq is None or i >= len(specs):
                continue
            handle, spec = specs[i]
            mjc_body0 = mjc_body(spec["body0"])
            mjc_body1 = mjc_body(spec["body1"])
            if mjc_body0 is None or mjc_body1 is None:
                log.warning(f"Attachment constraint {handle} references a body missing from the model; skipping.")
                continue
            # MuJoCo weld: obj1's anchor is relpose's translation, obj2's anchor is eq anchor, and
            # relpose's rotation is obj2's orientation in obj1's frame.
            eq_obj1id[mjc_eq] = mjc_body0
            eq_obj2id[mjc_eq] = mjc_body1
            anchor[slot] = spec["anchor1"].numpy()
            relpose[slot] = th.cat([spec["anchor0"], spec["rel_quat"]]).numpy()
            torquescale[slot] = spec["torquescale"]
            enabled[slot] = True

        solver.mjw_model.eq_obj1id.assign(eq_obj1id)
        solver.mjw_model.eq_obj2id.assign(eq_obj2id)
        attrs.equality_constraint_anchor.assign(anchor)
        attrs.equality_constraint_relpose.assign(relpose)
        attrs.equality_constraint_torquescale.assign(torquescale)
        attrs.equality_constraint_enabled.assign(enabled)
        solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
        # Matches _notify_dof_properties_changed(): don't replay a graph captured before a notify.
        self._step_graphs = {}

    def _fix_cross_object_constraint_frames(self):
        solver = self._get_mujoco_solver()
        if solver is None or solver.mjw_model is None or not self._cross_object_constraints:
            return
        eq_body_pairs = self._resolve_eq_body_pairs(solver)
        eq_obj1id = _wp_to_torch(solver.mjw_model.eq_obj1id)
        body_map = _wp_to_torch(solver.mjc_body_to_newton)[0]
        eq_data = _wp_to_torch(solver.mjw_model.eq_data)
        for body0, body1, is_spherical, p_pos, p_quat, c_pos, c_quat in self._cross_object_constraints:
            eq = eq_body_pairs.get((body0, body1))
            if eq is None:
                continue
            if int(body_map[int(eq_obj1id[eq])]) != body0:
                p_pos, p_quat, c_pos, c_quat = c_pos, c_quat, p_pos, p_quat
            row = eq_data[:, eq]
            device = row.device
            if is_spherical:
                row[:, 0:3] = p_pos.to(device)
                row[:, 3:6] = c_pos.to(device)
            else:
                rel = T.quat_multiply(p_quat, T.quat_inverse(c_quat))
                row[:, 0:3] = c_pos.to(device)
                row[:, 3:6] = p_pos.to(device)
                row[:, 6:10] = rel[[3, 0, 1, 2]].to(device)
        self._step_graphs = {}

    def _resolve_eq_body_pairs(self, solver):
        model = solver.mjw_model
        eq_obj1id = _wp_to_torch(model.eq_obj1id)
        eq_obj2id = _wp_to_torch(model.eq_obj2id)
        body_map = _wp_to_torch(solver.mjc_body_to_newton)[0]
        # Attachment slots are retargeted at runtime, so they must not shadow the USD joints' rows
        slot_rows = set()
        index_maps = self._mujoco_view_index_maps(solver) if self._attachment_slots else None
        if index_maps is not None:
            slot_eqs = {index_maps[0](slot) for slot in self._attachment_slots} - {-1}
            eq_map = _wp_to_torch(solver.mjc_eq_to_newton_eq)[0].tolist()
            slot_rows = {i for i, n in enumerate(eq_map) if n in slot_eqs}
        pairs = {}
        for i in range(eq_obj1id.shape[0]):
            if i in slot_rows:
                continue
            nb0 = int(body_map[int(eq_obj1id[i])])
            nb1 = int(body_map[int(eq_obj2id[i])])
            pairs[(nb0, nb1)] = i
            pairs[(nb1, nb0)] = i
        return pairs

    def _check_joint_breaks(self):
        if not self._breakable_joints:
            return
        if self._joints_settle_steps_remaining > 0:
            self._joints_settle_steps_remaining -= 1
            return
        solver = self._get_mujoco_solver()
        if solver is None or solver.mjw_data is None:
            return
        eq_body_pairs = self._resolve_eq_body_pairs(solver)
        d = solver.mjw_data
        efc_type = _wp_to_torch(d.efc.type)[0]
        efc_id = _wp_to_torch(d.efc.id)[0]
        efc_force = _wp_to_torch(d.efc.force)[0]
        nefc = int(_wp_to_torch(d.nefc)[0].item())
        equality_type = 0  # mujoco_warp._src.types.ConstraintType.EQUALITY

        for joint_path, (break_force, break_torque, body0_idx, body1_idx) in list(self._breakable_joints.items()):
            if joint_path in self._already_broken_joints:
                continue
            eq_idx = eq_body_pairs.get((body0_idx, body1_idx))
            if eq_idx is None:
                continue
            row_mask = (efc_type[:nefc] == equality_type) & (efc_id[:nefc] == eq_idx)
            rows = efc_force[:nefc][row_mask]
            if rows.numel() == 0:
                continue
            if rows.numel() >= 6:
                broke = (break_force is not None and th.linalg.norm(rows[:3]).item() > break_force) or (
                    break_torque is not None and th.linalg.norm(rows[3:6]).item() > break_torque
                )
            else:
                broke = break_force is not None and th.linalg.norm(rows).item() > break_force
            if broke:
                self._already_broken_joints.add(joint_path)
                if self._joint_break_cb is not None:
                    self._joint_break_cb(_NewtonJointBreakEvent(joint_path))

    def raycast_closest(self, origin, dir, distance):
        return self._raycast_closest_rays([origin], [dir], [distance])[0]

    def raycast_closest_batch(self, origins, dirs, distances):
        return self._raycast_closest_rays(origins, dirs, distances)

    def prepare_raycast_batch(self, n_rays):
        """Refresh the model's query transforms and return whether the batch can have hits."""
        if self._model is None or self._model.shape_count == 0 or n_rays == 0:
            return False
        self._ensure_bvh_fresh()
        return True

    def _raycast_closest_rays(self, origins, dirs, distances):
        import warp as wp

        n_rays = len(origins)
        if not self.prepare_raycast_batch(n_rays):
            return [{"hit": False} for _ in range(n_rays)]

        dev = self._model.device
        out_dist = wp.zeros(n_rays, dtype=wp.float32, device=dev)
        out_shape_id = wp.full(n_rays, -1, dtype=wp.int32, device=dev)
        out_normal = wp.zeros(n_rays, dtype=wp.vec3, device=dev)
        newton_raycast.intersect_ray(
            self._model,
            ray_origins=wp.array(origins, dtype=wp.vec3, device=dev),
            ray_directions=wp.array(dirs, dtype=wp.vec3, device=dev),
            ray_worlds=wp.full(n_rays, -1, dtype=wp.int32, device=dev),
            out_dist=out_dist,
            out_shape_id=out_shape_id,
            out_normal=out_normal,
        )

        shape_ids = out_shape_id.numpy()
        hit_dists = out_dist.numpy()
        hit_normals = out_normal.numpy()
        shape_body = self._model.shape_body.numpy()

        results = []
        for i in range(n_rays):
            shape_id = int(shape_ids[i])
            hit_dist = float(hit_dists[i])
            # intersect_ray has no max-distance cutoff -- treat a hit beyond the requested distance as a miss.
            if shape_id < 0 or hit_dist > float(distances[i]):
                results.append({"hit": False})
                continue
            rigid_body = self._resolve_body_path(int(shape_body[shape_id]))
            origin_t = th.as_tensor(origins[i], dtype=th.float32)
            dir_t = th.as_tensor(dirs[i], dtype=th.float32)
            results.append(
                {
                    "hit": True,
                    "position": (origin_t + dir_t * hit_dist).tolist(),
                    "normal": hit_normals[i].tolist(),
                    "distance": hit_dist,
                    "collision": rigid_body,
                    "rigidBody": rigid_body,
                }
            )
        return results

    def raycast_all(self, origin, dir, distance, reportFn):
        import warp as wp

        if self._model is None or self._model.shape_count == 0:
            return
        self._ensure_bvh_fresh()

        dev = self._model.device
        origin_t = th.as_tensor(origin, dtype=th.float32)
        dir_t = th.as_tensor(dir, dtype=th.float32)
        traveled = 0.0
        epsilon = 1e-4
        for _ in range(64):
            remaining = distance - traveled
            if remaining <= 0:
                break
            cur_origin = (origin_t + dir_t * traveled).tolist()
            out_dist = wp.zeros(1, dtype=wp.float32, device=dev)
            out_shape_id = wp.full(1, -1, dtype=wp.int32, device=dev)
            out_normal = wp.zeros(1, dtype=wp.vec3, device=dev)
            newton_raycast.intersect_ray(
                self._model,
                ray_origins=wp.array([cur_origin], dtype=wp.vec3, device=dev),
                ray_directions=wp.array([dir], dtype=wp.vec3, device=dev),
                ray_worlds=wp.array([-1], dtype=wp.int32, device=dev),
                out_dist=out_dist,
                out_shape_id=out_shape_id,
                out_normal=out_normal,
            )
            shape_id = int(out_shape_id.numpy()[0])
            if shape_id < 0:
                break
            seg_dist = float(out_dist.numpy()[0])
            if seg_dist > remaining:
                break
            hit_dist = traveled + seg_dist
            body_idx = int(self._model.shape_body.numpy()[shape_id])
            rigid_body = self._resolve_body_path(body_idx)
            position = (origin_t + dir_t * hit_dist).tolist()
            hit = _SceneQueryHit(
                rigid_body, position=position, normal=out_normal.numpy()[0].tolist(), distance=hit_dist
            )
            if not reportFn(hit):
                return
            traveled = hit_dist + epsilon

    def is_joint_break_event(self, event):
        return isinstance(event, _NewtonJointBreakEvent)

    def decode_joint_break_event(self, event):
        return event.joint_path
