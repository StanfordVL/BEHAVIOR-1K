"""Apply the existing Newton joint initialization policy from one imported topology."""

import numpy as np
import torch


def model_defaults(gravity):
    """Apply the same shape and solver attributes to both model construction paths."""
    import newton

    builder = newton.ModelBuilder(gravity=[0.0, 0.0, -gravity])
    cfg = builder.default_shape_cfg
    cfg.ke = 2.5e3
    cfg.kd = 1.0e2
    cfg.mu = 1.0
    cfg.margin = 0.0
    cfg.gap = 0.01
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    return builder


def pose_from_matrix(matrix):
    """Return the translation and xyzw rotation in the order expected by Newton."""
    from pxr import Gf
    from typing import cast

    transform = Gf.Transform(matrix)
    # The generated USD bindings omit the result types for these getters.
    rotation = cast(Gf.Rotation, transform.GetRotation())
    quat = cast(Gf.Quatd, rotation.GetQuat())
    translation = cast(Gf.Vec3d, transform.GetTranslation())
    return (*translation, *cast(Gf.Vec3d, quat.GetImaginary()), quat.GetReal())


def set_root_frames(index, free_type, joint_q, joint_x_p, read_pose):
    """Read authored world poses in joint order and upload the rows in batches.

    Floating roots store their pose in the coordinate array, other roots use
    the parent frame. Unmapped floating roots retain their original translation.
    """
    paths = index.body_paths
    coordinates, values = [], []
    rows, frames = [], []
    for j, parent in enumerate(index.parent):
        if parent != -1:
            continue
        path = paths.get(int(index.child[j]))
        if index.types[j] == free_type:
            first = int(index.q_start[j])
            if path is None:
                coordinates.extend(range(first + 3, first + 7))
                values.extend((0.0, 0.0, 0.0, 1.0))
            else:
                coordinates.extend(range(first, first + 7))
                values.extend(read_pose(path))
        elif path is not None:
            rows.append(j)
            frames.append(read_pose(path))
    if rows:
        joint_x_p.index_copy_(0, torch.tensor(rows, device=joint_x_p.device), joint_x_p.new_tensor(frames))
    if coordinates:
        joint_q.index_copy_(0, torch.tensor(coordinates, device=joint_q.device), joint_q.new_tensor(values))


def set_joint_defaults(model, index, free_type, ball_type):
    """Clamp scalar coordinates and preserve the existing effort-dependent gain cap.

    The limit calculation uses Python floats from the finalized float32 values.
    Only damping is multiplied on the simulation device. Keeping the scalar
    clamp preserves its signed-zero and NaN behavior on each device.
    """
    import warp as wp

    if not model.joint_dof_count:
        return
    q = wp.to_torch(model.joint_q)
    target = wp.to_torch(model.joint_target_q)
    lower = wp.to_torch(model.joint_limit_lower)
    upper = wp.to_torch(model.joint_limit_upper)
    effort = wp.to_torch(model.joint_effort_limit)
    ke = wp.to_torch(model.joint_limit_ke)
    kd = wp.to_torch(model.joint_limit_kd)
    characteristic_violation = 0.05
    safety_factor = 10.0
    target.zero_()
    # One host read for all joints instead of four device syncs per DOF.
    limits = torch.stack((lower, upper, effort, ke), dim=1).tolist()
    for j, kind in enumerate(index.types):
        if kind in (free_type, ball_type):
            continue
        start = int(index.qd_start[j])
        stop = int(index.qd_start[j + 1])
        if start == stop:
            continue
        first = int(index.q_start[j])
        for dof in range(start, stop):
            lo, hi, force, stiffness = limits[dof]
            q[first + dof - start].clamp_(min=lo, max=hi)
            if not (0 < force < float("inf")) or stiffness <= 0:
                continue
            capped = min(stiffness, safety_factor * force / characteristic_violation)
            if capped < stiffness:
                ke[dof] = capped
                kd[dof] = kd[dof] * (capped / stiffness)
        target[first : first + stop - start] = q[first : first + stop - start]


def repair_moving_bodies(model, types, children, fixed_type):
    """Keep unmodified USD masses except non-positive ones on moving child bodies.

    Newton may emit zero mass and inertia for virtual links without collision
    geometry. MuJoCo rejects those on moving bodies. The topology arrays are
    already on the host for the entity index. Read masses once per model so
    that checking each child does not synchronize the device separately.
    """
    moving = np.unique(children[types != fixed_type])
    if not moving.size:
        return
    missing = moving[model.body_mass.numpy()[moving] <= 0]
    if not missing.size:
        return

    import warp as wp

    masses = wp.to_torch(model.body_mass)
    inverse_masses = wp.to_torch(model.body_inv_mass)
    inertia = wp.to_torch(model.body_inertia)
    inverse_inertia = wp.to_torch(model.body_inv_inertia)
    indices = torch.as_tensor(missing, device=masses.device, dtype=torch.long)
    mass = 1e-4
    moment = 1e-8
    masses[indices] = mass
    inverse_masses[indices] = 1.0 / mass
    inertia[indices] = torch.eye(3, dtype=inertia.dtype, device=inertia.device) * moment
    inverse_inertia[indices] = torch.eye(3, dtype=inverse_inertia.dtype, device=inverse_inertia.device) * (1.0 / moment)
