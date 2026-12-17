# Generated from physics_suite/framework/liquid_motion.py by tools/sync_to_repo.py; edit the source.
# source sha256: 510995a88eb10a24
"""Helpers for the moving-container liquid cases (F4 tilt, F4b carry, F6 transfer): a per-substep kinematic driver for
a non-fixed object on Newton, the container-frame transform, a spill tracker that tells over-the-rim spills from
leaks through the base / walls, and a free-surface plane fit.

Kinematic control on Newton (main, d9933a807): OmniGibson has no kinematic-body path on Newton, and moving a
fixed-base object rewrites its world joint frame (a teleport with zero velocity: the MPM solver sees a collider jump,
not a moving wall). So the container is a non-fixed object whose links are authored kinematic before play
(physics:kinematicEnabled -> Newton BodyFlags.KINEMATIC: huge MuJoCo armature, one-way 'staggered' MPM proxy), and
whose free joint is overwritten before EVERY physics substep (chained into the backend's pre-step callback) with the
scripted pose and the twist (COM velocity, world angular velocity) that reaches the next pose. MPM therefore sees a
collider moving with the right velocity. KinematicDriver.tracking_error() reports how far the body strayed from the
script between writes (validity check).
"""

import math

import torch as th


# ---------------------------------------------------------------- quaternions (x, y, z, w), torch float64 on CPU
def qmul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return th.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dim=-1,
    )


def qconj(q):
    return th.cat([-q[..., :3], q[..., 3:]], dim=-1)


def qmat(q):
    x, y, z, w = q.unbind(-1)
    return th.stack(
        [
            th.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            th.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            th.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        dim=-2,
    )


def qaxis(axis, angle_rad):
    a = th.as_tensor(axis, dtype=th.float64)
    a = a / a.norm()
    s = math.sin(angle_rad / 2)
    return th.tensor([a[0] * s, a[1] * s, a[2] * s, math.cos(angle_rad / 2)], dtype=th.float64)


def qangle_deg(a, b):
    d = abs(float((a * b).sum()))
    return math.degrees(2 * math.acos(max(-1.0, min(1.0, d))))


def rotation_about(pivot, axis, angle_rad, pos0, quat0):
    """Pose after rotating a body at (pos0, quat0) by @angle_rad about the world line through @pivot along @axis."""
    qr = qaxis(axis, angle_rad)
    pivot = th.as_tensor(pivot, dtype=th.float64)
    pos = pivot + qmat(qr) @ (pos0 - pivot)
    return pos, qmul(qr, quat0)


# ---------------------------------------------------------------- kinematic driver
class KinematicDriver:
    """Drive a NON-fixed object's root body along pose_fn(t) -> (pos (3,), quat xyzw (4,)) [world, root link frame,
    float64 tensors]. t is the time since install() in seconds, advanced by the physics dt at every substep.

    The body must be made kinematic before play (make_kinematic_before_play()). Each substep the body sits at
    pose(t) and carries the twist towards pose(t + dt): MPM gets it as a collider at that pose moving with that
    velocity (staggered proxy: end pose = start pose for a kinematic body, end velocity = the written twist)."""

    def __init__(self, obj):
        import omnigibson as og

        self.obj = obj
        self.backend = og.sim.physics_backend
        self.dt = og.sim.get_physics_dt()
        self.pose_fn = None
        self.t = 0.0
        self._model_id = None
        self._orig_cb = None
        self._installed = False
        self.n_applied = 0
        self.err_pos_max = 0.0
        self.err_ang_max = 0.0
        self.last_cmd = None

    @staticmethod
    def make_kinematic_before_play(obj):
        """Author physics:kinematicEnabled=True on the object's ROOT link (sim stopped; Newton allows only bodies
        jointed to the world to be kinematic, the other links hang off it with fixed joints). Newton's USD importer turns it
        into BodyFlags.KINEMATIC: MuJoCo gives the body a 1e10 armature (forces and gravity do not move it, it keeps
        the velocity it is given) and the coupled solver hands it to MPM as a 'staggered' proxy with its end pose
        and end velocity, without two-way feedback. Without this, the free body is a lagged two-way proxy: inside
        each MPM substep the water's weight accelerates the (light) pot proxy down and the water falls through it
        (measured: 100% of the water left a driven, non-kinematic stockpot within 0.3 s)."""
        import omnigibson as og
        from pxr import Sdf

        with og.sim.editing_usd():
            obj.root_link.prim.CreateAttribute("physics:kinematicEnabled", Sdf.ValueTypeNames.Bool).Set(True)
        # OmniGibson's RigidContactAPI asserts every contact-reporting RigidDynamicPrim is a DYNAMIC Newton body; take
        # the (now kinematic) root link out of contact reporting (its contacts are not used by these cases).
        og.sim.physics_backend._contact_reporting_paths.discard(obj.root_link.prim_path)

    def is_kinematic(self):
        import newton

        self._resolve()
        return bool(int(self.backend._model.body_flags.numpy()[self.body]) & int(newton.BodyFlags.KINEMATIC))

    def _resolve(self):
        import newton

        m = self.backend._model
        if self._model_id == id(m):
            return
        self._model_id = id(m)
        self.body = self.backend._path_body_map[self.obj.root_link.prim_path]
        jc, jt = m.joint_child.numpy(), m.joint_type.numpy()
        self.q0 = self.qd0 = None
        for j in range(m.joint_count):
            if jc[j] == self.body and jt[j] == int(newton.JointType.FREE):
                self.q0, self.qd0 = int(m.joint_q_start.numpy()[j]), int(m.joint_qd_start.numpy()[j])
                break
        if self.q0 is None:
            raise RuntimeError("KinematicDriver: the object's root body has no free joint (is it fixed_base?)")
        self.com_local = th.as_tensor(m.body_com.numpy()[self.body], dtype=th.float64)

    def install(self, pose_fn):
        """Start following @pose_fn (t restarts at 0). Re-installing only swaps the trajectory."""
        self.pose_fn = pose_fn
        self.t = 0.0
        self.last_cmd = None
        if self._installed:
            return
        self._installed = True
        self._orig_cb = self.backend._pre_step_cb

        def cb():
            self.apply()
            if self._orig_cb is not None:
                self._orig_cb()

        self._cb = cb
        self.backend._pre_step_cb = cb

    def uninstall(self):
        if self._installed:
            self._replaced = self.backend._pre_step_cb is not self._cb
            self.backend._pre_step_cb = self._orig_cb
            self._installed = False

    def intact(self):
        """True if the drive ran uninterrupted: its pre-step callback was still the backend's when checked (or when
        uninstall() ran). False if something replaced it (OmniGibson re-sets the callback on play): the drive would
        have stopped silently. None if it was never installed."""
        if self._installed:
            return self.backend._pre_step_cb is self._cb
        if not hasattr(self, "_replaced"):
            return None
        return not self._replaced

    def current_pose(self):
        """(pos, quat) of the driven object at the current PHYSICS time: pose_fn(t), the pose the next substep will
        write. After og.sim.step() the particles have been integrated through every substep, while the body pose read
        back from the simulator is the one written before the last substep (one substep behind); use this, not
        obj.get_position_orientation(), to map particles into the moving container's frame. Before install(): the
        body pose."""
        if self.pose_fn is None:
            p, q = self.obj.get_position_orientation()
            return p.double().cpu(), q.double().cpu()
        p, q = self.pose_fn(self.t)
        return th.as_tensor(p, dtype=th.float64), th.as_tensor(q, dtype=th.float64)

    def _com(self, pos, quat):
        return pos + qmat(quat) @ self.com_local

    def apply(self):
        """Write pose(t) and the twist that reaches pose(t + dt) into the free joint, then FK."""
        import newton

        from omnigibson.physics_backends.newton_backend import _wp_to_torch

        self._resolve()
        # tracking error: Newton integrates no kinematic DOF (MuJoCo mocap body; the solver copies the input joint
        # coordinates and velocities to the output), so the body must still be exactly where it was written last
        # substep; anything else means something else moved it.
        if self.last_cmd is not None:
            jq = _wp_to_torch(self.backend._state_0.joint_q)
            p_now = jq[self.q0 : self.q0 + 3].double().cpu()
            q_now = jq[self.q0 + 3 : self.q0 + 7].double().cpu()
            p_want, q_want = self.last_cmd
            self.err_pos_max = max(self.err_pos_max, float((p_now - p_want).norm()))
            self.err_ang_max = max(self.err_ang_max, qangle_deg(q_now / q_now.norm(), q_want))
        p0, q0 = self.pose_fn(self.t)
        p1, q1 = self.pose_fn(self.t + self.dt)
        v = (self._com(p1, q1) - self._com(p0, q0)) / self.dt
        dq = qmul(q1, qconj(q0))
        if dq[3] < 0:
            dq = -dq
        ang = 2 * math.atan2(float(dq[:3].norm()), float(dq[3]))
        w = (dq[:3] / dq[:3].norm() * ang / self.dt) if ang > 1e-12 else th.zeros(3, dtype=th.float64)
        st = self.backend._state_0
        jq, jqd = _wp_to_torch(st.joint_q), _wp_to_torch(st.joint_qd)
        jq[self.q0 : self.q0 + 3] = p0.to(jq)
        jq[self.q0 + 3 : self.q0 + 7] = q0.to(jq)
        jqd[self.qd0 : self.qd0 + 3] = v.to(jqd)
        jqd[self.qd0 + 3 : self.qd0 + 6] = w.to(jqd)
        newton.eval_fk(self.backend._model, st.joint_q, st.joint_qd, st)
        self.backend._bvh_dirty = True
        self.last_cmd = (p0, q0)
        self.t += self.dt
        self.n_applied += 1

    def tracking_error(self):
        return {"pos_m_max": self.err_pos_max, "ang_deg_max": self.err_ang_max, "substeps": self.n_applied}


# ---------------------------------------------------------------- container frame
def to_reference_frame(p, pos, quat, pos0, quat0):
    """Map world points @p (N, 3) seen by a container at (pos, quat) into where they would be if the container were
    at its reference pose (pos0, quat0) (where scene.Container measured its geometry). float64 math, float32 result,
    as scene.Container.to_ref (prefer that: c.to_ref(p, pose=(pos, quat)))."""
    R = qmat(th.as_tensor(quat, dtype=th.float64))
    R0 = qmat(th.as_tensor(quat0, dtype=th.float64))
    local = (p.double() - th.as_tensor(pos, dtype=th.float64)) @ R  # R^T (p - pos), row form
    return (local @ R0.T + th.as_tensor(pos0, dtype=th.float64)).float()


class SpillTracker:
    """Per-particle fate against a Container measured at its reference pose; positions in an explicit frame
    (update(p_ref) / update(p_world=..., pose=...)). In / out uses the container's interior region (scene.Container.region:
    OmniGibson's interior test widened horizontally by the particle radius, not downward; fluid review X-1).
    Classifies the first exit after a particle has been inside, at the interpolated crossing point (X-13):
        over_rim  it was over the opening (above the interior top within the footprint, or z >= z_rim - r_p) at some
                  point since it entered, or crossed out at/above the interior top: a pour / spill
        bottom    crossed out below the interior floor of its column within the footprint (into / through the base)
        walls     anything else: through a side wall
    Never-inside particles that are escaped count as 'missed'. Also records, per particle, the value of a user tag
    (e.g. the tilt angle or time) at the moment of exit."""

    NAMES = {1: "bottom", 2: "walls", 3: "over_rim"}

    def __init__(self, container, particle_radius):
        self.c = container
        self.rp = particle_radius
        self.n = 0
        self.entered = th.zeros(0, dtype=th.bool)
        self.rimmed = th.zeros(0, dtype=th.bool)
        self.cls = th.zeros(0, dtype=th.int8)
        self.tag = th.zeros(0)
        self.inside = th.zeros(0, dtype=th.bool)
        self.escaped = th.zeros(0, dtype=th.bool)
        self.last_p = None

    def update(self, p_ref=None, tag=0.0, *, p_world=None, pose=None):
        """Positions in an EXPLICIT frame: p_ref (positional or keyword: already in the reference frame, e.g.
        c.to_ref(p, pose=drv.current_pose())) or p_world= (+ pose=, default the container's pose_now()). Same
        contract as particles.ExitTracker.update."""
        from _lib.particles import crossing_points

        p_ref = self.c.map_points(p_world=p_world, p_ref=p_ref, pose=pose)
        if p_ref.shape[0] > self.n:
            g = p_ref.shape[0] - self.n
            self.entered = th.cat([self.entered, th.zeros(g, dtype=th.bool)])
            self.rimmed = th.cat([self.rimmed, th.zeros(g, dtype=th.bool)])
            self.cls = th.cat([self.cls, th.zeros(g, dtype=th.int8)])
            self.tag = th.cat([self.tag, th.full((g,), float("nan"))])
            if self.last_p is not None:
                self.last_p = th.cat([self.last_p, th.full((g, 3), float("nan"))])
            self.n = p_ref.shape[0]
        p_ref = p_ref.float()
        r, z, inside, above, escaped = self.c.region(p_ref, self.rp)
        self.entered |= inside
        self.rimmed |= self.entered & self.c.over_opening(r, z, above, self.rp)
        new = self.entered & ~inside & escaped & (self.cls == 0)
        if new.any():
            idx = th.nonzero(new).squeeze(1)
            cur = p_ref[idx]
            if self.last_p is not None:
                prev = self.last_p[idx]
                ok = th.isfinite(prev).all(dim=1)
                prev = th.where(ok.unsqueeze(1), prev, cur)
                cross = crossing_points(lambda q: self.c.region(q, self.rp)[4], prev, cur)
            else:
                cross = cur
            rc = th.sqrt((cross[:, 0] - self.c.cx) ** 2 + (cross[:, 1] - self.c.cy) ** 2)
            zc = cross[:, 2]
            cls = th.where(
                self.rimmed[idx] | (zc >= self.c.top_z),
                th.tensor(3, dtype=th.int8),
                th.where(
                    (zc < self.c.floor_at(cross) + 0.5 * self.c.GRID_Z) & (rc < self.c.R),
                    th.tensor(1, dtype=th.int8),
                    th.tensor(2, dtype=th.int8),
                ),
            )
            self.cls[idx] = cls
            self.tag[idx] = float(tag)
        self.inside, self.escaped = inside, escaped
        self.last_p = p_ref

    def counts(self):
        """Cumulative exits (a particle counts from its first exit on, even if it falls back in)."""
        return {name: int((self.cls == k).sum()) for k, name in self.NAMES.items()}

    def buckets(self):
        ins = self.inside
        out = {"in_container": int(ins.sum())}
        for k, name in self.NAMES.items():
            out[name] = int(((self.cls == k) & ~ins).sum())
        out["above"] = int((~ins & ~self.escaped & (self.cls == 0)).sum())
        out["missed"] = int((~self.entered & ~ins & self.escaped).sum())
        out["unaccounted"] = int(ins.shape[0]) - sum(out.values())
        return out

    def first_tag_reaching(self, k, count):
        """Smallest tag at which the cumulative number of class-@k exits reached @count (None if never)."""
        t = self.tag[self.cls == k]
        t = t[th.isfinite(t)]
        if t.numel() < count or count <= 0:
            return None
        return float(th.sort(t).values[count - 1])

    def colour_index(self):
        """0 in container, 1 bottom, 2 walls, 3 over_rim, 4 other: by FINAL state (for recorder.render)."""
        col = th.zeros(self.n, dtype=th.long)
        for k in (1, 2, 3):
            col[(self.cls == k) & ~self.inside] = k
        col[(self.cls == 0) & ~self.inside] = 4
        return col


# ---------------------------------------------------------------- free surface
def fit_surface_plane(p_ref, mask, cx, cy, r_max, bin_m):
    """Fit z = a x + b y + c to the TOP particle of every (bin_m x bin_m) column within @r_max of the axis.
    Returns dict(slope_x=a, slope_y=b, n_columns, rms_m) or None when fewer than 6 columns."""
    q = p_ref[mask]
    if q.shape[0] < 6:
        return None
    x, y, z = q[:, 0] - cx, q[:, 1] - cy, q[:, 2]
    keep = (x * x + y * y) < r_max * r_max
    x, y, z = x[keep], y[keep], z[keep]
    if x.numel() < 6:
        return None
    ix = th.floor(x / bin_m).long()
    iy = th.floor(y / bin_m).long()
    key = (ix - ix.min()) * 100000 + (iy - iy.min())
    uniq, inv = th.unique(key, return_inverse=True)
    top = th.full((uniq.numel(),), -1e9).scatter_reduce(0, inv, z, reduce="amax")
    # column centre
    cxs = th.zeros(uniq.numel()).scatter_reduce(0, inv, (ix.float() + 0.5) * bin_m, reduce="mean", include_self=False)
    cys = th.zeros(uniq.numel()).scatter_reduce(0, inv, (iy.float() + 0.5) * bin_m, reduce="mean", include_self=False)
    if uniq.numel() < 6:
        return None
    A = th.stack([cxs, cys, th.ones_like(cxs)], dim=1).double()
    sol = th.linalg.lstsq(A, top.double().unsqueeze(1)).solution.squeeze(1)
    res = A @ sol - top.double()
    return {
        "slope_x": float(sol[0]),
        "slope_y": float(sol[1]),
        "n_columns": int(uniq.numel()),
        "rms_m": float(res.pow(2).mean().sqrt()),
    }
