# Generated from physics_suite/framework/rigid.py by tools/sync_to_repo.py; edit the source.
# source sha256: 67441135caf9136b
"""Rigid-body helpers shared by the R cases: support (table / floor), pose tracking, framing camera."""

import math

import torch as th

from _lib import rgb as RGB
from _lib import scene as S
from _lib.case import NotMeasured

TABLE = ("breakfast_table", "skczfi")  # the table tests/conftest.py uses (top 0.50 x 1.19 m, 0.48 m high)
SUPPORTS = ("floor", "table")


def add_support(env, support):
    """Build the fixed support while the sim is stopped. Returns {type, top_z_m, center_xy, [model], _obj}."""
    if support not in SUPPORTS:
        raise ValueError(f"support must be one of {SUPPORTS}, got {support!r}")
    if support == "floor":
        return {"type": "floor", "top_z_m": 0.0, "center_xy": [0.0, 0.0], "_obj": None}
    cat, model = TABLE
    obj = S.add_object(env, "table", cat, model, position=(0.0, 0.0, 1.0), fixed_base=True)
    lo, hi = [t.float().cpu() for t in obj.aabb]
    pos = obj.get_position_orientation()[0].float().cpu()
    obj.set_position_orientation(position=pos - th.tensor([0.0, 0.0, lo[2].item()]))  # feet on the floor
    lo, hi = [t.float().cpu() for t in obj.aabb]
    return {
        "type": "table",
        "model": f"{cat}/{model}",
        "top_z_m": hi[2].item(),
        "center_xy": [(lo[0] + hi[0]).item() / 2, (lo[1] + hi[1]).item() / 2],
        "top_extent_xy_m": [(hi[0] - lo[0]).item(), (hi[1] - lo[1]).item()],
        "_obj": obj,
    }


def quat_angle_deg(q0, q1):
    """Rotation angle between two (x, y, z, w) quaternions, in float64 via the relative quaternion (2 acos|q0.q1| on
    float32 input has a ~0.05 deg noise floor)."""
    x0, y0, z0, w0 = [float(v) for v in q0]
    x1, y1, z1, w1 = [float(v) for v in q1]
    # r = conj(q0) * q1
    rw = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    rx = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
    ry = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1
    rz = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1
    return math.degrees(2 * math.atan2(math.sqrt(rx * rx + ry * ry + rz * rz), abs(rw)))


def tilt_from_quat_deg(q):
    x, y, z, w = q.tolist()
    zz = 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


def poses(objs):
    """(N, 3) positions and (N, 4) quaternions (x, y, z, w) on the CPU."""
    ps, qs = [], []
    for o in objs:
        p, q = o.get_position_orientation()
        ps.append(p.float().cpu())
        qs.append(q.float().cpu())
    return th.stack(ps), th.stack(qs)


def lin_speeds(objs):
    return th.tensor([o.get_linear_velocity().float().cpu().norm().item() for o in objs])


def bottoms(objs):
    return th.tensor([o.aabb[0][2].float().cpu().item() for o in objs])


def union_aabb(objs):
    los = th.stack([o.aabb[0].float().cpu() for o in objs])
    his = th.stack([o.aabb[1].float().cpu() for o in objs])
    return los.min(dim=0).values, his.max(dim=0).values


def aim_at_objects(rgb, objs, elevation_deg=30.0, azimuth_deg=20.0, fill=0.7, aim_frac=0.35):
    """Point the viewer camera at the union AABB of @objs from (@azimuth, @elevation) so that the group spans about
    @fill of the frame (bounding-sphere fit against the smaller of the horizontal / vertical field of view)."""
    if not rgb.enabled:
        return None
    import omnigibson as og

    lo, hi = union_aabb(objs)
    target = ((lo + hi) / 2).tolist()
    target[2] = lo[2].item() + aim_frac * (hi - lo)[2].item()  # aim height within the group's AABB
    radius = 0.5 * (hi - lo).norm().item()
    cam = og.sim.viewer_camera
    try:
        hfov = 2 * math.atan(cam.horizontal_aperture / (2 * cam.focal_length))
    except Exception:  # noqa: BLE001
        hfov = math.radians(60)
    vfov = 2 * math.atan(math.tan(hfov / 2) * rgb.height / rgb.width)
    # The group is a wide, flat cloud: fit its projected horizontal size to the horizontal fov and its height
    # (seen from above at @elevation) to the vertical fov, take the farther of the two.
    span_h = max((hi - lo)[:2].tolist())
    span_v = (hi - lo)[2].item() * math.cos(math.radians(elevation_deg)) + min((hi - lo)[:2].tolist()) * math.sin(
        math.radians(elevation_deg)
    )
    d_h = (span_h / fill) / (2 * math.tan(hfov / 2))
    d_v = (span_v / fill) / (2 * math.tan(vfov / 2))
    dist = max(d_h, d_v, 0.3) + 0.5 * min((hi - lo)[:2].tolist())
    eye = RGB.orbit_eye(target, dist, azimuth_deg, elevation_deg)
    rgb.aim(eye, target)
    return {
        "eye": list(eye),
        "target": target,
        "distance_m": dist,
        "hfov_deg": math.degrees(hfov),
        "bounding_radius_m": radius,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Reference-run hygiene (TEST_PLAN section 4.8): the same contact material on every backend, PhysX sleeping optional.


def bind_material(objs, mu, path="/World/rigid_suite_mat", restitution=0.0):
    """Bind one UsdPhysics material (static = dynamic friction @mu, @restitution) to every collision mesh of @objs
    (sim stopped). Both backends read it from USD at play, so PhysX and Newton see the same coefficients.
    Returns the number of meshes bound."""
    import omnigibson as og
    from omnigibson.utils.usd_utils import PhysicsMaterial

    # Created inside editing_usd(): PrimitiveObject(link_physics_materials=...) trips the USD edit guard otherwise.
    with og.sim.editing_usd():
        mat = PhysicsMaterial(
            path, static_friction=float(mu), dynamic_friction=float(mu), restitution=float(restitution)
        )
    n = 0
    for o in objs:
        for link in o.links.values():
            for mesh in link.collision_meshes.values():
                mesh.apply_physics_material(mat)
                n += 1
    return n


def material_report(objs):
    """Bound friction per object (USD) and, on Newton, the friction of its imported shapes."""
    try:
        from cases import _rigid_extra as RX
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}
    out = {}
    for o in objs:
        rec = {}
        try:
            u = RX.usd_friction(o)
            rec["usd_static"] = sorted({x.get("static") for x in u if x.get("static") is not None})
            rec["usd_unbound_meshes"] = sum(1 for x in u if x.get("material") is None)
        except Exception as e:  # noqa: BLE001
            rec["usd_error"] = repr(e)
        try:
            nm = RX.newton_shape_mu(o)
            if nm is not None:
                rec["newton_mu"] = sorted(set(round(x, 4) for x in nm.get("mu", [])))
        except Exception as e:  # noqa: BLE001
            rec["newton_error"] = repr(e)
        out[o.name] = rec
    return out


def set_physx_sleep(objs, enabled):
    """PhysX only (no-op elsewhere): sleep threshold 0 on every object disables sleeping, so a reference run cannot
    pass just because its bodies were put to sleep. Call it with the sim STOPPED and OUTSIDE any og.sim.editing_usd()
    block (the setter opens its own; nesting asserts). A threshold written after play() may not reach PhysX; r1/r2 call
    it before play (and again after, harmless) and verify with asleep_report() at the end: in r1_rest_1202_0348 /
    r2_stack_1202_0355 no body was asleep and poses kept changing every sample of the last 10 s (with sleeping on they
    are frozen, drift exactly 0). Returns what was applied."""
    from omnigibson.macros import gm

    if gm.PHYSICS_BACKEND != "physx":
        return {"applied": False, "reason": f"{gm.PHYSICS_BACKEND} has no sleeping"}
    if enabled:
        return {"applied": False, "reason": "sleeping left on (PhysX default)"}
    n, errors = 0, []
    for o in objs:
        try:
            o.sleep_threshold = 0.0  # the setter opens its own editing_usd() context
            n += 1
        except Exception as e:  # noqa: BLE001
            errors.append(f"{o.name}: {e!r}")
    return {"applied": n > 0, "objects": n, "errors": errors[:5]}


def asleep_report(objs):
    """Which bodies the backend reports asleep (PhysX); None where the query fails."""
    import omnigibson as og

    out = {}
    for o in objs:
        try:
            out[o.name] = bool(og.sim.physics_backend.is_asleep(o.root_link.prim_path))
        except Exception:  # noqa: BLE001
            out[o.name] = None
    return out


def first_step_overlap(p_before, p_after, tol=0.001):
    """Construction check from the first physics step: free fall only moves a body down; a body that was placed
    overlapping another is pushed up or sideways. Returns (ok, per-item {up_mm, side_mm})."""
    d = p_after - p_before
    up = d[:, 2].clamp(min=0)
    side = d[:, :2].norm(dim=1)
    ok = bool((up <= tol).all() and (side <= tol).all())
    return ok, [
        {"up_mm": round(1000 * up[i].item(), 3), "side_mm": round(1000 * side[i].item(), 3)} for i in range(len(d))
    ]


class WindowStats:
    """Motion statistics of k bodies over a time window, from poses only (TEST_PLAN 4.6c: speed is net displacement
    over a window, not a per-step finite difference):
        net_rate   max over the window of |p(t) - p(t - W)| / W   (W = @w_steps steps)
        step_speed max per-step |p(t) - p(t - dt)| / dt          (jitter, informational)
        rms        RMS deviation of the position from its window mean (jitter amplitude)
        creep      |slope| of a least-squares line p(t) over the window (slow monotone drift rate)
    """

    def __init__(self, k, dt, w_steps):
        self.dt, self.w = dt, max(1, int(w_steps))
        self.hist = []
        self.net_rate = th.zeros(k, dtype=th.float64)
        self.step_speed = th.zeros(k, dtype=th.float64)
        self.n = 0
        self.st = 0.0
        self.stt = 0.0
        self.sp = th.zeros(k, 3, dtype=th.float64)
        self.spp = th.zeros(k, dtype=th.float64)
        self.stp = th.zeros(k, 3, dtype=th.float64)
        self.p_ref = None

    def update(self, t, p):
        p = p.double()
        if self.p_ref is None:
            self.p_ref = p.clone()  # centre the sums to keep float64 cancellation harmless
        x = p - self.p_ref
        if self.hist:
            self.step_speed = th.maximum(self.step_speed, (p - self.hist[-1]).norm(dim=1) / self.dt)
        self.hist.append(p)
        if len(self.hist) > self.w:
            old = self.hist.pop(0)
            self.net_rate = th.maximum(self.net_rate, (p - old).norm(dim=1) / (self.w * self.dt))
        self.n += 1
        self.st += t
        self.stt += t * t
        self.sp += x
        self.spp += (x * x).sum(dim=1)
        self.stp += t * x

    def rms(self):
        if self.n == 0:
            return NotMeasured("no samples in the window")
        mean = self.sp / self.n
        return (self.spp / self.n - (mean * mean).sum(dim=1)).clamp(min=0).sqrt()

    def creep(self):
        if self.n < 2:
            return NotMeasured("fewer than 2 samples in the window")
        var_t = self.stt / self.n - (self.st / self.n) ** 2
        if var_t <= 0:
            return NotMeasured("all samples at the same time")
        cov = self.stp / self.n - (self.st / self.n) * (self.sp / self.n)
        return (cov / var_t).norm(dim=1)


class BlockJitter:
    """In-place jitter amplitude of k bodies: the scored poses are cut into consecutive blocks of @w_steps steps, the
    position variance about each block's own mean is taken (so slow creep over the run does not count as jitter), and
    rms() returns sqrt(mean block variance) per body in metres. Incomplete trailing blocks are ignored."""

    def __init__(self, k, w_steps):
        self.w = max(2, int(w_steps))
        self.buf = []
        self.var_sum = th.zeros(k, dtype=th.float64)
        self.var_max = th.zeros(k, dtype=th.float64)
        self.blocks = 0

    def update(self, p):
        self.buf.append(p.double())
        if len(self.buf) == self.w:
            x = th.stack(self.buf)  # (w, k, 3)
            var = ((x - x.mean(dim=0)) ** 2).sum(dim=2).mean(dim=0)
            self.var_sum += var
            self.var_max = th.maximum(self.var_max, var)
            self.blocks += 1
            self.buf = []

    def rms(self):
        if self.blocks == 0:
            return NotMeasured(f"no complete block of {self.w} steps")
        return (self.var_sum / self.blocks).sqrt()

    def rms_max_block(self):
        if self.blocks == 0:
            return NotMeasured(f"no complete block of {self.w} steps")
        return self.var_max.sqrt()
