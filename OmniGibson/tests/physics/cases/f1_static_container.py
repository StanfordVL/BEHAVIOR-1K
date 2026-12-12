# Generated from physics_suite/cases/f1_static_container.py by tools/sync_to_repo.py; edit the source.
# source sha256: 0e90d63590864645
"""F1: a container pre-filled with water sits still (TEST_PLAN.md section 6, F1).

Requirement: 325 BDDL tasks start with (filled <container> <fluid>). That water must stay in, keep its shape,
and keep Filled true for the whole task.

Scene: empty scene, the container (non-fixed) rests on a support (default: the table, as TEST_PLAN F1 specifies). Water is placed on a cubic lattice
(spacing 2r) filling @fill of the container's interior volume from the bottom up, using OmniGibson's own interior
test, so the true fill fraction n (2r)^3 / V_interior is known exactly. Zero initial velocity. Then wait @duration.
@fill is a fraction or "full" (every lattice point that passes; what Filled.set_value(True) gives a BEHAVIOR task).

@spawn_clearance (default "contact"): lattice points whose particle would overlap a collider are dropped, as
Filled.set_value -> generate_particles_from_link(check_contact=True) does (sphere of the particle contact radius,
1.68 r for water). Without it the lattice put water inside the container's walls (PhysX launched such particles
metres away in the first step; the Kit render showed water through the pot wall at t = 0). Consequence: 90% fill is
not constructible (stockpot: 2077 of 2830 lattice points are clear = 73%; bowl: 37 of 92 = 44%), so the plans use
"full". "radius" tests only the particle's own sphere (r), "none" = the old lattice (interior test only).

@support:
    floor     the floor plane. Water that went through the base spreads along the floor, so the
              bottom / walls split of the exit tracker is ambiguous there.
    pedestal  a fixed narrow box (@pedestal_width square, default min(8 cm, half the container width); top at
              @pedestal_height). Anything leaking through the base falls straight down, so bottom and wall leaks
              separate cleanly.
    table     (default) a fixed breakfast_table (skczfi) standing on the floor; the container sits at the centre of
              its top.

In / out of the container: _lib.particles.ExitTracker on the interior region (OmniGibson's own interior test,
widened horizontally by the particle radius, not downward), following the container's pose. Water whose centre is
below the interior floor is in / under the base: a bottom leak, whatever supports the container.

G1 (leak) is a COUNT, 0 particles (decision 2026-12-03): the number of particles out of the container by any path
(bottom / walls / over_rim exits not back inside + never inside), the maximum over EVERY scored step. The radius band
of the interior test is measurement tolerance, not a leak allowance; the old 0.5% budget (leak_fraction, worst over
the last @window_s) is info only. Other G metrics are windowed (the worst value over the last @window_s seconds), not
end snapshots. Filled / Contains are
read every step.

@control (negative control, TEST_PLAN 4.9):
    none         normal run
    leak_inject  additionally spawn ceil(@inject_fraction * n) particles @inject_offset outside the container wall
                 (never inside): a leak of that size that the case must report (G1 must FAIL). The validity checks
                 cover only the real fill. Exercises only the tracker's 'missed' bucket.
    sink_inject  at @inject_t, ceil(@inject_fraction * n) particles that are inside (the lowest, nearest the axis) are
                 moved straight down to 10 cm under the container's bottom, inside its footprint, at zero velocity
                 (under the table top / pedestal top they fall free): water that was inside and left through the
                 base. Exercises the exit path (to_ref, interior region, crossing interpolation, 'bottom' class,
                 sticky bucket, window): G1 must FAIL (fluid review M10).
Tracker self-test (apparatus rule A:tracker_self_test, every run, CPU only): synthetic particles inside on the interior
floor that move into the middle of the base must be classified 'bottom' and counted as lost (the historical bug: water
sunk into the base counted as retained).
"""

import time

import torch as th

from _lib import mpm_debug as MD
from _lib import particles as P
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import scene as S
from _lib.case import case, is_not_measured
from _lib.variants import current_voxel

CONTAINERS = {"stockpot": ("stockpot", "dcleem"), "bowl": ("bowl", "ajzltc")}
TABLE = ("breakfast_table", "skczfi")  # the table tests/conftest.py uses
SUPPORTS = ("floor", "pedestal", "table")


def _add_support(env, container_obj, prm):
    """Build the fixed support (sim stopped) and put the container on it. Returns the support's info dict
    (type, top_z, bounds for the video) or None for the floor (container left at the original drop height)."""
    support = prm["support"]
    if support not in SUPPORTS:
        raise ValueError(f"support must be one of {SUPPORTS}, got {support!r}")
    if support == "floor":
        return None
    if support == "pedestal":
        lo, hi = [t.float().cpu() for t in container_obj.aabb]
        width = prm.get("pedestal_width") or min(0.08, 0.5 * min((hi - lo)[:2].tolist()))
        height = prm["pedestal_height"]
        obj = S.add_box(env, "pedestal", (width, width, height), (0.0, 0.0, height / 2), fixed_base=True)
        top, xy = height, (0.0, 0.0)
        info = {"type": "pedestal", "width_m": width, "height_m": height}
    else:
        cat, model = TABLE
        obj = S.add_object(env, "table", cat, model, position=(0.0, 0.0, 1.0), fixed_base=True)
        lo, hi = [t.float().cpu() for t in obj.aabb]
        pos = obj.get_position_orientation()[0].float().cpu()
        obj.set_position_orientation(position=pos - th.tensor([0.0, 0.0, lo[2].item()]))  # feet on the floor
        lo, hi = [t.float().cpu() for t in obj.aabb]
        top, xy = hi[2].item(), ((lo[0] + hi[0]).item() / 2, (lo[1] + hi[1]).item() / 2)
        info = {"type": "table", "model": f"{cat}/{model}"}
    S.place_on(container_obj, top, xy)
    info.update({"top_z_m": top, "center_xy": list(xy), "_obj": obj})
    return info


def _collider_profile(c, support):
    """Base / wall thickness of the container (and the support top) as the MPM collider meshes have them, by ray
    casting (debugging aid: the slab test F0 shows MPM water passes through colliders thinner than ~0.2-0.4 voxel)."""
    import omnigibson as og

    try:
        backend = og.sim.physics_backend
        info = MD.colliders(backend)
        if "error" in info:
            return info
        out = {
            "colliders": [
                {k: x[k] for k in ("id", "body", "n_points", "aabb_lo", "aabb_hi")} for x in info["colliders"]
            ]
        }
        cid = MD.find_collider(info, c.lo.tolist(), c.hi.tolist(), tol=0.01)
        out["container_collider_id"] = cid
        if cid is not None:
            h = c.z_rim - c.z_bot
            out["container"] = MD.thickness_profile(
                backend,
                cid,
                c.cx,
                c.cy,
                c.z_rim + 0.05,
                radii=[f * c.inner_R for f in (0.0, 0.25, 0.5, 0.75, 0.9)],
                heights=[c.z_bot + f * h for f in (0.05, 0.1, 0.25, 0.5, 0.75)],
                x_far=c.R + 0.1,
            )
        if support and support.get("bounds"):
            sid = MD.find_collider(info, support["bounds"]["lo"], support["bounds"]["hi"], tol=0.01)
            out["support_collider_id"] = sid
            if sid is not None:
                out["support"] = MD.thickness_profile(
                    backend, sid, c.cx, c.cy, support["top_z_m"] + 0.02, radii=[0.0, 0.05, 0.1], heights=[], x_far=0.0
                )
        return out
    except Exception as e:  # noqa: BLE001  diagnostics must never fail the case
        return {"error": repr(e)}


def _tracker_self_test(ctx, c, rp):
    """Apparatus check (CPU, synthetic points): water on the interior floor near the axis that moves into the middle
    of the base must be escaped, classified 'bottom', and counted as lost; points on the floor must be inside."""
    k = 5
    ang = th.arange(k, dtype=th.float32) * (2 * th.pi / k)
    rad = 0.3 * c.inner_R
    xy = th.stack([c.cx + rad * th.cos(ang), c.cy + rad * th.sin(ang)], dim=1)
    on_floor = th.cat([xy, th.full((k, 1), c.floor_z + rp)], dim=1)
    in_base = th.cat([xy, th.full((k, 1), 0.5 * (c.z_bot + c.floor_z))], dim=1)
    trk = P.ExitTracker(c, particle_radius=rp)
    trk.update(p_ref=on_floor)
    inside0 = int(trk.last_inside.sum())
    trk.update(p_ref=in_base)
    b = trk.buckets()
    lost = trk.lost_fraction()
    ok = inside0 == k and b["bottom"] == k and lost == 1.0
    ctx.apparatus(
        "tracker_self_test",
        ok,
        {
            "inside_on_floor": inside0,
            "buckets_after_moving_into_base": b,
            "lost_fraction": lost,
            "base_mid_z_m": 0.5 * (c.z_bot + c.floor_z),
            "floor_z_m": c.floor_z,
        },
    )


def _leaked_details(c, tracker, pts, p_end, leak_steps, dt, n_fill, k=12):
    """Diagnostics for the leak count (I): the first @k particles out of the container at the end: index, spawn
    position, distance of the spawn centre to the nearest collision-mesh triangle (USD collision meshes, object frame),
    exit class, exit height above the interior floor, time first seen out, end position. Water injected by a control
    (index >= n_fill) is marked."""
    b_ins = tracker.last_inside
    out = th.nonzero(~b_ins & ((tracker.exit_cls > 0) | ~tracker.entered)).squeeze(1)
    res = {"n": int(out.numel()), "first": []}
    if out.numel() == 0:
        return res
    sel = out[:k]
    try:
        geo = P.container_meshes_object_frame(c)
        t, R = P._pose_np(c.obj)
        q = (pts[sel].double().numpy() - t) @ R
        _, dmin = P.clear_of_meshes(q, geo["collision"], 0.0)
        dmin = dmin.tolist()
    except Exception as e:  # noqa: BLE001  diagnostics only
        dmin = [repr(e)] * int(sel.numel())
    names = {0: "never_inside", 1: "bottom", 2: "walls", 3: "over_rim"}
    for j, i in enumerate(sel.tolist()):
        res["first"].append(
            {
                "idx": i,
                "injected": i >= n_fill,
                "spawn": [round(float(x), 4) for x in pts[i]],
                "spawn_dist_to_collision_mesh_m": dmin[j] if isinstance(dmin[j], str) else round(float(dmin[j]), 4),
                "exit": names[int(tracker.exit_cls[i])],
                "exit_z_above_floor_m": float(tracker.exit_z[i]),
                "first_out_t_s": None if int(leak_steps[i]) < 0 else int(leak_steps[i]) * dt,
                "end": [round(float(x), 4) for x in p_end[i]],
            }
        )
    return res


def _sink_inject(ctx, water, tracker, c, n_fill, frac):
    """sink_inject control: move the k lowest inside particles (nearest the axis first) 10 cm below the container's
    bottom, within its footprint, at zero velocity."""
    p = P.positions(water)
    ins = th.nonzero(tracker.last_inside[:n_fill]).squeeze(1)
    k = max(1, int(-(-frac * n_fill // 1)))
    if ins.numel() < k:
        ctx.info["control"] = {"type": "sink_inject", "error": f"only {ins.numel()} inside, need {k}"}
        return
    pr = tracker.last_p_ref[ins]
    rr = th.sqrt((pr[:, 0] - c.cx) ** 2 + (pr[:, 1] - c.cy) ** 2)
    order = th.argsort(pr[:, 2] * 10.0 + rr)  # lowest layer first, then nearest the axis
    idx = ins[order[:k]]
    q = p.clone()
    q[idx, 2] = c.z_bot - 0.10
    water.set_particles_position_orientation(positions=q)
    inst = water.default_particle_instancer
    try:
        v = th.as_tensor(inst.particle_velocities).clone()
        v[idx] = 0.0
        inst.particle_velocities = v
    except Exception as e:  # noqa: BLE001  (velocity write is best effort; the position move is the control)
        ctx.info["sink_inject_velocity_write"] = repr(e)
    ctx.info["control"] = {
        "type": "sink_inject",
        "n_injected": k,
        "to_z_m": c.z_bot - 0.10,
        "at_inside": int(ins.numel()),
    }


@case(
    id="f1_static_container",
    family="F",
    layer="L0",
    priority="P0",
    requirement="Pre-filled container (325 tasks: filled in :init) keeps its water, its level, and Filled for the "
    "whole task.",
    defaults={
        "container": "stockpot",
        "fill": 0.3,
        "duration": 60.0,
        "frame_every": 2,
        "series_every_s": 0.5,
        "window_s": 10.0,
        "rgb_every": 2,
        "rgb_elev": 35,
        "rgb_az": -60,
        "rgb_tint": True,
        "support": "table",
        "pedestal_height": 0.4,
        "pedestal_width": None,
        "control": "none",
        "inject_fraction": 0.02,
        "inject_offset": 0.03,
        "inject_t": 1.0,
        "spawn_clearance": "contact",
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import ContainedParticles, Contains, Filled

    prm = ctx.params
    cat, model = CONTAINERS[prm["container"]]
    env = ctx.env = S.make_env()
    obj = S.add_object(env, "container", cat, model, position=(0.0, 0.0, 0.3), abilities={"fillable": {}})
    sup = _add_support(env, obj, prm)
    og.sim.play()
    S.settle(obj, ctx, max_steps=120, name="container_settled")
    ctx.check("container_upright", S.tilt_deg(obj) < 2.0, {"tilt_deg": S.tilt_deg(obj)})
    c = S.Container(obj)
    ctx.info["container"] = c.geometry()
    boxes = []  # support outline(s) for the particle video
    if sup is None:
        ctx.info["support"] = {"type": "floor", "top_z_m": 0.0}
    else:
        sup_obj = sup.pop("_obj")
        sup["bounds"] = S.box_bounds(sup_obj)
        ctx.info["support"] = sup
        boxes = [{**sup["bounds"], "color": "#8c564b"}]
        gap = c.z_bot - sup["top_z_m"]
        ctx.check("container_on_support", abs(gap) < 0.01, {"bottom_minus_support_top_m": gap})
    pose0 = obj.get_position_orientation()
    pose0 = (pose0[0].float().cpu(), pose0[1].float().cpu())

    water = env.scene.get_system("water")
    rp = P.particle_radius(water)
    # Clear of colliders, like Filled.set_value (generate_particles_from_link(check_contact=True)) when a task samples
    # (filled ...): lattice points inside the container's collision mesh were launched metres away on PhysX.
    # @spawn_clearance: "contact" = OmniGibson's own rule (particle contact radius), "radius" = the particle's own
    # sphere (r), "none" = interior test only (pre-2026-12-02 behaviour).
    clr = {"contact": True, "radius": rp, "none": False}[prm["spawn_clearance"]]
    lat = {}
    pts, achieved = P.fill_container_lattice(
        c, water, prm["fill"], check_contact=clr, info=lat, survey_radii=(rp, float(water.particle_contact_radius))
    )
    ctx.info["lattice"] = {**lat, "spawn_clearance": prm["spawn_clearance"]}
    gen_in = c.in_volume(pts).float().mean().item()
    ctx.check("generated_inside_interior", gen_in == 1.0, {"fraction": gen_in})
    # the tracker must see every placed particle as inside before anything moves (fluid review X-2)
    trk_in = c.region(c.to_ref(pts), rp)[2].float().mean().item()
    ctx.check("generated_inside_tracker", trk_in == 1.0, {"fraction": trk_in})
    n_fill = int(pts.shape[0])
    if prm["control"] == "leak_inject":
        k = max(1, int(-(-prm["inject_fraction"] * n_fill // 1)))
        ang = th.arange(k, dtype=th.float32) * (2 * th.pi / k)
        rad = c.R + prm["inject_offset"]
        z0 = c.floor_z + rp + 2 * rp * (th.arange(k) % 3).float()
        inj = th.stack([c.cx + rad * th.cos(ang), c.cy + rad * th.sin(ang), z0], dim=1)
        ctx.info["control"] = {"type": "leak_inject", "n_injected": k, "radius_m": rad}
        pts = th.cat([pts, inj])
    elif prm["control"] not in ("none", "sink_inject"):
        raise ValueError(f"unknown control {prm['control']!r}")
    _tracker_self_test(ctx, c, rp)
    water.generate_particles(positions=pts, velocities=th.zeros_like(pts))
    n = water.n_particles
    voxel = current_voxel()
    ctx.info.update(
        {
            "particle_radius_m": rp,
            "particle_volume_m3": P.particle_volume(water),
            "n_particles": n,
            "true_fill_fraction": achieved,
            "filled_threshold": 0.2,
        }
    )
    ctx.check("all_particles_spawned", n == pts.shape[0], {"spawned": n, "requested": int(pts.shape[0])})
    ctx.begin_scoring()  # every step from here on is the physics under test (water lost in step 1 is a leak)
    og.sim.step()
    p = P.positions(water)
    ctx.info["in_interior_after_first_step"] = c.in_volume(p).float().mean().item()
    ctx.info["in_tracker_after_first_step"] = c.region(c.to_ref(p[:n_fill]), rp)[2].float().mean().item()
    if og.sim.physics_backend.__class__.__name__.lower().startswith("newton"):
        ctx.info["mpm_collider_profile"] = _collider_profile(c, ctx.info.get("support"))

    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    series_every = max(1, int(round(prm["series_every_s"] / dt)))
    inject_step = int(round(prm["inject_t"] / dt)) if prm["control"] == "sink_inject" else None
    tracker = P.ExitTracker(c, particle_radius=rp)
    tracker.update(
        pts
    )  # register the placed positions (before any step), so water lost in step 1 is a leak, not 'missed'
    tracker.update(p)
    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm["rgb_tint"],
    )
    target = (c.cx, c.cy, c.z_bot + 0.4 * (c.z_rim - c.z_bot))
    rgb.aim(
        RGB.orbit_eye(target, distance=3.2 * c.R + 0.25, azimuth_deg=prm["rgb_az"], elevation_deg=prm["rgb_elev"]),
        target,
    )
    series = {
        "t": [],
        "in_interior": [],
        "escaped": [],
        "leak": [],
        "surface_m": [],
        "height_ratio": [],
        "above_rim": [],
        "above_interior": [],
    }
    filled_bits, contains_bits = [], []  # Filled / Contains at EVERY step (TEST_PLAN F1)
    count_drift, nonfinite, step_ms = 0, 0, []
    leak_count_max = tracker.lost_count()  # after the first step (G1: COUNT, max over every scored step)
    leak_steps = th.full((n,), -1, dtype=th.long)  # step at which each particle was first seen out (diagnostics)
    leak_steps[(tracker.exit_cls > 0) | (~tracker.entered & tracker.last_escaped)] = 0
    leak_first_step = None if leak_count_max == 0 else 0
    p_prev = p
    for s in range(n_steps):
        if s == inject_step:
            _sink_inject(ctx, water, tracker, c, n_fill, prm["inject_fraction"])
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        p_prev, p = p, P.positions(water)
        count_drift = max(count_drift, abs(p.shape[0] - n))
        if p.shape[0] != n:
            break
        nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum()))
        tracker.update(p)
        t = (s + 1) * dt
        lc = tracker.lost_count()
        if lc:
            newly = th.nonzero(
                ((tracker.exit_cls > 0) | (~tracker.entered & tracker.last_escaped)) & (leak_steps < 0)
            ).squeeze(1)
            leak_steps[newly] = s + 1
        if lc > leak_count_max:
            leak_count_max = lc
            leak_first_step = s + 1 if leak_first_step is None else leak_first_step
        filled_bits.append(bool(obj.states[Filled].get_value(water)))
        contains_bits.append(bool(obj.states[Contains].get_value(water)))
        if s % series_every == 0 or s == n_steps - 1:
            cp = obj.states[ContainedParticles].get_value(water)
            pr = tracker.last_p_ref
            lvl = (
                P.water_level(pr, tracker.last_inside, c, water) if int(tracker.last_inside.sum()) >= 10 else {}
            )  # no "level" for a few particles
            foot = th.sqrt((pr[:, 0] - c.cx) ** 2 + (pr[:, 1] - c.cy) ** 2) < c.R
            series["t"].append(t)
            series["in_interior"].append(int(cp.n_in_volume) / n)
            series["escaped"].append(int(tracker.last_escaped.sum()) / n)
            series["leak"].append(tracker.lost_fraction())
            series["surface_m"].append(lvl.get("surface_m"))  # water surface above the interior floor (the level)
            series["height_ratio"].append(lvl.get("height_over_flat_reference"))
            series["above_rim"].append(int((foot & (pr[:, 2] >= c.z_rim)).sum()) / n)
            series["above_interior"].append(int(tracker.last_above.sum()) / n)
        rec.maybe(s, t, p, {"Filled": filled_bits[-1]})
        rgb.maybe(s)

    ctx.info["rgb_video"] = rgb.close()

    # ---- invariants (H) ----
    ctx.invariants = {"count_drift_max": count_drift, "nonfinite_max": nonfinite}

    # ---- metrics (G / I) ----
    b = tracker.buckets()
    pr = tracker.last_p_ref
    lvl_end = P.water_level(pr, tracker.last_inside, c, water, voxel=voxel)
    W = prm["window_s"]
    t_ = series["t"]
    w_leak = P.window_stats(t_, series["leak"], W)
    w_h = P.window_stats(t_, series["height_ratio"], W)
    w_rim = P.window_stats(t_, series["above_rim"], W)
    foot_end = th.sqrt((pr[:, 0] - c.cx) ** 2 + (pr[:, 1] - c.cy) ** 2) < c.R
    below_floor = foot_end & (pr[:, 2] < c.floor_at(pr)) & ~tracker.last_inside
    disp_m, rot_deg = c.displacement()
    # level drift: water surface at the end vs 5 s in (after the initial settling); None when either is unmeasured
    i5 = next((i for i, tt in enumerate(t_) if tt >= 5.0), 0)
    h5, h_end = series["surface_m"][i5], series["surface_m"][-1]
    drift = (h_end - h5) if (h5 is not None and h_end is not None) else None
    pose1 = obj.get_position_orientation()
    # speed from the last two positions: the PhysX particle velocity attribute is not updated by the simulation
    # (f3_pour_1202_1238 read back the spawn velocity)
    vel = (p - p_prev) / dt if p_prev.shape[0] == p.shape[0] else None
    ctx.metrics = {
        "buckets": b,
        # I (was G1): worst lost fraction (bottom + walls + over_rim + never-inside) over the last @window_s
        "leak_count_max": leak_count_max,  # G1: particles out of the container (any path), max over the run
        "leak_first_t_s": None if leak_first_step is None else leak_first_step * dt,
        "leak_fraction": w_leak["max"],
        "leak_fraction_end": tracker.lost_fraction(),
        "leak_fraction_window": w_leak,
        # G5: water above the container's rim (within the footprint), worst over the window
        "above_rim_fraction": w_rim["max"],
        "above_interior_top_fraction_end": b["above"] / n,
        "in_interior_fraction_end": series["in_interior"][-1],
        # in / under the base within one particle radius of the interior floor (part of 'bottom': shallow penetration)
        "below_floor_shallow_fraction_end": int((below_floor & (pr[:, 2] >= c.floor_at(pr) - rp)).sum()) / n,
        "below_floor_fraction_end": int(below_floor.sum()) / n,
        "water_level": lvl_end,
        # G3: worst (surface height / flat height) over the window. 0.0 when no water is left in the container to
        # measure (fewer than 10 particles left: vacuous; G1 fails such runs anyway); see height_metric_vacuous.
        "height_over_flat_reference": w_h["max"],  # NotMeasured when < 10 particles stayed inside over the window
        "height_metric_vacuous": is_not_measured(w_h),
        "height_over_flat_reference_window": w_h,
        "height_over_flat_reference_end": lvl_end.get("height_over_flat_reference"),
        "level_drift_m": drift,
        "level_drift_voxels": (drift / voxel) if (voxel and drift is not None) else None,
        "mean_speed_end_m_s": float(vel.norm(dim=1).mean()) if vel is not None and vel.shape[0] == n else None,
        "container_displacement_m": disp_m,
        "container_rotation_deg": rot_deg,
        "container_tilt_end_deg": S.tilt_deg(obj),
        # Water well below the container's resting surface: it left the container and fell off the support
        # (pedestal / table; on the floor there is nowhere to fall).
        "bottom_exit_r_over_R": tracker.exit_radius_quantiles(1),
        "fell_below_support_fraction": (int((p[:, 2] < ctx.info["support"]["top_z_m"] - 0.05).sum()) / n)
        if sup is not None
        else None,
    }
    ctx.metrics["leaked_particles"] = _leaked_details(c, tracker, pts, p, leak_steps, dt, n_fill)
    flips = lambda xs: sum(1 for a, bb in zip(xs, xs[1:]) if a != bb)  # noqa: E731
    # Truth for G2 is the placed fill (Filled is strict '>' 0.2, filled.py): the requirement is that Filled stays
    # what it was at t = 0 while the container sits still. Whether Filled tracks the CURRENT fill is S1's job.
    expected_filled = achieved > 0.2
    ctx.predicates = {
        "expected_filled": expected_filled,
        "filled_end": filled_bits[-1],
        "filled_true_fraction": sum(filled_bits) / len(filled_bits),
        "filled_matches_truth_fraction": sum(1 for v in filled_bits if v == expected_filled) / len(filled_bits),
        "filled_flips": flips(filled_bits),
        "filled_first_false_s": next(((i + 1) * dt for i, v in enumerate(filled_bits) if not v), None),
        "contains_true_fraction": sum(contains_bits) / len(contains_bits),
        "contains_flips": flips(contains_bits),
        "sampled_every_step": True,
    }
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.info["series"] = series
    ctx.state_arrays = {
        "particles": p.numpy(),
        "container_pos": pose1[0].float().cpu().numpy(),
        "container_quat": pose1[1].float().cpu().numpy(),
    }
    from omnigibson.macros import gm

    where = ("" if sup is None else f" on {sup['type']}") + ("" if prm["control"] == "none" else f" [{prm['control']}]")
    title = f"F1 {prm['container']}{where} fill={prm['fill']} {gm.PHYSICS_BACKEND} voxel={voxel}"
    REC.render(rec, tracker.colour_index(), c, ctx.out, title, video=ctx.info.get("video", True), boxes=boxes)
