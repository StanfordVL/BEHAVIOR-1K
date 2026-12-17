# Generated from physics_suite/cases/f4_tilt_pour.py by tools/sync_to_repo.py; edit the source.
# source sha256: d4d78b8af3f63dad
"""F4(a): tilt a water-filled container slowly; when does it start to spill? (TEST_PLAN.md section 6, F4 (a)).

Scene: empty scene; stockpot/dcleem (the most cylindrical fillable container, interior radius 13.6 cm), a kinematic
body held in the air (bottom at @height) and moved by a per-physics-substep kinematic drive (cases/_fluid_backend:
Newton BodyFlags.KINEMATIC body via _lib.liquid_motion.KinematicDriver; PhysX: a heavy, weightless body driven
by a per-substep velocity servo, cases/_fluid_backend.PhysxDrivenContainer). Water fills
@fill of the interior volume on a lattice (as F1), rests @rest_s, then the container tilts about the horizontal y axis
through its +x outer lip at @rate_deg_s (1 deg/s) until @margin_deg past the CURRENT reference angle (or @max_deg).

Reference (cylinder of radius R, lip height H above the interior floor, quiescent water height h, surface not
reaching the floor before the spill: h >= H/2):  tan(theta_ref) = (H - h) / R
    R    = Container.inner_R (interior radius from OmniGibson's interior test)
    H    = z_rim (AABB top = the lip; dcleem has nothing above its rim) - interior floor (Container.floor_z)
    h(t) = MEASURED water top above the interior floor at the start of the tilt (h_meas0 = water_level surface_m:
           q98 of the particle centres + r, what the water really does, incl. MPM float / swelling), lowered by the
           volume that has left the container since: h(t) = h_meas0 - (flat(n_in0) - flat(n_in(t))), flat(n) =
           Container.flat_level(n (2r)^3). theta_ref(t) is recomputed every step, so water that leaks out moves the
           reference instead of making the onset look late (review F4-1).
    The flat-layer reference (h = flat(n_in), no swelling) is reported as I (review F4-2).
Deviation from TEST_PLAN: H uses the lip, not the top of the 'fillable' volume (which stops ~1.8 cm below the lip on
dcleem); h is measured, not nominal. Both alternatives are in the metrics.

Exit accounting in the container's reference frame (SpillTracker: inside = OmniGibson's interior test widened by r;
cases/_fluid_backend.ExitZ: WHERE the path crossed out: spill = at or above the interior top (over the lip), bottom =
below the interior floor, else wall). Each exit is
tagged with the tilt angle and theta_ref at that moment.
    onset            first angle at which the cumulative number of spills reaches max(@onset_min, @onset_frac n_in0)
                     (defaults: 3 particles, a fixed count: the old 0.5% of n = 10 particles took ~2 s of pouring at
                     1 deg/s and made the onset read ~2 deg late, review M3)
    onset_error_deg  onset - theta_ref(at onset). No onset by theta_ref + @margin_deg: censored, reported as
                     (theta_end - theta_ref(end)) >= @margin_deg (G1 fails). The container drained before any onset:
                     NotMeasured (G1 fails as not measured; it used to read as 'spilled 25 deg early', review minor 4).
    spilled_early    spills that left while theta < theta_ref(t) - 5 deg, / n_in0   (G2)
    leaked_before_onset  base + wall exits before the onset (or the end), / n_in0       (G3: a container that drains
                     through its base never gets to spill: that run must not pass)

Validity (setup, before scoring): the reference formula needs h >= H/2, checked on the NOMINAL water height (flat
level of the placed volume, a construction property; review M8). Everything after the first step is physics: the
leak during the rest is G4, not a validity check.

Negative control (@kick_m_s > 0): at the start of the tilt every particle's velocity is SET to (@kick_m_s, 0, 0)
(towards the lowering lip; explicit, not read-modify-write: the PhysX velocity attribute is stale). The water sloshes
over the lip far before theta_ref: G1 and G2 must FAIL.
"""

import math
import time

import torch as th

from cases import _fluid_backend as FB
from _lib import liquid_motion as LM
from _lib import particles as P
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import scene as S
from _lib.case import NotMeasured, case, is_not_measured
from _lib.variants import current_voxel

CONTAINERS = {
    "stockpot": ("stockpot", "dcleem"),
    "stockpot_small": ("stockpot", "fuzmdd"),
    "bucket": ("bucket", "wlilma"),
}


@case(
    id="f4_tilt_pour",
    family="F",
    layer="L1",
    priority="P0",
    requirement="A robot tilting a container of water: spilling starts at the angle geometry predicts "
    "(tan theta = (H - h_f) / R), not earlier.",
    defaults={
        "container": "stockpot",
        "fill": 0.7,
        "rate_deg_s": 1.0,
        "rest_s": 2.0,
        "margin_deg": 10.0,
        "max_deg": 80.0,
        "height": 0.4,
        "onset_frac": 0.0,
        "onset_min": 3,
        "kick_m_s": 0.0,
        "frame_every": 3,
        "rgb_every": 3,
        "rgb_elev": 30,
        "rgb_az": -45,
        "rgb_tint": True,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.macros import gm

    prm = ctx.params
    cat, model = CONTAINERS[prm["container"]]
    env = ctx.env = S.make_env()
    obj = FB.add_driven_container(
        env, "container", cat, model, (0.0, 0.0, prm["height"] + 0.1), abilities={"fillable": {}}
    )
    og.sim.play()
    drv = FB.make_driver(obj)
    pos0, quat0 = [t.double().cpu() for t in obj.get_position_orientation()]
    drv.install(lambda t: (pos0, quat0))  # hold still while filling
    S.step(5)
    c = S.Container(obj)
    ctx.info["container"] = c.geometry()
    ctx.check("container_upright", S.tilt_deg(obj) < 1.0, {"tilt_deg": S.tilt_deg(obj)})

    water = env.scene.get_system("water")
    rp = P.particle_radius(water)
    pts, achieved = P.fill_container_lattice(c, water, prm["fill"])
    water.generate_particles(positions=pts, velocities=th.zeros_like(pts))
    dt = og.sim.get_sim_step_dt()
    tracker = LM.SpillTracker(c, rp)
    exits = FB.ExitZ(tracker)
    tracker.update(c.to_ref(pts, pose=(pos0, quat0)), tag=0.0)  # spawn positions, before the first step
    exits.update(c.to_ref(pts, pose=(pos0, quat0)), theta=0.0, ref=float("nan"), phase=0)
    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm["rgb_tint"],
    )
    pivot = (c.cx + c.R, c.cy, c.z_rim)
    target = (c.cx + 0.3 * c.R, c.cy, c.z_bot + 0.2 * (c.z_rim - c.z_bot))
    rgb.aim(
        RGB.orbit_eye(target, distance=5.0 * c.R + 0.4, azimuth_deg=prm["rgb_az"], elevation_deg=prm["rgb_elev"]),
        target,
    )

    H = c.z_rim - c.floor_z
    R = c.inner_R
    vp = P.particle_volume(water)
    n0 = int(pts.shape[0])
    rate = math.radians(prm["rate_deg_s"])
    nonfinite, count_drift = [0], [0]
    h_nom = c.flat_level(n0 * vp)  # nominal water height: flat level of the placed volume (construction)
    ctx.check("formula_valid_h_ge_H_over_2", h_nom >= H / 2, {"h_nominal_m": h_nom, "H_m": H})
    sub = int(round(dt / og.sim.get_physics_dt()))
    n_steps_driven = [5]  # S.step(5) above ran with the hold drive installed

    def step_and_track(s, theta_deg, extra, tags):
        og.sim.step()
        n_steps_driven[0] += 1
        p = P.positions(water)
        nonfinite[0] = max(nonfinite[0], int((~th.isfinite(p).all(dim=1)).sum()))
        count_drift[0] = max(count_drift[0], abs(p.shape[0] - n0))
        pr = c.to_ref(p, pose=drv.current_pose())
        tracker.update(pr, tag=theta_deg)
        exits.update(pr, **tags)
        rec.maybe(s, s * dt, pr, extra)
        rgb.maybe(s)
        return p, pr

    # ---- rest: physics from the first step (a leak while resting is G4)
    ctx.begin_scoring()
    s = 0
    for _ in range(int(round(prm["rest_s"] / dt))):
        p, pr = step_and_track(s, 0.0, {"theta": "0.0"}, {"theta": 0.0, "ref": float("nan"), "phase": 0})
        s += 1
    n_in0 = int(tracker.inside.sum())
    leak_rest = exits.counts()
    lvl = P.water_level(pr, tracker.inside, c, water, voxel=current_voxel())
    h_flat0 = c.flat_level(n_in0 * vp)  # flat surface of the same volume, from the interior cross-sections
    # q98 particle centre + r above the interior floor; nothing inside: the flat level (0) so the run goes on and
    # the onset ends NotMeasured (drained)
    h_meas0 = h_flat0 if is_not_measured(lvl) else lvl["surface_m"]

    def refs(n_in):
        h_flat = c.flat_level(n_in * vp)
        return FB.theta_ref_deg(H, R, h_meas0 - (h_flat0 - h_flat)), FB.theta_ref_deg(H, R, h_flat)

    theta_ref0, theta_ref_flat0 = refs(n_in0)
    if prm["kick_m_s"]:
        inst = water.default_particle_instancer
        vel = th.zeros(n0, 3)
        vel[:, 0] = float(prm["kick_m_s"])
        inst.particle_velocities = vel

    # ---- tilt about the +x lip (y axis): the top leans toward +x, the +x lip goes down
    def pose(t):
        return LM.rotation_about(pivot, (0.0, 1.0, 0.0), min(rate * t, math.radians(prm["max_deg"])), pos0, quat0)

    drv.install(pose)
    onset_count = max(int(prm["onset_min"]), int(math.ceil(prm["onset_frac"] * n_in0)))
    step_ms = []
    series = {
        "theta_deg": [],
        "theta_ref_deg": [],
        "theta_ref_flat_deg": [],
        "in_container": [],
        "spill": [],
        "bottom": [],
        "walls": [],
    }
    k, ref_now, ref_flat_now, theta_deg, onset, onset_ref = 0, theta_ref0, theta_ref_flat0, 0.0, None, None
    max_steps = int(math.ceil(math.radians(prm["max_deg"]) / rate / dt)) + 1
    while k < max_steps:
        theta_deg = math.degrees(min(rate * (k + 1) * dt, math.radians(prm["max_deg"])))
        t0 = time.perf_counter()
        p, pr = step_and_track(
            s, theta_deg, {"theta": f"{theta_deg:5.1f}"}, {"theta": theta_deg, "ref": ref_now, "phase": 1}
        )
        step_ms.append(1000 * (time.perf_counter() - t0))
        s += 1
        k += 1
        n_in = int(tracker.inside.sum())
        ref_now, ref_flat_now = refs(n_in)
        cnt = exits.counts()
        if onset is None and cnt["spill"] >= onset_count:
            onset, onset_ref = theta_deg, ref_now
        if k % 15 == 0:
            series["theta_deg"].append(theta_deg)
            series["theta_ref_deg"].append(ref_now)
            series["theta_ref_flat_deg"].append(ref_flat_now)
            series["in_container"].append(n_in)
            for kk in ("spill", "bottom", "walls"):
                series[kk].append(cnt[kk])
        if theta_deg >= min(prm["max_deg"], ref_now + prm["margin_deg"]) or n_in < onset_count:
            break
    drv.uninstall()
    ctx.info["rgb_video"] = rgb.close()
    trk = FB.tracking_check(ctx, drv, theta_end_deg=theta_deg, expected_substeps=n_steps_driven[0] * sub)

    ctx.invariants = {"count_drift_max": count_drift[0], "nonfinite_max": nonfinite[0]}
    tilt = exits.tags["phase"] == 1
    th_x, ref_x = exits.tags["theta"], exits.tags["ref"]
    spill, leak = exits.mask("spill") & tilt, (exits.mask("bottom") | exits.mask("walls")) & tilt
    spilled_early = int((spill & (th_x < ref_x - 5.0)).sum())
    th_stop = onset if onset is not None else theta_deg
    leaked_before_onset = int((leak & (th_x < th_stop)).sum())
    first = th_x[spill]
    drained = onset is None and n_in < onset_count
    if onset is not None:
        onset_err = onset - onset_ref
    elif drained:
        onset_err = NotMeasured(f"drained before any spill onset ({n_in} particles left at {theta_deg:.1f} deg)")
    else:
        onset_err = theta_deg - ref_now  # censored: no onset by theta_ref + margin (>= margin: G1 fails)
    denom = max(1, n_in0)
    ctx.metrics = {
        "theta_ref0_deg": theta_ref0,
        "onset_deg": onset,
        "theta_ref_at_onset_deg": onset_ref,
        "onset_error_deg": onset_err,
        "onset_censored": onset is None,
        "onset_drained": drained,
        "first_spill_deg": float(first.min()) if first.numel() else None,
        "spilled_early_fraction": spilled_early / denom,
        "leaked_before_onset_fraction": leaked_before_onset / denom,
        "leaked_before_onset_count": leaked_before_onset,  # G3: base / wall before the onset, 0 particles
        "leaked_tilt_count": int(
            leak.sum()
        ),  # base / wall during the whole tilt (I: lip exits of a steep tilt can read 'walls')
        "leak_during_rest_count": leak_rest["bottom"] + leak_rest["walls"],  # G4: 0 particles
        "leak_during_rest_fraction": (leak_rest["bottom"] + leak_rest["walls"]) / n0,
        "exits_tilt": {
            "spill": int(spill.sum()),
            "bottom": int((exits.mask("bottom") & tilt).sum()),
            "walls": int((exits.mask("walls") & tilt).sum()),
        },
        "exits_spilltracker_sticky": tracker.counts(),
        "in_container_end": int(tracker.inside.sum()),
        "theta_end_deg": theta_deg,
        "theta_ref_end_deg": ref_now,
        "h_meas0_m": h_meas0,
        "h_flat0_m": h_flat0,
        "theta_ref_flat0_deg": theta_ref_flat0,
        "onset_error_flat_deg": (onset - FB.theta_ref_deg(H, R, h_flat0)) if onset is not None else None,
        "theta_ref_nominal_fill_deg": FB.theta_ref_deg(H, R, c.flat_level(n0 * vp)),
        "theta_ref_fillable_top_deg": FB.theta_ref_deg(c.top_z - c.floor_z, R, h_flat0),
        "height_over_flat_reference_at_tilt_start": lvl.get("height_over_flat_reference"),
        "h_nominal_m": h_nom,
        "h_meas0_over_h_flat0": (h_meas0 / h_flat0) if h_flat0 > 0 else None,
        "geometry": {"H_m": H, "R_m": R, "pivot": list(pivot)},
        "onset_count": onset_count,
        "n_in0": n_in0,
    }
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.info.update(
        {
            "series": series,
            "n_particles": n0,
            "true_fill_fraction": achieved,
            "particle_radius_m": rp,
            "kinematic_tracking": trk,
        }
    )
    ctx.state_arrays = {"particles": p.numpy()}
    title = (
        f"F4 tilt {prm['container']} fill={prm['fill']} kick={prm['kick_m_s']} ref0={theta_ref0:.1f}deg "
        f"(container frame) {gm.PHYSICS_BACKEND}"
    )
    col = th.zeros(exits.cls.shape[0], dtype=th.long)
    col[exits.cls == 1] = 1
    col[exits.cls == 2] = 2
    col[exits.cls == 3] = 3
    col[tracker.inside] = 0
    REC.render(
        rec,
        col,
        c,
        ctx.out,
        title,
        video=ctx.info.get("video", True),
        names=["in container", "bottom leak", "wall leak", "over rim (spill)", "other"],
    )
