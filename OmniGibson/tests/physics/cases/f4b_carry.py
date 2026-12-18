# Generated from physics_suite/cases/f4b_carry.py by tools/sync_to_repo.py; edit the source.
# source sha256: e73cfba204ef7fbc
"""F4(b): carry a water-filled container with a horizontal acceleration; does the free surface tilt by atan(a / g)?
(TEST_PLAN.md section 6, F4 (b)).

Scene: as F4(a): stockpot/dcleem, a kinematic body held in the air and moved by a per-physics-substep kinematic drive
(cases/_fluid_backend: Newton BodyFlags.KINEMATIC via _lib.liquid_motion.KinematicDriver; PhysX: a heavy,
weightless body driven by a per-substep velocity servo, PhysxDrivenContainer). Water fills @fill of the interior volume
on a lattice (clear of the colliders, the same particle set on both backends) and rests @rest_s. Scoring starts with
the first step: a leak during the rest is G4 (it used to be a validity check computed after physics, review M8).

Motion along +x. The acceleration ramps smoothly from 0 to @a over @ramp_s (a(tau) = a (1 - cos(pi tau / ramp_s)) / 2;
a step in a would start a slosh of amplitude ~theta_ref that a short window cannot average out, review F4b-3) and is
then held. @window_s = 0.6 s is about one period of the first slosh mode of this pot at fill 0.5 (0.59 s):
    v(tau) = -v0 + V(tau),  x(tau) = -v0 tau + X(tau)   (V, X: the integrals of a(tau)),  v0 = V(T) / 2
so the container starts at -v0, decelerates, turns round and comes back. T = @t_max, shortened until the excursion
stays within @x_max = 1.5 m (Newton's MPM grid is 'fixed', built once around the particles; a smoke run with a 2.1 m
excursion turned 1402 of 1423 particles non-finite, while 1.5 m runs were fine).
At tau = 0 every water particle gets the same velocity -v0 as the container (Galilean shift: no relative motion;
Newton: added to the particles' current velocities; PhysX: set to (-v0, 0, 0), its velocity attribute is stale).
Apparatus rule A:galilean_shift: after the first step, the mean x displacement of the water inside vs the container's
(container pose at the physics time, KinematicDriver.current_pose: fluid review B1, the readout used to lag one
substep and read 0.75 v0), from POSITIONS (the PhysX velocity attribute only reads back what was written).
Apparatus rule A:kinematic_tracking also checks the number of driven substeps and the final pose against pose(T)
(a drive that silently stopped would leave the container short of it; review M12).
The motion runs floor(T / dt) steps, all with tau <= T (a ceil() here added one step past T where the clamped pose
stops the container dead within one step; that jolt put a -17 deg sample into the window, PhysX a = 1 G1 FAIL in
f4b_carry_1202_0434).
Deviation from TEST_PLAN: 'horizontally accelerated' is this ramp + decelerate-and-return trajectory with the same
held acceleration, to stay on the fixed MPM grid; the physics in the accelerating frame is identical.

Measurement: every step, fit a plane z = alpha x + beta y + c to the top particle of each (@bin_m)^2 column within
0.85 R_inner of the axis (container frame); tilt = atan(-alpha) (positive: water piles up at -x, the expected side).
    theta_rest     mean tilt over the last @window_s of the rest (the fit's own bias on a flat surface)
    theta_surface  mean tilt over the last @window_s of the motion (acceleration held) MINUS theta_rest
    G1             |theta_surface - atan(a/g)| <= max(1 deg, 20% of atan(a/g))   (theta_error_over_tol <= 1; the old
                   +-5 deg was wider than the reference itself at a <= 1, review F4b-1). No surface to fit (at rest
                   or in the window): NotMeasured (G1 fails)
    G2             leaked (base + wall) during the motion <= 5% of the water inside at the start
    G3             no spill over the rim when the tilted surface stays below it (H - h > R a/g), spec F4(b)
    G4             leaked (base + wall) during the rest <= 5% of the water placed
a = 0 is the zero check (theta_ref = 0, tolerance 1 deg).
Negative control (@control = static): the container does not move but theta_ref is still atan(a/g): G1 must FAIL.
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

CONTAINERS = {"stockpot": ("stockpot", "dcleem")}
G = 9.81


def profile(a, ramp):
    """(V(tau), X(tau)) of a(tau) = a (1 - cos(pi tau / ramp)) / 2 for tau < ramp, a after."""

    def VX(tau):
        if ramp <= 0:
            return a * tau, 0.5 * a * tau * tau
        if tau < ramp:
            w = math.pi / ramp
            return (
                a * (tau / 2 - math.sin(w * tau) / (2 * w)),
                a * (tau * tau / 4 + (math.cos(w * tau) - 1) / (2 * w * w)),
            )
        V1, X1 = a * ramp / 2, a * (ramp * ramp / 4 - ramp * ramp / math.pi**2)
        u = tau - ramp
        return V1 + a * u, X1 + V1 * u + 0.5 * a * u * u

    return VX


def plan_motion(a, ramp, t_max, x_max, dt):
    VX = profile(a, ramp)
    T = t_max
    while True:
        v0 = VX(T)[0] / 2
        xs = [-v0 * k * dt + VX(k * dt)[1] for k in range(int(T / dt) + 2)]
        if min(xs) >= -x_max or T <= ramp + 0.2:
            return T, v0, VX, min(xs)
        T -= 0.05


@case(
    id="f4b_carry",
    family="F",
    layer="L1",
    priority="P0",
    requirement="Water in a container carried with horizontal acceleration a: the free surface tilts by atan(a/g), "
    "so spilling while a robot carries a filled container follows physics.",
    defaults={
        "container": "stockpot",
        "fill": 0.5,
        "a": 1.0,
        "rest_s": 2.0,
        "ramp_s": 0.6,
        "x_max": 1.5,
        "t_max": 4.0,
        "window_s": 0.6,
        "bin_m": 0.02,
        "height": 0.4,
        "control": "none",
        "frame_every": 2,
        "rgb_every": 2,
        "rgb_elev": 50,
        "rgb_az": -90,
        "rgb_tint": True,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.macros import gm

    prm = ctx.params
    a = float(prm["a"])
    static = prm["control"] == "static"
    if prm["control"] not in ("none", "static"):
        raise ValueError("control must be none or static")
    cat, model = CONTAINERS[prm["container"]]
    env = ctx.env = S.make_env()
    obj = FB.add_driven_container(
        env, "container", cat, model, (0.0, 0.0, prm["height"] + 0.1), abilities={"fillable": {}}
    )
    og.sim.play()
    drv = FB.make_driver(obj)
    pos0, quat0 = [t.double().cpu() for t in obj.get_position_orientation()]
    drv.install(lambda t: (pos0, quat0))
    S.step(5)
    c = S.Container(obj)
    ctx.info["container"] = c.geometry()
    ctx.check("container_upright", S.tilt_deg(obj) < 1.0, {"tilt_deg": S.tilt_deg(obj)})

    water = env.scene.get_system("water")
    rp = P.particle_radius(water)
    pts, achieved = P.fill_container_lattice(c, water, prm["fill"])
    water.generate_particles(positions=pts, velocities=th.zeros_like(pts))
    n0 = int(pts.shape[0])
    dt = og.sim.get_sim_step_dt()
    window = float(prm["window_s"])
    T, v0, VX, x_min = plan_motion(a, float(prm["ramp_s"]), float(prm["t_max"]), float(prm["x_max"]), dt)
    if static:
        v0 = 0.0
    ctx.check(
        "trajectory_fits",
        T - window >= float(prm["ramp_s"]) + 0.3 and x_min >= -float(prm["x_max"]),
        {"T_s": T, "window_s": window, "ramp_s": prm["ramp_s"], "x_min_m": x_min},
    )
    tracker = LM.SpillTracker(c, rp)
    exits = FB.ExitZ(tracker)
    tracker.update(c.to_ref(pts, pose=(pos0, quat0)), tag=-1.0)  # spawn positions, before the first step
    exits.update(c.to_ref(pts, pose=(pos0, quat0)), phase=0)
    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm["rgb_tint"],
    )
    mid = (c.cx, c.cy, c.z_bot + 0.5 * (c.z_rim - c.z_bot))

    def aim_at(offset_x):
        if rgb.enabled:
            tgt = (mid[0] + offset_x, mid[1], mid[2])
            eye = RGB.orbit_eye(
                tgt, distance=3.0 * c.R + 0.35, azimuth_deg=prm["rgb_az"], elevation_deg=prm["rgb_elev"]
            )
            og.sim.viewer_camera.set_position_orientation(
                position=th.tensor(eye, dtype=th.float32), orientation=RGB.look_at_quat(eye, tgt)
            )

    rgb.aim(RGB.orbit_eye(mid, 3.0 * c.R + 0.35, prm["rgb_az"], prm["rgb_elev"]), mid)
    r_fit = 0.85 * c.inner_R
    nonfinite, count_drift = [0], [0]
    sub = int(round(dt / og.sim.get_physics_dt()))
    n_steps_driven = 5  # S.step(5) above ran with the hold drive installed

    def observe(tag, phase):
        p = P.positions(water)
        nonfinite[0] = max(nonfinite[0], int((~th.isfinite(p).all(dim=1)).sum()))
        count_drift[0] = max(count_drift[0], abs(p.shape[0] - n0))
        pos, quat = drv.current_pose()
        pr = c.to_ref(p, pose=(pos, quat))
        tracker.update(pr, tag=tag)
        exits.update(pr, phase=phase)
        return p, pr, pos

    def tilt_of(pr):
        f = LM.fit_surface_plane(pr, tracker.inside, c.cx, c.cy, r_fit, prm["bin_m"])
        return (f, math.degrees(math.atan(-f["slope_x"]))) if f else (None, None)

    # ---- rest: physics from the first step (a leak while resting is G4)
    ctx.begin_scoring()
    s, rest_t = 0, []
    n_rest = int(round(prm["rest_s"] / dt))
    for k in range(n_rest):
        og.sim.step()
        n_steps_driven += 1
        p, pr, _ = observe(-1.0, 0)
        if (k + 1) * dt > prm["rest_s"] - window:
            _, th_deg = tilt_of(pr)
            if th_deg is not None:
                rest_t.append(th_deg)
        rec.maybe(s, s * dt, pr, {"a": "0 (rest)"})
        rgb.maybe(s)
        s += 1
    n_in0 = int(tracker.inside.sum())
    leak_rest = exits.counts()
    lvl = P.water_level(pr, tracker.inside, c, water, voxel=current_voxel())
    h_meas = c.flat_level(n_in0 * P.particle_volume(water)) if is_not_measured(lvl) else lvl["surface_m"]
    H = c.z_rim - c.floor_z

    # ---- Galilean shift: the water gets the container's initial velocity -v0
    if v0:
        inst = water.default_particle_instancer
        if gm.PHYSICS_BACKEND == "newton":
            vel = P.velocities(water).clone()  # the real velocities (stale on PhysX: set there)
        else:
            vel = th.zeros(int(p.shape[0]), 3)
        vel[:, 0] -= v0
        inst.particle_velocities = vel
    ex = th.tensor([1.0, 0.0, 0.0], dtype=th.float64)

    def pose(t):
        if static:
            return pos0, quat0
        tau = min(t, T)
        return pos0 + ex * (-v0 * tau + VX(tau)[1]), quat0

    drv.install(pose)
    n_move = int(math.floor(T / dt + 1e-6))  # every step has tau <= T (no dead stop at the clamp inside the window)
    win_t, win_fits, step_ms = [], [], []
    series = {"t": [], "theta_deg": [], "x_m": []}
    galilean = None
    in_rest = tracker.inside.clone()
    x_in0 = float(p[in_rest, 0].double().mean()) if in_rest.any() else None
    for k in range(n_move):
        t0 = time.perf_counter()
        og.sim.step()
        n_steps_driven += 1
        step_ms.append(1000 * (time.perf_counter() - t0))
        tau = (k + 1) * dt
        p, pr, pos = observe(tau, 1)
        if k == 0 and x_in0 is not None and in_rest.any():
            # positions, not the velocity attribute (stale on PhysX): mean x velocity over the first step of the
            # water that was inside at the end of the rest, vs the container's
            v_cont = float(pos[0] - pos0[0]) / dt
            galilean = {
                "water_vx_mean_m_s": (float(p[in_rest, 0].double().mean()) - x_in0) / dt,
                "container_vx_m_s": v_cont,
                "method": "position difference over the first step",
            }
            galilean["relative_m_s"] = galilean["water_vx_mean_m_s"] - v_cont
        f, th_deg = tilt_of(pr)
        if f:
            series["t"].append(tau)
            series["theta_deg"].append(th_deg)
            series["x_m"].append(float(pos[0] - pos0[0]))
            if tau >= T - window - 1e-9:
                win_t.append(th_deg)
                win_fits.append(f)
        rec.maybe(s, s * dt, pr, {"a": f"{a}", "tau": f"{tau:4.2f}", "theta": f"{th_deg:5.1f}" if f else "-"})
        aim_at(float(pos[0] - pos0[0]))
        rgb.maybe(s)
        s += 1
    # end pose vs pose(T) (a drive that stopped early leaves the container short; the Newton body readout lags one
    # substep: tolerance 1 cm + 1.5 |v(T)| dt_physics)
    p_end = obj.get_position_orientation()[0].double().cpu()
    p_cmd = pose(n_move * dt)[0]
    v_end = 0.0 if static else abs(-v0 + VX(min(n_move * dt, T))[0])
    tol_end = 0.01 + 1.5 * v_end * og.sim.get_physics_dt()
    end_err = float((p_end - p_cmd).norm())
    drv.uninstall()
    ctx.info["rgb_video"] = rgb.close()
    trk = FB.tracking_check(ctx, drv, expected_substeps=n_steps_driven * sub)
    ctx.apparatus(
        "drive_end_pose",
        end_err <= tol_end,
        {"end_pos_err_m": end_err, "tol_m": tol_end, "commanded_end_x_m": float(p_cmd[0] - pos0[0])},
    )
    ctx.apparatus(
        "galilean_shift",
        galilean is not None and abs(galilean["relative_m_s"]) < 0.05,
        galilean or {"error": "no water inside at the motion start" if v0 else "a = 0: no shift"},
    )

    ctx.invariants = {"count_drift_max": count_drift[0], "nonfinite_max": nonfinite[0]}
    theta_ref = math.degrees(math.atan(a / G))
    tol = max(1.0, 0.2 * theta_ref)
    tt = th.tensor(win_t, dtype=th.float64) if win_t else th.zeros(0, dtype=th.float64)
    rest = sum(rest_t) / len(rest_t) if len(rest_t) >= 5 else NotMeasured(f"{len(rest_t)} surface fits at rest (< 5)")
    raw = float(tt.mean()) if tt.numel() else NotMeasured("no surface fit in the window (no water inside to fit)")
    surf = (
        raw - rest if not (is_not_measured(raw) or is_not_measured(rest)) else (raw if is_not_measured(raw) else rest)
    )
    err = surf - theta_ref if not is_not_measured(surf) else surf
    move = exits.tags["phase"] == 1
    leaked = int(((exits.mask("bottom") | exits.mask("walls")) & move).sum())
    spilled = int((exits.mask("spill") & move).sum())
    spill_expected = (H - h_meas) <= c.inner_R * a / G
    denom = max(1, n_in0)
    ctx.metrics = {
        "theta_ref_deg": theta_ref,
        "theta_surface_deg": surf,
        "theta_window_raw_deg": raw,
        "theta_rest_deg": rest,
        "theta_error_deg": err,
        "theta_tolerance_deg": tol,
        # no surface to fit (all water gone): NotMeasured, G1 fails as not measured
        "theta_error_over_tol": abs(err) / tol if not is_not_measured(err) else err,
        "theta_unmeasured": is_not_measured(err),
        "theta_surface_std_deg": float(tt.std()) if tt.numel() > 1 else None,
        "theta_surface_min_max_deg": [float(tt.min()), float(tt.max())] if tt.numel() else None,
        "theta_cross_axis_deg_mean": (
            sum(math.degrees(math.atan(f["slope_y"])) for f in win_fits) / len(win_fits) if win_fits else None
        ),
        "fit_rms_m_mean": sum(f["rms_m"] for f in win_fits) / len(win_fits) if win_fits else None,
        "fit_columns_mean": sum(f["n_columns"] for f in win_fits) / len(win_fits) if win_fits else None,
        "leaked_fraction_motion": leaked / denom,
        "leaked_count_motion": leaked,  # G2: base / wall during the carry, 0 particles
        "spilled_over_rim_fraction": spilled / denom,
        "spill_expected": spill_expected,
        "unexpected_spill_fraction": 0.0 if spill_expected else spilled / denom,
        "in_container_fraction_end": int(tracker.inside.sum()) / denom,
        "leaked_fraction_rest": (leak_rest["bottom"] + leak_rest["walls"]) / n0,
        "leaked_count_rest": leak_rest["bottom"] + leak_rest["walls"],  # G4: 0 particles
        "in_container_fraction_motion_start": n_in0 / n0,
        "h_meas_m": h_meas,
        "height_over_flat_reference_at_start": lvl.get("height_over_flat_reference"),
        "motion": {
            "a_m_s2": a,
            "control": prm["control"],
            "T_s": T,
            "ramp_s": prm["ramp_s"],
            "v0_m_s": v0,
            "window_s": window,
            "x_min_m": 0.0 if static else x_min,
        },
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
            "galilean": galilean,
            "rest_theta_series": rest_t,
        }
    )
    ctx.state_arrays = {"particles": p.numpy()}
    title = f"F4b carry a={a} m/s2 {prm['control']} ref={theta_ref:.1f}deg (container frame) {gm.PHYSICS_BACKEND}"
    names = ["in container", "bottom leak", "wall leak", "over rim (spill)", "other"]
    REC.render(rec, tracker.colour_index(), c, ctx.out, title, video=ctx.info.get("video", True), names=names)
