# Generated from physics_suite/cases/g1_static_container.py by tools/sync_to_repo.py; edit the source.
# source sha256: 0199ee7cadf7b178
"""G1-static (TEST_PLAN.md section 6, G2 "granular in a container"): like F1, with rice / salt instead of water.

Requirement: 103 BDDL tasks have (filled <container> <granular>), mostly in :init. The grains must stay in the
container and keep Filled true while nothing happens.

Scene: empty scene, the container (non-fixed) on the floor (or @support as in F1). Grains are placed on a cubic
lattice (spacing 2r) filling @fill of the interior volume from the bottom up (OmniGibson's own interior test), so
the true fill fraction n (2r)^3 / V_interior is exactly the quantity Filled thresholds. Zero initial velocity, then
wait @duration. Same per-particle exit buckets as F1 (_lib.particles.ExitTracker). Lattice points whose grain
sphere would overlap the container's collision mesh are dropped (geometric clearance, same set on both backends).
Filled is compared, at every sample, with the fill NOW (grains still inside x (2r)^3 / V > 0.2), not the spawn fill:
a leak that really drops the fill below 20% makes Filled = False correct (G1 catches the leak itself).

Newton: granular systems are MPM particles in the same SolverImplicitMPM as water, with the material
{mpm:friction 0.68, tensile_yield_ratio 0, viscosity 0} (NewtonBackend._fluid_material / _GRANULAR_FRICTION).

Case id: the lead named it g1_static_container (TEST_PLAN calls it G2).

Deviations from "same as F1": default support is the breakfast table (as the F1 spec), duration 30 s (F1 spec: 60 s;
GPU budget, as F1's own plans). F1's G3 (level height / flat <= 1.3) is I here: grains are not a liquid and need not
level out. Above-rim grains are G3 (F1 G5).

@negative_control:
    none     (default)
    outside  the same lattice translated sideways so it starts just outside the container wall (3 cm gap): every
             grain is "lost" from the start, G1 (leak count == 0) must FAIL. The generated_inside check then verifies
             the control was built as intended (all points outside the interior).
"""

import torch as th

from cases import _gm_common as GC
from cases.f1_static_container import CONTAINERS, _add_support
from _lib import particles as P
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import NotMeasured, case, is_not_measured
from _lib.variants import current_voxel


FILL_TOL = 0.03


@case(
    id="g1_static_container",
    family="G",
    layer="L0",
    priority="P1",
    requirement="A container pre-filled with grains (103 tasks: filled with rice/salt/...) keeps them and keeps "
    "Filled while nothing moves.",
    defaults={
        "system": "white_rice",
        "container": "stockpot",
        "fill": 0.3,
        "duration": 30.0,
        "frame_every": 4,
        "pred_every_s": 0.5,
        "rgb_every": 2,
        "rgb_elev": 35,
        "rgb_az": -60,
        "rgb_tint": False,
        "support": "table",
        "pedestal_height": 0.4,
        "pedestal_width": None,
        "negative_control": "none",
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
    boxes = []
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

    grains = env.scene.get_system(prm["system"])
    ctx.info["system"] = GC.system_info(grains)
    pts, achieved = P.fill_container_lattice(c, grains, prm["fill"])
    if prm["negative_control"] == "outside":
        # shift the lattice so its nearest points sit 3 cm outside the container's outer footprint
        dx = (c.R + 0.03) - (float(pts[:, 0].min()) - c.cx)
        pts = pts + th.tensor([dx, 0.0, 0.0])
        gen_in = c.in_volume(pts).float().mean().item()
        ctx.check("control_generated_outside", gen_in == 0.0, {"fraction_inside": gen_in, "shift_m": dx})
        ctx.info["negative_control"] = "outside"
    elif prm["negative_control"] != "none":
        raise ValueError(f"unknown negative_control {prm['negative_control']!r}")
    else:
        gen_in = c.in_volume(pts).float().mean().item()
        ctx.check("generated_inside_interior", gen_in == 1.0, {"fraction": gen_in})
    grains.generate_particles(positions=pts, velocities=th.zeros_like(pts))
    tracker = P.ExitTracker(c, particle_radius=P.particle_radius(grains))
    tracker.update(pts.float())  # spawn positions, BEFORE the first step (framework API)
    og.sim.step()
    n = grains.n_particles
    voxel = current_voxel()
    ctx.info.update(
        {
            "particle_radius_m": P.particle_radius(grains),
            "particle_volume_m3": P.particle_volume(grains),
            "n_particles": n,
            "true_fill_fraction": achieved,
            "filled_threshold": 0.2,
        }
    )
    ctx.check("all_particles_spawned", n == pts.shape[0], {"spawned": n, "requested": int(pts.shape[0])})

    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    pred_every = max(1, int(round(prm["pred_every_s"] / dt)))
    rec = REC.FrameRecorder(prm["frame_every"])
    target = (c.cx, c.cy, c.z_bot + 0.4 * (c.z_rim - c.z_bot))
    rgb = GC.make_rgb(ctx, prm, dt, target, 3.2 * c.R + 0.25)
    series = {"t": [], "filled": [], "contains": [], "in_interior": [], "escaped": [], "height_m": [], "fill_now": []}
    count_drift, nonfinite, step_ms = 0, 0, []
    p = P.positions(grains)
    tracker.update(p)  # after the spawn step
    speed = P.SpeedFromPositions()  # position difference (the velocity attribute is stale on PhysX)
    leak_max = tracker.lost_count()  # G1: grains out of the pot (any path), COUNT, max over every step
    ctx.begin_scoring()
    for s in range(n_steps):
        GC.timed_step(step_ms)
        p = P.positions(grains)
        count_drift = max(count_drift, abs(p.shape[0] - n))
        if p.shape[0] != n:
            break
        nonfinite = max(nonfinite, GC.nonfinite(p))
        tracker.update(p)
        leak_max = max(leak_max, tracker.lost_count())
        t = (s + 1) * dt
        speed.update(p, t)
        if s % pred_every == 0 or s == n_steps - 1:
            cp = obj.states[ContainedParticles].get_value(grains)
            lvl = P.water_level(tracker.last_p_ref, tracker.last_inside, c, grains)
            series["t"].append(t)
            series["filled"].append(bool(obj.states[Filled].get_value(grains)))
            series["contains"].append(bool(obj.states[Contains].get_value(grains)))
            series["in_interior"].append(int(cp.n_in_volume) / n)
            series["escaped"].append(int(tracker.last_escaped.sum()) / n)
            series["height_m"].append(lvl.get("height_m"))
            # true fill NOW: grains still inside (interior + one radius horizontally) x (2r)^3 / V (review2 M7: the
            # truth follows the leak instead of being frozen at the spawn fill)
            series["fill_now"].append(achieved * int(tracker.last_inside.sum()) / n)
        rec.maybe(s, t, p, {"Filled": series["filled"][-1] if series["filled"] else None})
        rgb.maybe(s)
    ctx.info["rgb_video"] = rgb.close()

    ctx.invariants = {"count_drift_max": count_drift, "nonfinite_max": nonfinite}
    b = tracker.buckets()
    lvl_end = P.water_level(tracker.last_p_ref, tracker.last_inside, c, grains, voxel=voxel)

    h = [x for x in series["height_m"] if x is not None and not is_not_measured(x)]
    i5 = next((i for i, tt in enumerate(series["t"]) if tt >= 5.0), 0)
    pose1 = obj.get_position_orientation()
    sp_end = speed.speed()
    ctx.metrics = {
        "buckets": b,
        "leak_fraction": tracker.lost_fraction(),
        "leak_count_max": leak_max,
        "above_rim_fraction": b["above"] / n,
        "in_interior_fraction_end": series["in_interior"][-1],
        "level": lvl_end,
        "height_over_flat_reference": lvl_end.get("height_over_flat_reference"),
        "in_interior_fraction_last5s": P.window_stats(series["t"], series["in_interior"], 5.0),
        "level_drift_m": (h[-1] - h[i5]) if len(h) > i5 else None,
        "mean_speed_end_m_s": sp_end if is_not_measured(sp_end) else float(sp_end.mean()),
        "container_displacement_m": float((pose1[0].float().cpu() - pose0[0]).norm()),
        "container_tilt_end_deg": S.tilt_deg(obj),
        "bottom_exit_r_over_R": tracker.exit_radius_quantiles(1),
    }
    # Truth per sample: fill_now > 0.2 (strict, as filled.py). Samples within +-FILL_TOL of 0.2 are not judged (the
    # interior test and the band differ from ContainedParticles' count by a few grains; S1 uses the same +-3% band).
    judged = [(v, f > 0.2) for v, f in zip(series["filled"], series["fill_now"]) if abs(f - 0.2) > FILL_TOL]
    ctx.predicates = {
        "expected_filled_at_spawn": achieved > 0.2,
        "fill_now_end": series["fill_now"][-1],
        "filled_end": series["filled"][-1],
        "filled_true_fraction": sum(series["filled"]) / len(series["filled"]),
        "filled_samples_judged": len(judged),
        "filled_matches_truth_fraction": (sum(1 for v, tr in judged if v == tr) / len(judged))
        if judged
        else NotMeasured(f"every sample within +-{FILL_TOL} of the 0.2 threshold"),
        "filled_flips": GC.flips(series["filled"]),
        "contains_true_fraction": sum(series["contains"]) / len(series["contains"]),
        "contains_flips": GC.flips(series["contains"]),
    }
    ctx.perf = GC.perf(step_ms)
    ctx.info["series"] = series
    ctx.state_arrays = {
        "particles": p.numpy(),
        "container_pos": pose1[0].float().cpu().numpy(),
        "container_quat": pose1[1].float().cpu().numpy(),
    }
    from omnigibson.macros import gm

    title = f"G1-static {prm['system']} in {prm['container']} fill={prm['fill']} {gm.PHYSICS_BACKEND} voxel={voxel}"
    REC.render(rec, tracker.colour_index(), c, ctx.out, title, video=ctx.info.get("video", True), boxes=boxes)
