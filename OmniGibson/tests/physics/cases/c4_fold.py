# Generated from physics_suite/cases/c4_fold.py by tools/sync_to_repo.py; edit the source.
# source sha256: 5fb10ad8604767f7
"""C4: fold a cloth in half and let it rest: Folded must become true and stay true (TEST_PLAN.md section 6, C4).

Requirement: `folded` (34 tasks) / `unfolded` (7 tasks). A folded cloth left alone must stay folded (no springing
back open, no bouncing) and the predicate must keep saying so.

Scene (tests/test_object_states.py test_folded_unfolded on PR #2400, slowed down and followed by a rest):
the cloth (default carpet/ctclvd) lies flat on the floor (lowest particle 1 cm up), settles for @settle_s. Then the
particles in its lowest 10% along y (one short edge) are moved kinematically (ClothPrim.set_particle_positions every
step, held through Newton's cloth substeps): up by @lift_frac x y-extent, then over to +0.9 y-extent, linearly in
two halves over @fold_s seconds, i.e. the edge is carried over onto the other half (@fold_frac = 0.9 of the
y-extent; the negative control @fold_frac = 0 lifts the edge and puts it back: Folded must stay false and the run
must FAIL). Then they are released and the
cloth rests for @rest_s.
@grab_mode: mass0 (default: the grabbed particles also get mass 0 in NewtonBackend._model while they are carried,
i.e. truly kinematic for VBD; restored at release) or hold (the PR's API alone, exactly as the test). hold is not
the default: at the PR head of review smoke 1202_0321 set_particle_positions() particles were held for only the
first physics step of a sim step, so the carried edge sagged in between and ended 2.9 cm off its target (mass0:
0.0 cm). At PR head 83c1592dc the hold still covers only the first of the 4 physics steps of a sim step (see
_cloth.PR_PRIVATE_API).
Apparatus `grab_followed_target`: after every fold step, every grabbed particle is within @grab_tol_m of where it was
put (the carried edge really is kinematic; review2 M11).
test_folded_unfolded does the same move in 50 steps (0.83 s at 60 Hz); @fold_s = 2 s by default.

Validity (scene construction, before the fold): the settled cloth is flat (z-extent < @flat_max_m).
Geometric truth (independent of FoldedLevel's keypoint convex hull): footprint area from occupied 1 cm grid cells of
all particles, relative to the flat footprint before the fold (area_grid_ratio), and the distance between the grabbed
edge and the far edge over the y-extent (edge_gap_frac). Truth folded = area_grid_ratio < 0.75 and
edge_gap_frac < 0.5 (flat: ~0.9-1.0; folded in half: nominally 0.1, measured 0.19-0.24 in the smoke because the
carried edge lags its target and the top layer slides on); ambiguous within +-@truth_band of 0.75.
Metrics / predicates:
    unfolded_before / folded_before          predicates on the flat cloth (gated: Unfolded true, Folded false)
    edge_reach_error_m                       grabbed particles' distance from their target at release (gated: the
                                             fold motion was actually carried out)
    folded_mismatch_rest                     rest samples where Folded != unambiguous geometric truth (gated)
    folded_at_release                        Folded right after the edge is released
    folded_true_fraction_rest, folded_flips_rest, folded_end   over the rest (sampled every @pred_every_s = 0.1 s)
    area_ratio / diagonal_ratio / smoothness (FoldedLevel) at release and at the end; Folded needs area < 0.75,
                                             diagonal < 0.85, smoothness >= 0.5
    unfold_drift_mm                          RMS particle displacement from release + 1 s to the end
    speed_p99_end_mm_s, stretch_max / stretch_regular_max (from t = settle_s), nonfinite (checked every step,
    including the settle: a NaN ends the run with H1 failing, before any predicate sees NaN positions; every gated
    predicate / metric is then _lib.NotMeasured, so the verdict is FAIL from H1, never ERROR)
PhysX: not run (cloth unsupported on PhysX, #2042).
"""

import time

import torch as th

from cases import _cloth as CL
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import case

NAMES = ["cloth", "grabbed edge"]
PALETTE = ["#2b7bba", "#d62728"]


def _flips(xs):
    return sum(1 for a, b in zip(xs, xs[1:]) if a != b)


@case(
    id="c4_fold",
    family="C",
    layer="L2",
    priority="P1",
    requirement="A cloth folded in half becomes Folded and stays folded at rest (folded: 34 tasks, unfolded: 7).",
    defaults={
        "cloth": "carpet",
        "config": "default",
        "settle_s": 1.0,
        "fold_s": 2.0,
        "rest_s": 10.0,
        "lift_frac": 0.2,
        "edge_frac": 0.1,
        "fold_frac": 0.9,
        "grab_mode": "mass0",
        "pred_every_s": 0.1,
        "flat_max_m": 0.03,
        "truth_band": 0.05,
        "grab_tol_m": 0.001,
        "frame_dt": 0.05,
        "rgb_every": 4,
        "rgb_elev": 35,
        "rgb_az": -40,
        "kit_cloth_sync": True,
    },
    accepts=CL.OVERRIDE_PARAMS,
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import Folded, FoldedLevel, Unfolded

    CL.require_newton()
    prm = ctx.params
    env = ctx.env = S.make_env()
    CL.apply_cloth_overrides(prm, ctx.info)
    cloth = CL.add_cloth(env, "cloth", prm["cloth"], config=prm["config"])
    og.sim.play()  # cloth poses only take effect while playing (PR #2400 moves the particles)
    CL.place_cloth_on(cloth, 0.0, (0.0, 0.0), gap=0.01)
    nc = CL.newton_cloth_info(cloth)
    ctx.info["cloth"] = {"object": "/".join(CL.CLOTHS[prm["cloth"]]), **nc}
    ctx.check("cloth_in_newton_model", nc.get("in_newton_model", False), nc)
    CL.check_pr_api(ctx)
    p0 = CL.particles(cloth)
    n = p0.shape[0]
    e = CL.edges(cloth)
    L0 = CL.edge_lengths(p0, e)
    dt = og.sim.get_sim_step_dt()
    frame_every = max(1, int(round(prm["frame_dt"] / dt)))
    pred_every = max(1, int(round(prm["pred_every_s"] / dt)))
    rec = REC.FrameRecorder(frame_every)
    rgb = CL.ClothRGB(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        cloths=[cloth],
        sync=prm["kit_cloth_sync"],
    )
    lo0, hi0 = p0.min(dim=0).values, p0.max(dim=0).values
    half = 0.6 * max((hi0 - lo0)[:2].tolist())
    ctx.info["camera"] = CL.aim_box(
        rgb,
        [-half, -half, 0.0],
        [half, half, 0.3 * half],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
        fill=0.85,
    )
    state = {"s": 0, "nonfin": 0, "step_ms": [], "stretch_max": -1.0, "stretch_regular_max": -1.0}
    grabbed = th.zeros(n, dtype=th.bool)

    def step(hold=None):
        if hold is not None:
            idx, pos = hold
            cloth.root_link.set_particle_positions(pos.to(dev), idxs=idx.to(dev))
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        state["step_ms"].append(1000 * (time.perf_counter() - t0))
        state["s"] += 1
        p = CL.particles(cloth)
        state["nonfin"] = max(state["nonfin"], CL.nonfinite(p))
        if state["nonfin"] and state.get("first_nonfinite_t") is None:
            state["first_nonfinite_t"] = state["s"] * dt
            state["first_nonfinite_phase"] = state.get("phase")
        t = state["s"] * dt
        if t >= prm["settle_s"]:
            ss = CL.stretch_stats(p, e, L0)
            state["stretch_max"] = max(state["stretch_max"], ss["max"])
            state["stretch_regular_max"] = max(state["stretch_regular_max"], ss["max_regular_edges"])
        rec.maybe(state["s"], t, p)
        rgb.maybe(state["s"])
        return p, t

    def level():
        fl = cloth.states[FoldedLevel].get_value()
        return {"smoothness": float(fl.smoothness), "area_ratio": float(fl.area), "diagonal_ratio": float(fl.diagonal)}

    def finish_nan():
        """Blew up: record H, no predicates on NaN positions; the gated keys become NotMeasured (H1 decides)."""
        from omnigibson.macros import gm

        from _lib.case import NotMeasured

        ctx.invariants = {
            "nonfinite_max": state["nonfin"],
            "first_nonfinite_t_s": state["first_nonfinite_t"],
            "first_nonfinite_phase": state["first_nonfinite_phase"],
        }
        nm = NotMeasured(
            f"cloth positions non-finite (NaN / inf) from t = {state['first_nonfinite_t']:.3f} s "
            f"({state['first_nonfinite_phase']})"
        )
        ctx.predicates = {
            k: before.get(k.removesuffix("_before"), nm) if k.endswith("_before") else nm
            for k in ("unfolded_before", "folded_before", "folded_at_release", "folded_stays", "folded_mismatch_rest")
        }
        ctx.metrics = {"edge_reach_error_m": reach if reach is not None else nm}
        if grab_dev["max"] is not None:
            ctx.apparatus(
                "grab_followed_target",
                grab_dev["max"] <= prm["grab_tol_m"],
                {"max_deviation_m": grab_dev["max"], "tol_m": prm["grab_tol_m"]},
            )
        ctx.info["rgb_video"] = rgb.close()
        CL.render_video(
            rec,
            grabbed.long(),
            ctx.out,
            f"C4 {prm['cloth']} fold  {gm.PHYSICS_BACKEND}  (NaN)",
            [],
            NAMES,
            PALETTE,
            video=ctx.info.get("video", True),
        )

    dev = cloth.root_link.compute_particle_positions().device
    before, reach, grab_dev = {}, None, {"max": None}
    rgb.maybe(0, force=True)
    state["phase"] = "settle"
    for _ in range(int(round(prm["settle_s"] / dt))):
        p, t = step()
        if state["nonfin"]:
            return finish_nan()
    z_ext = float(p[:, 2].max() - p[:, 2].min())
    ctx.check("settled_flat_before_fold", z_ext < prm["flat_max_m"], {"z_extent_m": z_ext})
    ctx.begin_scoring()
    before = {
        "folded": bool(cloth.states[Folded].get_value()),
        "unfolded": bool(cloth.states[Unfolded].get_value()),
        **level(),
    }
    area0 = CL.xy_area_grid(p[:, :2])

    # fold: the lowest edge_frac of particles along y
    pos = CL.particles(cloth)
    y_extent = (pos[:, 1].max() - pos[:, 1].min()).item()
    idx = th.argsort(pos[:, 1])[: max(1, int(n * prm["edge_frac"]))]
    grabbed[idx] = True
    start = pos[idx].clone()
    mid = start.clone()
    mid[:, 2] += y_extent * prm["lift_frac"]
    end = mid.clone()
    end[:, 1] += y_extent * prm["fold_frac"]
    nf = max(2, int(round(prm["fold_s"] / dt)))
    state["phase"] = "fold"
    grab = CL.Pins(cloth, idx) if prm["grab_mode"] == "mass0" else None
    for k in range(nf):
        if state["nonfin"]:
            break
        if grab is not None:
            grab.ensure()  # re-applied if the model was rebuilt
        a = (k + 1) / nf
        tgt = start * (1 - 2 * a) + mid * (2 * a) if a < 0.5 else mid * (2 - 2 * a) + end * (2 * a - 1)
        p, t = step((idx, tgt))
        if not state["nonfin"]:
            grab_dev["max"] = max(grab_dev["max"] or 0.0, float((p[idx] - tgt).norm(dim=1).max()))
    t_release = t
    if grab is not None:
        grab.release()
        ctx.info["grab_pins_reapplied_after_rebuild"] = grab.n_reapplied
    if not state["nonfin"]:
        reach = float((p[idx] - end).norm(dim=1).max())
    state["phase"] = "rest"
    if state["nonfin"]:  # blew up while folding: no predicates on NaN positions
        return finish_nan()
    far = th.argsort(pos[:, 1], descending=True)[: idx.numel()]  # the opposite 10% edge

    def geo(q):
        ar = CL.xy_area_grid(q[:, :2]) / area0
        gap = float((q[idx, :2].mean(dim=0) - q[far, :2].mean(dim=0)).norm()) / y_extent
        return {
            "area_grid_ratio": ar,
            "edge_gap_frac": gap,
            "folded": ar < 0.75 and gap < 0.5,
            "ambiguous": abs(ar - 0.75) < prm["truth_band"],
        }

    at_release = {"folded": bool(cloth.states[Folded].get_value()), **level(), "truth": geo(p)}

    series = {
        "t": [],
        "folded": [],
        "unfolded": [],
        "area_ratio": [],
        "diagonal_ratio": [],
        "smoothness": [],
        "truth": [],
    }
    n_rest = int(round(prm["rest_s"] / dt))
    p_ref, p_prev = None, None
    for k in range(n_rest):
        if state["nonfin"]:
            break
        p, t = step()
        if k + 1 == int(round(1.0 / dt)):
            p_ref = p.clone()
        if k == n_rest - 1 - max(1, int(round(0.25 / dt))):
            p_prev, t_prev = p.clone(), t
        if ((k + 1) % pred_every == 0 or k == n_rest - 1) and not state["nonfin"]:
            lv = level()
            series["t"].append(t)
            series["folded"].append(bool(cloth.states[Folded].get_value()))
            series["unfolded"].append(bool(cloth.states[Unfolded].get_value()))
            for key in ("area_ratio", "diagonal_ratio", "smoothness"):
                series[key].append(lv[key])
            series["truth"].append(geo(p))
    if state["nonfin"]:
        return finish_nan()
    ctx.info["rgb_video"] = rgb.close()
    ctx.apparatus(
        "grab_followed_target",
        grab_dev["max"] is not None and grab_dev["max"] <= prm["grab_tol_m"],
        {"max_deviation_m": grab_dev["max"], "tol_m": prm["grab_tol_m"]},
    )

    ctx.invariants = {
        "nonfinite_max": state["nonfin"],
        "first_nonfinite_t_s": state.get("first_nonfinite_t"),
        "first_nonfinite_phase": state.get("first_nonfinite_phase"),
    }
    ctx.predicates = {
        "unfolded_before": before["unfolded"],
        "folded_before": before["folded"],
        "folded_at_release": at_release["folded"],
        "folded_end": series["folded"][-1],
        "unfolded_end": series["unfolded"][-1],
        "folded_true_fraction_rest": sum(series["folded"]) / len(series["folded"]),
        "folded_flips_rest": _flips(series["folded"]),
        "folded_stays": at_release["folded"] and all(series["folded"]),
        "folded_mismatch_rest": sum(
            1 for v, g in zip(series["folded"], series["truth"]) if not g["ambiguous"] and v != g["folded"]
        ),
    }
    ctx.metrics = {
        "before": before,
        "at_release": at_release,
        "area_ratio_end": series["area_ratio"][-1],
        "diagonal_ratio_end": series["diagonal_ratio"][-1],
        "smoothness_end": series["smoothness"][-1],
        "area_ratio_max_rest": max((x for x in series["area_ratio"] if x is not None), default=None),
        "unfold_drift_rms_mm": 1000 * float((p - p_ref).norm(dim=1).pow(2).mean().sqrt())
        if p_ref is not None
        else None,
        "unfold_drift_max_mm": 1000 * float((p - p_ref).norm(dim=1).max()) if p_ref is not None else None,
        "speed_p99_end_mm_s": 1000 * float(th.quantile((p - p_prev).norm(dim=1) / (t - t_prev), 0.99))
        if p_prev is not None
        else None,
        "stretch_max": state["stretch_max"],
        "stretch_regular_max": state["stretch_regular_max"],
        "edge_reach_error_m": reach,
        "folded_truth_at_release": at_release["truth"]["folded"],
        "folded_truth_end": series["truth"][-1]["folded"],
        "area_grid_ratio_end": series["truth"][-1]["area_grid_ratio"],
        "edge_gap_frac_end": series["truth"][-1]["edge_gap_frac"],
        "fold_height_end_m": float(p[:, 2].max()),
        "t_release_s": t_release,
    }
    ctx.info["series"] = series
    st = sorted(state["step_ms"])
    ctx.perf = {
        "ms_per_step_mean": sum(st) / len(st),
        "ms_per_step_p95": st[int(0.95 * (len(st) - 1))],
        "n_particles": n,
    }
    ctx.state_arrays = {"cloth_particles": p.numpy()}
    from omnigibson.macros import gm

    title = f"C4 {prm['cloth']} fold  {gm.PHYSICS_BACKEND}"
    CL.render_video(rec, grabbed.long(), ctx.out, title, [], NAMES, PALETTE, video=ctx.info.get("video", True))
