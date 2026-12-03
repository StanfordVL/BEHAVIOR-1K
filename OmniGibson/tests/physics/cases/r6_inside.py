# Generated from physics_suite/cases/r6_inside.py by tools/sync_to_repo.py; edit the source.
# source sha256: faf51d3e2b0d8739
"""R6: a bowl put into a cabinet: is Inside right, every time? (TEST_PLAN.md section 6, R6)

Requirement: (inside <obj> <cabinet/drawer/fridge>) is one of the most common BDDL relations in the Challenge tasks.
tests/test_object_states.py::test_inside, which checks it, is known to be flaky. The predicate sits on physics
(where the bowl ends up), so a wrong Inside is either a physics or a predicate problem; this case separates the two
by scoring the predicate against an independent geometric truth.

Scene / steps follow test_inside: bottom_cabinet/immwzb placed on the floor (non-fixed, place_obj_on_floor_plane),
bowl/ajzltc. One trial:
  A  bowl set at (jx, jy, 0.08), jx, jy uniform in +-@jitter_m (seeded per process unless @seed is given), 5 steps
  A2 @settle_s more physics (the bowl comes to rest)
  B  bowl moved to (10, 10, 1), 5 steps
  C  Inside.set_value(cabinet, True) (up to 5 attempts, restoring the state between attempts as the test does)
  C2 @settle_s more physics
Truth (independent of Inside), @truth = fillable (default): at least @fillable_min_frac of the bowl's collision-hull
points lie in the cabinet's fillable meta-link volumes, i.e. the annotated interior of its compartments (the asset's
own interior annotation, the volume OmniGibson's Contains / fillable machinery uses; Inside does not use it). The
loaded immwzb has such volumes (smoke: 0.77 of the bowl's points inside after placing), although its
misc/metadata.json lists no meta links. A cabinet without them is INVALID (truth_volume_available). Second opinion,
recorded per step (I): the bowl's AABB inside the cabinet's outer AABB shrunk by @margin_m (@truth = aabb gates on
this one instead).
Gated: Inside == truth at A, A2, B and C2 (G1), and physics keeps the physically placed bowl inside (truth at A2,
G2). The first version trusted set_value and the (0, 0, 0.08) spot (circular); C2 is now judged against geometry.
Cross-process flakiness: one trial per process (@n_trials = 1), repeated across processes by the plan (repeat 10).
Deviation from test_inside: the dishtowel is not used (cloth: not simulated by Newton on main; C6 covers cloth).
Negative control: @place = on_top puts the bowl 2 cm above the cabinet's top instead of inside: G2 must FAIL.
"""

import os
import random
import time

import torch as th

from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case


def _place_on_floor(obj, z_offset=0.01):
    """tests/utils.py place_obj_on_floor_plane."""
    obj.keep_still()
    c, e = obj.aabb_center, obj.aabb_extent
    off = obj.get_position_orientation()[0] - c
    obj.set_position_orientation(
        position=th.tensor([0, 0, e[2] / 2.0], device=off.device)
        + th.tensor([0.0, 0.0, z_offset], device=off.device)
        + off
    )


def _truth(bowl, cab, margin):
    blo, bhi = [t.float().cpu() for t in bowl.aabb]
    clo, chi = [t.float().cpu() for t in cab.aabb]
    return bool((blo >= clo + margin).all() and (bhi <= chi - margin).all())


def _fillable_fraction(bowl, cab):
    """Fraction of the bowl's collision hull points inside any fillable meta link of the cabinet (second opinion)."""
    try:
        pts = bowl.root_link.collision_boundary_points_world
        if pts is None or len(pts) == 0:
            return None
        inside = th.zeros(pts.shape[0], dtype=th.bool)
        found = False
        for link in cab.links.values():
            if link.is_meta_link and link.meta_link_type == "fillable":
                found = True
                inside |= link.check_points_in_volume(pts.to(cab.aabb[0].device)).cpu().reshape(-1)
        return inside.float().mean().item() if found else None
    except Exception:  # noqa: BLE001
        return None


@case(
    id="r6_inside",
    family="R",
    layer="L0/L3",
    priority="P0",
    requirement="A bowl placed inside a cabinet stays inside and is reported Inside, every time (mirror of the "
    "flaky test_inside, judged against geometry).",
    defaults={
        "n_trials": 1,
        "jitter_m": 0.01,
        "settle_s": 1.0,
        "seed": None,
        "place": "inside",
        "margin_m": 0.002,
        "truth": "fillable",
        "fillable_min_frac": 0.5,
        # camera: the cabinet's open front faces +x; from az -60 the -y side wall hid the bowl in both
        # compartments (r6_inside_fix_1202_1005), az -25 / elev 15 looks into them
        "rgb_every": 2,
        "rgb_elev": 15,
        "rgb_az": -25,
        "rgb_fill": 0.7,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import Inside

    prm = ctx.params
    seed = prm["seed"] if prm["seed"] is not None else (os.getpid() ^ int(time.time() * 1000)) & 0xFFFFFFFF
    ctx.info["seed"] = seed
    env = ctx.env = S.make_env()
    cab = S.add_object(env, "bottom_cabinet", "bottom_cabinet", "immwzb", position=(0.0, 0.0, 1.0))
    bowl = S.add_object(env, "bowl", "bowl", "ajzltc", position=(5.0, 5.0, 1.0))
    og.sim.play()
    _place_on_floor(cab)
    bowl.set_position_orientation(position=th.tensor([10.0, 10.0, 1.0]))
    og.sim.step()
    state0 = og.sim.dump_state(serialized=False)
    clo, chi = [t.float().cpu() for t in cab.aabb]
    ctx.info["cabinet_aabb"] = [clo.tolist(), chi.tolist()]
    # construction validity: cabinet upright, standing on the floor
    tilt = float(S.tilt_deg(cab))
    ctx.check("cabinet_upright", tilt < 1.0, {"tilt_deg": tilt})
    ctx.check("cabinet_on_floor", abs(clo[2].item()) < 0.02, {"bottom_z_m": clo[2].item()})
    fill_links = [n for n, l in cab.links.items() if l.is_meta_link and l.meta_link_type == "fillable"]
    ctx.info["fillable_links"] = fill_links
    if prm["truth"] == "fillable":
        ctx.check("truth_volume_available", len(fill_links) > 0, {"fillable_links": fill_links})
    cab_pos0 = cab.get_position_orientation()[0].float().cpu()
    bowl_h = (bowl.aabb[1] - bowl.aabb[0])[2].item()

    rng = random.Random(seed)
    dt = og.sim.get_sim_step_dt()
    n_settle = int(round(prm["settle_s"] / dt))
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    ctx.info["camera"] = RG.aim_at_objects(rgb, [cab], prm["rgb_elev"], prm["rgb_az"], prm["rgb_fill"], aim_frac=0.4)
    if rgb.enabled:  # the cabinet is opaque: hide the moving parts (doors / drawers) visually so the bowl shows
        hidden = []
        try:
            for j in cab.joints.values():
                if "Revolute" in str(j.joint_type) or "Prismatic" in str(j.joint_type):
                    child = j.body1.split("/")[-1] if isinstance(j.body1, str) else None
                    if child in cab.links:
                        # the visible setter opens its own og.sim.editing_usd() (an outer one raised "Cannot nest
                        # editing_usd() contexts", so r6_inside_1202_0427's video showed the closed cabinet only)
                        cab.links[child].visible = False
                        hidden.append(child)
        except Exception as e:  # noqa: BLE001
            ctx.info["hide_error"] = repr(e)
        ctx.info["hidden_links_in_video"] = hidden
    frame = [0]

    def step(n):
        for _ in range(n):
            og.sim.step()
            rgb.maybe(frame[0])
            frame[0] += 1

    def observe(tag, tr):
        tr[f"{tag}_pred"] = bool(bowl.states[Inside].get_value(cab))
        ff = _fillable_fraction(bowl, cab)
        tr[f"{tag}_fillable_frac"] = ff
        tr[f"{tag}_truth_aabb"] = _truth(bowl, cab, prm["margin_m"])
        tr[f"{tag}_truth_fillable"] = (ff is not None and ff >= prm["fillable_min_frac"]) if ff is not None else None
        tr[f"{tag}_truth"] = tr[f"{tag}_truth_fillable"] if prm["truth"] == "fillable" else tr[f"{tag}_truth_aabb"]
        tr[f"{tag}_truths_disagree"] = (
            tr[f"{tag}_truth_fillable"] is not None and tr[f"{tag}_truth_fillable"] != tr[f"{tag}_truth_aabb"]
        )
        tr[f"{tag}_bowl_pos"] = bowl.get_position_orientation()[0].float().cpu().tolist()

    trials, nonfinite, step_ms = [], 0, []
    # setup ends here (cabinet standing, truth volume known); every trial step below is scored: what happens to the
    # bowl is G2 (physics) and what Inside says is G1 (predicate), nothing in the trials is a validity check
    ctx.begin_scoring()
    for k in range(prm["n_trials"]):
        og.sim.load_state(state0, serialized=False)
        og.sim.step()
        tr = {"trial": k}
        jx = rng.uniform(-prm["jitter_m"], prm["jitter_m"]) if prm["jitter_m"] else 0.0
        jy = rng.uniform(-prm["jitter_m"], prm["jitter_m"]) if prm["jitter_m"] else 0.0
        z = 0.08 if prm["place"] == "inside" else chi[2].item() + 0.02 + 0.5 * bowl_h
        tr["start"] = [jx, jy, z]
        # A: physical placement (as test_inside)
        bowl.set_position_orientation(position=th.tensor([jx, jy, z]), orientation=th.tensor([0.0, 0.0, 0.0, 1.0]))
        t0 = time.perf_counter()
        step(5)
        step_ms.append(1000 * (time.perf_counter() - t0) / 5)
        observe("A", tr)
        # A2: let it come to rest
        p_a = bowl.get_position_orientation()[0].float().cpu()
        step(n_settle)
        observe("A2", tr)
        p = bowl.get_position_orientation()[0].float().cpu()
        nonfinite = max(nonfinite, int((~th.isfinite(p)).sum()))
        tr["A2_bowl_drift_mm"] = 1000 * (p - p_a).norm().item()
        tr["A2_bowl_bottom_z"] = bowl.aabb[0][2].item()
        # B: removed
        bowl.set_position_orientation(position=th.tensor([10.0, 10.0, 1.0]))
        step(5)
        observe("B", tr)
        # C: sampler (informational step, its result is judged against geometry at C2)
        st = og.sim.dump_state(serialized=False)
        ok, attempts = False, 0
        for attempts in range(1, 6):
            if bowl.states[Inside].set_value(cab, True):
                ok = True
                break
            og.sim.load_state(st, serialized=False)
        tr["C_set_ok"], tr["C_attempts"] = ok, attempts
        observe("C", tr)
        # C2
        step(n_settle)
        observe("C2", tr)
        p = bowl.get_position_orientation()[0].float().cpu()
        nonfinite = max(nonfinite, int((~th.isfinite(p)).sum()))
        tr["cabinet_displacement_mm"] = (
            1000 * (cab.get_position_orientation()[0].float().cpu() - cab_pos0).norm().item()
        )
        tr["pred_errors"] = [t for t in ("A", "A2", "B", "C2") if tr[f"{t}_pred"] != tr[f"{t}_truth"]]
        trials.append(tr)
        print("TRIAL", k, {kk: v for kk, v in tr.items() if not kk.endswith("pos")}, flush=True)
    ctx.info["rgb_video"] = rgb.close()
    ctx.info["trials"] = trials
    n = len(trials)

    def cnt(key):
        return sum(1 for t in trials if t[key])

    ctx.invariants = {"nonfinite_max": nonfinite}
    ctx.predicates = {f"{t}_{w}_count": cnt(f"{t}_{w}") for t in ("A", "A2", "B", "C", "C2") for w in ("pred", "truth")}
    ctx.metrics = {
        "n_trials": n,
        "predicate_error_count": sum(len(t["pred_errors"]) for t in trials),
        "predicate_errors": sorted({e for t in trials for e in t["pred_errors"]}),
        "bowl_not_inside_after_settle_count": n - cnt("A2_truth"),
        "set_value_fail_count": n - cnt("C_set_ok"),
        "set_value_not_inside_count": n - cnt("C2_truth"),
        "mean_set_value_attempts": sum(t["C_attempts"] for t in trials) / n,
        "max_bowl_drift_during_settle_mm": max(t["A2_bowl_drift_mm"] for t in trials),
        "max_cabinet_displacement_mm": max(t["cabinet_displacement_mm"] for t in trials),
        "truth_disagreement_count": sum(
            1 for t in trials for g in ("A", "A2", "B", "C", "C2") if t[f"{g}_truths_disagree"]
        ),
        "min_fillable_fraction_A2": min(
            (t["A2_fillable_frac"] for t in trials if t["A2_fillable_frac"] is not None), default=None
        ),
    }
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st)}
    p, q = RG.poses([bowl, cab])
    ctx.state_arrays = {"pos": p.numpy(), "quat": q.numpy()}
