# Generated from physics_suite/cases/i1_scene_rest.py by tools/sync_to_repo.py; edit the source.
# source sha256: 901f1460b253cc7a
"""I1: a full furnished room (Rs_int, every object) left alone for 30 s (TEST_PLAN.md section 6, I1).

Requirement: every BEHAVIOR task starts in a full scene with hundreds of objects. Before the robot does anything, the
scene must stay as loaded: nothing slides off a shelf, sinks through a table, drops out of the house or explodes, and
every OnTop / Inside relation the task's :init relies on keeps holding. Single-object cases (R1/R2) don't cover the
many-contact, many-body integration: thin shelves, objects resting on objects, articulated furniture, scale.

Scene: InteractiveTraversableScene @scene with every object, no robot. Construction then OmniGibson's own settle, as
the challenge evaluator does it (omnigibson/eval/evaluator.py _settle_and_finalize): env.reset(), 25 physics substeps
with keep_still() on every object, update_initial_file(), env.reset(). Scoring starts from that state (what a policy
sees at t=0), so construction artifacts are excluded (TEST_PLAN 4.6b) and anything that moves afterwards counts.

Scored window (@duration s; displacement read at EVERY env step, the series and the joints every @sample_every_s):
  - movers: objects whose position differs by more than @move_tol from the t=0 pose at any step (listed by name, with
    the end displacement: an object that hops or is launched and lands back near its spot is a mover too)
  - out of the house: centre outside every floor's xy AABB (+@room_margin) or below the floor top by > @below_floor
  - relations: candidate pairs (A non-fixed, non-structural; B any object whose AABB is within 2 cm of A's) at t=0.
    Geometric truth (independent of the predicates, TEST_PLAN 4.6c):
        on_top(A, B):  A's xy centre inside B's xy AABB and A's AABB bottom within +-@ontop_band of B's AABB top
        inside(A, B):  >= 90% of A's AABB volume inside B's AABB
    A relation is kept when the condition still holds at the end AND A's position in B's frame changed <= @move_tol.
    The OnTop / Inside predicates are evaluated on the same pairs at t=0 and at the end (initially-true pairs kept).
  - articulated joints: largest change of any joint position (revolute in deg, prismatic in mm), informational
  - NaN / inf in any pose (H), step time, GPU memory, peak RSS

Validity (construction only): the scene loaded (>= @min_objects objects), every pose finite before scoring.

@control (negative control, TEST_PLAN 4.9): "lift" teleports one resting object (@lift_object, or the first non-fixed
object with a geometric on_top relation on a non-floor support and nothing resting on it) @lift_dz straight up at t=0,
after the reference poses are taken (@lift_dxy sideways, default 0). It falls back onto its own spot within ~0.1 s: a
hop that lands back in place. The movers rule must FAIL by that transient (review2 M-2: the first version sampled every
0.5 s and missed it; the fix is the per-step displacement, not a sideways shove that fails by construction).
"""

import math

import torch as th

from cases import _bi_common as BI
from _lib import rgb as RGB
from _lib.case import NotMeasured, case


def _pair_geo(lo_a, hi_a, lo_b, hi_b, band):
    ca = (lo_a + hi_a) / 2
    on_top = bool(lo_b[0] <= ca[0] <= hi_b[0] and lo_b[1] <= ca[1] <= hi_b[1] and abs(lo_a[2] - hi_b[2]) <= band)
    inter = (th.minimum(hi_a, hi_b) - th.maximum(lo_a, lo_b)).clamp(min=0).prod()
    vol = (hi_a - lo_a).clamp(min=1e-9).prod()
    inside = bool(inter / vol >= 0.9)
    return on_top, inside


def _rel_pos(p_a, p_b, q_b):
    """A's position in B's frame."""
    import omnigibson.utils.transform_utils as T

    return T.quat2mat(q_b).T @ (p_a - p_b)


@case(
    id="i1_scene_rest",
    family="I",
    layer="L0",
    priority="P0",
    requirement="A full room left alone for 30 s stays as loaded: nothing moves > 1 cm, falls out, or loses its "
    "OnTop/Inside relation.",
    defaults={
        "scene": "Rs_int",
        "duration": 30.0,
        "sample_every_s": 0.5,
        "move_tol": 0.01,
        "ontop_band": 0.02,
        "room_margin": 0.1,
        "below_floor": 0.05,
        "og_settle_steps": 25,
        "min_objects": 50,
        "control": "none",
        "lift_object": None,
        "lift_dz": 0.05,
        "lift_dxy": [0.0, 0.0],
        "render": None,
        "rgb_every": 6,
        "rgb_eye": None,
        "rgb_target_category": "coffee_table",
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson import object_states as OS

    prm = ctx.params
    if prm["control"] not in ("none", "lift"):
        raise ValueError(f"control must be none or lift, got {prm['control']!r}")
    cfg = {"env": BI.env_overrides(), "scene": {"type": "InteractiveTraversableScene", "scene_model": prm["scene"]}}
    env = ctx.env = og.Environment(configs=cfg)
    scene = env.scene
    objs = [o for o in scene.objects]
    names = [o.name for o in objs]
    k = len(objs)
    dynamic = [i for i, o in enumerate(objs) if not o.fixed_base and o.category not in BI.STRUCTURAL]
    ctx.check("scene_loaded", k >= prm["min_objects"], {"n_objects": k})

    # ---- OmniGibson settle (evaluator _settle_and_finalize) ----
    env.reset()
    for _ in range(int(prm["og_settle_steps"])):
        og.sim.step_physics()
        for o in objs:
            o.keep_still()
    scene.update_initial_file()
    env.reset()

    def poses():
        ps, qs = [], []
        for o in objs:
            p, q = o.get_position_orientation()
            ps.append(p.float().cpu())
            qs.append(q.float().cpu())
        return th.stack(ps), th.stack(qs)

    p0, q0 = poses()
    ctx.check("poses_finite_at_start", bool(th.isfinite(p0).all() and th.isfinite(q0).all()), None)
    aabbs0 = [BI.aabb_np(o) for o in objs]
    floors = BI.floors_of(scene)
    floor_z = BI.floor_top_z(scene)
    floor_boxes = [BI.aabb_np(f) for f in floors]
    cats = {}
    for o in objs:
        cats[o.category] = cats.get(o.category, 0) + 1
    ctx.info["scene"] = {
        "model": prm["scene"],
        "n_objects": k,
        "n_dynamic": len(dynamic),
        "n_fixed": k - len(dynamic),
        "floor_top_z": floor_z,
        "categories": cats,
    }

    # ---- relations at t=0 ----
    band = float(prm["ontop_band"])
    rels = []  # (a, b, geo_on_top, geo_inside, pred_ontop0, pred_inside0)
    pred_err = []

    def pred_val(state, a, b):
        try:
            return bool(objs[a].states[state].get_value(objs[b]))
        except Exception as e:  # noqa: BLE001
            pred_err.append(f"{state.__name__}({names[a]},{names[b]}): {e!r}"[:300])
            return None

    for a in dynamic:
        lo_a, hi_a = aabbs0[a]
        for b in range(k):
            if b == a:
                continue
            lo_b, hi_b = aabbs0[b]
            if bool(((lo_a - 0.02) > hi_b).any() or ((hi_a + 0.02) < lo_b).any()):
                continue
            g_on, g_in = _pair_geo(lo_a, hi_a, lo_b, hi_b, band)
            has_on = OS.OnTop in objs[a].states
            has_in = OS.Inside in objs[a].states
            p_on = pred_val(OS.OnTop, a, b) if has_on else None
            p_in = pred_val(OS.Inside, a, b) if has_in else None
            if g_on or g_in or p_on or p_in:
                rels.append([a, b, g_on, g_in, p_on, p_in])
    ctx.info["n_candidate_relations"] = len(rels)

    # ---- negative control ----
    lifted = None
    if prm["control"] == "lift":
        if prm["lift_object"]:
            lifted = names.index(prm["lift_object"])
        else:
            # Only objects that nothing rests on: the first version picked the coffee table (on top of the carpet),
            # and teleporting it 5 cm up drove its top 5 cm into the laptop and the plant on it -- a penetration test,
            # not "an object falls" (Newton shot the plant 1.8 m away; i1_scene_rest_1202_1312 newton lift).
            supports = {r[1] for r in rels if r[2] or r[3]}
            cand = [r[0] for r in rels if r[2] and objs[r[1]].category not in BI.STRUCTURAL and r[0] not in supports]
            lifted = cand[0] if cand else dynamic[0]
        o = objs[lifted]
        # A pure 5 cm lift lands back on its own spot within ~0.1 s; only the per-step displacement sees it.
        dx, dy = (float(v) for v in prm["lift_dxy"])
        o.set_position_orientation(
            position=p0[lifted] + th.tensor([dx, dy, float(prm["lift_dz"])]), orientation=q0[lifted]
        )
        ctx.info["control"] = {
            "lifted_object": names[lifted],
            "lift_dz_m": float(prm["lift_dz"]),
            "lift_dxy_m": [dx, dy],
        }

    # ---- camera (one Kit video per case) ----
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (og.sim.get_sim_step_dt() * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=False,
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    if rgb.enabled:
        # Aim at the living-room coffee table (the lift control's object, with things on it) from inside its room:
        # the old fixed eye (2.6, -2.6, 2.6) was outside the walls and the video showed only a wall.
        tobj = next((o for o in objs if o.category == prm["rgb_target_category"]), objs[0])
        tlo, thi = BI.aabb_np(tobj)
        tgt = ((float(tlo[0]) + float(thi[0])) / 2, (float(tlo[1]) + float(thi[1])) / 2, float(thi[2]))
        eye, cam_info = (tuple(prm["rgb_eye"]), {"fixed": True}) if prm["rgb_eye"] else BI.room_camera(scene, tgt)
        ctx.info["rgb_camera"] = {"eye": list(eye), "target": list(tgt), "object": tobj.name, **cam_info}
        rgb.aim(eye, tgt)  # PhysX handle refresh: inside aim()

    # articulated joints
    art = [i for i, o in enumerate(objs) if getattr(o, "n_joints", 0) > 0 and o.category not in BI.STRUCTURAL]

    def joint_pos():
        out = {}
        for i in art:
            try:
                out[i] = objs[i].get_joint_positions().float().cpu()
            except Exception:  # noqa: BLE001
                pass
        return out

    j0 = joint_pos()
    jtypes = {}
    for i in art:
        try:
            jtypes[i] = [
                ("revolute" if "revolute" in str(j.joint_type).lower() else "prismatic")
                for j in objs[i].joints.values()
                if j.n_dof > 0
            ]
        except Exception:  # noqa: BLE001
            jtypes[i] = None

    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    every = max(1, int(round(prm["sample_every_s"] / dt)))
    timer = BI.StepTimer()
    max_disp = th.zeros(k)
    nonfinite = 0
    gpu_peak = BI.gpu_mem_mb()
    series_t, series_nmov = [], []
    ctx.begin_scoring()
    for s in range(n_steps):
        with timer:
            og.sim.step()
        rgb.maybe(s)
        p, q = poses()  # every step (review2 M-2): a hop that lands back between samples is still a mover
        bad = ~(th.isfinite(p).all(dim=1) & th.isfinite(q).all(dim=1))
        nonfinite = max(nonfinite, int(bad.sum()))
        d = (p - p0).norm(dim=1)
        d[bad] = float("inf")
        max_disp = th.maximum(max_disp, d)
        if (s + 1) % every == 0 or s == n_steps - 1:
            series_t.append(round((s + 1) * dt, 3))
            series_nmov.append(int((max_disp > prm["move_tol"]).sum()))
            if (s + 1) % (every * 10) == 0:
                g = BI.gpu_mem_mb()
                gpu_peak = max(gpu_peak or 0, g or 0)
    ctx.info["rgb_video"] = rgb.close()

    p1, q1 = poses()
    aabbs1 = [BI.aabb_np(o) for o in objs]
    movers = sorted(
        [
            (names[i], objs[i].category, 1000 * max_disp[i].item(), 1000 * (p1[i] - p0[i]).norm().item())
            for i in range(k)
            if max_disp[i] > prm["move_tol"]
        ],
        key=lambda x: -x[2],
    )

    # out of the house / below the floor
    def outside(i):
        c = p1[i]
        if not bool(th.isfinite(c).all()):
            return True
        m = float(prm["room_margin"])
        in_xy = any(lo[0] - m <= c[0] <= hi[0] + m and lo[1] - m <= c[1] <= hi[1] + m for lo, hi in floor_boxes)
        below = aabbs1[i][1][2] < floor_z - float(prm["below_floor"])  # whole AABB under the floor top
        return (not in_xy) or bool(below)

    fell = [names[i] for i in range(k) if objs[i].category not in BI.STRUCTURAL and outside(i)]

    # relations at the end
    geo_total = geo_kept = 0
    pred_total = pred_kept = 0
    broken_geo, broken_pred = [], []
    for a, b, g_on, g_in, p_on, p_in in rels:
        lo_a, hi_a = aabbs1[a]
        lo_b, hi_b = aabbs1[b]
        e_on, e_in = _pair_geo(lo_a, hi_a, lo_b, hi_b, band)
        rel_move = (_rel_pos(p1[a], p1[b], q1[b]) - _rel_pos(p0[a], p0[b], q0[b])).norm().item()
        for kind, g0, g1 in (("on_top", g_on, e_on), ("inside", g_in, e_in)):
            if g0:
                geo_total += 1
                ok = g1 and rel_move <= prm["move_tol"]
                geo_kept += int(ok)
                if not ok:
                    broken_geo.append(
                        {
                            "kind": kind,
                            "a": names[a],
                            "b": names[b],
                            "still_geo": g1,
                            "relative_move_mm": round(1000 * rel_move, 2),
                        }
                    )
        for kind, st, v0 in (("OnTop", OS.OnTop, p_on), ("Inside", OS.Inside, p_in)):
            if v0:
                pred_total += 1
                v1 = pred_val(st, a, b)
                pred_kept += int(bool(v1))
                if not v1:
                    broken_pred.append(
                        {
                            "pred": kind,
                            "a": names[a],
                            "b": names[b],
                            "end": v1,
                            "relative_move_mm": round(1000 * rel_move, 2),
                        }
                    )
    # predicate vs geometry agreement at t=0 (informational: geometry is a crude AABB test)
    agree_on = sum(1 for r in rels if r[4] is not None and bool(r[4]) == r[2])
    n_on = sum(1 for r in rels if r[4] is not None)

    jmax_deg = jmax_mm = 0.0
    jworst = jworst_mm = None
    j1 = joint_pos()
    for i, q in j0.items():
        if i not in j1 or not jtypes.get(i) or len(jtypes[i]) != len(q):
            continue
        for t_, a0, a1 in zip(jtypes[i], q.tolist(), j1[i].tolist()):
            if t_ == "revolute" and abs(math.degrees(a1 - a0)) > jmax_deg:
                jmax_deg, jworst = abs(math.degrees(a1 - a0)), names[i]
            if t_ == "prismatic" and abs(1000 * (a1 - a0)) > jmax_mm:
                jmax_mm, jworst_mm = abs(1000 * (a1 - a0)), names[i]

    ctx.invariants = {"nonfinite_max": nonfinite}
    ctx.metrics = {
        "n_movers": len(movers),
        "n_fell_out": len(fell),
        "max_displacement_mm": 1000 * max_disp.max().item() if k else 0.0,
        "max_displacement_object": names[int(max_disp.argmax())] if k else None,
        "relations_geo_total": geo_total,
        "relations_geo_kept_fraction": (
            geo_kept / geo_total if geo_total else NotMeasured("no geometric on-top / inside relation at t=0")
        ),
        "joint_max_change_deg": jmax_deg,
        "joint_max_change_mm": jmax_mm,
        "joint_worst_object": jworst,  # worst revolute joint (deg)
        "joint_worst_object_prismatic": jworst_mm,
        "movers": [
            {"name": n, "category": c, "max_mm": round(m, 2), "end_mm": round(e, 2)} for n, c, m, e in movers[:60]
        ],
        "fell_out": fell[:60],
        "relations_geo_broken": broken_geo[:60],
    }
    ctx.predicates = {
        "relations_pred_total": pred_total,
        "relations_pred_kept_fraction": (
            pred_kept / pred_total if pred_total else NotMeasured("no OnTop / Inside pair true at t=0")
        ),
        "relations_pred_broken": broken_pred[:60],
        "ontop_pred_vs_geo_agree_t0": agree_on / n_on if n_on else None,
        "predicate_errors": pred_err[:20],
        "n_predicate_errors": len(pred_err),
    }
    ctx.info["series"] = {"t": series_t, "n_movers": series_nmov}
    ctx.perf = {**timer.stats(), "gpu_mem_mb_peak": gpu_peak, "rss_peak_mb": BI.rss_mb()}
    ctx.state_arrays = {"pos": p1.numpy(), "quat": q1.numpy()}
