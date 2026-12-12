# Generated from physics_suite/cases/i2_task_init.py by tools/sync_to_repo.py; edit the source.
# source sha256: dd5c468c69562376
"""I2: BEHAVIOR challenge task initial states stay true while nothing happens (TEST_PLAN.md section 6, I2).

Requirement: every challenge episode starts from a stored task instance whose BDDL :init conditions (ontop, inside,
inroom, open, ...) all hold. If the physics moves things while the robot is still standing there, the task starts
from a state the task designer never wrote (a bowl already off the shelf, a door already ajar), and a policy is
scored against a broken setup. One config = one task (@task), loaded the way the challenge evaluator loads it.

Scene: omnigibson.eval.utils.eval_utils.generate_basic_environment_config(@task) + the evaluator's partial scene load
(only the task's rooms, TASK_NAMES_TO_ROOMS), BehaviorTask with the cached template instance (activity instance 0,
from 2026-challenge-task-instances), R1Pro configured as the eval robot (velocity base, position arms, 250 kg base
link) without cameras at the task's robot start pose; gm.USE_GPU_DYNAMICS=False and no viewer camera (unless recording),
as the evaluator sets them. OmniGibson's settle as the evaluator does it
(_settle_and_finalize): 25 physics substeps with keep_still() on every task object, update_initial_file(), env.reset().
Then @duration s of env.step with a hold action (base velocity 0, joints at the reset pose).

A SAMPLE of the B100 tasks (the plan lists which); the full B100 sweep is not part of this suite.

Metrics (all physics outcomes, judged): the compiled BDDL initial conditions evaluated with the task's own evaluator
at t=0 (right after OmniGibson's settle) and at the end:
- init_true_at_start_fraction: conditions true at t=0 / all (G0: the settle is physics, so a condition the settle
  broke is a failure, not a filtered-out entry; review2 B-4);
- init_kept_fraction: conditions true at t=0 still true at the end (G1); NotMeasured if none was true at t=0;
- n_task_objects_moved: task objects whose position moved > @move_tol from t=0 at ANY env step of the hold (G2;
  geometric, independent of the predicates: a condition can hold although its object moved), max displacement info.
Validity (construction only): the task loaded with every non-future scope entity assigned.

@control (negative control, TEST_PLAN 4.9): "perturb" moves one task object that appears in a true ontop / inside /
under / nextto condition at t=0 (@perturb_object or the first one) by @perturb_offset (default 0.6 m sideways and
0.3 m up) right after the t=0 evaluation; it ends somewhere else, so its condition breaks and G1 must FAIL. The
displacement reference is taken after the move, so G2 sees only what physics does next (the object falls 0.3 m).
"""

import torch as th

from cases import _bi_common as BI
from _lib import rgb as RGB
from _lib.case import NotMeasured, case

KINEMATIC = ("ontop", "inside", "under", "nextto", "touching", "overlaid", "draped")


def _cond_text(c):
    for attr in ("terms", "body"):
        v = getattr(c, attr, None)
        if v:
            try:
                return " ".join(str(x) for x in v)
            except Exception:  # noqa: BLE001
                pass
    return str(c)[:200]


def _leaf(c):
    """(predicate name, args, negated) of a single-predicate HEAD, else None."""
    node = c
    neg = False
    for _ in range(4):
        kids = getattr(node, "children", None)
        if not kids or len(kids) != 1:
            break
        if type(node).__name__ == "Negation":
            neg = not neg
        node = kids[0]
    body = getattr(node, "body", None)
    name = getattr(node, "STATE_NAME", None)
    if body is None or name is None:
        return None
    return str(name), [str(b) for b in body], neg


@case(
    id="i2_task_init",
    family="I",
    layer="L3",
    priority="P1",
    requirement="Every BDDL :init condition of a loaded challenge task instance (a sample of B100 tasks) holds after "
    "OmniGibson's settle and still holds, with no task object moving > 1 cm, after 10 s of doing nothing.",
    defaults={
        "task": "turning_on_radio",
        "duration": 10.0,
        "partial_scene_load": True,
        "og_settle_steps": 25,
        "move_tol": 0.01,
        "control": "none",
        "perturb_object": None,
        "perturb_offset": [0.6, 0.0, 0.3],
        "render": None,
        "rgb_every": 6,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.eval.utils.eval_utils import TASK_NAMES_TO_ROOMS, generate_basic_environment_config
    from omnigibson.utils.asset_utils import get_dataset_path
    from omnigibson.utils.bddl_utils import is_system_bddl_inst

    import yaml

    prm = ctx.params
    if prm["control"] not in ("none", "perturb"):
        raise ValueError(f"control must be none or perturb, got {prm['control']!r}")
    task = prm["task"]
    # As the challenge evaluator (omnigibson/eval/evaluator.py, eval.py): CPU PhysX dynamics and no viewer camera.
    # With GPU dynamics + the viewer camera, Kit ran out of the 16 GB GPU loading house_single_floor's textures
    # (segfault, i2_task_init_1202_1331 sorting_vegetables physx). Newton ignores USE_GPU_DYNAMICS.
    from omnigibson.macros import gm

    gm.USE_GPU_DYNAMICS = False
    if not prm.get("render"):
        gm.RENDER_VIEWER_CAMERA = False
    ctx.info["eval_macros"] = {"USE_GPU_DYNAMICS": gm.USE_GPU_DYNAMICS, "RENDER_VIEWER_CAMERA": gm.RENDER_VIEWER_CAMERA}
    avail = yaml.safe_load(open(f"{get_dataset_path('2026-challenge-task-instances')}/metadata/available_tasks.yaml"))
    task_cfg = avail[task][0]
    cfg = generate_basic_environment_config(task_name=task, task_cfg=task_cfg)
    if prm["partial_scene_load"]:
        cfg["scene"]["load_room_instances"] = TASK_NAMES_TO_ROOMS[task]
    cfg["env"].update(BI.env_overrides())
    robot = BI.r1pro_eval_robot()
    robot["position"] = task_cfg["robot_start_position"]
    robot["orientation"] = task_cfg["robot_start_orientation"]
    cfg["robots"] = [robot]
    ctx.info["task"] = {
        "name": task,
        "scene_model": task_cfg["scene_model"],
        "instance": "template (activity instance 0)",
        "rooms": cfg["scene"].get("load_room_instances"),
    }
    env = ctx.env = og.Environment(configs=cfg)
    r = env.scene.robots[0]
    BI.apply_eval_base_mass(r)
    scope = env.task.object_scopes[0]
    future = getattr(env.task, "future_obj_instances", set()) or set()
    unassigned = [k for k, v in scope.items() if v is None and k not in future]
    ctx.check("scope_assigned", not unassigned, {"unassigned": unassigned[:20]})
    ctx.info["scene"] = {"n_objects": len(env.scene.objects)}

    # ---- OmniGibson settle (evaluator _settle_and_finalize) ----
    env.reset()
    ents = [e for k, e in scope.items() if e is not None and not is_system_bddl_inst(k)]
    for _ in range(int(prm["og_settle_steps"])):
        og.sim.step_physics()
        for e in ents:
            e.keep_still()
    env.scene.update_initial_file()
    env.reset()

    conds = env.task.compiled_task.initial_conditions
    nl = getattr(env.task, "activity_natural_language_initial_conditions", None)

    def evaluate():
        vals, errs = [], []
        for i, c in enumerate(conds):
            try:
                vals.append(bool(c.evaluate(lambda p, *e: env.task._evaluate_predicate(0, p, *e))))
            except Exception as ex:  # noqa: BLE001
                vals.append(None)
                errs.append(f"{i}: {ex!r}"[:300])
        return vals, errs

    objs = [
        (k, e)
        for k, e in scope.items()
        if e is not None and not is_system_bddl_inst(k) and hasattr(e, "get_position_orientation") and e is not r
    ]

    def poses():
        return th.stack([e.get_position_orientation()[0].float().cpu() for _, e in objs])

    v0, e0 = evaluate()
    leaves = [_leaf(c) for c in conds]

    perturbed = None
    if prm["control"] == "perturb":
        cand = []
        for v, lf in zip(v0, leaves):
            if v and lf and lf[0].lower() in KINEMATIC and not lf[2]:
                cand.append(lf[1][0])
        want = prm["perturb_object"] or next(
            (c for c in cand if scope.get(c) is not None and not getattr(scope[c], "fixed_base", True)), None
        )
        if want is None:
            raise RuntimeError(f"no movable object in a true kinematic init condition (candidates {cand[:10]})")
        e = scope[want]
        p, q = e.get_position_orientation()
        e.set_position_orientation(
            position=p + th.tensor(prm["perturb_offset"], dtype=p.dtype, device=p.device), orientation=q
        )
        perturbed = want
        ctx.info["control"] = {"perturbed": want, "offset_m": prm["perturb_offset"]}

    p0 = poses()  # displacement reference: after the control's move (G2 judges only what physics does from here)
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (og.sim.get_sim_step_dt() * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=False,
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    if rgb.enabled and len(objs):
        # The old orbit eye around the bounding box of all task objects (spread over several rooms) ended up inside
        # walls (the video showed only a wall). Aim at the task objects of the room holding most of them (agent and
        # floors excluded), from an eye inside that room (BI.room_camera).
        seg = env.scene.seg_map
        keep = [i for i, (k, _) in enumerate(objs) if not k.startswith(("agent.", "floor."))] or list(range(len(objs)))
        rooms = [seg.get_room_instance_by_point(p0[i, :2].tolist()) for i in keep]
        best = max(set(rooms), key=lambda x: (x is not None, rooms.count(x)))
        sel = [i for i, rm in zip(keep, rooms) if rm == best]
        tgt = p0[sel].median(dim=0).values.tolist()
        eye, cam_info = BI.room_camera(env.scene, tgt, dist=2.0, height=1.6)
        ctx.info["rgb_camera"] = {
            "eye": list(eye),
            "target": tgt,
            "room": best,
            "objects": [objs[i][0] for i in sel],
            **cam_info,
        }
        rgb.aim(eye, tgt)  # PhysX handle refresh: inside aim()

    q_hold = th.tensor(robot["reset_joint_pos"], dtype=th.float32)
    a_hold = BI.joint_hold_action(r, q_hold)
    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    timer = BI.StepTimer()
    max_disp = th.zeros(len(objs))
    nonfinite = 0
    ctx.begin_scoring()
    for s in range(n_steps):
        with timer:
            env.step(a_hold)
        rgb.maybe(s)
        p = poses()  # every env step: a hop that lands back in place still counts (review2 M-2, as I1)
        bad = ~th.isfinite(p).all(dim=1)
        nonfinite = max(nonfinite, int(bad.sum()))
        d = (p - p0).norm(dim=1)
        d[bad] = float("inf")
        max_disp = th.maximum(max_disp, d)
    ctx.info["rgb_video"] = rgb.close()
    v1, e1 = evaluate()

    true0 = [i for i, v in enumerate(v0) if v]
    kept = [i for i in true0 if v1[i]]
    broken = [
        {
            "i": i,
            "cond": _cond_text(conds[i]),
            "leaf": leaves[i],
            "nl": nl[i] if isinstance(nl, (list, tuple)) and len(nl) == len(conds) else None,
            "end": v1[i],
        }
        for i in true0
        if not v1[i]
    ]
    false0 = [
        {"i": i, "cond": _cond_text(conds[i]), "leaf": leaves[i], "value": v0[i]} for i, v in enumerate(v0) if not v
    ]
    movers = sorted(
        [(objs[i][0], round(1000 * max_disp[i].item(), 2)) for i in range(len(objs)) if max_disp[i] > prm["move_tol"]],
        key=lambda x: -x[1],
    )
    ctx.invariants = {"nonfinite_max": nonfinite}
    ctx.predicates = {
        "init_conditions_total": len(conds),
        "init_true_at_start": len(true0),
        "init_kept_fraction": len(kept) / len(true0) if true0 else NotMeasured("no init condition true at t=0"),
        "init_true_at_start_fraction": len(true0) / len(conds) if conds else NotMeasured("task has no init conditions"),
        "init_broken": broken[:40],
        "init_false_at_start": false0[:40],
        "init_all_true_at_start": len(true0) == len(conds),
        "eval_errors": (e0 + e1)[:20],
    }
    ctx.metrics = {
        "n_task_objects": len(objs),
        "n_task_objects_moved": len(movers),
        "task_objects_moved": movers[:40],
        "max_task_object_displacement_mm": 1000 * max_disp.max().item() if len(objs) else 0.0,
    }
    ctx.info["perturbed"] = perturbed
    ctx.perf = {**timer.stats(), "gpu_mem_mb": BI.gpu_mem_mb(), "rss_peak_mb": BI.rss_mb()}
    ctx.state_arrays = {"pos": poses().numpy()}
