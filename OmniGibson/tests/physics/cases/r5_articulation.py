# Generated from physics_suite/cases/r5_articulation.py by tools/sync_to_repo.py; edit the source.
# source sha256: 0fe61f0e34b28187
"""R5: open and close a drawer / a cabinet door 20 times (TEST_PLAN.md section 6, R5).

Requirement: half of all BEHAVIOR tasks (48 of B100) involve articulated furniture: open the fridge, close the
drawer. Joint limits must hold when a drawer or door is pushed into them (no overshoot, no bounce back past the
Open threshold), the Open predicate must be right at both ends, and nothing may explode.

Scene: empty scene, one articulated object (@object, BEHAVIOR-1K asset, fixed base, standing on the floor). One
joint is driven (@joint, default: the first joint of @joint_type among the object's Open-relevant joints, else among
all its joints). The other joints are left alone.

Drive: joint velocity (TEST_PLAN: "position target or velocity"; object joints are passive, not motor-driven, so
OmniGibson only allows setting the joint velocity directly): every step the joint velocity is set to +-@speed
(prismatic m/s, revolute rad/s) until the joint is within half a step of travel (@speed dt / 2: 1.25 mm / 0.24 deg at
120 Hz) of the target limit, or within @reach_frac of the travel if given; then the command stops and the joint
coasts into the limit and dwells there for @dwell_s, untouched. (The first version stopped 1% of the travel short,
3.6 mm / 1.8 deg: the PhysX door's joint damping stops it ~0.8 deg after the command ends, so it never reached either
limit and the overshoot rules tested nothing: r5_articulation_1202_0441 physx revolute, G5 40 of 40 ends.) The open
end is the
limit Open treats as open (its joint direction). One cycle = open + close; @n_cycles cycles.

Per end, per cycle: overshoot past the limit (max over the dwell; prismatic mm, revolute deg), whether the limit was
hit at all (max (q - limit) * sign >= -@hit_tol: a drawer stopped short by damping never tests the limit), the bounce
back over the last @bounce_window_s of the @dwell_s dwell (worst = largest distance back from the limit in that window,
gated at half of Open's 5% threshold; mean and spread are info, so an oscillating joint is not read at one phase),
the Open predicate at the end of the dwell against the GEOMETRIC truth at that same instant (any Open-relevant joint
more than 5% of its travel from its closed end, asset limits; ends within @open_ambiguity of that threshold are not
judged), and whether the end was reached within @timeout_s. The predicate is judged against the pose the joint is
really in, so a bounce (G6) does not show up as a predicate error (review2 M-4); whether the end STATE was the
commanded one is info (open_state_vs_commanded_errors).
Link follows joint: validity before scoring (teleport to mid-travel), and every 4 steps as info. Both engines here are
reduced-coordinate (the link pose is forward kinematics of q), so this cannot fail on either; it stays as a sanity
check, not a gate (review2 M-3). Explosion: NaN, the fastest link (m/s, from the
change of each link's collision-AABB centre; the door link's own origin sits on the hinge), base motion, drift of
the other joints. @joint_type must match the driven joint's actual kind (validity), since rules select on it.
Negative control: @control = limit_extend raises the open-end limit by 2 cm / 5 deg in-process and drives to the new
limit, while the overshoot is still measured against the asset's limit: the overshoot rule must FAIL.
"""

import math
import time

import torch as th

from cases import _rigid_extra as X
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case


def _jtype(j):
    t = str(j.joint_type).lower()
    return "prismatic" if "prismatic" in t else ("revolute" if "revolute" in t else t)


def _q(j):
    return float(j.get_state()[0].reshape(-1)[0])


@case(
    id="r5_articulation",
    family="R",
    layer="L1",
    priority="P0",
    requirement="A drawer / door driven into its limits 20 times: no limit overshoot (<=1 cm / 1 deg), Open right at "
    "both ends, no explosion.",
    defaults={
        "object": "bottom_cabinet/immwzb",
        "joint_type": "prismatic",
        "joint": None,
        "n_cycles": 20,
        "speed": None,
        "reach_frac": None,
        "dwell_s": 1.0,
        "bounce_window_s": 0.2,
        "open_ambiguity": None,
        "timeout_s": 5.0,
        "hit_tol": None,
        "control": None,
        "rgb_every": 4,
        "rgb_elev": 25,
        "rgb_az": -50,
        "rgb_fill": 0.6,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import Open
    from omnigibson.object_states.open_state import _get_relevant_joints

    prm = ctx.params
    cat, model = prm["object"].split("/")
    env = ctx.env = X.make_env_fine(prm.get("step_hz", 120))  # og.sim.step() = one physics step
    obj = S.add_object(env, "articulated", cat, model, position=(0.0, 0.0, 2.0), fixed_base=True)
    lo, hi = [t.float().cpu() for t in obj.aabb]
    pos = obj.get_position_orientation()[0].float().cpu()
    obj.set_position_orientation(position=pos - th.tensor([0.0, 0.0, lo[2].item() - 0.002]))
    og.sim.play()
    og.sim.step()

    both_sides, rel_joints, rel_dirs = _get_relevant_joints(obj)
    key_of = {id(jj): k for k, jj in obj.joints.items()}  # JointPrim.name is "<obj>:joint_<key>"; use the dict keys
    rel_names = [key_of.get(id(j), j.name) for j in rel_joints]
    ctx.info["joints"] = {
        n: {
            "type": _jtype(j),
            "lower": float(j.lower_limit),
            "upper": float(j.upper_limit),
            "open_relevant": n in rel_names,
            "friction": float(j.friction) if j.friction is not None else None,
            "damping": float(j.damping) if j.damping is not None else None,
        }
        for n, j in obj.joints.items()
    }
    if prm["joint"]:
        jname = prm["joint"]
    else:
        cands = [key_of.get(id(j), j.name) for j in rel_joints if _jtype(j) == prm["joint_type"]] or [
            n for n, j in obj.joints.items() if _jtype(j) == prm["joint_type"]
        ]
        jname = cands[0] if cands else None
    ctx.check("joint_found", jname in obj.joints, {"joint": jname, "type": prm["joint_type"]})
    if jname not in obj.joints:
        return
    j = obj.joints[jname]
    prismatic = _jtype(j) == "prismatic"
    ctx.check("joint_type_matches", _jtype(j) == prm["joint_type"], {"param": prm["joint_type"], "actual": _jtype(j)})
    lower, upper = float(j.lower_limit), float(j.upper_limit)
    direction = rel_dirs[rel_names.index(jname)] if jname in rel_names else 1
    open_end, closed_end = (upper, lower) if direction >= 0 else (lower, upper)
    drive_open = open_end  # where the open stroke drives to (differs from open_end only in the negative control)
    if prm.get("control") == "limit_extend":
        ext = (0.02 if prismatic else math.radians(5.0)) * (1 if open_end == upper else -1)
        if open_end == upper:
            j.upper_limit = upper + ext
        else:
            j.lower_limit = lower + ext
        og.sim.step()
        drive_open = open_end + ext
        ctx.info["negative_control"] = {
            "limit_extend": ext,
            "limits_after": [float(j.lower_limit), float(j.upper_limit)],
        }
    travel = upper - lower
    speed = prm["speed"] or (0.3 if prismatic else 1.0)
    unit = 1000.0 if prismatic else math.degrees(1.0)  # report in mm / deg
    hit_tol = prm["hit_tol"] if prm["hit_tol"] is not None else (0.001 if prismatic else math.radians(0.2))
    dt0 = og.sim.get_sim_step_dt()
    reach_tol = prm["reach_frac"] * travel if prm["reach_frac"] is not None else 0.5 * speed * dt0
    open_thr = 0.05 * travel  # Open's JOINT_THRESHOLD_BY_TYPE (5% of the travel from the closed end)
    amb = prm["open_ambiguity"] if prm["open_ambiguity"] is not None else (0.0005 if prismatic else math.radians(0.25))
    # geometric truth for Open, from the ASSET limits read here (the control's extended limit is not used)
    rel_geo = [(jj, float(jj.lower_limit), float(jj.upper_limit), d) for jj, d in zip(rel_joints, rel_dirs)]

    def open_truth():
        """(truth, ambiguous): any Open-relevant joint > 5% of its travel from its closed end; ambiguous if the
        decisive joint is within @open_ambiguity of that threshold."""
        best = -1e9
        for jj, lo_, hi_, d in rel_geo:
            closed_ = lo_ if d == 1 else hi_
            dist = (_q(jj) - closed_) * (1 if d == 1 else -1) - 0.05 * (hi_ - lo_)
            best = max(best, dist)
        return best > 0, abs(best) < amb

    ctx.info.update(
        {
            "joint": jname,
            "joint_kind": "prismatic" if prismatic else "revolute",
            "lower": lower,
            "upper": upper,
            "open_end": open_end,
            "closed_end": closed_end,
            "speed": speed,
            "reach_tol": reach_tol,
            "open_relevant_joints": rel_names,
            "open_both_sides": bool(both_sides),
        }
    )
    ctx.check("joint_has_limits", math.isfinite(travel) and travel > 0, {"lower": lower, "upper": upper})
    others = [o for n, o in obj.joints.items() if n != jname and _jtype(o) in ("prismatic", "revolute")]

    # start closed, at rest
    for jj in obj.joints.values():
        if _jtype(jj) in ("prismatic", "revolute"):
            jj.keep_still()
    j.set_pos(closed_end)
    og.sim.step()
    ctx.check("predicate_closed_at_start", not obj.states[Open].get_value(), {"open": obj.states[Open].get_value()})
    q_others0 = [_q(o) for o in others]
    base0 = obj.get_position_orientation()[0].float().cpu()
    child = obj.links.get(str(j.body1).split("/")[-1])

    def link_state():
        pc, qc = child.get_position_orientation()
        return pc.float().cpu(), qc.float().cpu(), child.aabb_center.float().cpu()

    ref_q = _q(j)
    ref_pose = link_state()

    def kin_mismatch():
        """|link motion - joint motion| since the reference pose, in mm or deg."""
        p1, q1, c1 = link_state()
        dq = abs(_q(j) - ref_q)
        if prismatic:
            moved = (c1 - ref_pose[2]).norm().item()
            return abs(moved - dq) * 1000.0, moved * 1000.0
        ang = RG.quat_angle_deg(ref_pose[1], q1)  # in [0, 180]: compare with the joint angle folded the same way
        dq_deg = math.degrees(dq) % 360.0
        return abs(ang - min(dq_deg, 360.0 - dq_deg)), ang

    # validity (construction, before scoring): teleport to mid-travel and back; the link must follow the coordinate
    j.set_pos(0.5 * (lower + upper))
    og.sim.step()
    mm, moved = kin_mismatch()
    ctx.check(
        "link_follows_joint",
        child is not None and mm <= (1.0 if prismatic else 1.0),
        {
            "mismatch": mm,
            "link_moved": moved,
            "joint_moved": abs(_q(j) - ref_q) * unit,
            "unit": "mm" if prismatic else "deg",
        },
    )
    j.set_pos(closed_end)
    j.keep_still()
    og.sim.step()
    ref_q = _q(j)
    ref_pose = link_state()

    dt = og.sim.get_sim_step_dt()
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    if rgb.enabled:
        # view the front (the side the drawers / doors open towards): the moving link's offset from the base
        j.set_pos(open_end)
        og.sim.step()
        child = obj.links.get(str(j.body1).split("/")[-1])
        az = prm["rgb_az"]
        if child is not None:
            d = (child.aabb_center - obj.aabb_center).float().cpu()
            if d[:2].norm() > 0.02:
                az = math.degrees(math.atan2(d[1].item(), d[0].item())) + prm["rgb_az"] + 90.0
        ctx.info["camera"] = RG.aim_at_objects(rgb, [obj], prm["rgb_elev"], az, prm["rgb_fill"], aim_frac=0.5)
        j.set_pos(closed_end)
        j.keep_still()
        og.sim.step()
    frame = [0]
    step_ms, nonfinite = [], 0
    max_link_speed, max_base_disp, max_other_drift, max_reported, max_kin = 0.0, 0.0, 0.0, 0.0, 0.0
    links = list(obj.links.values())
    link_p_prev = [None]
    trace = {"t": [], "q": []}

    def one_step(cmd):
        nonlocal nonfinite, max_link_speed, max_base_disp, max_other_drift, max_reported, max_kin
        if cmd is not None:
            j.set_vel(cmd)
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        rgb.maybe(frame[0])
        frame[0] += 1
        q = _q(j)
        if not math.isfinite(q):
            nonfinite += 1
        if frame[0] % 4 == 0:
            # link speed from the change of each link's collision-AABB centre over 4 steps (the door link's origin and
            # COM as reported sit on its hinge, so the reported velocity stays 0 while the door swings: info only)
            lp = th.stack([l.aabb_center.float().cpu() for l in links])
            if link_p_prev[0] is not None:
                sp = ((lp - link_p_prev[0]).norm(dim=1).max() / (4 * dt)).item()
                max_link_speed = max(max_link_speed, sp if math.isfinite(sp) else 1e9)
            link_p_prev[0] = lp
            rv = max(l.get_linear_velocity().float().cpu().norm().item() for l in links)
            max_reported = max(max_reported, rv if math.isfinite(rv) else 1e9)
            max_base_disp = max(max_base_disp, (obj.get_position_orientation()[0].float().cpu() - base0).norm().item())
            if others:
                max_other_drift = max(max_other_drift, max(abs(_q(o) - q0) for o, q0 in zip(others, q_others0)))
            max_kin = max(max_kin, kin_mismatch()[0])
            trace["t"].append(round(frame[0] * dt, 4))
            trace["q"].append(round(q, 5))
        return q

    ends = []
    n_dwell = int(round(prm["dwell_s"] / dt))
    n_win = max(1, min(n_dwell, int(round(prm["bounce_window_s"] / dt))))
    ctx.begin_scoring()
    n_timeout = int(round(prm["timeout_s"] / dt))
    for c in range(prm["n_cycles"]):
        for end_name, target, drive_to in (("open", open_end, drive_open), ("closed", closed_end, closed_end)):
            sgn = 1.0 if drive_to > _q(j) else -1.0
            reached, steps = False, 0
            q = _q(j)
            over_drive = -1e9  # the last driven step may already reach the limit
            while steps < n_timeout:
                if (drive_to - q) * sgn <= reach_tol:
                    reached = True
                    break
                q = one_step(sgn * speed)
                steps += 1
                over_drive = max(over_drive, (q - target) * sgn)
            over = over_drive
            offs = []
            for _ in range(n_dwell):
                q = one_step(None)
                over = max(over, (q - target) * sgn)
                offs.append((q - target) * sgn * unit)
            win = offs[-n_win:] if offs else [(q - target) * sgn * unit]
            pred = bool(obj.states[Open].get_value())
            truth, ambiguous = open_truth()
            ends.append(
                {
                    "cycle": c,
                    "end": end_name,
                    "reached": reached,
                    "approach_s": steps * dt,
                    "limit_hit": over >= -hit_tol,
                    "overshoot": over * unit,
                    "final_offset": (q - target) * sgn * unit,
                    "bounce_worst": max(-o for o in win),
                    "bounce_mean": -sum(win) / len(win),
                    "bounce_spread": max(win) - min(win),
                    "open_pred": pred,
                    "open_truth": truth,
                    "open_ambiguous": ambiguous,
                    "open_correct": ambiguous or pred == truth,
                    "open_state_as_commanded": pred == (end_name == "open"),
                }
            )
    ctx.info["rgb_video"] = rgb.close()
    ctx.info["ends"] = ends
    ctx.info["trace"] = trace
    u = "mm" if prismatic else "deg"
    ovs = [e["overshoot"] for e in ends if e["reached"]]
    ctx.invariants = {"nonfinite_max": nonfinite}
    ctx.metrics = {
        "joint_kind": "prismatic" if prismatic else "revolute",
        f"max_overshoot_{u}": max(ovs, default=None),
        "max_overshoot": max(ovs, default=None),
        "overshoot_unit": u,
        "max_overshoot_open_end": max(
            [e["overshoot"] for e in ends if e["end"] == "open" and e["reached"]], default=None
        ),
        "max_overshoot_closed_end": max(
            [e["overshoot"] for e in ends if e["end"] == "closed" and e["reached"]], default=None
        ),
        "max_bounce_back": max(e["bounce_worst"] for e in ends),
        "max_bounce_back_mean": max(e["bounce_mean"] for e in ends),
        "max_bounce_spread": max(e["bounce_spread"] for e in ends),
        "bounce_back_over_half_open_threshold": max(e["bounce_worst"] for e in ends) / (0.5 * open_thr * unit),
        "open_threshold": open_thr * unit,
        "open_threshold_margin": open_thr * unit - max(e["bounce_worst"] for e in ends),
        "limit_not_hit_count": sum(1 for e in ends if e["reached"] and not e["limit_hit"]),
        "max_link_kinematic_mismatch": max_kin,
        "not_reached_count": sum(1 for e in ends if not e["reached"]),
        "open_predicate_errors": sum(1 for e in ends if not e["open_correct"]),
        "open_ambiguous_ends": sum(1 for e in ends if e["open_ambiguous"]),
        "open_state_vs_commanded_errors": sum(1 for e in ends if not e["open_state_as_commanded"]),
        "open_errors_at_open_end": sum(1 for e in ends if e["end"] == "open" and not e["open_state_as_commanded"]),
        "open_errors_at_closed_end": sum(1 for e in ends if e["end"] == "closed" and not e["open_state_as_commanded"]),
        "max_link_speed_m_s": max_link_speed,
        "max_link_reported_velocity_m_s": max_reported,
        "max_base_displacement_mm": 1000 * max_base_disp,
        "max_other_joint_drift": max_other_drift,
        "n_ends": len(ends),
    }
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    p, q = RG.poses([obj])
    ctx.state_arrays = {"pos": p.numpy(), "quat": q.numpy(), "q": th.tensor([_q(j)]).numpy()}
    _plot(ctx, trace, lower, upper, prm, unit, u)


def _plot(ctx, trace, lower, upper, prm, unit, u):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from omnigibson.macros import gm

        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(trace["t"], [q * unit for q in trace["q"]], lw=0.8)
        for lim in (lower, upper):
            ax.axhline(lim * unit, color="k", ls="--", lw=0.8)
        ax.set_xlabel("t [s]")
        ax.set_ylabel(f"joint position [{u}]")
        ax.set_title(f"R5 {prm['object']} {ctx.info.get('joint')} ({ctx.info.get('joint_kind')}), {gm.PHYSICS_BACKEND}")
        fig.tight_layout()
        fig.savefig(ctx.out / "final.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        ctx.info["plot_error"] = repr(e)
