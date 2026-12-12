# Generated from physics_suite/cases/b1_robot_stand.py by tools/sync_to_repo.py; edit the source.
# source sha256: 791ac860b2615a30
"""B1: R1Pro stands still on the Rs_int floor, then drives 1 m and turns 90 deg (TEST_PLAN.md section 6, B1).

Requirement: all 100 challenge tasks are done by R1Pro. Before it touches anything it has to stand on the floor without
sliding, sinking or hopping, and its base has to go where the controller sends it (navigation, base alignment for
grasping). PR #2400 changes floor collision handling, which acts directly on the wheels.

Scene: Rs_int with only floors / walls / ceilings loaded (the floor the challenge robot drives on; no furniture in the
way), R1Pro configured as OmniGibson's challenge eval does (omnigibson/eval/r1pro.yaml: HolonomicBaseJointController in
velocity mode, vel_kp 150; trunk / arms held at the eval reset pose by position controllers; grippers held open), no
cameras. Env rates as the eval: 30 Hz actions, 120 Hz physics. The robot starts at @start_xy with yaw @start_yaw_deg.

Phases (all driven by env.step with base velocity commands):
  settle   @settle_s, zero base command (not scored; settle speed reported)
  still    @still_s, zero base command; reference pose = pose at the end of settle
  drive    forward at @drive_v m/s for @drive_dist / @drive_v s (commanded distance @drive_dist), then @stop_s at zero
  turn     yaw rate @turn_rate rad/s for (@turn_deg in rad) / @turn_rate s (commanded @turn_deg), then @stop_s at zero

Metrics (poses of the base footprint link, read every env step):
  still: max displacement from the reference pose (3D) and yaw drift over the still window; net rate over 1 s windows
  drive: travelled distance = net base displacement from drive start to the end of the stop after it; error vs the
         commanded distance; lateral deviation; heading change
  turn: yaw turned vs commanded; base translation during the turn
  floor contact (truth independent of OnTop): the lowest floor-touching wheel link's AABB bottom within
         [-@contact_tol_below, +@contact_tol_above] of the floor top and base tilt <= @contact_tilt_deg, every step
         (wheel collision is a bounding sphere larger than the wheel mesh, so mesh AABBs sit 5-12 mm above the floor)
  OnTop(robot, floor) predicate every @pred_every_s (fraction True); evaluated on whichever floor object is under
         the robot (any floor -> True)

Validity (construction only): the floor exists under the start pose; the robot has floor-touching base links.

@control (negative controls, TEST_PLAN 4.9):
  "drop":      spawn the robot @drop_dz above the floor and start scoring immediately (settle_s=0): the base falls
               @drop_dz in the still window, so the still-drift rule must FAIL (and OnTop / wheel contact are False at
               the start)
  "overdrive": drive 25% longer than commanded (command time x1.25) while the reference stays @drive_dist: the
               distance error rule must FAIL. 25% (not 10%): Newton's ~7% speed shortfall turned a x1.1 overdrive into
               a 2.3% error that PASSED (b1_robot_stand_1202_1521); x1.25 gives ~16% (Newton) / ~21% (PhysX)
"""

import math

import torch as th

from cases import _bi_common as BI
from _lib import rgb as RGB
from _lib.case import case


@case(
    id="b1_robot_stand",
    family="B",
    layer="L0",
    priority="P0",
    requirement="R1Pro stands still on the floor (drift <= 1 cm, OnTop true) and its base drives 1 m / turns 90 deg "
    "as commanded (distance error <= 5%).",
    defaults={
        "scene": "Rs_int",
        "start_xy": [0.0, 0.0],
        "start_yaw_deg": 0.0,
        "settle_s": 2.0,
        "still_s": 30.0,
        "drive_v": 0.25,
        "drive_dist": 1.0,
        "turn_rate": 0.5,
        "turn_deg": 90.0,
        "stop_s": 2.0,
        "pred_every_s": 0.5,
        "rate_window_s": 1.0,
        "contact_tol_below": 0.01,
        "contact_tol_above": 0.01,
        "contact_tilt_deg": 2.0,
        "control": "none",
        "drop_dz": 0.05,
        "overdrive": 1.25,
        "rgb_every": 6,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson import object_states as OS

    prm = ctx.params
    if prm["control"] not in ("none", "drop", "overdrive"):
        raise ValueError(f"control must be none, drop or overdrive, got {prm['control']!r}")
    settle_s = 0.0 if prm["control"] == "drop" else float(prm["settle_s"])
    spawn_z = float(prm["drop_dz"]) if prm["control"] == "drop" else 0.0
    yaw0 = math.radians(float(prm["start_yaw_deg"]))
    robot_cfg = BI.r1pro_eval_robot(position=(*prm["start_xy"], spawn_z), yaw=yaw0)
    cfg = {
        "env": BI.env_overrides(),
        "scene": {
            "type": "InteractiveTraversableScene",
            "scene_model": prm["scene"],
            "load_object_categories": list(BI.STRUCTURAL),
        },
        "robots": [robot_cfg],
    }
    env = ctx.env = og.Environment(configs=cfg)
    robot = env.scene.robots[0]
    scene = env.scene
    base_mass_before = BI.apply_eval_base_mass(robot)
    if spawn_z > 0:  # the robot config position is applied at load; make sure the spawn height really is above
        p, q = robot.get_position_orientation()
        robot.set_position_orientation(position=th.tensor([p[0], p[1], spawn_z]), orientation=q)
    floors = BI.floors_of(scene)
    floor_z = BI.floor_top_z(scene)
    wheels = [robot.links[n] for n in robot.floor_touching_base_link_names]
    sx, sy = prm["start_xy"]
    under = [f.name for f in floors if f.aabb[0][0] <= sx <= f.aabb[1][0] and f.aabb[0][1] <= sy <= f.aabb[1][1]]
    ctx.check("floor_under_start", len(under) > 0, {"floors": [f.name for f in floors], "under_start": under})
    ctx.check("has_wheels", len(wheels) > 0, {"floor_touching_links": robot.floor_touching_base_link_names})
    ctx.info["scene"] = {
        "model": prm["scene"],
        "n_objects": len(scene.objects),
        "floor_top_z": floor_z,
        "floors": [f.name for f in floors],
    }
    ctx.info["robot"] = {
        "model": "R1Pro",
        "controller_base": robot_cfg["controller_config"]["base"],
        "action_dim": int(robot.action_dim),
        "mass_kg": float(robot.mass),
        "base_link_mass_kg": {"default": base_mass_before, "eval": BI.EVAL_BASE_LINK_MASS},
    }

    act_dt = og.sim.get_sim_step_dt()  # one env.step = one og.sim.step = 1 / action_frequency
    ctx.begin_scoring()  # no ctx.check below: the settle is unscored by the rules' windows, not by validity
    base_cfg = robot_cfg["controller_config"]["base"]
    lin_scale = float(base_cfg["command_output_limits"][1][0]) / float(base_cfg["command_input_limits"][1][0])
    ang_scale = float(base_cfg["command_output_limits"][1][2]) / float(base_cfg["command_input_limits"][1][2])
    ctx.info["timing"] = {
        "action_dt_s": act_dt,
        "physics_dt_s": og.sim.get_physics_dt(),
        "lin_cmd_scale": lin_scale,
        "ang_cmd_scale": ang_scale,
    }

    q_hold = th.tensor(robot_cfg["reset_joint_pos"], dtype=th.float32)

    def action(vx=0.0, wz=0.0):
        return BI.joint_hold_action(robot, q_hold, (vx / lin_scale, 0.0, wz / ang_scale))

    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (act_dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    if rgb.enabled:
        tgt = (sx + 0.5 * math.cos(yaw0), sy + 0.5 * math.sin(yaw0), 0.6)
        rgb.aim(RGB.orbit_eye(tgt, 3.5, math.degrees(yaw0) - 70, 30), tgt)  # PhysX handle refresh: inside aim()
        ctx.info["camera_target"] = tgt

    timer = BI.StepTimer()
    rec = {"t": [], "p": [], "yaw": [], "tilt": [], "wheel_gap_min": [], "wheel_gap_max": [], "phase": []}
    pred = {"t": [], "ontop": [], "phase": []}
    nonfinite = 0
    pred_every = max(1, int(round(prm["pred_every_s"] / act_dt)))
    step_i = [0]

    def ontop_now():
        vals = []
        for f in floors:
            try:
                vals.append(bool(robot.states[OS.OnTop].get_value(f)))
            except Exception as e:  # noqa: BLE001
                ctx.info.setdefault("ontop_errors", []).append(repr(e)[:300])
                return None
        return any(vals)

    def do_step(a, phase):
        nonlocal nonfinite
        with timer:
            env.step(a)
        rgb.maybe(step_i[0])
        step_i[0] += 1
        p, q = robot.get_position_orientation()
        p, q = p.float().cpu(), q.float().cpu()
        if not (th.isfinite(p).all() and th.isfinite(q).all()):
            nonfinite += 1
        x, y, z, w = q.tolist()
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))
        gaps = [float(wl.aabb[0][2]) - floor_z for wl in wheels]
        rec["t"].append(step_i[0] * act_dt)
        rec["p"].append(p)
        rec["yaw"].append(math.degrees(BI.yaw_of(q)))
        rec["tilt"].append(tilt)
        rec["wheel_gap_min"].append(min(gaps))
        rec["wheel_gap_max"].append(max(gaps))
        rec["phase"].append(phase)
        if step_i[0] % pred_every == 0:
            pred["t"].append(step_i[0] * act_dt)
            pred["ontop"].append(ontop_now())
            pred["phase"].append(phase)

    def n_of(seconds):
        return int(round(seconds / act_dt))

    env.reset()
    if spawn_z > 0:  # env.reset() restores the loaded pose; re-apply the raised spawn for the drop control
        p, q = robot.get_position_orientation()
        robot.set_position_orientation(position=th.tensor([p[0], p[1], floor_z + spawn_z]), orientation=q)
    p_start, q_start = [t.float().cpu() for t in robot.get_position_orientation()]
    ctx.info["start_pose"] = {
        "pos": p_start.tolist(),
        "yaw_deg": math.degrees(BI.yaw_of(q_start)),
        "wheel_gap_m": [float(wl.aabb[0][2]) - floor_z for wl in wheels],
    }
    # t=0 sample (before any step): the drop control must be caught at its very first instant
    pred["t"].append(0.0)
    pred["ontop"].append(ontop_now())
    pred["phase"].append("still" if settle_s == 0 else "settle")

    # ---- settle (not scored) ----
    for _ in range(n_of(settle_s)):
        do_step(action(), "settle")
    i_ref = len(rec["p"]) - 1
    p_ref = rec["p"][i_ref] if i_ref >= 0 else p_start
    yaw_ref = rec["yaw"][i_ref] if i_ref >= 0 else math.degrees(BI.yaw_of(q_start))
    w = max(1, n_of(prm["rate_window_s"]))
    if i_ref >= w:
        settle_speed = (rec["p"][i_ref] - rec["p"][i_ref - w]).norm().item() / (w * act_dt)
    else:
        settle_speed = None

    # ---- still (scored) ----
    for _ in range(n_of(prm["still_s"])):
        do_step(action(), "still")
    still = [i for i, ph in enumerate(rec["phase"]) if ph == "still"]
    P = th.stack([rec["p"][i] for i in still])
    disp = (P - p_ref).norm(dim=1)
    disp_xy = (P[:, :2] - p_ref[:2]).norm(dim=1)
    yaw_drift = max(abs(BI.wrap_deg(rec["yaw"][i] - yaw_ref)) for i in still)
    rates = [(P[k] - P[k - w]).norm().item() / (w * act_dt) for k in range(w, len(P))]

    # ---- drive ----
    i_d0 = len(rec["p"]) - 1
    t_drive = float(prm["drive_dist"]) / float(prm["drive_v"])
    if prm["control"] == "overdrive":
        t_drive *= float(prm["overdrive"])
    for _ in range(n_of(t_drive)):
        do_step(action(vx=float(prm["drive_v"])), "drive")
    for _ in range(n_of(prm["stop_s"])):
        do_step(action(), "drive_stop")
    i_d1 = len(rec["p"]) - 1
    d_vec = rec["p"][i_d1][:2] - rec["p"][i_d0][:2]
    heading0 = math.radians(rec["yaw"][i_d0])
    fwd = th.tensor([math.cos(heading0), math.sin(heading0)])
    travelled = d_vec.norm().item()
    along = float(d_vec @ fwd)
    lateral = float(d_vec[0] * -fwd[1] + d_vec[1] * fwd[0])
    dist_err = abs(travelled - float(prm["drive_dist"])) / float(prm["drive_dist"])
    drive_yaw = BI.wrap_deg(rec["yaw"][i_d1] - rec["yaw"][i_d0])

    # ---- turn ----
    t_turn = math.radians(float(prm["turn_deg"])) / float(prm["turn_rate"])
    for _ in range(n_of(t_turn)):
        do_step(action(wz=float(prm["turn_rate"])), "turn")
    for _ in range(n_of(prm["stop_s"])):
        do_step(action(), "turn_stop")
    i_t1 = len(rec["p"]) - 1
    turned = BI.wrap_deg(rec["yaw"][i_t1] - rec["yaw"][i_d1])
    turn_err = turned - float(prm["turn_deg"])
    turn_shift = (rec["p"][i_t1][:2] - rec["p"][i_d1][:2]).norm().item()

    ctx.info["rgb_video"] = rgb.close()

    # ---- floor contact truth (geometric) + OnTop ----
    lo, hi = -float(prm["contact_tol_below"]), float(prm["contact_tol_above"])
    scored = [i for i, ph in enumerate(rec["phase"]) if ph != "settle"]
    tilt_max = float(prm["contact_tilt_deg"])

    def geo_on_floor(i):
        # lowest wheel within +-1 cm of the floor top and the base level. Only the LOWEST wheel is tested: the wheel
        # links' AABBs come from the wheel meshes, whose collision is a larger bounding sphere (force_sphere_wheel_
        # approximation), so a wheel mesh AABB rides 5-12 mm above the floor and changes as the wheel turns.
        return lo <= rec["wheel_gap_min"][i] <= hi and rec["tilt"][i] <= tilt_max

    on_floor = [geo_on_floor(i) for i in scored]
    pv = [v for v, ph in zip(pred["ontop"], pred["phase"]) if ph != "settle"]
    ontop_known = [v for v in pv if v is not None]
    ctx.invariants = {"nonfinite_steps": nonfinite}
    ctx.metrics = {
        "settle_speed_mm_s": None if settle_speed is None else 1000 * settle_speed,
        "still_max_drift_mm": 1000 * disp.max().item(),
        "still_max_drift_xy_mm": 1000 * disp_xy.max().item(),
        "still_end_drift_mm": 1000 * disp[-1].item(),
        "still_max_net_rate_mm_s": 1000 * max(rates) if rates else None,
        "still_yaw_drift_deg": yaw_drift,
        "still_z_change_mm": 1000 * (P[:, 2] - p_ref[2]).abs().max().item(),
        "commanded_distance_m": float(prm["drive_dist"]),
        "travelled_m": travelled,
        "travelled_along_heading_m": along,
        "distance_error_frac": dist_err,
        "lateral_deviation_m": lateral,
        "drive_yaw_change_deg": drive_yaw,
        "commanded_turn_deg": float(prm["turn_deg"]),
        "turned_deg": turned,
        "turn_error_deg": turn_err,
        "turn_translation_m": turn_shift,
        "wheels_on_floor_fraction": sum(on_floor) / max(1, len(on_floor)),
        "wheel_gap_min_mm": 1000 * min(rec["wheel_gap_min"][i] for i in scored),
        "wheel_gap_max_mm": 1000 * max(rec["wheel_gap_max"][i] for i in scored),
        "max_tilt_deg": max(rec["tilt"][i] for i in scored),
    }
    ctx.predicates = {
        "ontop_floor_fraction": (sum(ontop_known) / len(ontop_known))
        if ontop_known and len(ontop_known) == len(pv)
        else None,
        "ontop_floor_samples": len(pv),
        "ontop_floor_false_t": [
            t for t, v, ph in zip(pred["t"], pred["ontop"], pred["phase"]) if ph != "settle" and v is False
        ][:20],
        "ontop_vs_wheels_disagree": None,
    }
    # agreement between OnTop and the geometric truth at the predicate samples
    t_index = {round(t, 6): i for i, t in enumerate(rec["t"])}
    dis = 0
    for t, v, ph in zip(pred["t"], pred["ontop"], pred["phase"]):
        i = t_index.get(round(t, 6))
        if ph == "settle" or v is None or i is None:
            continue
        geo = geo_on_floor(i)
        dis += int(geo != v)
    ctx.predicates["ontop_vs_wheels_disagree"] = dis
    ctx.info["series"] = {
        "t": [round(t, 4) for t in rec["t"]][::3],
        "phase": rec["phase"][::3],
        "xy": [[round(v, 5) for v in p[:2].tolist()] for p in rec["p"]][::3],
        "z": [round(p[2].item(), 5) for p in rec["p"]][::3],
        "yaw_deg": [round(v, 3) for v in rec["yaw"]][::3],
        "wheel_gap_min_mm": [round(1000 * v, 2) for v in rec["wheel_gap_min"]][::3],
    }
    ctx.info["control"] = {
        "control": prm["control"],
        "settle_s_used": settle_s,
        "spawn_dz": spawn_z,
        "drive_time_s": t_drive,
    }
    ctx.perf = {**timer.stats(), "gpu_mem_mb": BI.gpu_mem_mb(), "rss_peak_mb": BI.rss_mb()}
    p, q = robot.get_position_orientation()
    ctx.state_arrays = {"pos": p.float().cpu().numpy(), "quat": q.float().cpu().numpy()}
