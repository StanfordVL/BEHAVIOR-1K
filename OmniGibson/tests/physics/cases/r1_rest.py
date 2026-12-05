# Generated from physics_suite/cases/r1_rest.py by tools/sync_to_repo.py; edit the source.
# source sha256: 6abd7d4150f62426
"""R1: objects resting on a support do not move on their own (TEST_PLAN.md section 6, R1).

Requirement: every BEHAVIOR task starts with objects resting on furniture (ontop / inside in :init) and the robot
expects them to stay where they are. A resting object that creeps, spins, jitters or sinks breaks OnTop / NextTo /
Touching and grasp targets before the robot ever touches it.

Scene: empty scene, a fixed breakfast_table (skczfi) or the floor, and six objects of different shapes (box, bowl,
plate, tall bottle, mug, round fruit) in a 2 x 3 grid on it (centres >= 22 cm apart, AABB gaps checked). Each is
dropped from @gap above the support. One contact material (friction @mu, restitution 0) is bound to every object and
the table on every backend; on PhysX sleeping is disabled unless @physx_sleep (TEST_PLAN 4.8: the reference must not
pass because its bodies were put to sleep). Settle for @settle_s (not scored), then score from t=@settle_s to @duration.

Validity (construction only, TEST_PLAN 4.6b): footprints apart / on the table, material bound, and no body pushed up or
sideways by the first physics step (that only happens when it was placed overlapping something).
Everything after that is a physics outcome and is judged by rules: settled by t=@settle_s (net speed, gap to the
support, upright objects upright), then per object over the scored window: max displacement and rotation w.r.t. the
pose at t=@settle_s, fell off (z drop > 5 cm), and over the last @speed_window_s the net-displacement rate over
@rate_window_s windows (the gated drift speed, TEST_PLAN 4.6c), the in-place jitter amplitude (RMS position deviation
about the mean of each @rate_window_s block of the scored window, gated separately so an object that shakes in place
fails on jitter, not on speed), plus informational per-step speed, creep rate (least-squares slope over the whole
scored window), sinking since t=@settle_s and the engine's
reported velocity (not a motion measurement: PhysX reports tens of mm/s for bodies that do not move).

@control (negative control, TEST_PLAN 4.9): "kick" gives @kick_object a horizontal velocity of @kick_speed m/s at
t=@settle_s, right after the reference pose is taken. It slides several mm, so G1 must FAIL.
"""

import time

import torch as th

from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

# name -> (category, model, upright: tilt is gated at t=settle_s). Real BEHAVIOR-1K assets, sizes in comments.
OBJECTS = {
    "box": ("box_of_cereal", "ihedod", True),  # cereal box standing, 6 x 10.5 x 19 cm
    "bowl": ("bowl", "ajzltc", False),  # tests/conftest.py bowl, 11.8 x 10.5 x 6 cm
    "plate": ("plate", "iawoof", False),  # 20 x 20 x 2.4 cm
    "bottle": ("bottle_of_water", "migvlt", True),  # 7 x 7 x 22.8 cm, standing
    "mug": ("mug", "fapsrj", True),  # 8.7 x 11.3 x 7 cm
    "apple": ("apple", "agveuv", False),  # tests/conftest.py apple, ~8 cm
}
# 2 columns (x) x 3 rows (y) around the support centre; the table top is 0.50 (x) x 1.19 (y) m.
LAYOUT = {
    "plate": (-0.11, -0.36),
    "apple": (0.11, -0.36),
    "bowl": (-0.11, 0.0),
    "mug": (0.11, 0.0),
    "box": (-0.11, 0.36),
    "bottle": (0.11, 0.36),
}


@case(
    id="r1_rest",
    family="R",
    layer="L0",
    priority="P0",
    requirement="Objects resting on a table (every task's :init) stay put: no drift, spin, jitter or sinking.",
    defaults={
        "support": "table",
        "duration": 30.0,
        "settle_s": 2.0,
        "speed_window_s": 10.0,
        "rate_window_s": 1.0,
        "gap": 0.003,
        "sample_every_s": 0.25,
        "mu": 0.5,
        "physx_sleep": False,
        "control": "none",
        "kick_object": "mug",
        "kick_speed": 0.3,
        "rgb_every": 4,
        "rgb_elev": 30,
        "rgb_az": 10,
        "rgb_fill": 0.7,
    },
)
def run(ctx):
    import omnigibson as og

    prm = ctx.params
    if prm["control"] not in ("none", "kick"):
        raise ValueError(f"control must be none or kick, got {prm['control']!r}")
    env = ctx.env = S.make_env()
    sup = RG.add_support(env, prm["support"])
    table = sup.pop("_obj")
    ctx.info["support"] = sup
    names = list(OBJECTS)
    objs = []
    for i, n in enumerate(names):
        cat, model, _ = OBJECTS[n]
        o = S.add_object(env, n, cat, model, position=(3.0 + 0.5 * i, 3.0, 0.5))
        dx, dy = LAYOUT[n]
        S.place_on(o, sup["top_z_m"], (sup["center_xy"][0] + dx, sup["center_xy"][1] + dy), gap=prm["gap"])
        objs.append(o)
    ctx.info["objects"] = {n: f"{OBJECTS[n][0]}/{OBJECTS[n][1]}" for n in names}

    # ---- construction validity (before play) ----
    los = th.stack([o.aabb[0].float().cpu() for o in objs])
    his = th.stack([o.aabb[1].float().cpu() for o in objs])
    min_gap = min(
        max((los[j, :2] - his[i, :2]).max().item(), (los[i, :2] - his[j, :2]).max().item())
        for i in range(len(objs))
        for j in range(i + 1, len(objs))
    )
    ctx.check("footprints_apart", min_gap >= 0.05, {"min_aabb_gap_m": min_gap})
    if sup["type"] == "table":
        cx, cy = sup["center_xy"]
        ex, ey = sup["top_extent_xy_m"]
        inside = bool(
            (los[:, 0] > cx - ex / 2).all()
            and (his[:, 0] < cx + ex / 2).all()
            and (los[:, 1] > cy - ey / 2).all()
            and (his[:, 1] < cy + ey / 2).all()
        )
        ctx.check("footprints_on_table", inside, {"lo": los[:, :2].tolist(), "hi": his[:, :2].tolist()})
    bodies = objs + ([table] if table is not None else [])
    if str(prm["mu"]) != "native":
        n_bound = RG.bind_material(bodies, prm["mu"])
        ctx.check(
            "material_bound",
            n_bound > 0,
            {"meshes": n_bound, "mu": prm["mu"], "floor": "not bound (floor plane keeps its own material)"},
        )
    ctx.info["physx_sleep"] = RG.set_physx_sleep(objs, prm["physx_sleep"])

    p_placed, _ = RG.poses(objs)
    og.sim.play()
    if not prm["physx_sleep"]:
        ctx.info["physx_sleep_after_play"] = RG.set_physx_sleep(objs, False)
    ctx.info["masses_kg"] = {n: float(o.mass) for n, o in zip(names, objs)}
    ctx.info["materials"] = RG.material_report(bodies)

    dt = og.sim.get_sim_step_dt()
    n_settle = int(round(prm["settle_s"] / dt))
    n_steps = int(round(prm["duration"] / dt))
    win_start = n_steps - int(round(prm["speed_window_s"] / dt))  # first step index of the speed window
    w = max(1, int(round(prm["rate_window_s"] / dt)))
    sample_every = max(1, int(round(prm["sample_every_s"] / dt)))
    top = sup["top_z_m"]
    ctx.info["timing"] = {"dt_s": dt, "rate_window_steps": w, "rate_window_s": w * dt, "settle_steps": n_settle}

    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))  # physx runs default to Kit; record only when asked
    ctx.info["camera"] = RG.aim_at_objects(rgb, objs, prm["rgb_elev"], prm["rgb_az"], prm["rgb_fill"])

    k = len(objs)
    nonfinite, step_ms = 0, []
    p0 = q0 = gap0 = None
    settle = {}
    max_disp = th.zeros(k)
    max_rot = th.zeros(k)
    max_drop = th.zeros(k)
    max_sink = th.zeros(k)  # extra sinking below the settled bottom height
    max_vel_rep = th.zeros(k)
    hist = []  # last w+1 poses before settle (settle speed)
    win = RG.WindowStats(k, dt, w)  # last @speed_window_s
    whole = RG.WindowStats(k, dt, w)  # whole scored window (creep slope)
    jit = RG.BlockJitter(k, w)  # whole scored window, RMS about each @rate_window_s block mean (gated jitter)
    series = {"t": [], "disp_mm": [], "net_rate_mm_s": []}
    p_prev_sample = None
    for s in range(n_steps):
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        rgb.maybe(s)
        p, q = RG.poses(objs)
        nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum() + (~th.isfinite(q).all(dim=1)).sum()))
        if s == 0:
            ok, det = RG.first_step_overlap(p_placed, p)
            ctx.check("no_initial_overlap", ok, dict(zip(names, det)))
            ctx.begin_scoring()  # construction ends with the first-step overlap check
        t = (s + 1) * dt
        if s + 1 <= n_settle:
            hist = (hist + [p])[-(w + 1) :]
            if s + 1 == n_settle:  # t = settle_s: reference pose; settle quality becomes G rules
                p0, q0 = p.clone(), q.clone()
                v = (hist[-1] - hist[0]).norm(dim=1) / ((len(hist) - 1) * dt) if len(hist) > 1 else th.zeros(k)
                gap0 = RG.bottoms(objs) - top
                tilts = [RG.tilt_from_quat_deg(q[i]) for i in range(k)]
                ctx.info["at_settle"] = {
                    n: {
                        "net_speed_mm_s": 1000 * v[i].item(),
                        "bottom_minus_top_mm": 1000 * gap0[i].item(),
                        "tilt_deg": tilts[i],
                    }
                    for i, n in enumerate(names)
                }
                settle = {
                    "settle_speed_max_mm_s": 1000 * v.max().item(),
                    "settle_gap_max_abs_mm": 1000 * gap0.abs().max().item(),
                    "settle_tilt_upright_max_deg": max(tilts[i] for i, n in enumerate(names) if OBJECTS[n][2]),
                }
                if prm["control"] == "kick":
                    i = names.index(prm["kick_object"])
                    objs[i].set_linear_velocity(th.tensor([0.0, -float(prm["kick_speed"]), 0.0]))
                    ctx.info["control"] = {"kick_object": prm["kick_object"], "kick_speed_m_s": prm["kick_speed"]}
            continue
        disp = (p - p0).norm(dim=1)
        max_disp = th.maximum(max_disp, disp)
        rot = th.tensor([RG.quat_angle_deg(q0[i], q[i]) for i in range(k)])
        max_rot = th.maximum(max_rot, rot)
        max_drop = th.maximum(max_drop, p0[:, 2] - p[:, 2])
        whole.update(t, p)
        jit.update(p)
        if s >= win_start:
            win.update(t, p)
            max_vel_rep = th.maximum(max_vel_rep, RG.lin_speeds(objs))
        if (s + 1) % sample_every == 0 or s == n_steps - 1:
            max_sink = th.maximum(max_sink, gap0 - (RG.bottoms(objs) - top))
            series["t"].append(round(t, 4))
            series["disp_mm"].append([round(1000 * x, 4) for x in disp.tolist()])
            if p_prev_sample is not None:
                series["net_rate_mm_s"].append(
                    [round(1000 * x, 4) for x in ((p - p_prev_sample).norm(dim=1) / (sample_every * dt)).tolist()]
                )
            p_prev_sample = p.clone()

    ctx.info["rgb_video"] = rgb.close()
    ctx.info["asleep_end"] = RG.asleep_report(objs)
    fell = max_drop > 0.05
    net, step_v, rms, creep, creep_all = win.net_rate, win.step_speed, win.rms(), win.creep(), whole.creep()
    jrms, jmax = jit.rms(), jit.rms_max_block()
    per = {
        n: {
            "model": f"{OBJECTS[n][0]}/{OBJECTS[n][1]}",
            "drift_mm": 1000 * max_disp[i].item(),
            "rotation_deg": max_rot[i].item(),
            "net_rate_mm_s": 1000 * net[i].item(),
            "step_speed_mm_s": 1000 * step_v[i].item(),
            "jitter_rms_um": 1e6 * jrms[i].item(),
            "jitter_rms_max_block_um": 1e6 * jmax[i].item(),
            "rms_last_window_um": 1e6 * rms[i].item(),
            "creep_um_s": 1e6 * creep_all[i].item(),
            "creep_last_window_um_s": 1e6 * creep[i].item(),
            "sink_since_settle_mm": 1000 * max_sink[i].item(),
            "reported_velocity_mm_s": 1000 * max_vel_rep[i].item(),
            "fell_off": bool(fell[i]),
        }
        for i, n in enumerate(names)
    }
    ctx.info["per_object"] = per
    ctx.info["series"] = series | {"names": names}
    ctx.invariants = {"nonfinite_max": nonfinite}

    def worst(key):
        n = max(per, key=lambda m: per[m][key])
        return per[n][key], n

    ctx.metrics = {
        **settle,
        "max_drift_mm": worst("drift_mm")[0],
        "max_drift_object": worst("drift_mm")[1],
        "max_rotation_deg": worst("rotation_deg")[0],
        "max_rotation_object": worst("rotation_deg")[1],
        "max_net_rate_mm_s": worst("net_rate_mm_s")[0],
        "max_net_rate_object": worst("net_rate_mm_s")[1],
        "n_fell_off": int(fell.sum()),
        "max_step_speed_mm_s": worst("step_speed_mm_s")[0],
        "max_step_speed_object": worst("step_speed_mm_s")[1],
        "max_jitter_rms_um": worst("jitter_rms_um")[0],
        "max_jitter_object": worst("jitter_rms_um")[1],
        "max_jitter_rms_max_block_um": worst("jitter_rms_max_block_um")[0],
        "max_creep_um_s": worst("creep_um_s")[0],
        "max_creep_object": worst("creep_um_s")[1],
        "max_sink_since_settle_mm": worst("sink_since_settle_mm")[0],
        "max_reported_velocity_mm_s": worst("reported_velocity_mm_s")[0],
    }
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    p, q = RG.poses(objs)
    ctx.state_arrays = {"pos": p.numpy(), "quat": q.numpy()}
