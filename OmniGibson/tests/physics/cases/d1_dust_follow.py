# Generated from physics_suite/cases/d1_dust_follow.py by tools/sync_to_repo.py; edit the source.
# source sha256: fef04f0168c97a12
"""D1: dust stays attached to a plate that is carried away (TEST_PLAN.md section 6, D1).

Requirement: 249 BEHAVIOR tasks have covered(obj, dust/stain) (14 in B100). Visual particles are not simulated; they
are USD prims parented under the link they sit on, and OmniGibson computes their world pose as the link's live pose
(Newton: body_q; PhysX: Fabric) times a stored local pose. When the object moves, the dust must move with it and
Covered must stay True. A stale link pose, a local pose rewritten in the wrong frame, or particles dropped while the
object moves break covered() goals and the rendered dust.

Scene: empty scene, fixed breakfast_table (skczfi), plate (plate/iawoof, 20 cm, dynamic) set down 3 mm above the
table at (centre x, centre y - @travel/2) and settled for @settle_s. Dust is put on it the way a BDDL :init does it:
plate.states[Covered].set_value(dust, True) (OmniGibson's raycast sampler, up to 20 particles).
Motion (@motion), all along a smooth (cosine) profile:
    lift @lift m over @lift_s -> translate @travel m along the table's long axis (+y) while turning @yaw_deg about z
    over @move_s -> lower to @drop_gap above where it started (in z) over @lift_s -> release (no drive) for @rest_s.
    motion=teleport  set_position_orientation every step (velocities zeroed): how scripted setups / primitives move
                     objects; the backend sees a pose write (Newton: on_subtree_moved, PhysX: view write).
    motion=servo     the plate stays a free dynamic body; every step its linear and angular velocity are set so that it
                     reaches the next path pose in one step (plus gravity compensation): the backend integrates it,
                     as when a robot carries it.
Scoring starts right after the dust is placed and covers the whole motion and the rest phase.

Metrics (truth independent of Covered: geometry of the particles in the plate frame, plate pose from the plate's own
get_position_orientation, particles from the dust system's pose API):
    rel_disp_p99_max_mm   per step: p99 over particles of |particle position in the plate frame - the same at the
                          start|; max over all steps (G1)
    rel_disp_max_mm       same with max over particles (I)
    covered_false_steps   steps at which Covered(plate, dust) read False (G2)
    count_drift_max       |number of plate dust particles - initial| (H)
    plate_travel_error_mm |horizontal displacement of the plate (end - start) - commanded @travel| (G: the motion
                          really happened, so G1 is not passed by a plate that never moved)
    plate_yaw_error_deg   |yaw change - @yaw_deg| (G)
    plate_end_gap_mm      plate AABB bottom - table top at the end (G: it was put down on the table)
    cmd_frame_disp_p99_max_mm  (fix round 2, review2 M5) HORIZONTAL p99 distance between each dust particle and where
                          it would be on the plate at the COMMANDED pose (the path pose this test wrote; start offsets
                          rel0), not at the plate pose read back from the link: OmniGibson computes the dust pose from
                          that same link pose, so rel_disp_* (G1) can only catch broken local-pose bookkeeping, never a
                          stale link pose that both share. During motion=teleport the plate IS at the commanded pose
                          when written and then falls freely for one step (Newton 30 Hz, 4 substeps: 6.8 mm, all
                          vertical), so only the horizontal part is gated; vertical is cmd_frame_disp_z_p99_max_mm (I).
                          A one-step stale pose at the carry's peak speed (~0.4 m/s) is ~13 mm horizontally. Gated
                          only for
                          teleport (servo: the plate lags its command by the drive's tracking error, so the commanded
                          frame is not the plate's frame there; I only). Motion phase only (after release the plate
                          drops @drop_gap and has no commanded pose).
Negative control @control=freeze: after every step the dust is written back to its world pose at the start (the
attachment update is defeated: dust left hanging in the air where the plate was). G1 must FAIL.
"""

import math
import time

import torch as th

from _lib import dust as D
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import NotMeasured, case

PLATE = ("plate", "iawoof")
PALETTE = ["#8c564b", "#ff7f0e"]
NAMES = ["dust", "plate centre"]


def _smooth(a):
    a = min(1.0, max(0.0, a))
    return 0.5 - 0.5 * math.cos(math.pi * a)


@case(
    id="d1_dust_follow",
    family="D",
    layer="L1",
    priority="P0",
    requirement="Dust on a plate moves with the plate when it is carried 0.5 m and turned 90 deg; Covered stays True.",
    defaults={
        "motion": "teleport",
        "travel": 0.5,
        "yaw_deg": 90.0,
        "lift": 0.05,
        "lift_s": 0.5,
        "move_s": 2.0,
        "rest_s": 1.5,
        "settle_s": 1.0,
        "drop_gap": 0.003,
        "control": "none",
        "system": "dust",
        "frame_dt": 0.05,
        "rgb_every": 2,
        "rgb_elev": 40,
        "rgb_az": -35,
    },
)
def run(ctx):
    import omnigibson as og
    import omnigibson.utils.transform_utils as T
    from omnigibson.object_states import Covered

    prm = ctx.params
    if prm["motion"] not in ("teleport", "servo"):
        raise ValueError(f"motion must be teleport or servo, got {prm['motion']!r}")
    if prm["control"] not in ("none", "freeze"):
        raise ValueError(f"control must be none or freeze, got {prm['control']!r}")
    env = ctx.env = S.make_env()
    sup = RG.add_support(env, "table")
    table = sup.pop("_obj")
    top = sup["top_z_m"]
    cx, cy = sup["center_xy"]
    plate = S.add_object(env, "plate", *PLATE, position=(3.0, 3.0, 0.5))
    y0 = cy - prm["travel"] / 2
    S.place_on(plate, top, (cx, y0), gap=prm["drop_gap"])
    og.sim.play()
    dt = og.sim.get_sim_step_dt()
    for _ in range(int(round(prm["settle_s"] / dt))):
        og.sim.step()
    ctx.info["support"] = sup
    ctx.info["plate"] = "/".join(PLATE)
    ctx.info["dt_s"] = dt

    # ---- dust, sampled the BDDL way ----
    sysm = D.system(env, prm["system"])
    ok = plate.states[Covered].set_value(sysm, True)
    og.sim.step()
    names0 = D.group_names(sysm, plate)
    n0 = len(names0)
    lo, hi = [t.float().cpu() for t in plate.aabb]
    w0 = D.world_positions(sysm)
    P0 = th.stack([w0[n] for n in names0]) if n0 else th.zeros((0, 3), dtype=th.float64)
    on_plate = bool(
        n0
        and (P0[:, 0] > lo[0] - 0.005).all()
        and (P0[:, 0] < hi[0] + 0.005).all()
        and (P0[:, 1] > lo[1] - 0.005).all()
        and (P0[:, 1] < hi[1] + 0.005).all()
        and (P0[:, 2] > lo[2] - 0.005).all()
        and (P0[:, 2] < hi[2] + 0.01).all()
    )
    ctx.check("covered_set_true", bool(ok) and n0 >= 1, {"set_value": bool(ok), "n_particles": n0})
    ctx.check(
        "dust_on_plate",
        on_plate,
        {
            "plate_aabb": [lo.tolist(), hi.tolist()],
            "dust_lo": P0.min(dim=0).values.tolist() if n0 else None,
            "dust_hi": P0.max(dim=0).values.tolist() if n0 else None,
        },
    )
    ctx.info["dust"] = {
        "n": n0,
        "half_extent_xy_m": D.particle_half_extent_xy(sysm).get(names0[0]) if n0 else None,
        "z_above_table_mm": [round(1000 * (float(z) - top), 2) for z in P0[:, 2]] if n0 else [],
    }
    pose0 = [t.float().cpu() for t in plate.get_position_orientation()]
    rel0 = D.pose_inv_apply(pose0[0], pose0[1], P0)
    wp0 = D.world_poses(sysm)
    frz_p = th.stack([wp0[n][0] for n in names0]).float().to(og.sim.device) if n0 else None
    frz_q = th.stack([wp0[n][1] for n in names0]).float().to(og.sim.device) if n0 else None
    group = sysm.get_group_name(obj=plate)

    # ---- path ----
    p_start = pose0[0].double()
    q_start = pose0[1].double()
    yaw0 = D.yaw_deg(q_start)
    n_lift = max(1, int(round(prm["lift_s"] / dt)))
    n_move = max(1, int(round(prm["move_s"] / dt)))
    n_rest = int(round(prm["rest_s"] / dt))
    z_end = p_start[2] + prm["drop_gap"]

    def target(k):
        """Path pose after step k (k = 1 .. 2 n_lift + n_move); None afterwards (released)."""
        if k <= n_lift:
            a = _smooth(k / n_lift)
            return p_start + th.tensor([0.0, 0.0, prm["lift"] * a], dtype=th.float64), 0.0
        if k <= n_lift + n_move:
            a = _smooth((k - n_lift) / n_move)
            return p_start + th.tensor([0.0, prm["travel"] * a, prm["lift"]], dtype=th.float64), prm["yaw_deg"] * a
        if k <= 2 * n_lift + n_move:
            a = _smooth((k - n_lift - n_move) / n_lift)
            p = p_start + th.tensor([0.0, prm["travel"], 0.0], dtype=th.float64)
            p[2] = p_start[2] + prm["lift"] + (z_end - p_start[2] - prm["lift"]) * a
            return p, prm["yaw_deg"]
        return None

    def quat_of(dyaw_deg):
        qz = T.euler2quat(th.tensor([0.0, 0.0, math.radians(dyaw_deg)], dtype=th.float32)).double()
        return T.quat_multiply(qz.float(), q_start.float()).double()

    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    ctx.info["camera"] = D.aim_box(
        rgb,
        [cx - 0.2, y0 - 0.15, top],
        [cx + 0.2, y0 + prm["travel"] + 0.15, top + 0.1],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
    )
    # PhysX: the handle refresh after aiming the camera is inside RGBRecorder.aim() (_lib.rgb)
    from omnigibson.macros import gm

    frame_every = max(1, int(round(prm["frame_dt"] / dt)))
    rec = REC.FrameRecorder(frame_every)

    g = 9.81
    n_total = 2 * n_lift + n_move + n_rest
    st = {
        "p99": [],
        "max": [],
        "covered_false": 0,
        "count_drift": 0,
        "nonfinite": 0,
        "track_err_mm": 0.0,
        "step_ms": [],
        "cmd_p99": [],
        "cmd_z_p99": [],
    }
    series = {"t": [], "rel_disp_p99_mm": [], "covered": []}
    rgb.maybe(0, force=True)
    ctx.begin_scoring()
    for k in range(1, n_total + 1):
        tg = target(k)
        if tg is not None:
            p_t, yaw_t = tg
            q_t = quat_of(yaw_t)
            if prm["motion"] == "teleport":
                plate.set_position_orientation(position=p_t.float(), orientation=q_t.float())
                plate.set_linear_velocity(th.zeros(3))
                plate.set_angular_velocity(th.zeros(3))
            else:
                p_now, q_now = [t.double().cpu() for t in plate.get_position_orientation()]
                v = (p_t - p_now) / dt
                v[2] += 0.5 * g * dt  # gravity acts during the step
                dq = T.quat_multiply(q_t.float(), T.quat_inverse(q_now.float()))
                w = T.quat2axisangle(dq).double() / dt
                plate.set_linear_velocity(v.float())
                plate.set_angular_velocity(w.float())
        elif k == 2 * n_lift + n_move + 1:  # released: start from rest
            plate.set_linear_velocity(th.zeros(3))
            plate.set_angular_velocity(th.zeros(3))
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        st["step_ms"].append(1000 * (time.perf_counter() - t0))
        if prm["control"] == "freeze" and n0:
            sysm.set_group_particles_position_orientation(group, positions=frz_p, orientations=frz_q)
        pos, quat = [t.float().cpu() for t in plate.get_position_orientation()]
        if tg is not None:
            st["track_err_mm"] = max(st["track_err_mm"], 1000 * float((pos.double() - tg[0]).norm()))
        names = D.group_names(sysm, plate)
        st["count_drift"] = max(st["count_drift"], abs(len(names) - n0))
        wpos = D.world_positions(sysm)
        common = [i for i, n in enumerate(names0) if n in wpos]
        Pk = th.stack([wpos[names0[i]] for i in common]) if common else th.zeros((0, 3), dtype=th.float64)
        st["nonfinite"] = max(
            st["nonfinite"], int((~th.isfinite(Pk)).any(dim=1).sum()) + int(not th.isfinite(pos).all())
        )
        rel = D.pose_inv_apply(pos, quat, Pk)
        d = (rel - rel0[common]).norm(dim=1) if common else th.zeros(0, dtype=th.float64)
        st["p99"].append(1000 * D.p99(d) if common else 0.0)
        st["max"].append(1000 * float(d.max()) if common else 0.0)
        if tg is not None and common:  # dust vs the commanded plate frame (independent of the link pose readback)
            Rc = T.quat2mat(quat_of(tg[1]).float()).double()
            expect = tg[0].double() + rel0[common] @ Rc.T  # where the dust would be on the plate at the commanded pose
            dev = Pk - expect
            st["cmd_p99"].append(1000 * D.p99(dev[:, :2].norm(dim=1)))
            st["cmd_z_p99"].append(1000 * D.p99(dev[:, 2].abs()))
        cov = bool(plate.states[Covered].get_value(sysm))
        st["covered_false"] += int(not cov)
        if k % frame_every == 0 or k == n_total:
            series["t"].append(round(k * dt, 4))
            series["rel_disp_p99_mm"].append(round(st["p99"][-1], 4))
            series["covered"].append(cov)
            allp = th.cat([Pk.float(), pos.reshape(1, 3)]) if common else pos.reshape(1, 3)
            pad = th.full((n0 + 1 - allp.shape[0], 3), float("nan"))
            rec.maybe(k, k * dt, th.cat([allp[:-1], pad, allp[-1:]]) if pad.numel() else allp, force=True)
        rgb.maybe(k)
    ctx.info["rgb_video"] = rgb.close()

    pos, quat = [t.float().cpu() for t in plate.get_position_orientation()]
    dxy = (pos[:2].double() - p_start[:2]).norm().item()
    dyaw = (D.yaw_deg(quat) - yaw0 + 180.0) % 360.0 - 180.0
    plo, _ = [t.float().cpu() for t in plate.aabb]
    n_motion = 2 * n_lift + n_move
    ctx.invariants = {"nonfinite_max": st["nonfinite"], "count_drift_max": st["count_drift"]}
    ctx.metrics = {
        "n_dust": n0,
        "rel_disp_p99_max_mm": max(st["p99"]) if st["p99"] else None,
        "rel_disp_max_mm": max(st["max"]) if st["max"] else None,
        "rel_disp_p99_max_motion_mm": max(st["p99"][:n_motion]),
        "rel_disp_p99_max_rest_mm": max(st["p99"][n_motion:]) if n_rest else None,
        "plate_travel_m": dxy,
        "plate_travel_error_mm": 1000 * abs(dxy - prm["travel"]),
        "plate_yaw_change_deg": dyaw,
        # signed (review2 m3: abs(abs(dyaw) - abs(yaw)) accepted a turn the wrong way), wrapped to [-180, 180)
        "plate_yaw_error_deg": abs((dyaw - prm["yaw_deg"] + 180.0) % 360.0 - 180.0),
        "cmd_frame_disp_p99_max_mm": max(st["cmd_p99"]) if st["cmd_p99"] else NotMeasured("no dust / no motion step"),
        "cmd_frame_disp_z_p99_max_mm": max(st["cmd_z_p99"])
        if st["cmd_z_p99"]
        else NotMeasured("no dust / no motion step"),
        "plate_end_gap_mm": 1000 * (float(plo[2]) - top),
        "plate_end_tilt_deg": RG.tilt_from_quat_deg(quat),
        "path_tracking_error_max_mm": st["track_err_mm"],
    }
    ctx.predicates = {
        "covered_false_steps": st["covered_false"],
        "covered_end": bool(plate.states[Covered].get_value(sysm)),
        "steps": n_total,
    }
    ctx.info["series"] = series
    stt = sorted(st["step_ms"])
    ctx.perf = {"ms_per_step_mean": sum(stt) / len(stt), "ms_per_step_p95": stt[int(0.95 * (len(stt) - 1))]}

    col = th.cat([th.zeros(n0, dtype=th.long), th.ones(1, dtype=th.long)])
    tb = S.box_bounds(table)
    REC.render(
        rec,
        col,
        None,
        ctx.out,
        f"D1 dust on plate ({prm['motion']}, {prm['control']})  {gm.PHYSICS_BACKEND}",
        video=ctx.info.get("video", True),
        boxes=[{"lo": [*tb["lo"][:2], top - 0.02], "hi": tb["hi"], "color": "#8c564b"}],
        palette=PALETTE,
        names=NAMES,
    )
