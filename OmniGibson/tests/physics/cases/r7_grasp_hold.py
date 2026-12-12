# Generated from physics_suite/cases/r7_grasp_hold.py by tools/sync_to_repo.py; edit the source.
# source sha256: e005a030703b4305
"""R7: grasp an object, lift it and hold it for 10 s: does it slip? (TEST_PLAN.md section 6, R7)

Requirement: every pick-and-place in the Challenge tasks holds an object between gripper fingers by friction while
the robot moves. If a held object creeps out of the grasp (soft-contact creep, friction too low, squeeze force
leaking away) it is dropped or ends up somewhere else, whatever the policy does.

Gripper: two box fingers (PrimitiveObject Cube, 2 cm thick, @finger_mass kg each, gravity disabled), dynamic bodies.
Closing: velocity servo (every step linear velocity = clip(@kp * (target - x), +-@vmax) per axis, angular velocity =
proportional orientation correction) to targets on the object's surface. Squeeze (from @squeeze_s before the lift to
the end): a constant known force @squeeze_force_N pushes each finger towards the object along x
(og.sim.physics_backend.apply_force_at_pos at the finger's COM, re-applied before every physics step: both backends
clear applied forces after a step); the x velocity is left to the engine, only y / z / orientation stay servoed.
Friction: one material (static = dynamic = @mu) bound to the fingers and the object on both backends, so the
predicted holding margin 2 mu F / (m g) is known (recorded; for the cube with mu 0.5, F 20 N: 16; for the bottle: 3).
This is the "two boxes squeezing the object" option of the R7 spec (a full robot would add arm control / IK to what
we measure); it runs identically on Newton and PhysX.

Steps: object resting on the floor; fingers open at +-(half width + @open_m) along x, at the object's mid height.
Validity (construction, before scoring): finger gravity really off (fingers left alone for 5 steps fall < 1 mm),
the squeeze force really acts (one step of @squeeze_force_N on a free finger changes its velocity by F dt / m
+-10%: apply_force_at_pos is backend code), material bound, both finger faces touch the object after the squeeze
phase (AABB gap <= @contact_tol_m and Touching True for both fingers). Scoring starts with the lift. Release: once the
object has left the grasp
(entirely below the fingers, or inner faces closer than half its width) the squeeze stops. Then lift by @lift_m at
@vmax, settle 0.5 s, hold @hold_s.
Scored: slip = change of the object's COM relative to the finger midpoint from the start of the lift to the end of
the hold (G1 <= 1 cm; TEST_PLAN R7 states the 10 s hold; the lift is included so that a slip during the lift is not
hidden), and whether the object was dropped (G2). Info: slip during the lift / the hold alone, finger penetration.
Objects: cube = PrimitiveObject Cube 5 cm; bottle = bottle_of_water/migvlt (standing, 7 cm diameter).
Negative control: @mu = 0.05 with the bottle: predicted margin 0.3 (< 1): the object must slip out (G1 / G2 FAIL).
"""

import time

import torch as th

from cases import _rigid_extra as X
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

FINGER = {"cube": (0.02, 0.05, 0.05), "bottle": (0.02, 0.05, 0.07)}


@case(
    id="r7_grasp_hold",
    family="R",
    layer="L2",
    priority="P1",
    requirement="An object squeezed between two fingers, lifted and held for 10 s slips <= 1 cm.",
    defaults={
        "object": "cube",
        "hold_s": 10.0,
        "settle_s": 0.5,
        "close_s": 1.5,
        "lift_m": 0.15,
        "vmax": 0.1,
        "kp": 20.0,
        "k_rot": 10.0,
        "squeeze_force_N": 20.0,
        "squeeze_s": 0.5,
        "mu": 0.5,
        "open_m": 0.03,
        "finger_mass": 1.0,
        "contact_tol_m": 0.002,
        "rgb_every": 4,
        "rgb_elev": 15,
        "rgb_az": -75,
        "rgb_fill": 0.5,
    },
)
def run(ctx):
    import omnigibson as og
    import omnigibson.lazy as lazy
    from omnigibson.objects import PrimitiveObject

    prm = ctx.params
    env = ctx.env = X.make_env_fine(prm.get("step_hz", 120))  # og.sim.step() = one physics step
    if prm["object"] == "cube":
        obj = PrimitiveObject(name="target", primitive_type="Cube", scale=[0.05, 0.05, 0.05], rgba=[0.2, 0.5, 0.9, 1.0])
        env.scene.add_object(obj)
        obj.set_position_orientation(position=th.tensor([0.0, 0.0, 0.026]))
    else:
        obj = S.add_object(env, "target", "bottle_of_water", "migvlt", position=(0.0, 0.0, 0.5))
        S.place_on(obj, 0.0, (0.0, 0.0), gap=0.002)
    fsize = FINGER[prm["object"]]
    fingers = []
    for i, side in enumerate((-1, 1)):
        f = PrimitiveObject(name=f"finger{i}", primitive_type="Cube", scale=list(fsize), rgba=[0.9, 0.6, 0.1, 1.0])
        env.scene.add_object(f)
        f.set_position_orientation(position=th.tensor([side * 0.3, 0.0, 0.5]))
        fingers.append(f)
    with og.sim.editing_usd():  # mass before play: both backends read it from USD at load
        for f in fingers:
            prim = og.sim.stage.GetPrimAtPath(f.root_link.prim_path)
            lazy.pxr.UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(float(prm["finger_mass"]))
    n_bound = RG.bind_material([obj] + fingers, prm["mu"], path="/World/r7_grip_mat")
    ctx.info["material_meshes_bound"] = n_bound

    og.sim.play()
    for f in fingers:
        try:
            f.root_link.disable_gravity()
        except Exception as e:  # noqa: BLE001
            ctx.info["disable_gravity_error"] = repr(e)
    og.sim.step()
    # validity: gravity really off for the fingers (5 free steps: with gravity they would fall ~8 mm)
    for f in fingers:
        f.set_linear_velocity(th.zeros(3))
        f.set_angular_velocity(th.zeros(3))
    zf0 = [f.get_position_orientation()[0][2].item() for f in fingers]
    for _ in range(5):
        og.sim.step()
    fall = max(z0 - f.get_position_orientation()[0][2].item() for f, z0 in zip(fingers, zf0))
    ctx.check("finger_gravity_disabled", fall < 0.001, {"finger_fall_in_5_steps_mm": 1000 * fall})
    # validity: the squeeze force really acts on this backend (free finger, one step: dv = F dt / m)
    dt0 = og.sim.get_sim_step_dt()
    dv_exp = prm["squeeze_force_N"] * dt0 / float(prm["finger_mass"])
    dvs = []
    for f in fingers:
        f.set_linear_velocity(th.zeros(3))
        f.set_angular_velocity(th.zeros(3))
        com = X.com_world(f.root_link, f.root_link.center_of_mass.float().cpu().reshape(3))
        og.sim.physics_backend.apply_force_at_pos(
            f.root_link.prim_path, [prm["squeeze_force_N"], 0.0, 0.0], [float(c) for c in com]
        )
        og.sim.step()
        dvs.append(f.get_linear_velocity().float().cpu()[0].item())
        f.set_linear_velocity(th.zeros(3))
    ctx.info["force_probe_dv_m_s"] = {"expected": dv_exp, "measured": dvs}
    ctx.check(
        "squeeze_force_acts",
        all(abs(dv - dv_exp) <= 0.1 * dv_exp for dv in dvs),
        {"expected_dv_m_s": dv_exp, "measured_dv_m_s": dvs},
    )
    mat = RG.material_report([obj] + fingers)
    ctx.info["friction"] = mat
    usd_ok = all(
        r.get("usd_unbound_meshes", 1) == 0
        and len(r.get("usd_static") or []) == 1
        and abs(r["usd_static"][0] - float(prm["mu"])) < 1e-4
        for r in mat.values()
    )
    nwt_ok = all(abs(x - float(prm["mu"])) < 1e-4 for r in mat.values() for x in r.get("newton_mu", [prm["mu"]]))
    ctx.check("material_applied", n_bound > 0 and usd_ok and nwt_ok, mat)
    lo, hi = [t.float().cpu() for t in obj.aabb]
    cx, cy = ((lo[:2] + hi[:2]) / 2).tolist()
    hw = (hi[0] - lo[0]).item() / 2
    zc = max((lo[2] + hi[2]).item() / 2, fsize[2] / 2 + 0.006)
    fx = fsize[0] / 2
    open_x = [cx - (hw + prm["open_m"] + fx), cx + (hw + prm["open_m"] + fx)]
    for f, x in zip(fingers, open_x):
        f.set_position_orientation(position=th.tensor([x, cy, zc]), orientation=th.tensor([0.0, 0.0, 0.0, 1.0]))
        f.set_linear_velocity(th.zeros(3))
        f.set_angular_velocity(th.zeros(3))
    ctx.info["object_mass_kg"] = float(obj.mass)
    ctx.info["finger_mass_kg"] = [float(f.mass) for f in fingers]
    ctx.info["object_half_width_m"] = hw
    ctx.check(
        "finger_mass_applied",
        all(abs(float(f.mass) - prm["finger_mass"]) < 1e-3 for f in fingers),
        ctx.info["finger_mass_kg"],
    )
    weight = float(obj.mass) * 9.81
    ctx.info["predicted_margin"] = 2 * float(prm["mu"]) * prm["squeeze_force_N"] / weight

    dt = og.sim.get_sim_step_dt()
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    if rgb.enabled:
        ctx.info["camera"] = RG.aim_at_objects(
            rgb, [obj] + fingers, prm["rgb_elev"], prm["rgb_az"], prm["rgb_fill"], aim_frac=0.9
        )
    targets = [th.tensor([x, cy, zc]) for x in open_x]
    nonfinite, step_ms, frame = 0, [], [0]
    force_on = [False]
    series = {"t": [], "phase": [], "obj_rel_mm": [], "gap_mm": [], "obj_z": []}

    def servo():
        if force_on[0] and object_gone():
            # object gone (dropped): stop pushing, or the two forced fingers accelerate through each other forever
            force_on[0] = False
            ctx.info["squeeze_released_at_s"] = frame[0] * dt
            # x: hold where the finger is now; y / z: keep following the planned motion (the lift goes on, so the
            # slip of the lost object keeps being measured against moving fingers)
            for i, f in enumerate(fingers):
                targets[i] = targets[i].clone()
                targets[i][0] = f.get_position_orientation()[0][0].item()
        for f, tgt in zip(fingers, targets):
            p, q = f.get_position_orientation()
            p, q = p.float().cpu(), q.float().cpu()
            # per-axis clamp: clamping the vector norm would scale the squeeze (x) down while lifting (z)
            v = (prm["kp"] * (tgt - p)).clamp(-prm["vmax"], prm["vmax"])
            sgn = 1.0 if q[3] >= 0 else -1.0
            w = -prm["k_rot"] * 2 * sgn * q[:3]
            if force_on[0]:  # x is force-controlled: keep the engine's x velocity, push with the known force
                v[0] = f.get_linear_velocity().float().cpu()[0]
                inward = 1.0 if tgt[0].item() < obj.get_position_orientation()[0][0].item() else -1.0
                com = X.com_world(f.root_link, f.root_link.center_of_mass.float().cpu().reshape(3))
                og.sim.physics_backend.apply_force_at_pos(
                    f.root_link.prim_path, [inward * prm["squeeze_force_N"], 0.0, 0.0], [float(c) for c in com]
                )
            f.set_linear_velocity(v)
            f.set_angular_velocity(w)

    def object_gone():
        """The object has left the grasp: it is entirely below the fingers, or the fingers' inner faces are closer
        than half its width. (Not an AABB overlap test: the squeeze impact transiently overlaps a bottle's AABB by
        several mm while the object is still held.)"""
        olo, ohi = obj.aabb
        f_bottom = min(f.aabb[0][2].item() for f in fingers)
        sep = fingers[1].aabb[0][0].item() - fingers[0].aabb[1][0].item()
        return ohi[2].item() < f_bottom or sep < hw

    def gaps():
        lo_, hi_ = [t.float().cpu() for t in obj.aabb]
        l_in = fingers[0].aabb[1][0].item()  # inner face of the -x finger
        r_in = fingers[1].aabb[0][0].item()
        return lo_[0].item() - l_in, r_in - hi_[0].item()

    def rel():
        po = obj.get_position_orientation()[0].float().cpu()
        pm = 0.5 * (
            fingers[0].get_position_orientation()[0].float().cpu()
            + fingers[1].get_position_orientation()[0].float().cpu()
        )
        return po - pm

    def run_phase(name, seconds, every_rec=None):
        nonlocal nonfinite
        n = int(round(seconds / dt))
        every_rec = every_rec or max(1, int(round(0.05 / dt)))
        for s in range(n):
            servo()
            t0 = time.perf_counter()
            og.sim.step()
            if th.cuda.is_available():
                th.cuda.synchronize()
            step_ms.append(1000 * (time.perf_counter() - t0))
            rgb.maybe(frame[0])
            frame[0] += 1
            if s % every_rec == 0 or s == n - 1:
                r = rel()
                nonfinite = max(nonfinite, int((~th.isfinite(r)).sum()))
                g = gaps()
                series["t"].append(round(frame[0] * dt, 4))
                series["phase"].append(name)
                series["obj_rel_mm"].append([round(1000 * v, 3) for v in r.tolist()])
                series["gap_mm"].append([round(1000 * v, 3) for v in g])
                series["obj_z"].append(round(obj.aabb[0][2].item(), 5))

    run_phase("settle", prm["settle_s"])
    targets = [th.tensor([cx - (hw + fx), cy, zc]), th.tensor([cx + (hw + fx), cy, zc])]  # faces on the surface
    run_phase("close", prm["close_s"])
    force_on[0] = True
    run_phase("squeeze", prm["squeeze_s"])
    g = gaps()
    touching = None
    try:
        from omnigibson.object_states import Touching

        touching = [bool(obj.states[Touching].get_value(f)) for f in fingers]
    except Exception as e:  # noqa: BLE001
        ctx.info["touching_error"] = repr(e)
    ctx.info["after_close"] = {"gap_mm": [1000 * v for v in g], "touching": touching}
    # AABB face gap (<= tol) AND OmniGibson's contact-based Touching for both fingers (a round bottle's AABB face
    # gap only sees its extreme x points). Setup validity (TEST_PLAN 4.6b names grasp contact as one): checked on the
    # object still resting on the floor, before the lift, the first scored step
    ctx.check(
        "contact_both_fingers",
        max(g) <= prm["contact_tol_m"] and (touching is None or all(touching)),
        {"gap_mm": [round(1000 * v, 3) for v in g], "touching": touching},
    )
    z0_obj = obj.aabb[0][2].item()
    r_before_lift = rel()
    ctx.begin_scoring()  # setup ends here: the object is squeezed; slip is measured from the start of the lift
    targets = [t + th.tensor([0.0, 0.0, prm["lift_m"]]) for t in targets]
    run_phase("lift", prm["lift_m"] / prm["vmax"] + 0.5)
    r_hold0 = rel()
    lifted = obj.aabb[0][2].item() - z0_obj
    run_phase("hold", prm["hold_s"])
    r_end = rel()
    ctx.info["rgb_video"] = rgb.close()
    slip = (r_end - r_hold0).norm().item()
    slip_total = (r_end - r_before_lift).norm().item()
    dropped = (obj.aabb[0][2].item() - z0_obj) < 0.5 * prm["lift_m"]
    g_end = gaps()
    ctx.invariants = {"nonfinite_max": nonfinite}
    ctx.metrics = {
        "slip_total_mm": 1000 * slip_total,
        "slip_hold_mm": 1000 * slip,
        "slip_hold_z_mm": 1000 * (r_end - r_hold0)[2].item(),
        "slip_lift_mm": 1000 * (r_hold0 - r_before_lift).norm().item(),
        "lifted_mm": 1000 * lifted,
        "dropped": bool(dropped),
        "finger_penetration_mm_end": [round(-1000 * v, 3) for v in g_end],
        "squeeze_force_N": prm["squeeze_force_N"],
        "object_weight_N": weight,
        "predicted_margin": ctx.info["predicted_margin"],
    }
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.info["series"] = series
    p, q = RG.poses([obj] + fingers)
    ctx.state_arrays = {"pos": p.numpy(), "quat": q.numpy()}
    _plot(ctx, series, prm)


def _plot(ctx, series, prm):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from omnigibson.macros import gm

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        t = series["t"]
        rel = series["obj_rel_mm"]
        for k, lab in enumerate("xyz"):
            axes[0].plot(t, [r[k] for r in rel], label=f"object - finger midpoint, {lab}")
        axes[0].set_ylabel("[mm]")
        axes[1].plot(t, [g[0] for g in series["gap_mm"]], label="gap left finger")
        axes[1].plot(t, [g[1] for g in series["gap_mm"]], label="gap right finger")
        axes[1].set_ylabel("finger face - object surface [mm] (negative = overlap)")
        for ax in axes:
            ax.set_xlabel("t [s]")
            ax.legend(fontsize=8)
            ph = series["phase"]
            for i in range(1, len(ph)):
                if ph[i] != ph[i - 1]:
                    ax.axvline(t[i], color="#7f7f7f", ls=":", lw=0.8)
                    ax.text(t[i], ax.get_ylim()[1], ph[i], fontsize=7, va="top")
        fig.suptitle(f"R7 grasp hold, {prm['object']}, {gm.PHYSICS_BACKEND}")
        fig.tight_layout()
        fig.savefig(ctx.out / "final.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        ctx.info["plot_error"] = repr(e)
