# Generated from physics_suite/cases/r8_attached.py by tools/sync_to_repo.py; edit the source.
# source sha256: 83955a5b8b9953b2
"""R8: AttachedTo holds an attached object rigidly while its parent is carried, and breaks only above the break force
(TEST_PLAN.md section 6, R supplement R8; 60 BEHAVIOR tasks use `attached`).

Requirement: when a task attaches A to B (lens on camera, picture on wall nail, bulb in lamp), OmniGibson makes a
fixed joint between their attachment meta links (object_states/attached_to.py: break force 5000 N, break torque
10000 N m). Carrying the parent must carry the child with it (no sag, no creep), the joint must survive forces below
the break force and must break above it, and AttachedTo must say what the geometry says.
Newton implements breaking itself (newton_backend._check_joint_breaks: the MuJoCo weld-equality constraint force of
the joint, read after every physics substep, against physics:breakForce / breakTorque); PhysX breaks the joint in the
solver. Both report the break through OmniGibson's joint-break callback, which detaches (deletes the joint prim).

Scene: empty scene, no table. Parent digital_camera/wbzzjl (attachment meta link lenscameraF), child lens/oeeuic
(lenscameraM): the BDDL pair `attached lens.n.01 digital_camera.n.01`; both get the 'attachable' ability like
tests/test_object_states.py::test_attached_to. The camera is the driven body (cases/_fluid_backend.make_driver:
Newton kinematic root body, PhysX 200 kg weightless velocity servo, both driven before every physics substep), held
at @height. The lens starts in free fall away from it.

Construction (validity, before scoring): the force hook delivers the force it is given (one sim step of a 3 m g upward
force on the falling lens: measured dv / expected dv within 10%), AttachedTo.set_value(camera, True,
bypass_alignment_checking=True) succeeds (snaps the lens onto the camera and creates the joint), the joint prim exists
with break force 5000 N.

Phases (t from the attach):
  hold   [0, @settle_s)                         camera still; reference pose of the lens in the camera frame at t=0
                                                (the snapped pose); offset at @settle_s = G1b (sag under its weight)
  move   [@settle_s, +@move_s + @hold_s)        camera lifted by (@move_dx, @move_dy, @move_dz), yawed @yaw_deg and
                                                rolled @roll_deg (smootherstep), then held @hold_s. Drift = |lens
                                                position in the camera frame - its pose at t=@settle_s|, p99 over the
                                                window = G1. Rotation the same way (informational).
  force  [.., +@ramp_s + @force_hold_s)          camera held; a force along (lens centre of mass - camera attachment
                                                point) on the lens centre of mass, applied before EVERY physics
                                                substep (OmniGibson's apply_force_at_pos lasts one substep on both
                                                backends), ramped linearly from 0 to @force_factor x break force over
                                                @ramp_s and then held. If the lens gets more than @stop_mm from its
                                                pre-force pose (in the camera frame) the force stops for good and the
                                                lens velocity is zeroed: a broken joint lets it fly off, and a soft
                                                joint would otherwise be stretched without bound.
  post   @post_s                                 no force; a joint that still exists pulls the lens back
Separated (geometric truth) = at the end the lens is > @sep_mm from its pre-force pose in the camera frame.
Rules (metrics, all physics outcomes after the attach):
- joint_lost_before_force: the joint disappeared before any force was applied (contact push-out etc.).
- broke_under_force (@force_factor > 1): the joint was alive when the force started AND the lens ended > @sep_mm
  from its pre-force pose; NotMeasured if the joint was already gone (nothing left to break).
- joint_break_force_over_break_force: commanded force / breakForce at the first step the joint prim was gone, with
  the joint alive at force start; NotMeasured if it was gone before the force or never broke. Resolution: the ramp
  step, @force_factor / (@ramp_s / dt). Gated in [0.5, 1.5] (the joint breaks near its break force).
- joint_exists_end (@force_factor < 1): the joint survived a force below its break force.
- pred_mismatch_steps: AttachedTo(lens, camera) != truth, counted outside the force phase only (hold, carry, post:
  where a disagreement is an error of the predicate, e.g. True after the joint is gone); truth = joint prim exists
  AND lens within @sep_mm of its snapped pose in the camera frame (independent of the predicate's own bookkeeping),
  except @grace_steps steps after a transition (OmniGibson defers the break callback to the end of the step). The
  in-pull disagreement (a soft weld stretched > @sep_mm while still present) is pred_mismatch_steps_force (info).
Informational: the commanded force when the force was stopped, over the break force; the largest stretch under load
while the joint existed.
@lens_collisions: True (default) = OmniGibson as is: at the snapped pose the lens and camera collision meshes overlap
and
OmniGibson leaves the pair colliding (attached_to.py comments out _disable_collision_between_child_and_parent). This
is the gating configuration (what every task with `attached` runs). False disables the lens's collisions (it touches
nothing else here): an info config that isolates the joint itself, and the configuration of the negative controls
(the PhysX reference holds the lens to 0.000 mm there, so a control failure is caused by the control alone).
Diagnostic params (accepted, not defaults; any of them makes the run FAIL the apparatus rule A:no_diagnostic_params,
so a gating run can never use them): @filter_pair (filter lens-camera collisions before play, PhysX only),
@diag_drive=free (undriven weightless camera), @diag_break_force / @diag_break_torque (OmniGibson's thresholds for
the joint about to be created; restored right after), @diag_solver_iters (PhysX position iterations of both objects).

@control (negative controls, TEST_PLAN 4.9):
- "unattached": the lens is snapped onto the camera and immediately detached, and its auto-attach on contact
  (AttachedTo._update) is switched off, so it is only placed there. Carrying the camera must FAIL G1 / G1b (gross:
  with lens collisions off the lens falls).
- "weak_break" (with @weak_break_factor in (0, 1)): a weakened but still working attachment. The joint is made by
  AttachedTo exactly as in production, except that OmniGibson's break thresholds (attached_to.py m.DEFAULT_BREAK_FORCE /
  m.DEFAULT_BREAK_TORQUE, written to the joint prim as physics:breakForce / physics:breakTorque by
  usd_utils.create_joint) are multiplied by @weak_break_factor for this one joint. The requirement is still judged
  against OmniGibson's nominal 5000 N (the force ramp and every ratio use the nominal value), so the weakened joint must
  break under a pull it is required to survive. Run with force_factor 0.01 (50 N) and lens collisions off: G3L
  (joint_exists_end == 1) must FAIL; the unweakened twin (control none, same params) passes G3L on both backends.
  These two thresholds are the only joint parameters AttachedTo applies that BOTH backends read: PhysX breaks the joint
  in its solver; Newton reads them in _rebuild_impl (newton_backend.py:1996-1998, _read_joint_break_thresholds
  :1839-1844) and compares the weld's MuJoCo constraint force after every substep (_check_joint_breaks :3039-3075,
  called at :1497).
  Newton builds a cross-object joint from its body targets, local frames and type only (add_joint_fixed /
  add_joint_ball, :1963-1981): no stiffness or compliance attribute reaches it (the weld softness is the MuJoCo solver
  default), and a PhysX fixed joint has none either, so a "soft joint" control cannot be made through AttachedTo.
  The factor is set per backend because the backends turn the same breakForce into different real thresholds: PhysX
  breaks at breakForce / 31.6 (32 position iterations; TEST_PLAN 11 R8, diag smokes px_diag32 / px_diag64), Newton at
  breakForce. Both factors put the real threshold near 20 N: above the hold / carry load (lens weight 3.6 N) and well
  below the 50 N pull (PhysX 0.125 x 5000 / 31.6 = 19.8 N, Newton 0.004 x 5000 = 20 N); the nominal joint holds 50 N
  on both (PhysX 158 N, Newton never broke). Construction checks the weakened thresholds really are on the joint prim
  (validity break_force_as_configured / break_torque_as_configured), and apparatus A:weak_joint_alive_at_force_start
  that the weakened joint survived the hold and the carry (otherwise the control would only show a free fall).
- "spherical": the attachment is made with OmniGibson's other attachment joint type (JointType.JOINT_SPHERICAL)
  instead of the fixed joint: the anchor point is held, the orientation is free, so the lens (centre of mass 68 mm
  from the anchor) swings down under its own weight and swings again as the camera rolls. A mis-held child that is
  still attached: G1b / G1 must FAIL. NOT RUNNABLE on OmniGibson d9933a807: AttachedTo._attach with JOINT_SPHERICAL
  raises AttributeError (attached_to.py:449 passes Python lists to T.relative_pose_transform), on both backends; kept
  so the control can be enabled once that is fixed (no plan config uses it).
"""

import math
import time

import numpy as np
import torch as th

from cases import _fluid_backend as FB
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import NotMeasured, case
from _lib.liquid_motion import qaxis, qconj, qmat, qmul

DIAG_PARAMS = ("filter_pair", "diag_drive", "diag_break_force", "diag_break_torque", "diag_solver_iters")
PARENT = ("digital_camera", "wbzzjl")
CHILD = ("lens", "oeeuic")
G = 9.81


def _smoother(x):
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (6 * x - 15) + 10)


def _pose(obj):
    p, q = obj.get_position_orientation()
    return p.double().cpu(), q.double().cpu()


def _rel(pp, qp, pc, qc):
    """Child pose in the parent frame."""
    return qmat(qp).T @ (pc - pp), qmul(qconj(qp), qc)


def _qang_deg(a, b):
    d = abs(float((a * b).sum()) / (float(a.norm()) * float(b.norm())))
    return math.degrees(2 * math.acos(max(-1.0, min(1.0, d))))


def _com_world(obj):
    p, q = [t.double().cpu() for t in obj.root_link.get_position_orientation()]
    return p + qmat(q) @ obj.root_link.center_of_mass.double().cpu()


class SubstepForce:
    """Apply force @force (world, N) at world point @pos on @link before EVERY physics substep, on either backend.
    OmniGibson's apply_force_at_pos acts for one physics substep only (Newton clears body_f after each substep; PhysX
    clears applied forces after each simulate), i.e. a quarter of a 30 Hz sim step at 120 Hz physics."""

    def __init__(self, link):
        import omnigibson as og
        from omnigibson.macros import gm

        self.path = link.prim_path
        self.force = None
        self.pos = None
        self.n_applied = 0
        self.sub = None
        be = og.sim.physics_backend
        if gm.PHYSICS_BACKEND == "newton":
            orig = be._pre_step_cb

            def cb():
                self.apply()
                if orig is not None:
                    orig()

            be._pre_step_cb = cb
        else:
            import omni.physx

            self.sub = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
                lambda dt: self.apply(), pre_step=True, order=6
            )

    def set(self, force, pos):
        self.force = None if force is None else np.asarray(force, dtype=np.float32)
        self.pos = None if pos is None else np.asarray(pos, dtype=np.float32)

    def apply(self):
        import omnigibson as og

        if self.force is None:
            return
        og.sim.physics_backend.apply_force_at_pos(self.path, self.force, self.pos)
        self.n_applied += 1


@case(
    id="r8_attached",
    family="R",
    layer="L2",
    priority="P1",
    requirement="An attached object stays rigidly on its carried parent (<= 2 mm), the attachment breaks only above "
    "the break force, and AttachedTo agrees with the joint and the geometry.",
    defaults={
        "height": 0.6,
        "settle_s": 1.0,
        "move_s": 3.0,
        "hold_s": 1.0,
        "move_dx": 0.3,
        "move_dy": 0.2,
        "move_dz": 0.3,
        "yaw_deg": 90.0,
        "roll_deg": 60.0,
        "ramp_s": 1.0,
        "force_hold_s": 1.0,
        "post_s": 0.5,
        "force_factor": 2.0,
        "sep_mm": 10.0,
        "stop_mm": 50.0,
        "grace_steps": 2,
        "control": "none",
        "weak_break_factor": 1.0,
        "lens_collisions": True,
        "rgb_every": 2,
        "rgb_elev": 20,
        "rgb_az": 35,
        "rgb_dist": 1.4,
    },
    accepts=DIAG_PARAMS,
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import AttachedTo

    prm = ctx.params
    if prm["control"] not in ("none", "unattached", "spherical", "weak_break"):
        raise ValueError(f"control must be none, unattached, spherical or weak_break, got {prm['control']!r}")
    weak = float(prm["weak_break_factor"])
    if (prm["control"] == "weak_break") != (weak != 1.0) or not 0.0 < weak <= 1.0:
        raise ValueError(f"weak_break_factor must be in (0, 1) with control=weak_break and 1.0 otherwise, got {weak}")
    diag = {k: prm[k] for k in DIAG_PARAMS if prm.get(k) is not None}
    ctx.info["diagnostic_params"] = diag
    ctx.apparatus(
        "no_diagnostic_params", not diag, {"diagnostic_params": diag, "note": "diagnostic runs are never a verdict"}
    )
    env = ctx.env = S.make_env()
    z0 = float(prm["height"])
    cam = FB.add_driven_container(env, "camera", *PARENT, (0.0, 0.0, z0), abilities={"attachable": {}})
    lens = S.add_object(env, "lens", *CHILD, (0.6, 0.0, z0 + 0.4), abilities={"attachable": {}})
    ctx.info["objects"] = {"parent": "/".join(PARENT), "child": "/".join(CHILD)}

    # diagnostic: no lens-camera contacts (OmniGibson leaves them on; attached_to.py comments
    # out _disable_collision_between_child_and_parent), to tell a contact push-out from a joint-frame offset
    if prm.get("filter_pair"):
        for a in lens.links.values():
            for b in cam.links.values():
                a.add_filtered_collision_pair(b)
    if not prm["lens_collisions"]:  # the lens collides with nothing (both backends honour collisionEnabled; Newton
        # ignores cross-object physics:filteredPairs, so filter_pair only works on PhysX)
        for a in lens.links.values():
            a.disable_collisions()
    if prm.get("diag_solver_iters") is not None:  # diagnostic only: PhysX position iterations of both objects (OG: 32)
        for o in (lens, cam):
            o.solver_position_iteration_count = int(prm["diag_solver_iters"])
    try:
        ctx.info["solver_position_iterations"] = {
            "lens": lens.solver_position_iteration_count,
            "camera": cam.solver_position_iteration_count,
        }
    except Exception as e:  # informational only
        ctx.info["solver_position_iterations"] = repr(e)
    ctx.info["physx_sleep"] = RG.set_physx_sleep([lens], False)  # PhysX: the lens never sleeps (no-op on Newton)
    og.sim.play()
    dt = og.sim.get_sim_step_dt()
    ctx.info["timing"] = {"sim_step_dt_s": dt, "physics_dt_s": og.sim.get_physics_dt()}
    diag_drive = prm.get("diag_drive") or "servo"
    if diag_drive not in ("servo", "free"):
        raise ValueError(f"diag_drive must be servo or free, got {diag_drive!r}")
    # diag_drive=free (diagnostic only): the camera is not driven, only weightless (it floats and is pulled by the lens)
    drv = FB.make_driver(cam) if diag_drive == "servo" else None
    if drv is None:
        cam.disable_gravity()
    pc0, qc0 = _pose(cam)
    pr0, qr0 = [t.double().cpu() for t in cam.root_link.get_position_orientation()]
    # Newton's driver poses the root link, PhysX's the object frame: they must coincide for one trajectory to serve both
    ctx.check(
        "parent_root_is_object_frame",
        float((pr0 - pc0).norm()) < 1e-4 and _qang_deg(qr0, qc0) < 0.01,
        {"root_minus_object_m": float((pr0 - pc0).norm()), "angle_deg": _qang_deg(qr0, qc0)},
    )
    if drv is not None:
        drv.install(lambda t: (pc0.clone(), qc0.clone()))
    hook = SubstepForce(lens.root_link)
    m_lens = float(lens.mass)
    ctx.info["masses_kg"] = {"camera_before_drive": float(cam.mass), "lens": m_lens}

    # ---- construction: the force hook delivers its force (lens in free fall, nothing else touching it) ----
    og.sim.step()
    v1 = lens.get_linear_velocity().double().cpu()
    f_cal = 3.0 * m_lens * G
    hook.set([0.0, 0.0, f_cal], _com_world(lens).tolist())
    og.sim.step()
    hook.set(None, None)
    v2 = lens.get_linear_velocity().double().cpu()
    dv_expected = (f_cal / m_lens - G) * dt
    ratio = float(v2[2] - v1[2]) / dv_expected
    ctx.check(
        "force_hook_delivers",
        abs(ratio - 1.0) <= 0.1,
        {
            "dv_measured_m_s": float(v2[2] - v1[2]),
            "dv_expected_m_s": dv_expected,
            "ratio": ratio,
            "substeps_applied": hook.n_applied,
        },
    )

    # ---- attach (snap + joint) ----
    st = lens.states[AttachedTo]
    from omnigibson.object_states import attached_to as ATM
    from omnigibson.utils.constants import JointType

    saved = (ATM.m.DEFAULT_BREAK_FORCE, ATM.m.DEFAULT_BREAK_TORQUE, ATM.m.DEFAULT_JOINT_TYPE)
    f_ref = float(ATM.m.DEFAULT_BREAK_FORCE)  # the break force the requirement refers to (ramp and ratios)
    t_ref = float(ATM.m.DEFAULT_BREAK_TORQUE)
    try:  # module macros of OmniGibson changed only for the joint created here, restored right after
        with ATM.m.unlocked():
            if prm.get("diag_break_force") is not None:  # diagnostic only
                ATM.m.DEFAULT_BREAK_FORCE = f_ref = float(prm["diag_break_force"])
            if prm.get("diag_break_torque") is not None:  # diagnostic only
                ATM.m.DEFAULT_BREAK_TORQUE = t_ref = float(prm["diag_break_torque"])
            if prm["control"] == "spherical":  # negative control: anchor held, orientation free
                ATM.m.DEFAULT_JOINT_TYPE = JointType.JOINT_SPHERICAL
            if prm["control"] == "weak_break":  # negative control: weaker joint, still judged against f_ref
                ATM.m.DEFAULT_BREAK_FORCE = f_ref * weak
                ATM.m.DEFAULT_BREAK_TORQUE = t_ref * weak
        ok = st.set_value(cam, True, bypass_alignment_checking=True)
    finally:
        with ATM.m.unlocked():
            ATM.m.DEFAULT_BREAK_FORCE, ATM.m.DEFAULT_BREAK_TORQUE, ATM.m.DEFAULT_JOINT_TYPE = saved
    jpath = st.attachment_joint_prim_path
    stage = og.sim.stage

    def joint_exists():
        if jpath is None:
            return False
        prim = stage.GetPrimAtPath(jpath)
        return bool(prim and prim.IsValid() and prim.IsActive())

    brk = {}
    if jpath is not None and joint_exists():
        prim = stage.GetPrimAtPath(jpath)
        for k in ("physics:breakForce", "physics:breakTorque"):
            a = prim.GetAttribute(k)
            brk[k] = float(a.Get()) if a and a.Get() is not None else None
        brk["type"] = str(prim.GetTypeName())
    f_joint = brk.get("physics:breakForce")
    ctx.check(
        "attached",
        bool(ok) and joint_exists() and st.get_value(cam),
        {"set_value": bool(ok), "joint_path": jpath, "joint": brk},
    )
    ctx.check(
        "break_force_as_configured",
        f_joint is not None and abs(f_joint - f_ref * weak) < 1e-3,
        {"physics:breakForce": f_joint, "expected": f_ref * weak},
    )
    if prm["control"] == "weak_break":  # the weakening must really be on the joint prim both backends read
        t_joint = brk.get("physics:breakTorque")
        ctx.check(
            "break_torque_as_configured",
            t_joint is not None and abs(t_joint - t_ref * weak) < 1e-3,
            {"physics:breakTorque": t_joint, "expected": t_ref * weak},
        )
        ctx.info["weak_break"] = {
            "factor": weak,
            "joint_break_force_N": f_joint,
            "joint_break_torque_Nm": t_joint,
            "judged_against_break_force_N": f_ref,
            "pull_N": prm["force_factor"] * f_ref,
        }
    # the requirement's break force: ramp and ratios use it (== the joint's own value except in the weak_break control)
    f_break = f_ref
    ctx.info["break_thresholds"] = brk
    parent_link = st.parent_link
    # alignment of the two attachment meta links right after the snap, as the physics engine reports it (before a step)
    child_links = [lk for n, lk in lens.links.items() if "lenscameraM" in n]
    if child_links and parent_link is not None:
        cpl, cql = [t.double().cpu() for t in child_links[0].get_position_orientation()]
        ppl, pql = [t.double().cpu() for t in parent_link.get_position_orientation()]
        ctx.info["snap_alignment"] = {
            "child_link": child_links[0].prim_path,
            "pos_err_mm": 1000 * float((cpl - ppl).norm()),
            "ang_err_deg": _qang_deg(cql, pql),
        }
    pa, qa = [t.double().cpu() for t in parent_link.get_position_orientation()]
    pp, qp = _pose(cam)
    anchor_local = qmat(qp).T @ (pa - pp)  # camera attachment point in the camera frame
    ps, qs = _pose(lens)
    snap_p, snap_q = _rel(pp, qp, ps, qs)  # designed (snapped) lens pose in the camera frame
    if prm["control"] == "unattached":
        st.set_value(cam, False)
        st._update = lambda: None  # no auto-attach on contact: the lens is only placed
        ctx.info["control"] = {
            "unattached": True,
            "joint_exists_after_detach": joint_exists(),
            "predicate_after_detach": bool(st.get_value(cam)),
        }

    # ---- scoring ----
    n_settle = int(round(prm["settle_s"] / dt))
    n_move = int(round(prm["move_s"] / dt))
    n_hold = int(round(prm["hold_s"] / dt))
    n_ramp = int(round(prm["ramp_s"] / dt))
    n_fhold = int(round(prm["force_hold_s"] / dt))
    n_post = int(round(prm["post_s"] / dt))
    s_move0 = n_settle
    s_force0 = n_settle + n_move + n_hold
    s_force1 = s_force0 + n_ramp + n_fhold
    n_steps = s_force1 + n_post
    D = th.tensor([prm["move_dx"], prm["move_dy"], prm["move_dz"]], dtype=th.float64)
    T = prm["move_s"]
    yaw, roll = math.radians(prm["yaw_deg"]), math.radians(prm["roll_deg"])

    def traj(t):
        s = _smoother(t / T)
        return pc0 + s * D, qmul(qaxis([0, 0, 1], s * yaw), qmul(qaxis([1, 0, 0], s * roll), qc0))

    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    if rgb.enabled:
        target = (pc0 + D / 2).tolist()
        eye = RGB.orbit_eye(target, prm["rgb_dist"], prm["rgb_az"], prm["rgb_elev"])
        rgb.aim(eye, target)
        ctx.info["camera_view"] = {"eye": list(eye), "target": target}

    sep_m = prm["sep_mm"] / 1000.0
    stop_m = prm["stop_mm"] / 1000.0
    nonfinite = 0
    step_ms = []
    ref_p = ref_q = None
    pre_p = None  # lens pose in the camera frame just before the force phase
    settle_offset = settle_rot = None
    drift, rot = [], []
    track_at_motion_end = None
    truth_hist, pred_hist = [], []
    stopped, f_at_stop = False, None  # force switched off at a stretch > @stop_mm
    s_jbreak, f_at_jbreak = None, None
    s_jlost = None  # first step (any phase) the joint prim is gone (OmniGibson's break callback ran)
    load_stretch = 0.0
    f_cmd_max = 0.0
    series = {
        "t": [],
        "drift_from_snap_mm": [],
        "stretch_mm": [],
        "force_N": [],
        "attached_pred": [],
        "joint_exists": [],
    }
    direction = None
    ctx.begin_scoring()
    for s in range(n_steps):
        t = s * dt
        if s == s_move0 and drv is not None:
            drv.install(traj)
        f_cmd = 0.0
        if s_force0 <= s < s_force1 and not stopped:
            if direction is None:
                pp, qp = _pose(cam)
                anchor_w = pp + qmat(qp) @ anchor_local
                d = _com_world(lens) - anchor_w
                direction = d / d.norm()
                ctx.info["force_direction_world"] = direction.tolist()
                ctx.info["force_anchor_to_com_m"] = float(d.norm())
            f_cmd = prm["force_factor"] * f_break * min(1.0, (s - s_force0 + 1) / max(1, n_ramp))
            f_cmd_max = max(f_cmd_max, f_cmd)
            hook.set((f_cmd * direction).tolist(), _com_world(lens).tolist())
        else:
            hook.set(None, None)
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        rgb.maybe(s)
        pp, qp = _pose(cam)
        pl, ql = _pose(lens)
        nonfinite = max(
            nonfinite,
            int(
                not (
                    th.isfinite(pp).all() and th.isfinite(pl).all() and th.isfinite(qp).all() and th.isfinite(ql).all()
                )
            ),
        )
        rp, rq = _rel(pp, qp, pl, ql)
        d_snap = float((rp - snap_p).norm())
        if s + 1 == n_settle:
            ref_p, ref_q = rp.clone(), rq.clone()
            settle_offset = d_snap
            settle_rot = _qang_deg(rq, snap_q)
        if s_move0 <= s < s_force0 and ref_p is not None:
            drift.append(float((rp - ref_p).norm()))
            rot.append(_qang_deg(rq, ref_q))
            if s == s_force0 - 1:
                pre_p = rp.clone()
                trk = drv.tracking_error() if drv is not None else {"pos_m_max": 0.0, "ang_deg_max": 0.0}
                track_at_motion_end = {"pos_mm": 1000 * trk["pos_m_max"], "ang_deg": trk["ang_deg_max"], "detail": trk}
        je = joint_exists()
        if s_jlost is None and not je:
            s_jlost = s
        stretch = float((rp - pre_p).norm()) if pre_p is not None else 0.0
        if s_force0 <= s < s_force1:
            # only a joint alive at force start
            if s_jbreak is None and not je and (s_jlost is None or s_jlost >= s_force0):
                s_jbreak, f_at_jbreak = s, f_cmd
            if not stopped:
                if stretch > stop_m:  # broken, or stretched far: stop pulling, keep the run bounded
                    stopped, f_at_stop = True, f_cmd
                    hook.set(None, None)
                    lens.set_linear_velocity(th.zeros(3))
                    lens.set_angular_velocity(th.zeros(3))
                elif je:
                    load_stretch = max(load_stretch, stretch)
        pred = bool(st.get_value(cam))
        # judged from t=0 against the snapped (designed) pose: a lens pushed or sagging off its seat is not attached
        truth_hist.append(je and d_snap <= sep_m)
        pred_hist.append(pred)
        if s % 3 == 0 or s < 30 or s_force0 <= s < s_force1:
            series["t"].append(round(t + dt, 4))
            series["drift_from_snap_mm"].append(round(1000 * d_snap, 4))
            series["stretch_mm"].append(round(1000 * stretch, 4))
            series["force_N"].append(round(f_cmd, 1))
            series["attached_pred"].append(int(pred))
            series["joint_exists"].append(int(je))

    ctx.info["rgb_video"] = rgb.close()
    trk_end = drv.tracking_error() if drv is not None else None
    ctx.info["drive_tracking_end"] = trk_end
    ctx.info["force_substeps_applied"] = hook.n_applied
    # predicate vs truth, skipping @grace_steps after any transition of either
    g = int(prm["grace_steps"])
    skip = set()
    for i in range(1, len(truth_hist)):
        if truth_hist[i] != truth_hist[i - 1] or pred_hist[i] != pred_hist[i - 1]:
            skip.update(range(i, min(len(truth_hist), i + g + 1)))
    mism = [i for i in range(len(truth_hist)) if truth_hist[i] != pred_hist[i]]
    in_force = set(range(s_force0, s_force1))
    # gated: outside the force phase (review2 M-5: under a pull a stretched soft weld is still a joint); info: in it
    mism_judged = [i for i in mism if i not in skip and i not in in_force]
    mism_force = [i for i in mism if i not in skip and i in in_force]
    ctx.info["predicate_mismatch_steps"] = mism[:50]
    ctx.info["series"] = series
    end_stretch = float((rp - pre_p).norm()) if pre_p is not None else None

    def pct(x, q):
        return float(np.percentile(np.asarray(x), q)) if x else None

    lost_before = s_jlost is not None and s_jlost < s_force0
    if prm["control"] == "weak_break":  # the weakened joint must hold the hold and the carry: the pull is the test
        ctx.apparatus(
            "weak_joint_alive_at_force_start",
            not lost_before,
            {
                "joint_lost_time_s": None if s_jlost is None else (s_jlost + 1) * dt,
                "force_phase_start_s": s_force0 * dt,
            },
        )
    ctx.invariants = {"nonfinite_max": nonfinite}
    ctx.metrics = {
        "settle_offset_mm": None if settle_offset is None else 1000 * settle_offset,
        "settle_rotation_deg": settle_rot,
        "drift_p99_mm": None if not drift else 1000 * pct(drift, 99),
        "drift_max_mm": None if not drift else 1000 * max(drift),
        "rotation_p99_deg": pct(rot, 99),
        "rotation_max_deg": max(rot) if rot else None,
        "parent_tracking_pos_mm": None if track_at_motion_end is None else track_at_motion_end["pos_mm"],
        "parent_tracking_ang_deg": None if track_at_motion_end is None else track_at_motion_end["ang_deg"],
        "end_offset_from_preforce_mm": None if end_stretch is None else 1000 * end_stretch,
        "separated_end": None if end_stretch is None else int(end_stretch > sep_m),
        # the force can only break a joint that was there when it started
        "broke_under_force": (
            NotMeasured("joint already gone before the force phase")
            if lost_before
            else int(end_stretch is not None and end_stretch > sep_m)
        ),
        "joint_break_force_over_break_force": (
            NotMeasured("joint already gone before the force phase")
            if lost_before
            else NotMeasured("joint did not break")
            if f_at_jbreak is None
            else f_at_jbreak / f_break
        ),
        "ramp_resolution_over_break_force": prm["force_factor"] / max(1, n_ramp),
        "joint_break_time_s": None if s_jbreak is None else (s_jbreak - s_force0 + 1) * dt,
        "force_stop_force_over_break_force": None if f_at_stop is None else f_at_stop / f_break,
        "max_force_over_break_force": f_cmd_max / f_break,
        "load_stretch_max_mm": 1000 * load_stretch,
        "joint_exists_end": int(joint_exists()),
        "joint_lost_time_s": None if s_jlost is None else (s_jlost + 1) * dt,
        "joint_lost_before_force": int(lost_before),
        "attached_pred_end": int(bool(st.get_value(cam))),
        "pred_mismatch_steps": len(mism_judged),
        "pred_mismatch_steps_force": len(mism_force),
        "pred_mismatch_steps_raw": len(mism),
    }
    ctx.predicates = {"attached_end": bool(st.get_value(cam)), "mismatch_steps": len(mism_judged)}
    stt = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(stt) / len(stt), "ms_per_step_p95": stt[int(0.95 * (len(stt) - 1))]}
    p, q = _pose(lens)
    ctx.state_arrays = {"lens_pos": p.numpy(), "lens_quat": q.numpy()}
