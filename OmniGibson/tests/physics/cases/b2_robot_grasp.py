# Generated from physics_suite/cases/b2_robot_grasp.py by tools/sync_to_repo.py; edit the source.
# source sha256: 3152115f387eaa0d
"""B2: R1Pro grasps and lifts a cereal box, a cologne bottle and an apple with BEHAVIOR's action primitives
(TEST_PLAN.md section 6, B2).

Requirement: the 100 challenge tasks are done by R1Pro picking things up. The simplified two-finger gripper of R7/C5
is not the real robot: this case runs the real robot through OmniGibson's own StarterSemanticActionPrimitives (cuRobo
motion planning, the same path as tests/test_primitives.py) and checks that grasps succeed as often as on PhysX and
that a lifted object stays in the hand.

Scene: Rs_int with floors / walls / ceilings / coffee_table loaded (as tests/test_primitives.py test_grasp), R1Pro
from omnigibson/configs/r1pro_primitives.yaml (grasping mode @grasping_mode, sticky = the config default), no cameras.
@objects in a row on the coffee table top (centres @spacing apart along its long side, dropped from @gap), models
from MODELS (default box_of_cereal/ihedod upright, bottle_of_cologne/lyipur = tests/test_primitives.py's object,
apple/agveuv; TEST_PLAN's bowl and cup cannot be grasped by the sticky top-down sampler, see MODELS). Env rates as the
eval: 30 Hz actions, 120 Hz physics.

@grasping_mode (the robot's own `grasping_mode` config key, robots/robot.py AG_MODES):
  sticky / assisted: OmniGibson's assisted grasping holds the object with a joint once the fingers touch it; the GRASP
    primitive (apply_ref, attempts=1) does the whole grasp. This judges the assist joint plus the planner.
  physical: no assist joint at all (robot.py skips _handle_assisted_grasping); the object is held only by finger
    contact and friction under the finger drives. The GRASP primitive refuses this mode
    (starter_semantic_action_primitives.py _grasp: PRE_CONDITION_ERROR "Grasping mode not supported") and apply_ref
    would open the hand after a success (it releases whenever no AG object is in hand), so the case runs
    physical_grasp() instead: the primitive's own "assisted" branch step by step with the primitive's own pieces
    (_execute_release, _sample_grasp_pose, _navigate_if_needed, _move_hand), changed only where physical grasping
    needs it: (a) the top-down pose is yawed by 0 or 90 deg so the fingers close across the narrower horizontal side
    of the object's AABB (the box is 10.5 cm along the default closing axis, more than the 2 x 5 cm finger travel),
    (b) the eef goes down until the fingertips are @phys_grip_depth below the object's top (clamped to [5 mm, finger
    length below the palm - 1 cm]) instead of stopping at the top (the sticky pose, where the fingertips end ~2 cm
    below the eef), (c) the fingers are closed until they stop (cap: the primitive's 250 steps), and (d) from the
    close on, every action commands the fingers at their closed limit: the primitive's settle / motion-plan actions
    re-command the fingers at their measured positions (q_to_action(get_joint_positions()), full joint state of the
    plan), which removes the squeeze, and with no assist joint the object would fall for a reason that is not physics.
    The lift plan ignores the held object as an obstacle (there is no AG attachment to tell cuRobo it moves with the
    hand). No arm retraction after the grasp (apply_ref retracts in sticky mode); the lift starts at the grasp pose.
    Grasp check (the primitive's "Checking grasp" equivalent, reach criterion as in sticky): both finger links in
    contact with the object and the fingers stopped > 2 mm apart (sum of the two finger joint positions; a miss closes
    both to 0). One finger may stand at a joint limit: on PhysX the squeezed object is usually pushed sideways until
    one finger reaches its open or closed stop, and it is still held (2026-12-03 diag: cologne clamped with one finger
    at its closed stop was refused by the old "each finger > 1 mm above its closed limit" check).

Per try (@tries per object; every try starts from the same state: grasp released, robot reset to its start pose and
joints, all three objects put back on their settled poses with zero velocity, then @reset_settle_steps steps):
  1. GRASP (sticky: primitive, attempts=1; physical: physical_grasp): navigate if needed, approach, close, settle,
     grasp check. Errors are recorded per try (the primitive's ActionPrimitiveError reason).
  2. lift: move the hand @lift_h straight up (cuRobo plan via the primitive's _move_hand).
  3. hold @hold_s with the arm and the fingers commanded to stay (fingers at their closed limit).
Truth (independent of the robot's AG bookkeeping and of the grasp check): a try SUCCEEDS when the object's AABB bottom
is >= @lift_min above its resting height after the lift AND at the end of the hold. Slip = largest change of the
object's position in the end-effector frame during the hold (an object that drops gets a slip of its whole fall).
Finger penetration = deepest finger collision-hull vertex inside an object collision hull, or object vertex inside a
finger hull, sampled every 10 hold steps (convex hulls, vertex test: a lower bound; informational).

Apparatus (H rules A:*): grasping_mode_used = the robot really runs @grasping_mode (robot.grasping_mode); physical
only: no_assist_joint = no AG joint / AG object-in-hand on any arm at any step of any try (the object is held by
contact alone, not by a fallback to assisted grasping).

Validity (construction only): the coffee table exists, all three objects rest on its top after the initial settle
(bottom between 3 cm below and 1 cm above the table's AABB top -- the coffee table's surface sits ~11 mm below its AABB
top -- and the centre inside its footprint).

@control (negative control, TEST_PLAN 4.9): "drop" opens the gripper (primitive release + fingers to their open
limit) at the start of every hold: the object falls, so success and slip must FAIL (both grasping modes). Apparatus
drop_after_lift: at least one try had its object lifted when the hand opened (else the control tested nothing).
"""

import time
import traceback

import torch as th
import yaml

from cases import _bi_common as BI
from _lib import rgb as RGB
from _lib import scene as S
from _lib.case import NotMeasured, case

# name -> category/model. bowl and cup are kept for reference only: OmniGibson's sticky top-down grasp sampler
# (get_grasp_poses_for_object_sticky) puts the end effector at the AABB top centre, which for an open container is
# the empty middle -- the closed fingertips (~2 cm below the eef point) end inside it touching nothing, so the GRASP
# primitive fails by construction on both backends (smoke 1202: PhysX bowl, Newton bowl and cup; gripper contacts
# [] at "Checking grasp", eef stopped at the rim height). Gated objects are solid ones.
MODELS = {
    "bowl": "bowl/ajzltc",
    "cup": "paper_cup/guobeq",
    "box": "box_of_cereal/ihedod",
    "cologne": "bottle_of_cologne/lyipur",
    "apple": "apple/agveuv",
}


def _hull_cache(link):
    """Collision hulls of @link in the link frame (vertices, face normals, face offsets), from the USD meshes while
    USD and physics agree (right after env creation, before any step)."""
    import numpy as np
    import omnigibson.utils.transform_utils as T
    from omnigibson.utils.usd_utils import mesh_prim_to_trimesh_mesh

    p, q = link.get_position_orientation()
    inv = th.linalg.inv(T.pose2mat((p.float().cpu(), q.float().cpu()))).numpy()
    out = []
    for cm in link.collision_meshes.values():
        try:
            m = mesh_prim_to_trimesh_mesh(cm.prim, include_normals=False, include_texcoord=False, world_frame=True)
            h = m.convex_hull
            v = (inv[:3, :3] @ np.asarray(h.vertices).T).T + inv[:3, 3]
            n = (inv[:3, :3] @ np.asarray(h.face_normals).T).T
            d = np.einsum("ij,ij->i", n, v[np.asarray(h.faces)[:, 0]])
            out.append((v, n, d))  # hull vertices, face normals, face offsets (n.x <= d inside), link frame
        except Exception:  # noqa: BLE001
            continue
    return out


def _world_hulls(link, cache):
    import omnigibson.utils.transform_utils as T

    p, q = link.get_position_orientation()
    M = T.pose2mat((p.float().cpu(), q.float().cpu())).numpy()
    R, t = M[:3, :3], M[:3, 3]
    # transform the cached hull (rigid motion keeps it convex): no hull rebuild per sample (review2 M-9)
    return [((R @ v.T).T + t, (R @ n.T).T, d + (R @ n.T).T @ t) for v, n, d in cache]


def _depth(points, hull):
    """Depth of each point inside a convex hull (n.x <= d); 0 outside."""
    import numpy as np

    _, n, d = hull
    s = d[None, :] - points @ n.T  # >= 0 for every face <=> inside
    return np.clip(s.min(axis=1), 0, None)


def _penetration(fingers, obj_links):
    best = 0.0
    for f in fingers:
        for o in obj_links:
            for fv in f:
                for ov in o:
                    best = max(
                        best, float(_depth(fv[0], ov).max(initial=0.0)), float(_depth(ov[0], fv).max(initial=0.0))
                    )
    return best


def _median(xs, why):
    xs = sorted(xs)
    if not xs:
        return NotMeasured(why)
    k = len(xs) // 2
    return xs[k] if len(xs) % 2 else (xs[k - 1] + xs[k]) / 2


def _grip_diag(og, robot, arm, finger_links, objs, names):
    """Diagnostics only (@phys_diag): finger drive gains / limits and the contact material of fingers and objects,
    as each backend really holds them."""
    out = {"joints": {}, "backend": type(og.sim._physics_backend).__name__}
    for jn, j in robot.joints.items():
        if "gripper" in jn and arm in jn:
            d = {}
            for a in ("stiffness", "damping", "max_effort", "max_velocity", "friction", "armature"):
                try:
                    d[a] = float(getattr(j, a))
                except Exception as e:  # noqa: BLE001
                    d[a] = repr(e)[:80]
            out["joints"][jn] = d
    try:
        out["robot_solver_iters"] = [robot.solver_position_iteration_count, robot.solver_velocity_iteration_count]
        out["object_solver_iters"] = {
            n: [o.solver_position_iteration_count, o.solver_velocity_iteration_count] for n, o in zip(names, objs)
        }
    except Exception as e:  # noqa: BLE001
        out["solver_iters_error"] = repr(e)[:120]
    links = {fl.name: fl.prim_path for fl in finger_links}
    for n, o in zip(names, objs):
        links.update({f"{n}/{ln}": lk.prim_path for ln, lk in o.links.items()})
    be = og.sim._physics_backend
    try:
        if hasattr(be, "_model") and getattr(be, "_model", None) is not None:  # Newton
            import numpy as _np

            model = be._model
            sb = model.shape_body.numpy()
            fields = [f for f in dir(model) if f.startswith("shape_material_")]
            mats = {}
            for key, path in links.items():
                bi = be._path_body_map.get(path)
                if bi is None:
                    mats[key] = "no body"
                    continue
                shp = _np.nonzero(sb == int(bi))[0]
                mats[key] = {"body": int(bi), "n_shapes": len(shp)}
                for f in fields:
                    v = getattr(model, f).numpy()[shp]
                    mats[key][f] = sorted({round(float(x), 5) for x in _np.ravel(v)})[:6]
            out["newton_shape_material"] = mats
            solver = be._get_mujoco_solver()
            mj = getattr(solver, "mj_model", None)
            if mj is not None:
                m2n = solver.mjc_body_to_newton.numpy()[0]
                geo = {}
                for key, path in links.items():
                    bi = be._path_body_map.get(path)
                    gs = [
                        g
                        for g in range(mj.ngeom)
                        if 0 <= int(mj.geom_bodyid[g]) < len(m2n)
                        and int(m2n[int(mj.geom_bodyid[g])]) == int(bi if bi is not None else -9)
                    ]
                    geo[key] = {
                        "n_geoms": len(gs),
                        "friction": sorted({tuple(round(float(x), 4) for x in mj.geom_friction[g]) for g in gs})[:4],
                        "solref": sorted({tuple(round(float(x), 5) for x in mj.geom_solref[g]) for g in gs})[:4],
                        "solimp": sorted({tuple(round(float(x), 4) for x in mj.geom_solimp[g]) for g in gs})[:4],
                        "priority": sorted({int(mj.geom_priority[g]) for g in gs}),
                        "condim": sorted({int(mj.geom_condim[g]) for g in gs}),
                        "margin": sorted({round(float(mj.geom_margin[g]), 5) for g in gs}),
                        "gap": sorted({round(float(mj.geom_gap[g]), 5) for g in gs}),
                    }
                out["mujoco_geoms"] = geo
                out["mujoco_opt"] = {
                    "cone": int(mj.opt.cone),
                    "impratio": float(mj.opt.impratio),
                    "noslip_iterations": int(mj.opt.noslip_iterations),
                    "iterations": int(mj.opt.iterations),
                    "timestep": float(mj.opt.timestep),
                    "solver": int(mj.opt.solver),
                }
        else:  # PhysX: bound physics material + contact offsets of every collision prim under the link
            from pxr import Usd, UsdShade  # noqa: PLC0415

            stage = og.sim.stage
            mats = {}
            for key, path in links.items():
                rows = set()
                for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                    if not prim.HasAPI(lazy_collision_api()):
                        continue
                    mat, _rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
                    mp = mat.GetPrim() if mat else None
                    g = lambda pr, a: (pr.GetAttribute(a).Get() if pr is not None and pr.GetAttribute(a) else None)
                    rows.add(
                        (
                            str(mp.GetPath()) if mp else None,
                            g(mp, "physics:staticFriction"),
                            g(mp, "physics:dynamicFriction"),
                            g(prim, "physxCollision:contactOffset"),
                            g(prim, "physxCollision:restOffset"),
                        )
                    )
                mats[key] = sorted(map(str, rows))[:4]
            out["physx_collision_material"] = mats
    except Exception:  # noqa: BLE001
        out["material_error"] = traceback.format_exc()[-800:]
    return out


def lazy_collision_api():
    from pxr import UsdPhysics  # noqa: PLC0415

    return UsdPhysics.CollisionAPI


@case(
    id="b2_robot_grasp",
    family="B",
    layer="L2",
    priority="P0",
    requirement="R1Pro picks up a cereal box, a cologne bottle and an apple with BEHAVIOR's action primitives as "
    "reliably as on PhysX, and the lifted object does not slip (<= 1 cm over 10 s); both with "
    "OmniGibson's sticky assisted grasp and with a purely physical (contact + friction) grasp.",
    defaults={
        "tries": 5,
        "objects": ["box", "cologne", "apple"],
        "grasping_mode": "sticky",
        "spacing": 0.25,
        "gap": 0.005,
        "settle_steps": 60,
        "reset_settle_steps": 30,
        "lift_h": 0.15,
        "lift_min": 0.05,
        "hold_s": 10.0,
        "control": "none",
        "seed": 40,
        "rgb_every": 3,
        "max_try_s": 600,
        "trace": False,
        "phys_grip_depth": 0.03,
        "phys_diag": False,
    },
)
def run(ctx):
    import numpy as np
    import omnigibson as og
    import omnigibson.utils.transform_utils as T
    from omnigibson.action_primitives.starter_semantic_action_primitives import (
        ActionPrimitiveError,
        StarterSemanticActionPrimitives,
        StarterSemanticActionPrimitiveSet,
    )

    prm = ctx.params
    if prm["control"] not in ("none", "drop"):
        raise ValueError(f"control must be none or drop, got {prm['control']!r}")
    if prm["grasping_mode"] not in ("sticky", "assisted", "physical"):
        raise ValueError(f"grasping_mode must be sticky, assisted or physical, got {prm['grasping_mode']!r}")
    physical = prm["grasping_mode"] == "physical"
    import random

    random.seed(prm["seed"])
    np.random.seed(prm["seed"])
    th.manual_seed(prm["seed"])

    full = yaml.safe_load((BI.og_config_dir() / "configs" / "r1pro_primitives.yaml").read_text())
    robot_cfg = dict(full["robots"][0])
    robot_cfg["obs_modalities"] = []
    robot_cfg["grasping_mode"] = prm["grasping_mode"]
    robot_cfg.pop("sensor_config", None)
    models = {k: tuple(v.split("/")) for k, v in MODELS.items()}
    names = list(prm["objects"])
    cfg = {
        "env": BI.env_overrides(),
        "scene": {
            "type": "InteractiveTraversableScene",
            "scene_model": "Rs_int",
            "load_object_categories": list(BI.STRUCTURAL) + ["coffee_table"],
        },
        "robots": [robot_cfg],
        "objects": [
            {
                "type": "DatasetObject",
                "name": n,
                "category": models[n][0],
                "model": models[n][1],
                "position": [5.0 + i, 5.0, 0.5],
            }
            for i, n in enumerate(names)
        ],
    }
    t_load = time.time()
    env = ctx.env = og.Environment(configs=cfg)
    ctx.perf["env_load_s"] = time.time() - t_load
    robot = env.scene.robots[0]
    scene = env.scene
    objs = [scene.object_registry("name", n) for n in names]
    arm = robot.default_arm
    finger_links = robot.finger_links[arm]
    # the mode the robot really runs (not just the one requested): a silent fallback would turn the physical config
    # back into an assisted grasp
    ctx.info["grasping_mode_used"] = robot.grasping_mode
    ctx.apparatus(
        "grasping_mode_used",
        robot.grasping_mode == prm["grasping_mode"],
        {"requested": prm["grasping_mode"], "robot": robot.grasping_mode},
    )
    hull_f = [_hull_cache(fl) for fl in finger_links]
    hull_o = {n: [(_l, _hull_cache(_l)) for _l in o.links.values()] for n, o in zip(names, objs)}
    ctx.info["hulls"] = {
        "finger_links": [fl.name for fl in finger_links],
        "finger_hulls": [len(h) for h in hull_f],
        "object_hulls": {n: sum(len(c) for _, c in v) for n, v in hull_o.items()},
    }

    tables = [o for o in scene.objects if o.category == "coffee_table"]
    ctx.check("coffee_table", len(tables) > 0, {"n": len(tables)})
    table = tables[0]
    lo, hi = BI.aabb_np(table)
    top = float(hi[2])
    c = (lo + hi) / 2
    ext = hi - lo
    long_x = bool(ext[0] >= ext[1])
    for i, (_n, o) in enumerate(zip(names, objs)):
        off = (i - (len(objs) - 1) / 2) * prm["spacing"]
        xy = (float(c[0]) + off, float(c[1])) if long_x else (float(c[0]), float(c[1]) + off)
        S.place_on(o, top, xy, gap=prm["gap"])
    for _ in range(int(prm["settle_steps"])):
        og.sim.step()
    ctx.info["table"] = {"name": table.name, "top_z": top, "aabb_lo": lo.tolist(), "aabb_hi": hi.tolist()}
    rest = {}
    ok_all = True
    for n, o in zip(names, objs):
        olo, ohi = BI.aabb_np(o)
        p, q = o.get_position_orientation()
        rest[n] = (p.float().cpu().clone(), q.float().cpu().clone(), float(olo[2]))
        on = (
            -0.03 <= float(olo[2]) - top <= 0.01
            and lo[0] <= (olo[0] + ohi[0]) / 2 <= hi[0]
            and lo[1] <= (olo[1] + ohi[1]) / 2 <= hi[1]
        )
        ok_all &= bool(on)
        ctx.info.setdefault("objects", {})[n] = {
            "model": "/".join(models[n]),
            "size_m": (ohi - olo).tolist(),
            "bottom_minus_top_mm": 1000 * (float(olo[2]) - top),
            "mass_kg": float(o.mass),
        }
    ctx.check("objects_rest_on_table", ok_all, ctx.info["objects"])

    robot_p0, robot_q0 = [t.clone() for t in robot.get_position_orientation()]
    # OmniGibson / cuRobo / warp compatibility shims (one module, each feature-checked, all recorded): B2 tests a
    # patched stack, see _bi_common.apply_primitive_compat
    shims = BI.apply_primitive_compat()
    t_cu = time.time()
    prim = StarterSemanticActionPrimitives(env, robot, enable_head_tracking=False, curobo_batch_size=1)
    ctx.perf["curobo_init_s"] = time.time() - t_cu
    dev_shim = BI.wrap_primitive_device(prim)
    if dev_shim is not None:
        shims["primitive_results_to_sim_device"] = dev_shim
    ctx.info["compat_shims"] = shims
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (og.sim.get_sim_step_dt() * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=False,
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    if rgb.enabled:
        tgt = (float(c[0]), float(c[1]), top + 0.1)
        rgb.aim(RGB.orbit_eye(tgt, 2.2, -120, 35), tgt)  # PhysX handle refresh: inside aim()
    frame = [0]
    timer = BI.StepTimer()
    # Diagnostics: the primitive's phase prints (with the env step they happened at) and, with @trace, a per-step
    # record of the hand, the target and the fingers. "Checking grasp" also snapshots the AG state at the moment the
    # primitive checks it (apply_ref's clean-up -- release, arm reset, settle -- runs before the error reaches us).
    import omnigibson.action_primitives.starter_semantic_action_primitives as _ssap

    cur = {"phases": [], "trace": [], "obj": None, "check": None, "ag_steps": 0}
    _orig_print = _ssap.indented_print

    def _phase_print(msg, *a, **k):
        cur["phases"].append([frame[0], str(msg)[:60]])
        if str(msg).startswith("Checking grasp"):
            cur["check"] = {
                "frame": frame[0],
                "in_hand": getattr(prim._get_obj_in_hand(), "name", None),
                "contacts": sorted(str(x).rsplit("/", 2)[-2] for x in robot._find_gripper_contacts(arm=arm)[0]),
            }
        return _orig_print(msg, *a, **k)

    _ssap.indented_print = _phase_print

    def step(a):
        with timer:
            env.step(a)
        rgb.maybe(frame[0])
        if physical and any(
            robot._ag_obj_constraints[_a] is not None or robot._ag_obj_in_hand[_a] is not None for _a in robot.arm_names
        ):
            cur["ag_steps"] += 1  # an assist joint / AG bookkeeping in physical mode: apparatus no_assist_joint
        if prm["trace"] and cur["obj"] is not None:
            ep = robot.get_eef_pose(arm=arm)[0].float().cpu()
            op = cur["obj"].get_position_orientation()[0].float().cpu()
            fq = robot.get_joint_positions()[robot.gripper_control_idx[arm]].float().cpu()
            row = (
                [frame[0]] + [round(float(v), 4) for v in (*ep, *op, *fq)] + [int(prim._get_obj_in_hand() is not None)]
            )
            if prm["phys_diag"]:  # measured finger joint efforts (N): the grip force the drives really apply
                row += [
                    round(float(v), 3) for v in robot.get_joint_efforts()[robot.gripper_control_idx[arm]].float().cpu()
                ]
            cur["trace"].append(row)
        frame[0] += 1

    q_reset = robot.get_joint_positions().clone()
    fidx = robot.gripper_control_idx[arm]
    f_lo = robot.joint_lower_limits[fidx].float().cpu()
    f_hi = robot.joint_upper_limits[fidx].float().cpu()

    # ---- physical grasping (see the module docstring): the primitive's "assisted" branch, case-side
    g_aidx = robot.controller_action_idx[f"gripper_{arm}"]
    _q = robot.get_joint_positions().clone()
    _q[fidx] = robot.joint_lower_limits[fidx].to(_q.device)
    _act = robot.q_to_action(_q)
    a_grip_closed = _act[g_aidx.to(_act.device)].clone()  # gripper part only (base / arm parts depend on the pose)
    finger_len = float(np.mean([float(v) for v in robot.eef_to_fingertip_lengths[arm].values()]))
    finger_range = None  # fingertip depth below the palm (gripper body), eef frame, as robot.py infers it
    try:
        _inv = T.pose_inv(T.pose2mat(tuple(t.float().cpu() for t in robot.eef_links[arm].get_position_orientation())))
        _parent_path = next(j.body0 for j in robot.joints.values() if j.body1 == finger_links[0].prim_path)
        _parent = next(lk for lk in robot.links.values() if lk.prim_path == _parent_path)
        _pts = _parent.collision_boundary_points_world.float().cpu()
        _pts = th.cat([_pts, th.ones(len(_pts), 1)], dim=-1) @ _inv.T
        finger_range = finger_len - float(_pts[:, 2].max())
    except Exception as e:  # noqa: BLE001
        ctx.info["finger_range_error"] = repr(e)[:200]
    if prm["phys_diag"]:
        ctx.info["grip_diag"] = _grip_diag(og, robot, arm, finger_links, objs, names)
    ctx.info["gripper"] = {
        "eef_to_fingertip_m": finger_len,
        "fingertip_below_palm_m": finger_range,
        "finger_lower": f_lo.tolist(),
        "finger_upper": f_hi.tolist(),
        "grasping_mode": robot.grasping_mode,
    }

    def closed(gen):
        """Actions of @gen with the fingers commanded at their closed limit (physical mode: keep the squeeze)."""
        for a in gen:
            a = a.clone()
            a[g_aidx.to(a.device)] = a_grip_closed.to(a.device)
            yield a

    def physical_grasp_poses(o):
        """OmniGibson's top-down poses (prim._sample_grasp_pose: eef at the AABB top centre, pregrasp 1 cm above the
        fingertips' reach), yawed so the fingers close across the narrower horizontal AABB side, the grasp pose
        lowered until the fingertips are the grip depth below the object's top. Returns (pregrasp, grasp, geometry)."""
        (pre_p, q0), (g_p, _) = prim._sample_grasp_pose(o)
        olo, ohi = o.aabb
        oext = (ohi - olo).float().cpu()
        cands = []
        for yaw in (0.0, 90.0):
            qy = T.quat_multiply(
                T.euler2quat(th.tensor([0.0, 0.0, float(np.radians(yaw))], dtype=th.float32, device=q0.device)), q0
            )
            close_ax = T.quat2mat(qy.float().cpu())[:, 1]  # eef y = finger closing direction (robot.py convention)
            cands.append((float((close_ax.abs() * oext).sum()), yaw, qy))
        width, yaw, qy = min(cands, key=lambda x: x[0])
        depth = float(prm["phys_grip_depth"])
        if finger_range is not None:
            # the palm stays >= 1 cm above the object's top; the fingertips at least 5 mm below it
            depth = max(0.005, min(depth, finger_range - 0.01))
        g = g_p.clone()
        g[2] = g_p[2] - depth + finger_len  # fingertip (eef z - finger_len) at top - depth
        geo = {
            "yaw_deg": yaw,
            "closing_width_m": width,
            "other_width_m": max(cands, key=lambda x: x[0])[0],
            "grip_depth_m": depth,
            "object_top_z": float(g_p[2]),
        }
        return (pre_p, qy), (g, qy), geo

    def physical_check(o):
        """Both finger links touch the object and the fingers stopped > 2 mm apart (a miss closes both to 0). Also
        records the measured finger joint efforts (the squeeze the drives really apply, information only)."""
        _, links = robot._find_gripper_contacts(arm=arm)
        touching = set()
        for other, fls in links.items():
            if str(other) == o.prim_path or str(other).startswith(o.prim_path + "/"):
                touching |= {str(x) for x in fls}
        fq = robot.get_joint_positions()[fidx].float().cpu()
        stopped_open = bool(float((fq - f_lo).sum()) > 0.002)
        fe = robot.get_joint_efforts()[fidx].float().cpu()
        return {
            "frame": frame[0],
            "fingers_touching": sorted(x.rsplit("/", 1)[-1] for x in touching),
            "finger_q": fq.tolist(),
            "finger_effort_n": [round(float(v), 3) for v in fe],
            "ok": len(touching) >= len(finger_links) and stopped_open,
        }

    def close_fingers():
        """Close until the fingers stop moving (< 0.1 mm over 10 steps, after >= 15 steps); cap: the primitive's
        MAX_STEPS_FOR_GRASP_OR_RELEASE. The primitive's own loop only ends at the closed limit or on AG, neither of
        which happens with an object between the fingers in physical mode."""
        q = robot.get_joint_positions().clone()
        q[fidx] = robot.joint_lower_limits[fidx].to(q.device)
        a = robot.q_to_action(q)
        hist = []
        for i in range(int(_ssap.m.MAX_STEPS_FOR_GRASP_OR_RELEASE)):
            yield a
            hist.append(robot.get_joint_positions()[fidx].float().cpu())
            if i >= 15 and float((hist[-1] - hist[-11]).abs().max()) < 1e-4:
                return

    def physical_grasp(o):
        _ssap.indented_print("Opening hand before grasping")
        yield from prim._execute_release()
        pre, grasp, cur["grasp_geom"] = physical_grasp_poses(o)
        _ssap.indented_print("Navigating to grasp pose if needed")
        yield from prim._navigate_if_needed(o, eef_pose=pre)
        _ssap.indented_print("Moving hand to grasp pose")
        yield from prim._move_hand(pre)
        _ssap.indented_print("Physical grasping: approach")
        yield from prim._move_hand(grasp, motion_constraint=[1, 1, 1, 1, 1, 0])
        _ssap.indented_print("Physical grasping: close gripper")
        yield from close_fingers()
        yield from closed(prim._settle_robot())
        _ssap.indented_print("Checking grasp")
        cur["phys_check"] = physical_check(o)
        if not cur["phys_check"]["ok"]:
            raise ActionPrimitiveError(
                ActionPrimitiveError.Reason.POST_CONDITION_ERROR,
                "physical grasp: fingers not closed on the object",
                cur["phys_check"],
            )

    def reset_try():
        try:
            robot.release_grasp_immediately(arm=arm)
        except Exception:  # noqa: BLE001
            pass
        robot.reset()
        robot.set_position_orientation(position=robot_p0, orientation=robot_q0)
        robot.keep_still()
        for n, o in zip(names, objs):
            o.set_position_orientation(position=rest[n][0], orientation=rest[n][1])
            o.keep_still()
        for _ in range(int(prm["reset_settle_steps"])):
            step(robot.q_to_action(q_reset))

    def eef_frame_pos(o):
        ep, eq = robot.get_eef_pose(arm=arm)
        op = o.get_position_orientation()[0]
        return T.quat2mat(eq.float().cpu()).T @ (op.float().cpu() - ep.float().cpu())

    tries = []
    nonfinite = 0
    ctx.begin_scoring()
    for n, o in zip(names, objs):
        for k in range(int(prm["tries"])):
            reset_try()
            rec = {
                "object": n,
                "try": k,
                "grasp_ok": False,
                "error": None,
                "lifted_after_lift_mm": None,
                "lifted_end_mm": None,
                "slip_mm": None,
                "penetration_mm": None,
                "success": False,
            }
            t0 = time.time()
            cur.update(phases=[], trace=[], obj=o, check=None, ag_steps=0, grasp_geom=None, phys_check=None)
            try:
                gen = (
                    physical_grasp(o)
                    if physical
                    else prim.apply_ref(StarterSemanticActionPrimitiveSet.GRASP, o, attempts=1)
                )
                for a in gen:
                    step(a)
                    if time.time() - t0 > prm["max_try_s"]:
                        raise TimeoutError("grasp exceeded max_try_s")
                rec["grasp_ok"] = True
            except ActionPrimitiveError as e:
                rec["error"] = f"grasp: {e.reason.name if hasattr(e, 'reason') else ''} {str(e)[:200]}"
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"grasp: {e!r}"[:300]
                rec["traceback"] = traceback.format_exc()[-2500:]
            rec["in_hand_after_grasp"] = prim._get_obj_in_hand() is o  # after apply_ref's clean-up (see "check")
            rec["check"] = cur["check"]
            if physical:
                rec["grasp_geom"] = cur["grasp_geom"]
                rec["phys_check"] = cur["phys_check"]
            rec["phases"] = list(cur["phases"])
            # the primitive got as far as closing the hand on the object (navigation / approach planning succeeded)
            rec["reached_grasp_check"] = any(str(ph[1]).startswith("Checking grasp") for ph in cur["phases"])
            if rec["grasp_ok"]:
                r_grasp = eef_frame_pos(o)
                try:
                    ep, eq = robot.get_eef_pose(arm=arm)
                    target = (ep + th.tensor([0.0, 0.0, float(prm["lift_h"])], device=ep.device), eq)
                    # physical: fingers kept squeezing; the held object is not an obstacle of the lift plan
                    lift = closed(prim._move_hand(target, ignore_objects=[o])) if physical else prim._move_hand(target)
                    for a in lift:
                        step(a)
                except Exception as e:  # noqa: BLE001
                    rec["error"] = f"lift: {e!r}"[:300]
                    rec["traceback"] = traceback.format_exc()[-2500:]
                # object motion in the hand frame during the lift (informational; G2/G3 judge the hold)
                rec["lift_slip_mm"] = 1000 * (eef_frame_pos(o) - r_grasp).norm().item()
            rec["lifted_after_lift_mm"] = 1000 * (float(o.aabb[0][2]) - rest[n][2])
            # hold
            q_hold = robot.get_joint_positions().clone()
            q_hold[fidx] = robot.joint_lower_limits[fidx].to(q_hold.device)
            if prm["control"] == "drop":
                try:
                    robot.release_grasp_immediately(arm=arm)
                    q_hold[fidx] = robot.joint_upper_limits[fidx].to(q_hold.device)
                except Exception as e:  # noqa: BLE001
                    rec["control_error"] = repr(e)[:200]
            a_hold = robot.q_to_action(q_hold)
            r0 = eef_frame_pos(o)
            slip = 0.0
            pen = 0.0
            n_hold = int(round(prm["hold_s"] / og.sim.get_sim_step_dt()))
            for s in range(n_hold):
                step(a_hold)
                p = o.get_position_orientation()[0]
                if not bool(th.isfinite(p).all()):
                    nonfinite += 1
                    slip = float("inf")
                    break
                slip = max(slip, (eef_frame_pos(o) - r0).norm().item())
                if s % 10 == 0 and rec["lifted_after_lift_mm"] >= 1000 * prm["lift_min"]:
                    try:
                        fh = [_world_hulls(lk, h) for lk, h in zip(finger_links, hull_f)]
                        oh = [_world_hulls(lk, h) for lk, h in hull_o[n]]
                        pen = max(pen, _penetration([fh_ for fh_ in fh], [oh_ for oh_ in oh]))
                    except Exception as e:  # noqa: BLE001
                        rec["penetration_error"] = repr(e)[:200]
            rec["lifted_end_mm"] = 1000 * (float(o.aabb[0][2]) - rest[n][2])
            rec["slip_mm"] = 1000 * slip
            rec["penetration_mm"] = 1000 * pen
            lifted = rec["lifted_after_lift_mm"] >= 1000 * prm["lift_min"]
            # the grasp itself must have succeeded: an object thrown up by a failed grasp is not a success
            rec["success"] = bool(rec["grasp_ok"] and lifted and rec["lifted_end_mm"] >= 1000 * prm["lift_min"])
            rec["wall_s"] = time.time() - t0
            rec["ag_steps"] = cur["ag_steps"]  # physical mode: steps with an AG joint / AG object in hand (must be 0)
            if prm["trace"]:
                rec["trace"] = list(cur["trace"])  # [frame, eef xyz, object xyz, finger q..., in_hand]
            cur["obj"] = None
            tries.append(rec)
            print("TRY", {k: v for k, v in rec.items() if k not in ("trace", "traceback")}, flush=True)
    _ssap.indented_print = _orig_print  # diagnostic hook off again
    ctx.info["rgb_video"] = rgb.close()
    if physical:
        ag = {f"{t['object']}/{t['try']}": t["ag_steps"] for t in tries if t["ag_steps"]}
        ctx.apparatus("no_assist_joint", not ag, {"tries_with_ag_steps": ag})

    def rate(n=None, reached_only=False):
        xs = [t for t in tries if (n is None or t["object"] == n) and (t["reached_grasp_check"] or not reached_only)]
        if not xs:
            return NotMeasured("no try reached the grasp check" if reached_only else "no try")
        return sum(t["success"] for t in xs) / len(xs)

    def slip_of(n):
        xs = [t["slip_mm"] for t in lifted_tries if t["object"] == n]
        return max(xs) if xs else NotMeasured(f"no try lifted {n}")

    lifted_tries = [t for t in tries if (t["lifted_after_lift_mm"] or -1) >= 1000 * prm["lift_min"]]
    if prm["control"] == "drop":
        # the control breaks the hold, so it only tests something if an object was in the air when the hand opened;
        # with no lifted try it would be "caught" by the grasp failing, not by the drop
        ctx.apparatus("drop_after_lift", bool(lifted_tries), {"n_lifted": len(lifted_tries), "n_tries": len(tries)})
    ctx.invariants = {"nonfinite_hold_steps": nonfinite}
    ctx.metrics = {
        # G1: lifted and held, over the tries where the primitive closed the hand on the object (planner and
        # navigation failures before that are not grasp physics: reach rate below)
        "success_rate_reached": rate(reached_only=True),
        "reach_rate": sum(t["reached_grasp_check"] for t in tries) / len(tries),
        "n_compat_shims": len(shims),
        "compat_shims": sorted(shims),
        "success_rate": rate(),
        **{f"success_rate_{n}": rate(n) for n in names},
        "n_tries": len(tries),
        "grasp_primitive_ok_rate": sum(t["grasp_ok"] for t in tries) / len(tries),
        # slip over the tries whose object was actually lifted (a failed grasp has nothing to slip): NotMeasured when
        # none was lifted (review2 m-8: was 0.0, a vacuous pass)
        "max_slip_mm": max((t["slip_mm"] for t in lifted_tries), default=NotMeasured("no try lifted an object")),
        **{f"max_slip_mm_{n}": slip_of(n) for n in names},
        **{
            f"max_penetration_mm_{n}": max(
                (t["penetration_mm"] or 0.0 for t in lifted_tries if t["object"] == n), default=0.0
            )
            for n in names
        },
        "max_penetration_mm": max((t["penetration_mm"] or 0.0 for t in lifted_tries), default=0.0),
        "n_lifted": len(lifted_tries),
        "errors": sorted({(t["error"] or "")[:120] for t in tries if t["error"]}),
        "grasping_mode_used": robot.grasping_mode,
        "max_lift_slip_mm": max(
            (t["lift_slip_mm"] for t in tries if t.get("lift_slip_mm") is not None),
            default=NotMeasured("no try got past the grasp"),
        ),
        # physical mode, information only: the squeeze the finger drives apply at the grasp check (mean of the two
        # measured finger joint efforts, N), median over the tries that reached the check
        "grip_force_n": _median(
            [
                sum(abs(v) for v in t["phys_check"]["finger_effort_n"]) / 2
                for t in tries
                if (t.get("phys_check") or {}).get("finger_effort_n")
            ],
            "no try reached the physical grasp check",
        ),
    }
    ctx.info["tries"] = tries
    ctx.perf.update(
        {
            **timer.stats(),
            "gpu_mem_mb": BI.gpu_mem_mb(),
            "rss_peak_mb": BI.rss_mb(),
            "mean_try_s": sum(t["wall_s"] for t in tries) / len(tries),
        }
    )
    ps = th.stack([o.get_position_orientation()[0].float().cpu() for o in objs])
    ctx.state_arrays = {"obj_pos": ps.numpy()}
