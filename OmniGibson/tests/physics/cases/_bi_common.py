# Generated from physics_suite/cases/_bi_common.py by tools/sync_to_repo.py; edit the source.
# source sha256: 4557a0758d86b1f0
"""Shared helpers for the robot (B) and whole-scene (I) cases: scene / robot env configs, hold actions, perf probes.

Owned by the B/I cases (step 5). Nothing here changes physics: it only builds OmniGibson configs the way OmniGibson's
own eval / primitives configs do, and reads poses.
"""

import math
import os
import subprocess
import time
from pathlib import Path

import torch as th
import yaml

STRUCTURAL = ("floors", "walls", "ceilings")


def env_overrides(action_frequency=30, physics_frequency=120):
    """env section shared by all B/I cases: OmniGibson eval rates (30 Hz actions, 120 Hz physics), device from
    OMNIGIBSON_DEVICE, dt variant from _lib.variants."""
    env = {
        "action_frequency": action_frequency,
        "rendering_frequency": action_frequency,
        "physics_frequency": physics_frequency,
    }
    if os.environ.get("OMNIGIBSON_DEVICE"):
        env["device"] = os.environ["OMNIGIBSON_DEVICE"]
    if os.environ.get("PHYSICS_SUITE_PHYSICS_FREQ"):
        env["physics_frequency"] = int(os.environ["PHYSICS_SUITE_PHYSICS_FREQ"])
    return env


def og_config_dir():
    import omnigibson as og

    return Path(og.__file__).resolve().parent


def r1pro_eval_robot(position=(0.0, 0.0, 0.0), yaw=0.0, grasping_mode="assisted"):
    """R1Pro exactly as OmniGibson's challenge eval configures it (omnigibson/eval/r1pro.yaml: velocity base controller
    vel_kp 150, output +-0.75 m/s / +-1 rad/s, position joint controllers for trunk / arms), without cameras (no
    observation is needed) and with joint-position grippers (held open, so the action is just a joint vector)."""
    ev = yaml.safe_load((og_config_dir() / "eval" / "r1pro.yaml").read_text())
    ctrl = dict(ev["controller_config"])
    grip = {
        "name": "JointController",
        "motor_type": "position",
        "command_input_limits": None,
        "command_output_limits": None,
        "use_delta_commands": False,
        "use_impedances": False,
    }
    ctrl["gripper_left"], ctrl["gripper_right"] = dict(grip), dict(grip)
    ctrl.pop("camera", None)
    return {
        "type": "R1Pro",
        "name": "robot_r1",
        "obs_modalities": [],
        "grasping_mode": grasping_mode,
        "self_collisions": True,
        "action_normalize": False,
        "controller_config": ctrl,
        "reset_joint_pos": ev["reset_joint_pos"],
        "position": list(position),
        "orientation": [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)],
    }


def joint_hold_action(robot, q, base_cmd=(0.0, 0.0, 0.0)):
    """Action that holds every joint-position controller at @q (full joint vector) and sends @base_cmd to the base
    controller in its own input units."""
    from omnigibson.controllers import ControllerView

    act = th.zeros(robot.action_dim)
    for name, (gk, _) in robot.controllers.items():
        idx = robot.controller_action_idx[name]
        if name == "base":
            act[idx] = th.tensor(base_cmd, dtype=th.float32)
        else:
            act[idx] = q.cpu()[ControllerView.get_dof_idx(gk).cpu()].float()
    return act


def yaw_of(q):
    x, y, z, w = [float(v) for v in q]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def gpu_mem_mb():
    """GPU memory used by THIS process (nvidia-smi compute apps), MiB; None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        for line in out.strip().splitlines():
            pid, mem = [s.strip() for s in line.split(",")]
            if int(pid) == os.getpid():
                return float(mem)
    except Exception:  # noqa: BLE001
        pass
    return None


def rss_mb():
    try:
        for line in open(f"/proc/{os.getpid()}/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except Exception:  # noqa: BLE001
        pass
    return None


class StepTimer:
    def __init__(self):
        self.ms = []

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if th.cuda.is_available():
            th.cuda.synchronize()
        self.ms.append(1000 * (time.perf_counter() - self.t0))

    def stats(self):
        if not self.ms:
            return {}
        s = sorted(self.ms)
        return {
            "ms_per_step_mean": sum(s) / len(s),
            "ms_per_step_p95": s[int(0.95 * (len(s) - 1))],
            "n_steps_timed": len(s),
        }


def floors_of(scene):
    return [o for o in scene.objects if o.category == "floors"]


def floor_top_z(scene):
    fl = floors_of(scene)
    if not fl:
        return 0.0
    return max(float(f.aabb[1][2]) for f in fl)


def aabb_np(obj):
    lo, hi = obj.aabb
    return lo.float().cpu(), hi.float().cpu()


EVAL_BASE_LINK_MASS = 250.0  # omnigibson/eval/evaluator.py: heavier R1/R1Pro base during challenge eval


def apply_eval_base_mass(robot):
    """As OmniGibson's evaluator (_apply_robot_eval_settings): base footprint link mass 250 kg, written with the sim
    stopped. Returns the mass before."""
    import omnigibson as og

    before = float(robot.base_footprint_link.mass)
    og.sim.stop()
    robot.base_footprint_link.mass = EVAL_BASE_LINK_MASS
    og.sim.play()
    return before


def room_camera(scene, target, dist=2.2, height=1.6, az0=-120.0):
    """Viewer eye for a whole-scene Kit video that stays inside the target's room.

    An orbit eye at a fixed azimuth landed outside the walls in Rs_int / house scenes (the video showed only a wall).
    Tries azimuths around @target (from @az0, 15 deg steps) and distances @dist .. 1.0 m at @height and returns the
    first eye whose straight line to the target stays in the target's room on OmniGibson's room segmentation map
    (falls back to the plain orbit eye). Returns (eye, info)."""
    import math

    seg = getattr(scene, "seg_map", None)
    tx, ty, tz = (float(v) for v in target)
    room = seg.get_room_instance_by_point([tx, ty]) if seg is not None else None

    def same_room(x, y):
        return seg.get_room_instance_by_point([x, y]) == room

    if room is not None:
        for d in (dist, 0.8 * dist, 0.6 * dist, 1.0):
            for k in range(24):
                a = math.radians(az0 + 15 * k)
                ex, ey = tx + d * math.cos(a), ty + d * math.sin(a)
                # the eye and every point on the way (plus a 0.3 m margin behind the eye) are in the room
                pts = [(tx + f * (ex - tx), ty + f * (ey - ty)) for f in [i / 10 for i in range(1, 11)] + [1 + 0.3 / d]]
                if all(same_room(x, y) for x, y in pts):
                    return (ex, ey, height), {"room": room, "dist": d, "az_deg": az0 + 15 * k}
    a = math.radians(az0)
    return (tx + dist * math.cos(a), ty + dist * math.sin(a), height), {"room": room, "fallback": True}


# ---- OmniGibson / cuRobo / warp compatibility shims for the action primitives (B2) -----------------------------------
# Every shim works around a bug or version skew of the installed stack (OmniGibson main d9933a807, warp 1.17, the cuRobo
# build of setup.sh) that breaks StarterSemanticActionPrimitives for users too; the suite applies them in-process (repo
# untouched) so B2 can judge grasp physics at all. Each one is guarded by a feature check, so it switches itself off
# once upstream fixes the cause, and every applied shim is recorded in the result (info.compat_shims,
# metrics.n_compat_shims).
# B2 with these shims tests a PATCHED stack: stock OmniGibson fails B2 on both backends before any physics happens.
def apply_primitive_compat():
    """Apply the shims needed before StarterSemanticActionPrimitives is constructed. Returns {name: detail} of the
    shims actually applied (absent = not needed on this stack)."""
    import types

    import omnigibson as og

    applied = {}
    # 1. cuRobo calls wp.torch.device_from_torch; warp 1.17 (Newton / Isaac Sim 6.2) removed warp.torch but keeps the
    #    same function as wp.device_from_torch. Without it the primitives cannot be constructed on either backend.
    import warp as wp

    if not hasattr(getattr(wp, "torch", None), "device_from_torch"):
        wp.torch = types.SimpleNamespace(device_from_torch=wp.device_from_torch)
        applied["warp_torch_alias"] = {"warp": wp.__version__}
    # 2. OmniGibson's CuRoboMotionGenerator fills cuRobo's lock_joints / retract_config with robot.reset_joint_pos
    #    entries on og.sim.device; with a CUDA sim device (Newton, GPU dynamics) cuRobo's np.array(cuda tensor) raises.
    #    OmniGibson's test_primitives runs on a CPU device, so it never hits this. Hand cuRobo plain floats (same
    #    values).
    if str(og.sim.device) != "cpu":
        import curobo.types.robot as _cr

        if not getattr(_cr.RobotConfig.from_dict, "_suite_sanitized", False):
            _orig_from_dict = _cr.RobotConfig.from_dict

            def _plain(x):
                if isinstance(x, th.Tensor):
                    return x.detach().cpu().tolist()
                if isinstance(x, dict):
                    return {k: _plain(v) for k, v in x.items()}
                if isinstance(x, (list, tuple)):
                    return type(x)(_plain(v) for v in x)
                return x

            def _from_dict(data_dict_in, tensor_args=None):
                data = _plain(data_dict_in)
                return _orig_from_dict(data) if tensor_args is None else _orig_from_dict(data, tensor_args)

            _from_dict._suite_sanitized = True
            _cr.RobotConfig.from_dict = staticmethod(_from_dict)
            applied["curobo_config_to_cpu"] = {"sim_device": str(og.sim.device)}
    # 3. curobo.py:305 calls collision_mesh.get_world_scale(), which "Merge vector into main (#2329)" removed from
    #    XFormPrim: every obstacle update of the primitives raises AttributeError on BOTH backends. Restore the
    #    pre-#2329 implementation (USD local-to-world scale; scales are static).
    from omnigibson.prims.xform_prim import XFormPrim

    if not hasattr(XFormPrim, "get_world_scale"):
        import omnigibson.lazy as lazy

        def _get_world_scale(self):
            tf = lazy.pxr.UsdGeom.Xformable(self._prim).ComputeLocalToWorldTransform(lazy.pxr.Usd.TimeCode.Default())
            g = lazy.pxr.Gf.Transform()
            g.SetMatrix(tf)
            return th.tensor(g.GetScale())

        XFormPrim.get_world_scale = _get_world_scale
        applied["xformprim_get_world_scale"] = {"upstream": "removed in #2329"}
    return applied


def wrap_primitive_device(prim):
    """4. The primitives move cuRobo's joint plans / IK solutions to the CPU (_plan_joint_motion .cpu(),
    _ik_solver_cartesian_to_joint_space .cpu()) and subtract robot.get_joint_positions() on og.sim.device: with a CUDA
    sim device (Newton) every GRASP raises "Expected all tensors to be on the same device". Hand those results back on
    og.sim.device. Returns the shim record, or None on a CPU device (not needed)."""
    import omnigibson as og

    if str(og.sim.device) == "cpu":
        return None

    def _on_sim_device(fn):
        def wrapped(*a, **k):
            out = fn(*a, **k)
            return out.to(og.sim.device) if isinstance(out, th.Tensor) else out

        return wrapped

    prim._plan_joint_motion = _on_sim_device(prim._plan_joint_motion)
    prim._ik_solver_cartesian_to_joint_space = _on_sim_device(prim._ik_solver_cartesian_to_joint_space)
    return {"sim_device": str(og.sim.device)}
