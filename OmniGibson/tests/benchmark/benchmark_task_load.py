"""
Benchmark loading and stepping a BEHAVIOR challenge task.

Loads one task from its cached challenge instance the way the evaluator does (omnigibson/eval: the task's scene, the
R1Pro robot at its start pose), reports how long each phase of building the environment takes, then steps it holding
the robot still and reports the step time. One task per process, so app launch and first-time compilation count as
they would for a user; run it once per task to compare tasks or backends.

Example:
    python tests/benchmark/benchmark_task_load.py --task turning_on_radio --steps 200 --json results.json
    python tests/benchmark/benchmark_task_load.py --task picking_up_trash --profile load.prof  # snakeviz load.prof
"""

import argparse
import cProfile
import functools
import json
import os
import time

T_START = time.perf_counter()

import psutil  # noqa: E402
import torch as th  # noqa: E402

import omnigibson as og  # noqa: E402
from omnigibson.macros import gm  # noqa: E402

T_IMPORT = time.perf_counter() - T_START

PHASES = {}  # label -> [seconds, calls]


def timed(owner, name, label):
    """Wrap @owner.@name so every call adds its time to PHASES[@label]; nested calls of the same label count once."""
    fn = getattr(owner, name)
    active = [0]

    @functools.wraps(fn)
    def inner(*args, **kwargs):
        if active[0]:
            return fn(*args, **kwargs)
        active[0] += 1
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            active[0] -= 1
            entry = PHASES.setdefault(label, [0.0, 0])
            entry[0] += time.perf_counter() - start
            entry[1] += 1

    setattr(owner, name, inner)


def make_config(task_name):
    """
    The evaluator's environment config for @task_name (read without importing omnigibson.eval, which needs the eval
    extras), without cameras: nothing renders here.
    """
    import yaml

    from omnigibson.eval.utils.eval_utils import generate_basic_environment_config

    tasks_path = os.path.join(gm.DATA_PATH, "2026-challenge-task-instances", "metadata", "available_tasks.yaml")
    with open(tasks_path) as f:
        task_cfg = yaml.safe_load(f)[task_name][0]
    cfg = generate_basic_environment_config(task_name=task_name, task_cfg=task_cfg)
    with open(os.path.join(os.path.dirname(og.__file__), "eval", "r1pro.yaml")) as f:
        robot_cfg = yaml.safe_load(f)
    robot_cfg.pop("eval", None)
    robot_cfg["obs_modalities"] = ["proprio"]
    robot_cfg["position"] = task_cfg["robot_start_position"]
    robot_cfg["orientation"] = task_cfg["robot_start_orientation"]
    cfg["robots"] = [robot_cfg]
    return cfg


def hold_action(robot):
    """
    An action that keeps @robot still: absolute joint position controllers get the current joint positions, the rest
    (velocity, delta and end-effector controllers, grippers) zero.
    """
    from omnigibson.controllers.controller_view import ControllerView

    q = robot.get_joint_positions()
    action = th.zeros(robot.action_dim, device=q.device)
    for name, idx in robot.controller_action_idx.items():
        group_key = robot.controllers[name][0]
        # Exactly JointController: its subclasses (IK, OSC) take end-effector commands
        if (
            ControllerView.get_controller_type_str(group_key) == "JointController"
            and not ControllerView.get_use_delta_commands(group_key)
            and ControllerView.get_motor_type(group_key) == "position"
        ):
            action[idx] = ControllerView.reverse_preprocess_command(
                group_key, q[ControllerView.get_dof_idx(group_key)]
            ).to(action)
    return action


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="turning_on_radio", help="BEHAVIOR challenge task name")
    parser.add_argument("--steps", type=int, default=100, help="env steps to time after loading")
    parser.add_argument("--json", help="write the results to this file")
    parser.add_argument("--profile", help="write a cProfile of environment creation to this file")
    parser.add_argument("--physics-backend", default="newton", help="gm.PHYSICS_BACKEND")
    parser.add_argument("--render-backend", default="none", help="gm.RENDER_BACKEND")
    parser.add_argument("--device", default="cuda", help="simulation device")
    args = parser.parse_args()

    gm.PHYSICS_BACKEND = args.physics_backend
    gm.RENDER_BACKEND = args.render_backend
    gm.ENABLE_OBJECT_STATES = True
    gm.ENABLE_TRANSITION_RULES = True
    cfg = make_config(args.task)
    cfg["env"]["device"] = args.device

    from omnigibson.envs.env_base import Environment

    timed(og, "launch", "og.launch")
    for name in ("_load_scene", "_load_objects", "_load_robots", "_load_task", "_load_external_sensors"):
        timed(Environment, name, f"env.{name}")
    load = Environment.load

    def load_timing_sim(self):
        # The simulator exists only once the environment has launched it
        timed(og.sim, "play", "sim.play")
        backend = type(og.sim.physics_backend)
        for name in ("_rebuild", "update_handles"):
            if hasattr(backend, name):
                timed(backend, name, f"backend.{name}")
        return load(self)

    Environment.load = load_timing_sim

    profiler = cProfile.Profile() if args.profile else None
    start = time.perf_counter()
    if profiler:
        profiler.enable()
    env = og.Environment(configs=cfg)
    if profiler:
        profiler.disable()
        profiler.dump_stats(args.profile)
    t_env = time.perf_counter() - start

    start = time.perf_counter()
    env.reset()
    t_reset = time.perf_counter() - start

    robot = env.scenes[0].robots[0]
    action = hold_action(robot)
    step_ms = []
    for _ in range(args.steps):
        start = time.perf_counter()
        env.step(action)
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - start))

    steady = sorted(step_ms[1:]) or [float("nan")]
    results = {
        "task": args.task,
        "scene": cfg["scene"]["scene_model"],
        "physics_backend": gm.PHYSICS_BACKEND,
        "render_backend": gm.RENDER_BACKEND,
        "objects": len(env.scene.objects),
        "seconds": {
            "import_omnigibson": T_IMPORT,
            "environment": t_env,
            "reset": t_reset,
            "total_to_first_step": T_IMPORT + t_env + t_reset,
        },
        "phases": {label: {"seconds": s, "calls": n} for label, (s, n) in sorted(PHASES.items())},
        "step_ms": {
            "first": step_ms[0] if step_ms else None,
            "mean": sum(steady) / len(steady),
            "median": steady[len(steady) // 2],
            "p95": steady[int(0.95 * (len(steady) - 1))],
        },
        "peak_rss_gb": psutil.Process(os.getpid()).memory_info().rss / 1e9,
        "cuda_peak_gb": th.cuda.max_memory_allocated() / 1e9 if th.cuda.is_available() else None,
    }

    print(f"\n{args.task} ({results['scene']}, {results['objects']} objects, {gm.PHYSICS_BACKEND})")
    for key, value in results["seconds"].items():
        print(f"  {key:<22s} {value:7.1f} s")
    for label, entry in results["phases"].items():
        print(f"    {label:<28s} {entry['seconds']:7.1f} s  ({entry['calls']} calls)")
    print(
        "  step: first {first:.0f} ms, mean {mean:.1f} ms, median {median:.1f} ms, p95 {p95:.1f} ms".format(
            **results["step_ms"]
        )
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)

    og.shutdown()


if __name__ == "__main__":
    main()
