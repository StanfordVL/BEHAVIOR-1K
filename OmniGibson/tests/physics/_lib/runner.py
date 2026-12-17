# Generated from physics_suite/framework/runner.py by tools/sync_to_repo.py; edit the source.
# source sha256: d3adc1a45b8352ec
"""Run ONE case (one variant, one backend, one checkout) in this process and write result.json.

    cd physics_suite
    OMNIGIBSON_HEADLESS=1 OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=none OMNIGIBSON_DEVICE=cuda \
      [PYTHONPATH=<checkout>/OmniGibson] python -m _lib.runner --case f1_static_container \
      --params-json '{"container": "stockpot", "fill": 0.3}' --out results/<...>
    (--param k=v, YAML-parsed per value, is kept for ad-hoc runs; orchestrators pass one JSON object so types survive)

Params: every key must be a default of the case or one of FRAMEWORK_PARAMS; anything else (a typo) is refused before
the simulator starts (verdict ERROR), so a run can never silently use a default under a misleading run id.

Outputs in --out: result.json, state.npz (final state, hashed for V1), final.png, particles.mp4, (run.log by caller)

Batch mode (--batch-json, used by run_suite.py): several configurations of one case in ONE process, so Python,
OmniGibson and Kit start once instead of once per configuration (~10 s Newton, ~15 s PhysX each). Between two
configurations the simulator and its stage are dropped (_sim_teardown) and the in-process state a case can change is
put back (_ProcessState: gm macros, NewtonBackend class attributes, RNG states). Each configuration still gets its own
<out>/run.log and result.json in the usual format; result.json info.batch = {index, size} marks a batched run.
"""

import argparse
import copy
import hashlib
import io
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml

SUITE = Path(__file__).resolve().parents[1]
# Params the framework itself reads (runner / variants), accepted for every case
FRAMEWORK_PARAMS = {
    "render",
    "voxel",
    "physics_freq",
    "kit_fluid_patch",
    "kit_fluid_mode",
    "kit_fluid_extrapolate",
    "kit_fluid_kernel",
    "kit_fluid_surface_voxel",
}


def _parse_params(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def _resources():
    """Memory cap the orchestrator applied (PHYSICS_SUITE_MEMORY_MAX_MB) and this process's peak memory."""
    out = {
        "memory_max_mb": int(os.environ["PHYSICS_SUITE_MEMORY_MAX_MB"])
        if os.environ.get("PHYSICS_SUITE_MEMORY_MAX_MB", "").isdigit()
        else None,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }  # includes mapped GPU memory
    try:  # the scope's own peak (includes every process in it), cgroup v2
        cg = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
        peak = Path("/sys/fs/cgroup") / cg.lstrip("/") / "memory.peak"
        if peak.exists():
            out["cgroup_peak_mb"] = int(peak.read_text()) // (1024 * 1024)
    except Exception:  # noqa: BLE001
        pass
    return out


def _git(path):
    try:
        r = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _suite_code_hash(case_id):
    """sha256 (12 hex) of this case's file, its cases/_*.py helpers, framework/*.py and thresholds.yaml, so a result
    can be matched to the test code that produced it (stale results after a case fix are detectable)."""
    import hashlib

    suite = Path(__file__).resolve().parent.parent
    files = sorted((suite / "_lib").glob("*.py")) + sorted((suite / "cases").glob("_*.py"))
    files += [suite / "cases" / f"{case_id}.py", suite / "thresholds.yaml"]
    h = hashlib.sha256()
    for f in files:
        if f.exists():
            h.update(f.name.encode() + f.read_bytes())
    case_h = hashlib.sha256((suite / "cases" / f"{case_id}.py").read_bytes()).hexdigest()[:12]
    return {"all": h.hexdigest()[:12], "case_file": case_h}


def _sim_teardown():
    """Drop the current simulator and everything in its stage, keeping the Kit app, so the next case's
    og.Environment launches a fresh simulator with ITS OWN physics / rendering / step dt. This is og.clear() without
    its relaunch: og.clear() relaunches with the previous run's dt values, which fail the next Environment's dt check
    when two cases use different step rates (cases/_rigid_extra.make_env_fine)."""
    import omnigibson as og

    if og.sim is None:
        return
    backend = og.sim.physics_backend
    backend.before_clear()
    og.sim._partial_clear()
    backend.after_clear()
    og.sim = None
    backend.finalize()


def _macro_leaves(tree, prefix=()):
    """{key path: copy of value} for every non-dict value in a MacroDict tree (the "_read" bookkeeping sets excluded)."""
    out = {}
    for k, v in dict.items(tree):
        if k == "_read":
            continue
        if isinstance(v, dict):
            out.update(_macro_leaves(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = copy.copy(v)
    return out


class _ProcessState:
    """In-process state that a case may change and that a fresh process would have at its default: every macro (gm and
    the module macros `m` of create_module_macros, which all live in the one `omnigibson.macros.macros` tree: s1, s2,
    d3 set object-state thresholds), NewtonBackend class attributes (g1_repose, cases/_cloth.py, the voxel variant set
    them) and the RNG states. Captured once before the first case of a batch and restored before every later one.
    A macro module first imported after the capture keeps its values: it was not loaded when the capture ran."""

    def __init__(self):
        import random

        import numpy as np
        import torch as th
        from omnigibson.macros import macros

        self.macros = _macro_leaves(macros)
        # Only when the Newton backend module is already loaded (a PhysX process never imports it)
        mod = sys.modules.get("omnigibson.physics_backends.newton_backend")
        self.backend_cls = getattr(mod, "NewtonBackend", None)
        self.backend_attrs = (
            {
                k: v
                for k, v in vars(self.backend_cls).items()
                if isinstance(v, (bool, int, float, str, tuple, type(None)))
            }
            if self.backend_cls
            else {}
        )
        self.rng = (random.getstate(), np.random.get_state(), th.get_rng_state())

    def restore(self):
        import random

        import numpy as np
        import torch as th
        from omnigibson.macros import macros

        changed = []
        for path, v in self.macros.items():
            node = macros
            for k in path[:-1]:
                node = dict.get(node, k)
            if dict.get(node, path[-1]) != v:
                dict.__setitem__(node, path[-1], copy.copy(v))  # bypasses the read lock, like a fresh process
                changed.append(".".join(path))
        if self.backend_cls is not None:
            for k in list(vars(self.backend_cls)):
                if k not in self.backend_attrs and isinstance(vars(self.backend_cls)[k], (bool, int, float, str)):
                    delattr(self.backend_cls, k)  # added by the previous case
                    changed.append(f"NewtonBackend.{k}")
            for k, v in self.backend_attrs.items():
                if vars(self.backend_cls).get(k) != v:
                    setattr(self.backend_cls, k, v)
                    changed.append(f"NewtonBackend.{k}")
        random.setstate(self.rng[0])
        np.random.set_state(self.rng[1])
        th.set_rng_state(self.rng[2])
        if th.cuda.is_initialized():
            th.cuda.manual_seed_all(_TORCH_DEFAULT_SEED)  # a fresh process's CUDA generators start from this seed
        return changed


_TORCH_DEFAULT_SEED = 67280421310721  # c10::default_rng_seed_val (torch.initial_seed() of an unseeded process)


def _redirect_output(log_path):
    """Send this process's stdout / stderr (Python and native: Kit and Newton write to the fds) to @log_path."""
    sys.stdout.flush()
    sys.stderr.flush()
    fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)


def _run_config(case_id, overrides, out, label, no_video, thresholds, applied, batch=None):
    """Run one configuration in this process and write out/result.json. Returns the verdict."""
    import omnigibson as og
    from omnigibson.macros import gm

    from _lib import rgb as RGB
    from _lib import variants
    from _lib.case import Context, load_all_cases

    out.mkdir(parents=True, exist_ok=True)
    cases = load_all_cases()
    spec = cases[case_id]
    params = {**spec.defaults, **overrides}
    params_requested = copy.deepcopy(params)

    RGB.request(params.get("render"))  # RGB frames only when the run asks for them
    ctx = Context(params=params, out=out)
    ctx.info["video"] = not no_video
    ctx.info["variants_applied"] = applied
    if batch is not None:
        # Several configurations shared this process (run_suite --batch): wall_s of a later one excludes the Kit
        # start-up, and resources.peak_rss_mb is the process peak so far.
        ctx.info["batch"] = batch

    error = None
    unknown = sorted(set(overrides) - set(spec.defaults) - set(spec.accepts) - FRAMEWORK_PARAMS)
    t0 = time.time()
    if unknown:
        error = (
            f"unknown params {unknown} for case {spec.id} (not in its defaults or the framework params "
            f"{sorted(FRAMEWORK_PARAMS)}); refusing to run"
        )
        print(error)
    else:
        try:
            spec.fn(ctx)
        except Exception:  # noqa: BLE001
            error = traceback.format_exc()
            print(error)
    wall = time.time() - t0

    og_dir = Path(og.__file__).resolve().parents[1]
    try:
        import newton

        newton_v = newton.__version__
    except Exception:  # noqa: BLE001
        newton_v = None

    state_hash = None
    if ctx.state_arrays:
        import numpy as np

        buf = io.BytesIO()
        np.savez(buf, **{k: np.asarray(v) for k, v in sorted(ctx.state_arrays.items())})
        (out / "state.npz").write_bytes(buf.getvalue())
        h = hashlib.sha256()
        for k, v in sorted(ctx.state_arrays.items()):
            h.update(k.encode())
            h.update(np.ascontiguousarray(np.asarray(v)).tobytes())
        state_hash = h.hexdigest()[:16]

    if applied.get("kit_fluid_patch"):
        from _lib import kit_fluid_patch

        ctx.info["kit_fluid_patch"] = kit_fluid_patch.stats()
    result = {
        "case": spec.id,
        "family": spec.family,
        "layer": spec.layer,
        "priority": spec.priority,
        "requirement": spec.requirement,
        "label": label,
        "backend": gm.PHYSICS_BACKEND,
        "render_backend": gm.RENDER_BACKEND,
        "omnigibson_path": str(og_dir),
        "commit": _git(og_dir),
        "suite_code": _suite_code_hash(spec.id),
        "newton": newton_v,
        "voxel_m": variants.current_voxel(),
        "params": params,  # effective (a case may resolve a param at runtime, e.g. kit_cloth_sync)
        "params_requested": params_requested,
        "params_rewritten": sorted(k for k in params if params.get(k) != params_requested.get(k)),
        "scoring_started": ctx.scoring_started,
        "validity": ctx.validity,
        "apparatus": ctx.apparatus_checks,
        "invariants": ctx.invariants,
        "metrics": ctx.metrics,
        "predicates": ctx.predicates,
        "perf": {**ctx.perf, "wall_s": wall},
        "resources": _resources(),
        "info": ctx.info,
        "state_hash": state_hash,
        "error": error,
    }
    from _lib.case import json_default, to_jsonable
    from _lib.judge import judge, load

    try:
        verdict, rules, tver = judge(spec.id, result, load(thresholds))
    except Exception as e:  # noqa: BLE001
        verdict, rules, tver = "ERROR", [], None
        result["error"] = (result["error"] or "") + f"\njudge failed: {e}"
    result.update({"verdict": verdict, "rules": rules, "thresholds_version": tver})
    (out / "result.json").write_text(json.dumps(to_jsonable(result), indent=2, default=json_default))
    print("VERDICT", verdict, json.dumps({r["id"]: r.get("passed") for r in rules}), flush=True)
    return verdict


def _launch_setup(overrides):
    """Per-process settings, before and right after importing OmniGibson (identical for every configuration of a
    batch: run_suite only batches configurations with the same launch_key()). Returns the variants applied."""
    from _lib import variants

    applied = {}
    variants.apply_pre_launch(overrides, applied)
    if str(overrides.get("render", "")) in ("gl", "ovrtx") and not os.environ.get("DISPLAY"):
        # Newton's ViewerGL(headless=True) only hides the window; pyglet still needs an X display unless it is put
        # into EGL headless mode before pyglet.window is first imported.
        import pyglet

        pyglet.options["headless"] = True
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        applied["pyglet_headless"] = True

    import omnigibson  # noqa: F401
    from omnigibson.macros import gm

    if os.environ.get("OMNIGIBSON_PHYSICS_BACKEND"):
        gm.PHYSICS_BACKEND = os.environ["OMNIGIBSON_PHYSICS_BACKEND"]
    if os.environ.get("OMNIGIBSON_RENDER_BACKEND"):
        gm.RENDER_BACKEND = os.environ["OMNIGIBSON_RENDER_BACKEND"]
    if "render" in overrides:  # rendered RGB video (_lib.rgb), only when the run asks for it
        gm.RENDER_BACKEND = str(overrides["render"])

    gm.ENABLE_OBJECT_STATES = True
    gm.USE_GPU_DYNAMICS = True
    gm.ENABLE_TRANSITION_RULES = False
    variants.apply_post_import(overrides, applied)
    return applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--param", action="append", help="k=v (YAML-parsed), overrides case defaults")
    ap.add_argument("--params-json", default=None, help="JSON object of params (merged before --param)")
    ap.add_argument("--out", help="output directory (one configuration)")
    ap.add_argument(
        "--batch-json",
        default=None,
        help="file with a JSON list of {out, params, label}: run these configurations of --case one after "
        "the other in this process (same launch_key; run_suite --batch). Each gets its own "
        "<out>/run.log and result.json, as a single run would.",
    )
    ap.add_argument("--label", default="")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--thresholds", default=str(SUITE / "thresholds.yaml"))
    args = ap.parse_args()

    if args.batch_json:
        if args.param or args.params_json or args.out:
            ap.error("--batch-json carries the params and outputs of every configuration")
        batch = json.loads(Path(args.batch_json).read_text())
    else:
        if not args.out:
            ap.error("--out is required")
        overrides = {**(json.loads(args.params_json) if args.params_json else {}), **_parse_params(args.param)}
        batch = [{"out": args.out, "params": overrides, "label": args.label}]

    from _lib import variants

    state = None
    batch_fd = os.dup(1) if args.batch_json else None  # the batch log: gets the shutdown output
    for i, item in enumerate(batch):
        out, overrides = Path(item["out"]), item["params"]
        out.mkdir(parents=True, exist_ok=True)
        if args.batch_json:
            _redirect_output(out / "run.log")
        if i == 0:
            applied = _launch_setup(overrides)
        else:
            _sim_teardown()
            changed = state.restore()
            if changed:
                print(f"restored after the previous configuration: {changed}", flush=True)
            applied = {}
            variants.apply_pre_launch(overrides, applied)
            variants.apply_post_import(overrides, applied)
        if state is None and len(batch) > 1:
            state = _ProcessState()
        info = {"index": i, "size": len(batch)} if len(batch) > 1 else None
        _run_config(
            args.case, overrides, out, item.get("label", args.label), args.no_video, args.thresholds, applied, info
        )
    if batch_fd is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(batch_fd, 1)
        os.dup2(batch_fd, 2)
    import omnigibson as og

    og.shutdown()


if __name__ == "__main__":
    main()
