# Generated from physics_suite/framework/runner.py by tools/sync_to_repo.py; edit the source.
# source sha256: db96b13dda0b2f53
"""Run ONE case (one variant, one backend, one checkout) in this process and write result.json.

    cd physics_suite
    OMNIGIBSON_HEADLESS=1 OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=none OMNIGIBSON_DEVICE=cuda \
      [PYTHONPATH=<checkout>/OmniGibson] python -m _lib.runner --case f1_static_container \
      --params-json '{"container": "stockpot", "fill": 0.3}' --out results/<...>
    (--param k=v, YAML-parsed per value, is kept for ad-hoc runs; orchestrators pass one JSON object so types survive)

Params: every key must be a default of the case or one of FRAMEWORK_PARAMS; anything else (a typo) is refused before
the simulator starts (verdict ERROR), so a run can never silently use a default under a misleading run id.

Outputs in --out: result.json, state.npz (final state, hashed for V1), final.png, particles.mp4, (run.log by caller)
"""

import argparse
import copy
import hashlib
import io
import json
import os
import resource
import subprocess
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--param", action="append", help="k=v (YAML-parsed), overrides case defaults")
    ap.add_argument("--params-json", default=None, help="JSON object of params (merged before --param)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--thresholds", default=str(SUITE / "thresholds.yaml"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = {**(json.loads(args.params_json) if args.params_json else {}), **_parse_params(args.param)}

    from _lib import variants
    from _lib.case import Context, load_all_cases

    applied = {}
    variants.apply_pre_launch(overrides, applied)
    if str(overrides.get("render", "")) in ("gl", "ovrtx") and not os.environ.get("DISPLAY"):
        # Newton's ViewerGL(headless=True) only hides the window; pyglet still needs an X display unless it is put
        # into EGL headless mode before pyglet.window is first imported.
        import pyglet

        pyglet.options["headless"] = True
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        applied["pyglet_headless"] = True

    import omnigibson as og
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

    cases = load_all_cases()
    spec = cases[args.case]
    params = {**spec.defaults, **overrides}
    params_requested = copy.deepcopy(params)
    from _lib import rgb as RGB

    RGB.request(params.get("render"))  # RGB frames only when the run asks for them
    ctx = Context(params=params, out=out)
    ctx.info["video"] = not args.no_video
    ctx.info["variants_applied"] = applied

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
        "label": args.label,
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
        verdict, rules, tver = judge(spec.id, result, load(args.thresholds))
    except Exception as e:  # noqa: BLE001
        verdict, rules, tver = "ERROR", [], None
        result["error"] = (result["error"] or "") + f"\njudge failed: {e}"
    result.update({"verdict": verdict, "rules": rules, "thresholds_version": tver})
    (out / "result.json").write_text(json.dumps(to_jsonable(result), indent=2, default=json_default))
    print("VERDICT", verdict, json.dumps({r["id"]: r.get("passed") for r in rules}))
    og.shutdown()


if __name__ == "__main__":
    main()
