"""Helpers for the physics tests: plans -> configurations, one run of a case in a subprocess (GPU lock + resource
limits, as physics_suite/run_suite.py), and the check of the judged verdict. See README.md.

A configuration is one (case, backend, params) of plans/<case>.yaml. Its runs are numbered like run_suite's (the
`run_id`s of _lib.suite_policy.expand), so the output directories have run_suite's layout.

Two ways to run the configurations, with the same runs, params, repeat policy and verdicts:
  run_config(...)   one configuration at a time, one process per run (the default)
  prefetch(...)     every selected configuration up front through _lib.scheduler (pytest --physics-jobs N /
                    --physics-batch K): up to N simulator processes at once, up to K configurations of one case per
                    process; the tests then read their records (run_config returns them)
"""

import fcntl
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from _lib import scheduler as SCH
from _lib import suite_policy as SP

PHYSICS_DIR = Path(__file__).resolve().parent
OG_DIR = PHYSICS_DIR.parents[1]  # the OmniGibson checkout the runs use (first on the runner's PYTHONPATH)
PLANS_DIR = PHYSICS_DIR / "plans"
# Shared with physics_suite (physics_suite/tools/sync_to_repo.py links this file to physics_suite/.gpu.lock)
DEFAULT_GPU_LOCK = Path.home() / ".cache/omnigibson/physics_gpu.lock"
BACKEND_VARS = ("OMNIGIBSON_PHYSICS_BACKEND", "OMNIGIBSON_RENDER_BACKEND", "OMNIGIBSON_DEVICE")
VIDEO_RENDERERS = ("kit", "gl", "ovrtx")
NEWTON_BACKEND_SRC = OG_DIR / "omnigibson/physics_backends/newton_backend.py"
CLOTH_SKIP_REASON = (
    "cloth on Newton needs the Newton VBD cloth backend (NewtonBackend._CLOTH_DEFAULT_TRI_KE, on main since #2400), "
    f"which is not in {NEWTON_BACKEND_SRC}; update this checkout"
)
REPORT = []  # one line per configuration that ran; conftest prints them at the end of the session
# Past wall time / GPU memory per configuration (physics_suite/tools/perf_hints.py): only orders and admits the runs
# of --physics-jobs (longest first, GPU memory kept under _lib.scheduler.GPU_LIMIT); never affects a result
HINTS_PATH = PHYSICS_DIR / "perf_hints.json"
PREFETCHED = {}  # config_key -> run records, filled by prefetch() (--physics-jobs / --physics-batch)


def cloth_backend_available():
    """The C / X cloth cases need the Newton VBD cloth (#2400); its NewtonBackend has the _CLOTH_* class attributes that
    cases/_cloth.py reads and overrides."""
    return NEWTON_BACKEND_SRC.exists() and "_CLOTH_DEFAULT_TRI_KE" in NEWTON_BACKEND_SRC.read_text()


def current_backend():
    """The physics backend under test: OMNIGIBSON_PHYSICS_BACKEND, as tests/conftest.py, else OmniGibson's default."""
    if os.environ.get("OMNIGIBSON_PHYSICS_BACKEND"):
        return os.environ["OMNIGIBSON_PHYSICS_BACKEND"]
    try:
        from omnigibson.macros import gm

        return gm.PHYSICS_BACKEND
    except Exception:
        return "physx"


def gpu_lock_path():
    return Path(os.environ.get("OMNIGIBSON_PHYSICS_GPU_LOCK") or DEFAULT_GPU_LOCK)


# ---------------------------------------------------------------------------------------------------------------------
# Plans -> configurations
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class PhysicsConfig:
    case: str
    backend: str
    checkout: str
    params: dict
    grid: dict  # the grid values of this configuration (they name it)
    expect: str  # pass (normal gating config) | fail (negative control) | info (not a gate)
    why: str
    fail_rules: list  # negative control: the rules it must fail (plan `fail_rules`)
    run_ids: list  # run_suite run ids of its repeats, in order (len = _n_repeats)
    always_repeat: bool
    plan: dict = field(repr=False)
    id: str = ""

    @property
    def video(self):
        return str(self.params.get("render", "")) in VIDEO_RENDERERS


def _fmt(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (list, tuple)):
        return "+".join(_fmt(x) for x in v)
    return str(v).replace(" ", "")


def _assign_ids(configs):
    """`<backend>-<grid key>=<value>-...` (or `<backend>-default`); configurations that would share an id get the
    params that tell them apart appended."""
    for c in configs:
        c.id = "-".join([c.backend] + ([f"{k}={_fmt(v)}" for k, v in c.grid.items()] or ["default"]))
    by_id = defaultdict(list)
    for c in configs:
        by_id[c.id].append(c)
    for cid, cs in by_id.items():
        if len(cs) < 2:
            continue
        keys = list(dict.fromkeys(k for c in cs for k in c.params if k not in c.grid))
        varying = [k for k in keys if len({json.dumps(c.params.get(k), sort_keys=True) for c in cs}) > 1]
        for c in cs:
            extra = [f"{k}={_fmt(c.params[k])}" for k in varying if k in c.params]
            c.id = "-".join([cid.removesuffix("-default")] + extra) if extra else cid
    seen = defaultdict(int)
    for c in configs:  # identical configurations listed twice (should not happen in a final plan)
        seen[c.id] += 1
        if seen[c.id] > 1:
            c.id = f"{c.id}-{seen[c.id]}"


def load_configs(case_id):
    """Every configuration of plans/<case_id>.yaml, all backends, in plan order."""
    plan = yaml.safe_load((PLANS_DIR / f"{case_id}.yaml").read_text())
    runs = defaultdict(list)
    for r in SP.expand(plan):  # run ids and repeat counts exactly as run_suite
        runs[(r["case"], r["checkout"], r["backend"], json.dumps(r["params"], sort_keys=True))].append(r)
    configs, seen = [], set()
    for entry in plan["runs"]:
        grid = entry.get("grid") or {}
        keys = list(grid)
        for combo in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
            params = {**(entry.get("params") or {}), **dict(zip(keys, combo))}
            for co in entry.get("checkouts", ["main"]):
                for be in entry.get("backends", ["newton"]):
                    key = (entry["case"], co, be, json.dumps(params, sort_keys=True))
                    if key in seen:
                        continue
                    seen.add(key)
                    reps = sorted(runs[key], key=lambda r: r["rep"])
                    assert reps, f"{case_id}: configuration {key} not produced by suite_policy.expand"
                    configs.append(
                        PhysicsConfig(
                            case=entry["case"],
                            backend=be,
                            checkout=co,
                            params=params,
                            grid=dict(zip(keys, combo)),
                            expect=reps[0]["expect"],  # validated by suite_policy.expand (entry_expect)
                            why=reps[0]["why"],
                            fail_rules=reps[0]["fail_rules"],
                            run_ids=[r["run_id"] for r in reps],
                            always_repeat=reps[0]["always_repeat"],
                            plan=plan,
                        )
                    )
    _assign_ids(configs)
    return configs


# ---------------------------------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------------------------------

_LIMITS_OK = None


def limits_available():
    """systemd-run --user --scope works here (set OMNIGIBSON_PHYSICS_LIMITS=0 to run without the caps)."""
    global _LIMITS_OK
    if os.environ.get("OMNIGIBSON_PHYSICS_LIMITS") == "0":
        return False
    if _LIMITS_OK is None:
        _LIMITS_OK = bool(shutil.which("systemd-run")) and (
            subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "true"], capture_output=True).returncode == 0
        )
    return _LIMITS_OK


def run_env(backend):
    """run_suite's env for @backend; for the backend under test, the OMNIGIBSON_* variables set by the caller win."""
    env = {**os.environ, **SP.BACKEND_ENV[backend]}
    if backend == current_backend():
        env.update({k: os.environ[k] for k in BACKEND_VARS if os.environ.get(k)})
    env["OMNIGIBSON_HEADLESS"] = "1"
    datasets = OG_DIR.parent / "datasets"
    if not os.environ.get("OMNIGIBSON_DATA_PATH") and datasets.is_dir():
        env["OMNIGIBSON_DATA_PATH"] = str(datasets)
    # OmniGibson and the suite first (the checkout under test wins), then whatever the caller had
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(OG_DIR), str(PHYSICS_DIR), os.environ.get("PYTHONPATH")) if p)
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) * 9 // 10)))  # as physics_suite/run_suite.sh
    return env


def _notify(msg):
    print(f"[physics] {msg}", file=sys.__stderr__, flush=True)  # visible even while pytest captures output


def run_case(case_id, params, backend, out_dir, timeout_s=3600, label=None, memory_mb=None):
    """Run one case once, in a subprocess (`python -m _lib.runner`), holding the GPU lock, under the resource caps
    (with run_suite's memory floor: wait for memory instead of starting a run the cap would OOM-kill). On timeout
    the whole process group is killed before the lock is released. Returns {verdict, result (result.json or None),
    rc, dir, wall_s, lock_wait_s, memory_max_mb}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").unlink(missing_ok=True)  # never read a stale result
    cmd = [sys.executable, "-m", "_lib.runner", "--case", case_id, "--out", str(out_dir)]
    cmd += ["--label", label or f"pytest/{backend}", "--params-json", json.dumps(params)]  # types survive (JSON)
    lock_path = gpu_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    t_wait = time.time()
    # One simulation at a time on the GPU: the same lock as run_suite.py / run_one.sh (see DEFAULT_GPU_LOCK)
    with open(lock_path, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _notify(f"{case_id} [{backend}]: waiting for the GPU lock {lock_path} (another physics run holds it)")
            fcntl.flock(lock, fcntl.LOCK_EX)
        waited = time.time() - t_wait
        # Caps measured after taking the lock, as run_suite.main
        env = run_env(backend)
        t0 = time.time()
        rc, limited, max_mb = None, [], None
        if limits_available():
            floor = SP.memory_floor_mb(
                {"backend": backend, "params": params, "memory_mb": memory_mb},
                render_backend=env.get("OMNIGIBSON_RENDER_BACKEND"),
            )
            try:
                limited, max_mb = SP.resource_limits(min_mb=floor, notify=lambda m: _notify(f"{case_id}: {m}"))
                env["PHYSICS_SUITE_MEMORY_MAX_MB"] = str(max_mb)
            except SP.InsufficientMemory as e:
                rc = "insufficient_memory"
                (out_dir / "run.log").write_text(f"INSUFFICIENT_MEMORY: {e}\n")
        if rc is None:
            with open(out_dir / "run.log", "w") as log:
                rc = SP.run_limited(limited + cmd, env, PHYSICS_DIR, log, timeout_s)
        wall = time.time() - t0
    res = json.loads((out_dir / "result.json").read_text()) if (out_dir / "result.json").exists() else None
    if res:
        verdict = res["verdict"]
    else:
        verdict = "INSUFFICIENT_MEMORY" if rc == "insufficient_memory" else f"NO_RESULT(rc={rc})"
    return {
        "verdict": verdict,
        "result": res,
        "rc": rc,
        "dir": out_dir,
        "wall_s": wall,
        "lock_wait_s": waited,
        "memory_max_mb": max_mb,
    }


def _batch_dir(out_root, config, overrides=None):
    """<out>/<plan name>/: a run_suite batch layout (plan.yaml, meta.yaml, summary.json, <run_id>/...). With
    --physics-param overrides: <plan name>_override_<hash>/, so overridden runs never overwrite normal ones."""
    name = config.plan["name"]
    if overrides:
        name += "_override_" + hashlib.sha1(json.dumps(overrides, sort_keys=True).encode()).hexdigest()[:8]
    batch = Path(out_root) / name
    batch.mkdir(parents=True, exist_ok=True)
    if overrides:
        (batch / "overrides.json").write_text(json.dumps(overrides, indent=2))
    if not (batch / "plan.yaml").exists():
        (batch / "plan.yaml").write_text((PLANS_DIR / f"{config.case}.yaml").read_text())
        meta = {k: config.plan[k] for k in ("title", "question", "setup", "variables") if k in config.plan}
        (batch / "meta.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True, sort_keys=False))
    return batch


def _append_summary(batch, config, rep, run_id, params, rec):
    path = batch / "summary.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    rows = [r for r in rows if r.get("run_id") != run_id]
    res = rec["result"] or {}
    rows.append(
        {
            "case": config.case,
            "checkout": config.checkout,
            "backend": config.backend,
            "params": params,
            "rep": rep,
            "run_id": run_id,
            "always_repeat": config.always_repeat,
            "expect": config.expect,
            "fail_rules": config.fail_rules,
            "verdict": rec["verdict"],
            "memory_max_mb": rec["memory_max_mb"],
            "dir": run_id,
            "metrics": res.get("metrics"),
            "state_hash": res.get("state_hash"),
        }
    )
    path.write_text(json.dumps(rows, indent=2, default=str))


def config_key(config):
    return (config.case, config.backend, json.dumps(config.params, sort_keys=True))


def prefetch(configs, out_root, overrides=None, jobs=1, batch=1, log=None):
    """Run every run of @configs now through _lib.scheduler (up to @jobs processes at once, up to @batch configurations
    of one case per process), with the same runs, params and repeat policy as run_config, into the same directories.
    run_config then returns these records instead of running. Returns the scheduler's timing report."""
    overrides = overrides or {}
    plans = {}
    for c in configs:
        batch_dir = _batch_dir(out_root, c, overrides)
        mine = set(c.run_ids)
        runs = [r for r in SP.expand(c.plan) if r["run_id"] in mine]
        if batch_dir not in plans:
            plans[batch_dir] = SCH.PlanRuns(batch_dir.name, [], batch_dir, overrides, c.plan.get("timeout_s", 3600))
        plans[batch_dir].runs += runs
    for pl in plans.values():  # plan order, as run_config would visit them
        pl.order = {r["run_id"]: i for i, r in enumerate(pl.runs)}
    launcher = SCH.Launcher(
        cwd=PHYSICS_DIR,
        env_for=lambda r: run_env(r["backend"]),
        lock_path=gpu_lock_path(),
        limits=limits_available(),
        label_for=lambda r: f"pytest/{r['backend']}",
    )
    report = SCH.execute(
        list(plans.values()), launcher, jobs=jobs, batch=batch, hints=SCH.load_hints(HINTS_PATH), log=log or _notify
    )
    for c in configs:
        pl = plans[_batch_dir(out_root, c, overrides)]
        by_id = {x["run_id"]: x for x in pl.records}
        records = [
            {
                "verdict": x["verdict"],
                "result": x["result"],
                "rc": x["rc"],
                "dir": pl.out_root / x["run_id"],
                "wall_s": x["wall_s"] or 0.0,
                "lock_wait_s": 0.0,
                "memory_max_mb": x["memory_max_mb"],
            }
            for rid in c.run_ids
            if (x := by_id.get(rid))
        ]
        group = f"{c.case}|{c.checkout}|{c.backend}|{json.dumps(c.params, sort_keys=True)}"
        if records and group in pl.skipped:
            records[0]["repeats_skipped"] = pl.skipped[group]
        PREFETCHED[config_key(c)] = records
    (Path(out_root) / "_timing.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def run_config(config, out_root, overrides=None):
    """All runs of one configuration with run_suite's repeat policy: up to _n_repeats runs; a repeat runs only when
    suite_policy.more_repeats says so (first run not decisive; stop at bitwise-identical repeats) or the plan says
    repeat_policy: always. After prefetch(): the records it produced for this configuration."""
    if config_key(config) in PREFETCHED:
        return PREFETCHED[config_key(config)]
    batch = _batch_dir(out_root, config, overrides)
    params = {**config.params, **(overrides or {})}
    timeout_s = config.plan.get("timeout_s", 3600)
    records = []
    for rep, run_id in enumerate(config.run_ids):
        if rep and not config.always_repeat:
            more, why = SP.more_repeats([r["result"] for r in records])
            if not more:
                records[0]["repeats_skipped"] = why
                break
        rec = run_case(config.case, params, config.backend, batch / run_id, timeout_s)
        records.append(rec)
        _append_summary(batch, config, rep, run_id, params, rec)
    return records


# ---------------------------------------------------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------------------------------------------------


def _rule_line(r):
    if r.get("missing"):
        return f"{r['id']} ({r['level']}) {r['metric']}: MISSING {r.get('problem', '')}".rstrip()
    if r.get("not_measured"):
        pol = r.get("if_not_measured", "fail")
        return f"{r['id']} ({r['level']}) {r['metric']}: NOT MEASURED ({r['observed']}), if_not_measured: {pol}"
    xf = f"  [known gap: {r['xfail']}]" if r.get("xfail") else ""
    xp = "  XPASS: known-gap rule passed" if r.get("passed") and r.get("xfail") else ""
    return f"{r['id']} ({r['level']}) {r['metric']} = {r.get('observed')!r}, needs {r['op']} {r['value']!r}{xf}{xp}"


def _tail(path, n=25):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


def describe(records):
    """Per run: verdict, failed rules (observed vs threshold), failed validity checks, error, where the files are."""
    lines = []
    for i, rec in enumerate(records):
        res = rec["result"] or {}
        lines.append(f"run r{i}: {rec['verdict']}  ({rec['wall_s']:.0f} s)  {rec['dir']}")
        lines += [
            f"    {_rule_line(r)}"
            for r in res.get("rules", [])
            if r.get("passed") is False or (r.get("passed") and r.get("xfail")) or r.get("not_measured")
        ]
        lines += [
            f"    invalid scene: {k} {v.get('detail')}"
            for k, v in (res.get("validity") or {}).items()
            if not v.get("ok")
        ]
        if res.get("error"):
            lines.append("    error: " + res["error"].strip().splitlines()[-1])
        if not rec["result"]:
            lines.append(
                f"    no result.json; last lines of {rec['dir'] / 'run.log'}:\n{_tail(rec['dir'] / 'run.log')}"
            )
    return "\n".join(lines)


def _xfail_reason(records):
    gaps = {}
    for rec in records:
        for r in (rec["result"] or {}).get("rules", []):
            if r.get("passed") is False and r.get("xfail"):
                gaps[r["id"]] = r["xfail"]
    return "known backend gap (thresholds.yaml xfail): " + "; ".join(f"{k}: {v}" for k, v in gaps.items())


def check_outcome(config, records):
    """Assert on the configuration's outcome over its repeats (suite_policy.group_outcome, shared with run_suite):
    expect pass: PASS passes; XFAIL -> xfail (known gap); anything else fails: FAIL, XPASS (strict), INVALID, ERROR,
                 NOT_MEASURED, UNJUDGED (no requirement was checked), FLAKY (repeats disagree), no result.
    expect fail (negative control): CAUGHT (every run failed one of its fail_rules) passes; NOT_INFORMATIVE (the
                 target rules fail only where they are known gaps on this backend) -> xfail; otherwise fails.
    expect info: reported only, never fails."""
    results = [r["result"] if r["result"] else r["verdict"] for r in records]
    g = SP.group_outcome(config.expect, config.fail_rules, results)
    REPORT.append(
        {
            "test": f"{config.case}[{config.id}]",
            "expect": config.expect,
            "verdicts": g["runs"] + ([f"-> {g['verdict']}"] if g["verdict"] not in g["runs"] else []),
            "dir": str(Path(records[0]["dir"]).parents[2]) if records else "",
        }
    )
    detail = describe(records)
    if g["outcome"] in ("INFO", "PASS", "CAUGHT"):
        return
    if config.expect == "fail":
        if g["outcome"] == "NOT_INFORMATIVE":
            pytest.xfail(
                f"negative control not informative on {config.backend} ({config.why}): its target rules "
                f"{config.fail_rules} fail here only where they are known gaps (xfail)"
            )
        pytest.fail(
            f"negative control not caught ({config.why}): {g['verdict']}, runs {g.get('control_runs')}; it must fail "
            f"one of {config.fail_rules} in every run\n{detail}",
            pytrace=False,
        )
    if g["outcome"] == "XFAIL":
        pytest.xfail(_xfail_reason(records))
    msg = {
        "XPASS": "XPASS(strict): a known-gap rule passed; drop its xfail in thresholds.yaml",
        "UNJUDGED": "UNJUDGED: no G rule applied, so no requirement was checked (mark the config expect: info if "
        "that is intended)",
        "NOT_MEASURED": "NOT_MEASURED: the requirement could not be measured",
        "FLAKY": f"FLAKY: the repeats disagree ({', '.join(g['runs'])})",
    }.get(g["verdict"], f"verdict {g['verdict']}")
    pytest.fail(f"{msg}\n{detail}", pytrace=False)
