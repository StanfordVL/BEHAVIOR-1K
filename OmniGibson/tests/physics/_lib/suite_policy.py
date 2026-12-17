# Generated from physics_suite/framework/suite_policy.py by tools/sync_to_repo.py; edit the source.
# source sha256: 2a623bb36e9196ea
"""Suite policy shared by run_suite.py and the pytest layer (tests/physics, copied there as _lib/suite_policy.py).

    expand(plan)            plan -> runs (run ids, repeat counts, expectation of each configuration)
    decisive(res)           does one run settle its configuration (else the repeats run)
    resource_limits()       per-run caps (RAM, cores, nice), with a memory floor: wait instead of starting too small
    run_limited(...)        start one run in its own process group; on timeout kill the whole group
    cpu_slices / memory_budget_mb / limit_prefix   caps of simultaneous runs (run_suite --jobs)
    launch_key(run)         which runs may share one process (run_suite --batch); None = always alone
    control_outcome(...)    did a negative control fail the rule(s) it targets
    group_outcome(...)      verdict of a configuration over its repeats, and whether it met its expectation

Plan entry keys read here (besides case / checkouts / backends / grid / params / repeat / repeat_policy):
    expect: pass | fail | info     default pass. pass: a gate (PASS needed; UNJUDGED / NOT_MEASURED / FLAKY fail).
                                   fail: a negative control (the deliberate break must be caught). info: reported only.
    fail_rules: [rule ids]         expect: fail only, required: the control is CAUGHT in a run only if at least one of
                                   these rules fails there (not xfailed); in EVERY run for the configuration.
    why: "..."                     what the configuration is (shown for controls / info configs).
    memory_mb: <int>               memory floor for the run (default MEMORY_FLOOR_MB by render backend).
"""

import hashlib
import itertools
import json
import os
import signal
import subprocess
import time
from collections import defaultdict

BACKEND_ENV = {
    "newton": {
        "OMNIGIBSON_PHYSICS_BACKEND": "newton",
        "OMNIGIBSON_RENDER_BACKEND": "none",
        "OMNIGIBSON_DEVICE": "cuda",
    },
    # Kit is PhysX's renderer and app; RGB frames are only captured when a config asks for them (render=kit)
    "physx": {"OMNIGIBSON_PHYSICS_BACKEND": "physx", "OMNIGIBSON_RENDER_BACKEND": "kit"},
}
EXPECTS = ("pass", "fail", "info")
REPEAT_MARGIN = 0.25  # relative distance from a G threshold below which a result counts as borderline
# Worst first. Per-run precedence lives in _lib.judge; this ranks verdicts of repeats (NO_RESULT = no result.json).
VERDICT_RANK = [
    "NO_RESULT",
    "INSUFFICIENT_MEMORY",
    "ERROR",
    "FAIL",
    "INVALID",
    "NOT_MEASURED",
    "XPASS",
    "XFAIL",
    "PASS",
    "UNJUDGED",
]
MEMORY_FLOOR_MB = {
    "kit": 7000,
    "default": 6000,
}  # PhysX+Kit r1_rest peaks at 5.9 GB; heavy plans (b2, i1, i2, ~9.4 GB) set memory_mb: 9500 per entry
MEMORY_WAIT_S = int(os.environ.get("PHYSICS_SUITE_MEMORY_WAIT_S", "1800"))


def full_repeats():
    return os.environ.get("PHYSICS_SUITE_FULL_REPEATS") == "1"


def entry_expect(entry):
    """(expect, fail_rules, why) of a plan entry; raises ValueError on a malformed entry."""
    expect = entry.get("expect", "pass")
    if expect not in EXPECTS:
        raise ValueError(f"{entry.get('case')}: expect {expect!r} not in {EXPECTS}")
    rules = entry.get("fail_rules")
    if expect == "fail":
        if not rules or not isinstance(rules, list):
            raise ValueError(f"{entry.get('case')}: a negative control (expect: fail) must list fail_rules: [ids]")
    elif rules:
        raise ValueError(f"{entry.get('case')}: fail_rules only for expect: fail")
    return expect, list(rules or []), entry.get("why", "")


def _n_repeats(entry, backend, params):
    """Repeat policy (TEST_PLAN section 5): gating configurations (expect pass) keep the plan's `repeat` on every
    backend, PhysX included (a reference near its threshold is exactly the uncalibrated case); the extra repeats only
    run when the first run is not decisive (see decisive()). Negative controls and information configurations run
    once. PHYSICS_SUITE_FULL_REPEATS=1: the plan's `repeat` for everything."""
    n = int(entry.get("repeat", 1))
    if full_repeats():
        return n
    if entry_expect(entry)[0] != "pass":
        return 1
    return n


def _rel_margin(rule):
    """How far a G rule's observed value is from its threshold, relative (inf = far, 0 = on it), or None when the
    rule is not numeric. Passing `==` rules and passing rules with a zero threshold (event counts at 0) are 0: one
    clean run says little about a stochastic event."""
    v, o, op = rule.get("value"), rule.get("observed"), rule.get("op")
    if isinstance(o, bool) or isinstance(v, bool):
        return 0.0 if rule.get("passed") else float("inf")
    if not isinstance(o, (int, float)) or o != o:
        return None
    if op == "in" and isinstance(v, list) and len(v) == 2:
        half = (v[1] - v[0]) / 2
        if half <= 0:
            return 0.0
        return min(abs(o - v[0]), abs(v[1] - o)) / half
    if not isinstance(v, (int, float)):
        return None
    if op == "==" or v == 0:
        return 0.0 if rule.get("passed") else float("inf")
    return abs(o - v) / abs(v)


def decisive(res):
    """(bool, reason): one run settles its configuration when it produced one of PASS / FAIL / XFAIL / XPASS /
    UNJUDGED, and every applicable G rule is at least REPEAT_MARGIN (relative) from its threshold (`in` bands: from
    the nearest edge, relative to the half-width; passing `==` rules and passing zero-threshold rules are never far).
    ERROR / INVALID / NOT_MEASURED / no result always repeat (validity failures and crashes can be intermittent)."""
    if full_repeats():
        return False, "PHYSICS_SUITE_FULL_REPEATS=1"
    if not res:
        return False, "no result"
    if res.get("verdict") not in ("PASS", "FAIL", "XFAIL", "XPASS", "UNJUDGED"):
        return False, f"verdict {res.get('verdict')}"
    for rule in res.get("rules", []):
        if rule.get("level") != "G" or rule.get("passed") is None:
            continue
        m = _rel_margin(rule)
        if m is not None and m < REPEAT_MARGIN:
            return False, f"{rule['id']} borderline ({rule.get('observed')!r} {rule.get('op')} {rule.get('value')!r})"
    return True, "every G rule far from its threshold"


def _decisive(res):  # backward-compatible name
    return decisive(res)[0]


def more_repeats(prev):
    """(bool, reason): should the next repeat of a configuration run, given its previous results (in order; None for a
    run without result.json)? After the first run: only if it was not decisive(). After two or more: not if they are
    bitwise identical (same state hash and verdict: a deterministic backend cannot disagree with itself; Newton
    repeats of the fluid cases are), else yes."""
    if full_repeats():
        return True, "PHYSICS_SUITE_FULL_REPEATS=1"
    if len(prev) == 1:
        ok, why = decisive(prev[0])
        return (not ok), why
    hashes = {(r or {}).get("state_hash") for r in prev}
    verdicts = {(r or {}).get("verdict") for r in prev}
    if len(hashes) == 1 and None not in hashes and len(verdicts) == 1:
        return False, "bitwise-identical repeats (same state hash)"
    return True, "repeats differ"


def expand(plan):
    runs = []
    for entry in plan["runs"]:
        expect, fail_rules, why = entry_expect(entry)
        grid = entry.get("grid") or {}
        keys = list(grid)
        for combo in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
            params = {**(entry.get("params") or {}), **dict(zip(keys, combo))}
            for co in entry.get("checkouts", ["main"]):
                for be in entry.get("backends", ["newton"]):
                    for rep in range(_n_repeats(entry, be, params)):
                        pid = "_".join(f"{k}{v}" for k, v in dict(zip(keys, combo)).items()) or "default"
                        runs.append(
                            {
                                "case": entry["case"],
                                "checkout": co,
                                "backend": be,
                                "params": params,
                                "rep": rep,
                                "run_id": f"{entry['case']}/{co}_{be}/{pid}/r{rep}",
                                "group": f"{entry['case']}|{co}|{be}|{json.dumps(params, sort_keys=True)}",
                                # Plans for cases with known intermittent failures (a normal-looking first run, a
                                # blow-up in a later repeat) set `repeat_policy: always` to keep every repeat.
                                "always_repeat": (entry.get("repeat_policy") or plan.get("repeat_policy")) == "always",
                                "expect": expect,
                                "fail_rules": fail_rules,
                                "why": why,
                                "memory_mb": entry.get("memory_mb"),
                            }
                        )
    # Entries that differ only in fixed `params` (not grid keys) would get the same run_id and overwrite each other's
    # results: make such ids unique with a short hash of the full params (non-colliding ids stay unchanged).
    by_id = defaultdict(set)
    for r in runs:
        by_id[r["run_id"].rsplit("/", 1)[0]].add(r["group"])
    for r in runs:
        if len(by_id[r["run_id"].rsplit("/", 1)[0]]) > 1:
            h = hashlib.sha1(json.dumps(r["params"], sort_keys=True).encode()).hexdigest()[:6]
            head, rep = r["run_id"].rsplit("/", 1)
            r["run_id"] = f"{head}_p{h}/{rep}"
    assert len({r["run_id"] for r in runs}) == len(runs), "duplicate run ids after disambiguation"
    groups = defaultdict(set)
    for r in runs:
        groups[r["group"]].add((r["expect"], tuple(r["fail_rules"])))
    clash = [g for g, e in groups.items() if len(e) > 1]
    if clash:
        raise ValueError(f"the same configuration is listed with different expectations: {clash[:3]}")
    return runs


# ---------------------------------------------------------------------------------------------------------------------
# Batching (run_suite --batch): several configurations of one case in one process
# ---------------------------------------------------------------------------------------------------------------------

BATCH_BACKENDS = ("newton", "physx")  # default backends whose runs share a process (run_suite --batch-backends)
# Cases that never share a process: they load a full house scene / a robot / cuRobo (start-up is a small part of a
# run there) and i2 sets gm.USE_GPU_DYNAMICS, which OmniGibson only reads before the first launch. r8 on PhysX carries
# state from one configuration to the next that the runner does not restore (ws 2026-12-05: force_factor 0.5 alone
# settles 535 mm off, the strict xfail; right after force_factor 2.0 in the same process 0.0002 mm, an XPASS).
NO_BATCH_CASES = {"b1_robot_stand", "b2_robot_grasp", "i1_scene_rest", "i2_task_init", "r8_attached"}
# Params read before / at launch (_lib.runner._launch_setup, _lib.variants): configurations that differ in
# any of them never share a process. A `render` run (RGB video) always runs alone.
LAUNCH_PARAMS = (
    "physics_freq",
    "voxel",
    "kit_fluid_patch",
    "kit_fluid_mode",
    "kit_fluid_extrapolate",
    "kit_fluid_kernel",
    "kit_fluid_surface_voxel",
)


def launch_key(run, backends=BATCH_BACKENDS):
    """Runs with the same key may share one process (_lib.runner --batch-json); None: the run goes alone."""
    params = run.get("params") or {}
    if run["case"] in NO_BATCH_CASES or run["backend"] not in backends or params.get("render") not in (None, "none"):
        return None
    return (
        run["case"],
        run["checkout"],
        run["backend"],
        json.dumps({k: params[k] for k in LAUNCH_PARAMS if k in params}, sort_keys=True),
    )


# ---------------------------------------------------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------------------------------------------------


def _meminfo_mb(key):
    for line in open("/proc/meminfo"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) // 1024
    raise KeyError(key)


def memory_floor_mb(run, render_backend=None):
    """Smallest MemoryMax a run may start with: the entry's memory_mb, else PHYSICS_SUITE_MEMORY_FLOOR_MB, else by
    renderer (Kit ~9.5 GB: every PhysX run renders with Kit)."""
    if run.get("memory_mb"):
        return int(run["memory_mb"])
    if os.environ.get("PHYSICS_SUITE_MEMORY_FLOOR_MB", "").isdigit():
        return int(os.environ["PHYSICS_SUITE_MEMORY_FLOOR_MB"])
    render = str(
        (run.get("params") or {}).get("render")
        or render_backend
        or BACKEND_ENV.get(run.get("backend"), {}).get("OMNIGIBSON_RENDER_BACKEND", "none")
    )
    return MEMORY_FLOOR_MB["kit"] if render == "kit" else MEMORY_FLOOR_MB["default"]


class InsufficientMemory(RuntimeError):
    pass


def resource_limits(min_mb=0, wait_s=None, poll_s=30, notify=None):
    """Command prefix capping one run (RAM: MemAvailable - 20% MemTotal, no swap; 90% of the cores, nice 10) and the
    cap in MB. Measure it after taking the GPU lock. If the cap is below @min_mb, wait (polling every @poll_s) up to
    @wait_s (default MEMORY_WAIT_S) for memory to free up, then raise InsufficientMemory: never start a run that the
    cap would OOM-kill halfway."""
    wait_s = MEMORY_WAIT_S if wait_s is None else wait_s
    t0 = time.time()
    while True:
        max_mb = _meminfo_mb("MemAvailable") - _meminfo_mb("MemTotal") // 5
        if max_mb >= max(min_mb, 1024):
            break
        if time.time() - t0 >= wait_s:
            raise InsufficientMemory(f"MemoryMax would be {max_mb} MB < floor {min_mb} MB after waiting {wait_s} s")
        if notify:
            notify(f"MemoryMax would be {max_mb} MB < floor {min_mb} MB; waiting for memory")
        time.sleep(poll_s)
    ncores = max(1, (os.cpu_count() or 1) * 9 // 10)
    limited = [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "-p",
        f"MemoryMax={max_mb}M",
        "-p",
        "MemorySwapMax=0",
        "nice",
        "-n",
        "10",
        "taskset",
        "-c",
        f"0-{ncores - 1}",
    ]
    return limited, max_mb


def cpu_slices(n):
    """@n disjoint core lists for @n simultaneous runs, together 90% of the machine's cores (10% kept free)."""
    use = max(n, (os.cpu_count() or 1) * 9 // 10)
    cores = sorted(os.sched_getaffinity(0))[:use]
    k, extra = divmod(len(cores), n)
    out, i = [], 0
    for j in range(n):
        m = k + (1 if j < extra else 0)
        out.append(cores[i : i + m])
        i += m
    return out


def memory_budget_mb():
    """RAM all simultaneous runs may use together: MemAvailable - 20% of MemTotal."""
    return _meminfo_mb("MemAvailable") - _meminfo_mb("MemTotal") // 5


def limit_prefix(max_mb, cpus):
    """Command prefix capping one process: RAM @max_mb (no swap), the cores @cpus (list of ints), nice 10."""
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "-p",
        f"MemoryMax={max_mb}M",
        "-p",
        "MemorySwapMax=0",
        "nice",
        "-n",
        "10",
        "taskset",
        "-c",
        ",".join(str(c) for c in cpus),
    ]


def run_limited(cmd, env, cwd, log, timeout_s, progress=None, on_start=None):
    """Run @cmd (already prefixed) in a new session; on timeout SIGTERM then SIGKILL the whole process group (the
    simulator and anything it started), and only then return, so the caller releases the GPU lock on an idle GPU.
    systemd-run --scope, nice and taskset exec in place, so the group is the run's. Returns the exit code or
    'timeout'. @progress (batch runs): a callable returning how many configurations are done; the @timeout_s clock
    restarts whenever that number grows, so every configuration of a batch gets the full per-run timeout.
    @on_start(pid): called with the simulator's pid (systemd-run --scope, nice and taskset exec in place)."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    if on_start is not None:
        on_start(p.pid)
    try:
        if progress is None:
            return p.wait(timeout=timeout_s)
        done, deadline = progress(), time.time() + timeout_s
        while True:
            try:
                return p.wait(timeout=min(5.0, max(0.1, deadline - time.time())))
            except subprocess.TimeoutExpired:
                now_done = progress()
                if now_done > done:
                    done, deadline = now_done, time.time() + timeout_s
                elif time.time() >= deadline:
                    raise
    except subprocess.TimeoutExpired:
        for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 60)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            try:
                p.wait(timeout=grace)
                break
            except subprocess.TimeoutExpired:
                continue
        # stragglers that left the group but stayed in the session
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return "timeout"


# ---------------------------------------------------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------------------------------------------------


def rank(verdict):
    v = str(verdict)
    if v.startswith("NO_RESULT"):
        return 0
    return VERDICT_RANK.index(v) if v in VERDICT_RANK else 0


def verdict_class(v):
    """pass / xfail / xpass / unjudged / fail (every other verdict): repeats in different classes are FLAKY."""
    return {"PASS": "pass", "XFAIL": "xfail", "XPASS": "xpass", "UNJUDGED": "unjudged"}.get(str(v), "fail")


def control_outcome(res, fail_rules):
    """One negative-control run: CAUGHT (a target rule failed, not xfailed), NOT_INFORMATIVE (target rules failed
    only where they are xfailed on this backend: the rule fails without the break too), MISSED (no target rule
    failed), NO_TARGET_RULE (none of the target rules applies to this run), APPARATUS_FAILED, or the run's verdict
    when it produced no judgement (ERROR / INVALID / NO_RESULT...)."""
    if not res:
        return "NO_RESULT"
    if res.get("verdict") in ("ERROR", "INVALID", "INSUFFICIENT_MEMORY"):
        return res["verdict"]
    rules = res.get("rules", [])
    if any(r["id"].startswith("A:") and r.get("passed") is False for r in rules):
        return "APPARATUS_FAILED"
    targets = [r for r in rules if r["id"] in set(fail_rules) and r.get("passed") is not None]
    if not targets:
        return "NO_TARGET_RULE"
    failed = [r for r in targets if r["passed"] is False and not r.get("missing")]
    if any(not r.get("xfail") for r in failed):
        return "CAUGHT"
    if failed:
        return "NOT_INFORMATIVE"
    return "MISSED"


def group_outcome(expect, fail_rules, results):
    """Configuration outcome over its repeats. @results: result dicts (None for a run without result.json) or verdict
    strings. Returns {verdict, runs, consistent, expect, outcome, ok}:
      expect pass: verdict = FLAKY when the repeats fall in different classes (pass / xfail / xpass / unjudged /
                   fail), else the worst; outcome PASS (ok) | XFAIL (known gap, ok) | NOT_OK
      expect fail: verdict = CAUGHT only if every run is CAUGHT; NOT_INFORMATIVE if every run is CAUGHT or
                   NOT_INFORMATIVE; else the first other control outcome. ok only for CAUGHT.
      expect info: verdict as for pass; outcome INFO, ok always."""
    vs = [r if isinstance(r, str) else ((r or {}).get("verdict") or "NO_RESULT") for r in results]
    out = {"runs": vs, "consistent": len(set(vs)) == 1, "expect": expect}
    if expect == "fail":
        cos = [control_outcome(r, fail_rules) if not isinstance(r, str) else "NO_RESULT" for r in results]
        out["control_runs"] = cos
        if cos and all(c == "CAUGHT" for c in cos):
            out.update(verdict="CAUGHT", outcome="CAUGHT", ok=True)
        elif cos and all(c in ("CAUGHT", "NOT_INFORMATIVE") for c in cos):
            out.update(verdict="NOT_INFORMATIVE", outcome="NOT_INFORMATIVE", ok=False)
        else:
            bad = next((c for c in cos if c != "CAUGHT"), "NO_RESULT")
            out.update(verdict=f"NOT_CAUGHT({bad})", outcome="NOT_CAUGHT", ok=False)
        return out
    classes = {verdict_class(v) for v in vs}
    verdict = "FLAKY" if len(classes) > 1 else (min(vs, key=rank) if vs else "NO_RESULT")
    if expect == "info":
        out.update(verdict=verdict, outcome="INFO", ok=True)
    elif verdict == "PASS":
        out.update(verdict=verdict, outcome="PASS", ok=True)
    elif verdict == "XFAIL":
        out.update(verdict=verdict, outcome="XFAIL", ok=True)
    else:
        out.update(verdict=verdict, outcome="NOT_OK", ok=False)
    return out
