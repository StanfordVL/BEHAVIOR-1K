# Generated from physics_suite/framework/scheduler.py by tools/sync_to_repo.py; edit the source.
# source sha256: 28fe588ec8703483
"""Run many runs of the suite: shared processes (batch), simultaneous processes (jobs), GPU-memory admission, CUDA-OOM
requeue and adaptive repeats. Shared by run_suite.py and the pytest layer (tests/physics, copied there as
_lib/scheduler.py: pytest --physics-jobs / --physics-batch).

    plans = [PlanRuns(name, runs, out_root, overrides, timeout_s), ...]   # runs: suite_policy.expand(plan), filtered
    report = execute(plans, Launcher(cwd, env_for, lock_path), jobs=4, batch=8, hints=load_hints(path))
    # results: plans[i].records (run_suite's summary.json rows plus the result.json of each run)

Execution: every configuration's first run (r0) first, then the repeats that are needed (suite_policy.more_repeats;
every repeat with repeat_policy: always). Runs of one case that may share a process (suite_policy.launch_key) run up
to @batch at a time in one process (runner --batch-json); a run left without a result there runs again alone, so its
verdict is the one-process verdict. @jobs > 1: up to @jobs processes at once, each on its own cores and RAM cap
(suite_policy.cpu_slices / memory_budget_mb), the longest expected first; a run starts only if the GPU stays under
GPU_LIMIT of its memory (per-configuration estimates from a hints file, raised to what a configuration really used),
and a run that fails on a CUDA allocation is queued again once with its estimate raised to the limit; a run that
times out next to other jobs is queued again once to run with the machine to itself (no other job running). The session
holds the GPU lock throughout. @jobs == 1: one process at a time in plan order, each taking the GPU lock and measuring
its caps when it starts (as a run on its own).

Scheduling never changes what a run computes: every run is the runner subprocess with the same params as a run on its
own. Only batching shares a process between configurations; the runner restores the state OmniGibson keeps between
them (runner._ProcessState) and suite_policy.NO_BATCH_CASES lists the cases that must not share one.
"""

import fcntl
import json
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from _lib import suite_policy as SP

DEFAULT_HINT = {"wall_s": 120.0, "gpu_mb": 4000}  # a configuration without a hint
GPU_LIMIT = 0.85  # jobs > 1: do not start a run that would take the GPU over this fraction of its memory
RUNNER = f"{__package__ or '_lib'}.runner"  # the runner module of this package (workspace or repo copy)


def hint_key(r):
    """<case>/<backend>/<config id> (the third part of a run id): the key of perf_hints.json."""
    return f"{r['case']}/{r['backend']}/{r['run_id'].split('/')[2]}"


def load_hints(path):
    """{hint_key: {wall_s, gpu_mb}} from a perf_hints.json (tools/perf_hints.py); {} if there is none."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return {}


def gpu_oom(res):
    """True when a run ended in an ERROR from a failed CUDA allocation (Warp / torch / PhysX wording)."""
    if not res or res.get("verdict") != "ERROR":
        return False
    err = str(res.get("error") or "")
    return any(
        s in err for s in ("Failed to allocate", "CUDA out of memory", "cudaErrorMemoryAllocation", "out of memory")
    )


@dataclass
class Launcher:
    """How a run's process is started: working directory, environment per run (backend variables, PYTHONPATH of the
    checkout under test, data path), the GPU lock shared with every other physics run, resource caps on or off."""

    cwd: Path
    env_for: Callable  # run -> environment dict of its process
    lock_path: Path
    limits: bool = True  # systemd-run memory cap (needs a user systemd); off: nice + taskset only
    label_for: Callable = None  # run -> result.json label (default <checkout>/<backend>)
    python: str = sys.executable

    def label(self, r):
        return self.label_for(r) if self.label_for else f"{r['checkout']}/{r['backend']}"

    def prefix(self, max_mb, cpus):
        if self.limits:
            return SP.limit_prefix(max_mb, cpus)
        return ["nice", "-n", "10", "taskset", "-c", ",".join(str(c) for c in cpus)]


class PlanRuns:
    """The selected runs of one plan, its output directory (<out_root>/<run_id>/) and the results so far. record()
    keeps run_suite's summary.json there (rows of other sessions in the same directory are kept)."""

    def __init__(self, name, runs, out_root, overrides=None, timeout_s=3600):
        self.name, self.runs, self.out_root = name, runs, Path(out_root)
        self.overrides, self.timeout_s = dict(overrides or {}), timeout_s
        self.order = {r["run_id"]: i for i, r in enumerate(runs)}
        self.records, self.first_of_group, self.skipped = [], {}, {}
        self.settled = defaultdict(int)  # group -> repeats finished or skipped (the next repeat waits for them)

    def record(self, r, res, rc, max_mb, seconds=None):
        verdict = (
            res["verdict"] if res else ("INSUFFICIENT_MEMORY" if rc == "insufficient_memory" else f"NO_RESULT(rc={rc})")
        )
        self.first_of_group.setdefault(r["group"], []).append(res)
        self.settled[r["group"]] += 1
        row = {k: v for k, v in r.items() if not k.startswith("_")}
        self.records.append(
            {
                **row,
                "verdict": verdict,
                "result": res,
                "dir": r["run_id"],
                "memory_max_mb": max_mb,
                "rc": rc,
                "wall_s": seconds,
            }
        )
        self.records.sort(key=lambda x: self.order[x["run_id"]])  # plan order, as one process per run wrote it
        path = self.out_root / "summary.json"
        try:
            old = json.loads(path.read_text()) if path.exists() else []
        except ValueError:
            old = []
        mine = {x["run_id"] for x in self.records}
        rows = [x for x in old if x.get("run_id") not in mine]
        rows += [
            {k: v for k, v in x.items() if k not in ("result", "rc", "wall_s")}
            | {"metrics": (x["result"] or {}).get("metrics"), "state_hash": (x["result"] or {}).get("state_hash")}
            for x in self.records
        ]
        path.write_text(json.dumps(rows, indent=2, default=str))
        return verdict


class GpuSampler(threading.Thread):
    """nvidia-smi every @every s: memory used / total, utilisation, and each simulator pid's memory (peak per pid)."""

    def __init__(self, every=3.0):
        super().__init__(daemon=True)
        self.every, self.samples, self.pid_peak, self.stop_ev = every, [], defaultdict(int), threading.Event()
        self.total_mb = self.used_mb = None
        self.sample()

    def sample(self):
        try:
            q = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            used, total, util = (float(x) for x in q.stdout.strip().split(","))
            self.used_mb, self.total_mb = used, total
            self.samples.append((time.time(), used, util))
            a = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            for line in a.stdout.strip().splitlines():
                pid, mb = line.split(",")
                self.pid_peak[int(pid)] = max(self.pid_peak[int(pid)], int(float(mb)))
        except Exception:  # noqa: BLE001  (no nvidia-smi: no GPU numbers, the runs still go)
            pass

    def run(self):
        while not self.stop_ev.wait(self.every):
            self.sample()

    def stats(self):
        util = [u for _, _, u in self.samples]
        used = [m for _, m, _ in self.samples]
        return {
            "gpu_total_mb": self.total_mb,
            "gpu_used_peak_mb": max(used) if used else None,
            "gpu_util_mean": round(sum(util) / len(util), 1) if util else None,
            "gpu_util_max": max(util) if util else None,
            "gpu_samples": len(util),
        }


def chunks(todo, batch, backends=SP.BATCH_BACKENDS):
    """Split one wave's runs (plan order) into process groups: runs with the same suite_policy.launch_key, at most
    @batch per process; every other run alone. Groups come out in the order of their first run."""
    open_groups, out = {}, []
    for r in todo:
        key = SP.launch_key(r, backends) if batch > 1 else None
        if key is None:
            out.append([r])
            continue
        g = open_groups.get(key)
        if g is None or len(g) >= batch:
            g = open_groups[key] = []
            out.append(g)
        g.append(r)
    return out


class _Session:
    def __init__(self, plans, launcher, jobs, batch, backends, hints, log):
        self.plans, self.launcher, self.jobs, self.batch, self.backends = plans, launcher, jobs, batch, backends
        self.hints = hints if hints is not None else {}
        self._print = log or (lambda m: print(m, flush=True))
        self._lock = threading.Lock()
        self.done, self.total = 0, sum(len(pl.runs) for pl in plans)

    def log(self, msg, count=True):
        with self._lock:
            if count:
                self.done += 1
                msg = f"[{self.done}/{self.total}] {msg}"
            self._print(f"{time.strftime('%H:%M:%S')} {msg}")

    def est(self, r):
        return {**DEFAULT_HINT, **self.hints.get(hint_key(r), {})}

    def ready(self):
        """Runs whose previous repeat is settled, in plan order; repeats that are not needed are recorded as SKIP."""
        out = []
        for pl in self.plans:
            for r in pl.runs:
                if r.get("_state") or pl.settled[r["group"]] != r["rep"]:
                    continue
                if r["rep"] > 0 and not r["always_repeat"]:
                    # Adaptive repeats: an extra repeat only runs when the first run was not decisive
                    # (suite_policy.decisive), and stops once two repeats are bitwise identical.
                    more, why = SP.more_repeats(pl.first_of_group[r["group"]])
                    if not more:
                        r["_state"] = "skipped"
                        pl.settled[r["group"]] += 1
                        pl.skipped[r["group"]] = why
                        self.log(f"{r['run_id']} SKIP ({why})")
                        continue
                out.append((pl, r))
        return out

    def run_group(self, group, pl, slot=None, on_start=None):
        """Run @group (one run, or several sharing one process; all of @pl). Returns {run_id: (result or None, rc,
        MemoryMax)}; a batched run without result.json is left for the caller to retry.
        @slot None (jobs 1): take the GPU lock for this run and measure the caps now (a run on its own).
        @slot {cpus, max_mb} (jobs > 1): the caps of this job slot; the session already holds the GPU lock."""
        r0, L = group[0], self.launcher
        dirs = [pl.out_root / r["run_id"] for r in group]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            (d / "result.json").unlink(missing_ok=True)  # never read a stale result
        env = dict(L.env_for(r0))
        cmd = [L.python, "-m", RUNNER, "--case", r0["case"]]
        progress = None
        if len(group) == 1:
            cmd += [
                "--out",
                str(dirs[0]),
                "--label",
                L.label(r0),
                "--params-json",
                json.dumps({**r0["params"], **pl.overrides}),
            ]
            log_path = dirs[0] / "run.log"
        else:
            bdir = pl.out_root / "batch_logs"
            bdir.mkdir(parents=True, exist_ok=True)
            stem = f"{r0['case']}_{r0['backend']}_{time.strftime('%H%M%S')}_{abs(hash(dirs[0])) % 10**6}"
            (bdir / f"{stem}.json").write_text(
                json.dumps(
                    [
                        {"out": str(d), "params": {**r["params"], **pl.overrides}, "label": L.label(r)}
                        for d, r in zip(dirs, group)
                    ],
                    indent=1,
                )
            )
            cmd += ["--batch-json", str(bdir / f"{stem}.json")]
            log_path = bdir / f"{stem}.log"  # start-up / shutdown only: each configuration writes its own run.log
            progress = lambda: sum((d / "result.json").exists() for d in dirs)  # noqa: E731
        floor = max(SP.memory_floor_mb(r, env.get("OMNIGIBSON_RENDER_BACKEND")) for r in group)
        rc, max_mb, lock = None, None, None
        if slot is None:
            # One simulation at a time on the GPU: every physics run (run_suite, pytest, run_one.sh) takes this lock
            L.lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock = open(L.lock_path, "w")
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if slot is None:
                # Resource rule, measured now that this run holds the GPU: RAM cap = MemAvailable - 20% MemTotal, no
                # swap, never below the runs' memory floor (wait for memory instead); 90% of the cores, nice 10.
                try:
                    limited, max_mb = SP.resource_limits(min_mb=floor, notify=lambda m: self.log(f"({m})", False))
                    if not L.limits:
                        limited = limited[limited.index("nice") :]
                except SP.InsufficientMemory as e:
                    limited, rc = None, "insufficient_memory"
                    for d in dirs:
                        (d / "run.log").write_text(f"INSUFFICIENT_MEMORY: {e}\n")
            else:
                max_mb = slot["max_mb"]
                limited = L.prefix(max_mb, slot["cpus"])
                env["OMP_NUM_THREADS"] = str(len(slot["cpus"]))
            if limited is not None:
                env["PHYSICS_SUITE_MEMORY_MAX_MB"] = str(max_mb)
                with open(log_path, "w") as log:
                    rc = SP.run_limited(
                        limited + cmd, env, L.cwd, log, pl.timeout_s, progress=progress, on_start=on_start
                    )
        finally:  # the process group is gone (run_limited kills it on timeout) before the GPU is released
            if lock is not None:
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()
        out = {}
        for r, d in zip(group, dirs):
            res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else None
            out[r["run_id"]] = (res, rc, max_mb)
        return out

    def job(self, group, pl, slot):
        """Run @group, then alone every run of it the shared process did not finish. Returns ([(run, result, rc,
        MemoryMax, seconds, note, pid)], process seconds)."""
        pids = []
        t0 = time.time()
        got = self.run_group(group, pl, slot, pids.append)
        secs, out = time.time() - t0, []
        for r in group:
            res, rc, max_mb = got[r["run_id"]]
            if res is None and len(group) > 1:
                # The shared process died or timed out before this configuration finished: run it alone, as it would
                # have run without batching (its verdict is then exactly the one-process verdict).
                self.log(f"{r['run_id']}: no result in the shared process, running it again alone", count=False)
                t1, n = time.time(), len(pids)
                res, rc, max_mb = self.run_group([r], pl, slot, pids.append)[r["run_id"]]
                out.append(
                    (
                        r,
                        res,
                        rc,
                        max_mb,
                        time.time() - t1,
                        ", alone after the shared process failed",
                        pids[n] if len(pids) > n else None,
                    )
                )
            elif len(group) > 1:
                out.append(
                    (
                        r,
                        res,
                        rc,
                        max_mb,
                        (res or {}).get("perf", {}).get("wall_s", secs),
                        ", shared process",
                        pids[0] if pids else None,
                    )
                )
            else:
                out.append((r, res, rc, max_mb, secs, "", pids[0] if pids else None))
        return out, secs

    def job_safe(self, group, pl, slot):
        """job(), but a failure of the orchestration itself becomes NO_RESULT runs instead of a hung session."""
        try:
            return self.job(group, pl, slot)
        except Exception as e:  # noqa: BLE001
            self.log(f"job failed: {e!r}", count=False)
            return [(r, None, f"orchestrator error {type(e).__name__}", None, 0.0, "", None) for r in group], 0.0

    def execute(self):
        jobs, sampler = self.jobs, GpuSampler()
        sampler.start()
        gpu_other = sampler.used_mb or 0.0  # GPU memory used by others before this session started
        session_lock, slots, budget = None, [None], None
        if jobs > 1:
            # The session holds the GPU lock throughout: no other physics run starts meanwhile.
            self.launcher.lock_path.parent.mkdir(parents=True, exist_ok=True)
            session_lock = open(self.launcher.lock_path, "w")
            try:
                fcntl.flock(session_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.log(f"waiting for the GPU lock {self.launcher.lock_path} (another physics run holds it)", False)
                fcntl.flock(session_lock, fcntl.LOCK_EX)
            budget = SP.memory_budget_mb()
            slots = [{"cpus": c} for c in SP.cpu_slices(jobs)]
            self.log(
                f"jobs {jobs}, batch {self.batch}: RAM budget {budget} MB ({budget // jobs} MB per job), cores "
                f"{[f'{c[0]}-{c[-1]}' for c in (s['cpus'] for s in slots)]}, GPU {sampler.total_mb} MB "
                f"(limit {GPU_LIMIT:.0%}, {gpu_other:.0f} MB used by others)",
                False,
            )
        free = list(range(len(slots)))
        running, done_q, timing, n_proc = {}, queue.Queue(), [], 0
        t_start = time.time()
        try:
            while True:
                ready = self.ready()
                if not ready and not running:
                    break
                groups = []  # process groups among the ready runs (same plan, same launch key, at most batch each)
                for pl in self.plans:
                    mine = [r for p2, r in ready if p2 is pl and not r.get("_alone")]
                    groups += [(pl, g) for g in chunks(mine, self.batch, self.backends)] if mine else []
                    groups += [(pl, [r]) for p2, r in ready if p2 is pl and r.get("_alone")]
                if jobs > 1:  # biggest first (longest expected time), so the long runs do not end up last
                    groups.sort(key=lambda x: -sum(self.est(r)["wall_s"] for r in x[1]))
                    if any(g[0].get("_alone") for _, g in groups) or any(j["alone"] for j in running.values()):
                        # A run that timed out next to other jobs runs again with the machine to itself: start
                        # nothing else, let the running jobs finish, then run it alone on every job core
                        groups = [x for x in groups if x[1][0].get("_alone")][:1] if not running else []
                for pl, g in groups:
                    if not free:
                        break
                    slot = None
                    if jobs > 1 and g[0].get("_alone"):
                        slot = {"cpus": [c for sl in slots for c in sl["cpus"]], "max_mb": budget}
                    elif jobs > 1:
                        gpu_need = max(self.est(r)["gpu_mb"] for r in g)
                        mem_need = max(budget // jobs, max(SP.memory_floor_mb(r) for r in g))
                        gpu_now = max(sampler.used_mb or 0.0, gpu_other + sum(j["gpu_mb"] for j in running.values()))
                        if running and (
                            sampler.total_mb
                            and gpu_now + gpu_need > GPU_LIMIT * sampler.total_mb
                            or sum(j["max_mb"] for j in running.values()) + mem_need > budget
                        ):
                            continue  # waits for a job to finish (a smaller group may still fit)
                        slot = {**slots[free[0]], "max_mb": mem_need}
                    k = free.pop(0)
                    for r in g:
                        r["_state"] = "running"
                    names = g[0]["run_id"] if len(g) == 1 else f"{len(g)} runs of {g[0]['case']} [{g[0]['backend']}]"
                    self.log(
                        f"start {names}"
                        + (
                            f" (job {k}, cores {slot['cpus'][0]}-{slot['cpus'][-1]}, MemoryMax {slot['max_mb']}M)"
                            if slot
                            else ""
                        ),
                        count=False,
                    )
                    n_proc += 1
                    th = threading.Thread(
                        target=lambda pl=pl, g=g, slot=slot, k=k, n=n_proc: done_q.put(
                            (k, n, pl, g, *self.job_safe(g, pl, slot))
                        ),
                        daemon=True,
                    )
                    running[k] = {
                        "gpu_mb": max(self.est(r)["gpu_mb"] for r in g) if jobs > 1 else 0,
                        "max_mb": slot["max_mb"] if slot else 0,
                        "alone": bool(g[0].get("_alone")),
                    }
                    th.start()
                if not running:
                    continue
                k, n, pl, g, results, secs = done_q.get()
                running.pop(k)
                free.append(k)
                free.sort()
                for r, res, rc, max_mb, rsecs, note, pid in results:
                    peak = sampler.pid_peak.get(pid)
                    if jobs > 1 and peak:  # later runs of this configuration are scheduled with what it really used
                        h = self.hints.setdefault(hint_key(r), {})
                        h["gpu_mb"] = max(h.get("gpu_mb", 0), int(peak))
                    if jobs > 1 and gpu_oom(res) and not r.get("_oom_retried"):
                        # The GPU ran out because the memory estimates were too low: not a result. Run it again with
                        # the estimate raised to the whole limit, so it starts only when the GPU is free enough.
                        h = self.hints.setdefault(hint_key(r), {})
                        h["gpu_mb"] = max(h.get("gpu_mb", 0), int(GPU_LIMIT * (sampler.total_mb or 0)) - 1)
                        r["_oom_retried"] = True
                        r.pop("_state", None)
                        self.log(f"{r['run_id']} ran out of GPU memory: queued again", count=False)
                        continue
                    if jobs > 1 and res is None and rc == "timeout" and not r.get("_alone"):
                        # Timed out on a job slot (1/jobs of the cores, the other jobs competing for the GPU): not a
                        # result. Run it again once with the machine to itself, as a run on its own would have run.
                        r["_alone"] = True
                        r.pop("_state", None)
                        self.log(f"{r['run_id']} timed out next to other jobs: queued again to run alone", count=False)
                        continue
                    r["_state"] = "done"
                    verdict = pl.record(r, res, rc, max_mb, rsecs)
                    extra = f" [control: {SP.control_outcome(res, r['fail_rules'])}]" if r["expect"] == "fail" else ""
                    self.log(f"{r['run_id']} {verdict}{extra}  ({rsecs:.0f}s{note})")
                    timing.append(
                        {
                            "run_id": r["run_id"],
                            "plan": pl.name,
                            "verdict": verdict,
                            "seconds": round(rsecs, 1),
                            "process": n,
                            "process_seconds": round(secs, 1),
                            "shared_process": len(g) > 1,
                            "gpu_peak_mb": sampler.pid_peak.get(pid),
                            "hint_key": hint_key(r),
                        }
                    )
        finally:
            sampler.stop_ev.set()
            if session_lock is not None:
                fcntl.flock(session_lock, fcntl.LOCK_UN)
                session_lock.close()
        wall = time.time() - t_start
        procs = {t["process"]: t["process_seconds"] for t in timing}  # a shared process counts once
        return {
            "jobs": jobs,
            "batch": self.batch,
            "wall_s": round(wall, 1),
            "sum_process_s": round(sum(procs.values()), 1),
            "sum_run_s": round(sum(t["seconds"] for t in timing), 1),
            "n_runs": len(timing),
            **sampler.stats(),
            "sampler_every_s": sampler.every,
            "runs": timing,
        }


def execute(plans, launcher, jobs=1, batch=1, backends=SP.BATCH_BACKENDS, hints=None, log=None):
    """Run every run of @plans (PlanRuns) with @launcher: up to @jobs processes at once, up to @batch configurations
    of one case per process (see the module docstring). @hints: perf_hints.json content (updated in place with the
    GPU memory runs really used). @log(msg): progress lines (default print). Results go to each plan's records;
    returns the timing report (wall time, sum of run / process times, GPU use, one row per run)."""
    s = _Session(plans, launcher, max(1, int(jobs)), max(1, int(batch)), tuple(backends), hints, log)
    return s.execute()
