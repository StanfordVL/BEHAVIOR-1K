"""pytest setup for the physics tests (tests/physics). See README.md.

Every test function is marked `physics_case("<case>")` and takes `physics_config`: it is parametrized with the
configurations of plans/<case>.yaml for the selected mode. The backend under test comes from the environment
(OMNIGIBSON_PHYSICS_BACKEND / OMNIGIBSON_RENDER_BACKEND / OMNIGIBSON_DEVICE), as in tests/conftest.py.
"""

import subprocess
import sys
import warnings
from pathlib import Path

import physics_utils as PU
import pytest
import yaml

MARKERS = [
    "physics: physics test suite (tests/physics); every test runs a case in its own subprocess",
    "physics_case(case_id): the case a test function runs; its configurations come from plans/<case_id>.yaml",
    "physics_negative_control: a deliberate break the case must catch (verdict must be FAIL); full mode only",
    "physics_info: a configuration that is not a gate (verdict reported, never fails); full mode only",
    "physics_video: the configuration records a rendered RGB video (render=kit/gl); never a gate, run with "
    "--physics-video",
    "physics_cloth: needs the Newton VBD cloth backend (on main since #2400)",
]
_OUT_KEY = pytest.StashKey[Path]()
_PREFETCH_KEY = pytest.StashKey[dict]()


def pytest_addoption(parser):
    group = parser.getgroup("physics", "physics tests (tests/physics)")
    group.addoption(
        "--physics-mode",
        choices=("regression", "full"),
        default="regression",
        help="regression (default): the backend under test only, no negative controls / information configs, extra "
        "repeats only when a run is not decisive; full: also the PhysX reference runs, negative controls, "
        "information configs",
    )
    group.addoption(
        "--physics-out",
        default=None,
        help="directory for the run outputs (result.json, run.log, videos), in physics_suite's results layout; "
        "default: a pytest tmp dir",
    )
    group.addoption(
        "--physics-backends",
        default=None,
        help="comma list of backends to run, e.g. newton or newton,physx. Default: regression mode = the backend "
        "under test (OMNIGIBSON_PHYSICS_BACKEND); full mode = every backend in the plans",
    )
    group.addoption(
        "--physics-video",
        action="store_true",
        default=False,
        help="also run the rendered-video configurations (render=kit/gl; expect: info, never gates). Default: skipped",
    )
    group.addoption(
        "--physics-sync",
        choices=("warn", "fail", "off"),
        default="warn",
        help="at session start, compare this copy with physics_suite/ (tools/sync_to_repo.py --check) when that "
        "checkout is next to the repo: warn (default) or fail if the copy is stale",
    )
    group.addoption(
        "--physics-jobs",
        type=int,
        default=1,
        metavar="N",
        help="run up to N simulator processes at once (default 1). With N > 1 or --physics-batch > 1, every selected "
        "configuration runs up front through _lib.scheduler (as physics_suite/run_suite.py --jobs / --batch) and the "
        "tests then check their results; the runs, params, repeats and verdicts are those of the default mode. Each "
        "process gets 1/N of 90%% of the cores and of the free RAM (minus 20%% of the total); a run starts only while "
        "the GPU stays under 85%% of its memory (perf_hints.json estimates)",
    )
    group.addoption(
        "--physics-batch",
        type=int,
        default=1,
        metavar="K",
        help="up to K configurations of one case share one simulator process (default 1: one process per run). "
        "Saves the simulator start-up per configuration; cases that must run alone (_lib/suite_policy.py "
        "NO_BATCH_CASES, rendered videos) always do, and a configuration left without a result runs again alone",
    )
    group.addoption(
        "--physics-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a case param in every run (YAML value), e.g. duration=12 for a quick smoke; repeatable",
    )


def pytest_configure(config):
    for m in MARKERS:
        config.addinivalue_line("markers", m)


_SYNC_CHECKED = []


def _sync_check(config):
    """Is this copy (_lib, cases, plans, thresholds.yaml) what physics_suite/tools/sync_to_repo.py would generate now?
    Only where physics_suite/ sits next to the BEHAVIOR-1K checkout (the authoring machine); silent elsewhere."""
    mode = config.getoption("--physics-sync", default="warn")
    if mode == "off" or _SYNC_CHECKED:
        return
    _SYNC_CHECKED.append(True)
    tool = PU.OG_DIR.parents[1] / "physics_suite" / "tools" / "sync_to_repo.py"
    if not tool.exists():
        return
    r = subprocess.run(
        [sys.executable, str(tool), "--check", "--no-lock-link", "--repo", str(PU.OG_DIR.parent)],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0:
        return
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-12:])
    msg = f"tests/physics is not what {tool} generates now (rc={r.returncode}); re-sync:\n{tail}"
    if mode == "fail":
        raise pytest.UsageError(msg)
    warnings.warn(msg, stacklevel=1)


def _mode(config):
    return config.getoption("--physics-mode", default="regression")


def pytest_generate_tests(metafunc):
    if "physics_config" not in metafunc.fixturenames:
        return
    marker = metafunc.definition.get_closest_marker("physics_case")
    assert marker, f"{metafunc.function.__name__}: mark it with @pytest.mark.physics_case('<case id>')"
    case_id = marker.args[0]
    _sync_check(metafunc.config)
    mode, backend = _mode(metafunc.config), PU.current_backend()
    video = metafunc.config.getoption("--physics-video", default=False)
    params = []
    only = metafunc.config.getoption("--physics-backends", default=None)
    only = {b.strip() for b in only.split(",") if b.strip()} if only else None
    for c in PU.load_configs(case_id):
        if only is not None:
            if c.backend not in only:
                continue
        elif mode == "regression" and c.backend != backend:
            continue  # the PhysX reference (or another backend) runs in full mode only
        marks = [pytest.mark.physics]
        if c.expect == "fail":
            marks.append(pytest.mark.physics_negative_control)
            if mode == "regression":
                marks.append(pytest.mark.skip(reason=f"negative control ({c.why}): --physics-mode=full"))
        elif c.expect == "info":
            marks.append(pytest.mark.physics_info)
            if mode == "regression":
                marks.append(pytest.mark.skip(reason=f"not a gate ({c.why}): --physics-mode=full"))
        if c.video:
            marks.append(pytest.mark.physics_video)
            if not video:
                marks.append(pytest.mark.skip(reason="rendered-video configuration (not a gate): --physics-video"))
        params.append(pytest.param(c, id=c.id, marks=marks))
    if not params:
        params = [
            pytest.param(
                None,
                id=f"{backend}-none",
                marks=pytest.mark.skip(reason=f"plans/{case_id}.yaml has no configuration for backend {backend}"),
            )
        ]
    metafunc.parametrize("physics_config", params)


@pytest.fixture(scope="session")
def physics_out(request, tmp_path_factory):
    opt = request.config.getoption("--physics-out", default=None)
    out = Path(opt).resolve() if opt else tmp_path_factory.getbasetemp() / "physics"
    out.mkdir(parents=True, exist_ok=True)
    request.config.stash[_OUT_KEY] = out
    return out


@pytest.fixture(scope="session")
def physics_overrides(request):
    out = {}
    for item in request.config.getoption("--physics-param", default=[]) or []:
        k, v = item.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


@pytest.fixture(scope="session")
def run_case(physics_out):
    """run_case(case_id, params, backend=None) -> run record ({verdict, result (result.json), dir, ...}): one run in a
    subprocess through _lib/runner.py, under the GPU lock and the resource caps."""

    def _run(case_id, params, backend=None, out_dir=None, timeout_s=3600):
        backend = backend or PU.current_backend()
        return PU.run_case(case_id, params, backend, out_dir or physics_out / "adhoc" / case_id / backend, timeout_s)

    return _run


def _skipped(item):
    """The item is skipped by a mark (negative controls / info configs in regression mode, videos, cloth without
    the VBD backend): its configuration is not prefetched."""
    for m in item.iter_markers():
        if m.name == "skip":
            return True
        if m.name == "skipif":
            conds = list(m.args) + ([m.kwargs["condition"]] if "condition" in m.kwargs else [])
            if any(isinstance(c, bool) and c for c in conds):
                return True
    return False


@pytest.fixture(scope="session")
def physics_prefetch(request, physics_out, physics_overrides):
    """--physics-jobs N / --physics-batch K: run every configuration of the selected, not skipped tests up front
    through _lib.scheduler (PU.prefetch). Returns its timing report, or None in the default mode."""
    jobs = request.config.getoption("--physics-jobs", default=1)
    batch = request.config.getoption("--physics-batch", default=1)
    if jobs <= 1 and batch <= 1:
        return None
    configs, seen = [], set()
    for item in request.session.items:
        callspec = getattr(item, "callspec", None)
        config = callspec.params.get("physics_config") if callspec else None
        if config is None or _skipped(item) or PU.config_key(config) in seen:
            continue
        seen.add(PU.config_key(config))
        configs.append(config)
    if not configs:
        return None
    capman = request.config.pluginmanager.getplugin("capturemanager")
    tr = request.config.pluginmanager.getplugin("terminalreporter")

    def log(msg):  # progress on the terminal while pytest captures output (the scheduler serialises the calls)
        if capman is None or tr is None:
            return PU._notify(msg)
        with capman.global_and_fixture_disabled():
            tr.write_line(f"[physics] {msg}")
            tr.flush()  # also when the output goes to a file

    log(f"running {len(configs)} configurations up front: --physics-jobs {jobs} --physics-batch {batch}")
    report = PU.prefetch(configs, physics_out, physics_overrides, jobs=jobs, batch=batch, log=log)
    request.config.stash[_PREFETCH_KEY] = report
    return report


@pytest.fixture
def run_config(physics_out, physics_overrides, physics_prefetch):
    """run_config(physics_config) -> run records of that configuration (repeat policy of run_suite); with
    --physics-jobs / --physics-batch, the records the up-front run produced."""
    return lambda config: PU.run_config(config, physics_out, physics_overrides)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not PU.REPORT:
        return
    tr = terminalreporter
    tr.section("physics runs")
    width = max(len(r["test"]) for r in PU.REPORT)
    for r in PU.REPORT:
        tr.line(f"{r['test']:{width}s}  expect {r['expect']:4s}  verdicts {','.join(r['verdicts'])}")
    tr.line(f"outputs: {config.stash.get(_OUT_KEY, None)}")
    rep = config.stash.get(_PREFETCH_KEY, None)
    if rep:
        tr.line(
            f"up-front run (--physics-jobs {rep['jobs']} --physics-batch {rep['batch']}): {rep['n_runs']} runs in "
            f"{rep['wall_s'] / 60:.1f} min wall time (sum of process times {rep['sum_process_s'] / 60:.1f} min); "
            f"GPU memory peak {rep['gpu_used_peak_mb']} of {rep['gpu_total_mb']} MB; timing: _timing.json in the outputs"
        )
