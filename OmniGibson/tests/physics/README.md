# Physics tests (`tests/physics`)

These tests check that OmniGibson's physics backends give physically sensible results for what BEHAVIOR tasks need:
objects at rest, stacking, friction, drops, articulated doors and drawers, grasping, water in containers, grains,
cloth, particle predicates (Filled, Covered, ...), whole scenes and task initial states. They were written for the
PhysX -> Newton migration: Newton is the backend under test, PhysX is the reference.

How a test works:

1. A **case** (`cases/<case>.py`) builds a small scripted scene, runs it, and measures it.
2. A **plan** (`plans/<case>.yaml`) lists the configurations to run: backend, parameters, expected outcome.
3. The measurements are judged against the rules in **`thresholds.yaml`** (each rule: metric, threshold, why).

Every configuration runs in its own subprocess, so a crash or hang in one cannot affect the others (with
`--physics-batch`, configurations of one case may share one; see "Running faster").

## Quick start

Run from `OmniGibson/`. The backend is chosen with environment variables, as for the other tests.

```bash
export OMNIGIBSON_HEADLESS=1
export OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=none OMNIGIBSON_DEVICE=cuda   # Newton
# (leave these unset for PhysX, OmniGibson's default)

pytest tests/physics                                   # everything (several hours)
pytest tests/physics/test_physics_rigid.py             # one file
pytest tests/physics/test_physics_rigid.py -k r4_drop  # one case
pytest "tests/physics/test_physics_rigid.py::test_r1_rest[newton-support=table]"   # one configuration
```

Test ids are `<backend>-<param>=<value>-...` (`newton-default` when the plan sets no parameter).
`pytest tests/physics --collect-only -q` lists them all.

## Running less, or running faster

| option | what it does |
|---|---|
| `-k <expr>` | standard pytest selection, e.g. `-k "r1_rest and not kit"` |
| `--physics-backends newton` | only these backends (comma list) |
| `--physics-param KEY=VALUE` | override a case parameter in every run (YAML value); repeatable |
| `--physics-mode regression` / `full` | default `regression`: the backend under test only, repeats only when a run is not decisive. `full`: also the PhysX reference, negative controls and information configurations (see below) |
| `--physics-video` | also run the rendered-video configurations (they never gate) |
| `--physics-out <dir>` | where the run outputs go (default: a pytest tmp dir, printed at the end) |
| `--physics-jobs N` | run up to N simulations at once (see "Running faster") |
| `--physics-batch K` | up to K configurations of one case in one simulator process (see "Running faster") |
| `--physics-sync warn\|fail\|off` | compare this copy with `physics_suite/` when that checkout sits next to the repo (default `warn`) |

Useful case parameters for `--physics-param` (each case lists all of its parameters in its `@case(defaults=...)`):

| parameter | cases | example |
|---|---|---|
| `objects` | `b2_robot_grasp`, `r4_drop` | `objects=[apple]`: test one object only |
| `tries` | `b2_robot_grasp` | `tries=1`: one grasp per object instead of 5 |
| `object`, `joint` | `r5_articulation`, `r7_grasp_hold` | which object / joint |
| `task` | `i2_task_init` | `task=sorting_books_on_shelf` |
| `duration` | most cases | `duration=12`: a shorter run for a quick smoke check (some rules need the full length) |
| `seed` | cases with random placement | `seed=3` |

Example: one grasp of the apple on Newton only:

```bash
pytest tests/physics/test_physics_robot.py -k b2_robot_grasp --physics-backends newton \
  --physics-param "objects=[apple]" --physics-param tries=1
```

The slowest cases on Newton (one RTX 4090) are `b2_robot_grasp` (about 25-30 min per configuration),
`i2_task_init` (up to 35 min for `sorting_vegetables`) and `f1_static_container` (about 6 min per configuration).
By default pytest runs one simulation at a time.

## Running faster (`--physics-jobs`, `--physics-batch`)

```bash
pytest tests/physics --physics-jobs 4 --physics-batch 8      # what the daily Newton run on a 24 GB RTX 4090 uses
```

With either option above 1, every configuration of the selected tests (after `-k`, `--physics-backends`, the mode's
skips) runs first, through `_lib/scheduler.py` (the same scheduler as `physics_suite/run_suite.py --jobs / --batch`);
then each test checks its results exactly as in the default mode. The runs, their parameters, the repeat rule and the
verdicts are the same; only when and where they run changes:

- `--physics-jobs N`: up to N simulator processes at once, the longest expected first. Each gets its own 1/N of 90%
  of the CPU cores and of the free memory (minus 20% of the total). A run starts only while the GPU stays under 85%
  of its memory, using `perf_hints.json` (past GPU memory and wall time per configuration, updated with what each
  configuration really used during the session; it never affects a result). A run that still fails on a CUDA
  allocation is queued again once, to start when the GPU is free enough; a run that times out next to other jobs is
  queued again once to run with the machine to itself (the other jobs finish first, nothing else starts meanwhile).
  The session holds the GPU lock throughout.
- `--physics-batch K`: up to K configurations of one case share one simulator process, which saves the simulator
  start-up for each of them. Between configurations the runner clears the scene and restores what a case may change
  and a fresh process would have at its default (every macro, `gm` included, NewtonBackend class attributes, the RNG
  states); the cases that load a full house, a robot or cuRobo, or that keep state the runner cannot restore,
  always run alone (`NO_BATCH_CASES` in `_lib/suite_policy.py`), and so does every rendered-video configuration. A
  configuration left without a result in a shared process runs again alone.
- The scheduler's timing report (wall time, per-run seconds, GPU memory peak) is written to `_timing.json` in the
  outputs and summarised at the end of the pytest output.
- `-x` / `--maxfail` stop the checks early, not the up-front runs.

## What each file tests

| file | case | what must hold |
|---|---|---|
| `test_physics_rigid.py` | `r1_rest` | objects resting on a table stay put: no drift, spin, jitter or sinking |
| | `r2_stack` | stacked boxes and nested bowls stay stacked at rest |
| | `r3_friction` | a box on an incline holds below atan(mu), slides above it (onset within 2 deg), no creep |
| | `r4_drop` | an object dropped 0.5 m does not sink into the table, gains no energy, comes to rest |
| | `r9_soft_tagged` | "soft body" objects simulated as rigid (dough, bread, ...) rest like R1 |
| `test_physics_articulation.py` | `r5_articulation` | drawers / doors driven into their limits 20 times: no overshoot, Open right at both ends |
| | `r6_inside` | a bowl placed in a cabinet stays Inside, every time |
| | `r7_grasp_hold` | an object squeezed between two fingers and held 10 s slips <= 1 cm |
| | `r8_attached` | an attached part stays on its carried parent and breaks off only above the break force |
| `test_physics_fluid.py` | `f0_slab_penetration` | water resting on a fixed slab does not pass through it, however thin |
| | `f1_static_container` | a pre-filled pot / bowl keeps its water, its level and Filled |
| | `f3_pour` | water poured into a pot stays in it; every particle accounted for |
| | `f4_tilt_pour` | a tilted pot starts spilling at the angle geometry predicts |
| | `f4b_carry` | in an accelerated pot the water surface tilts by atan(a/g) |
| | `f5_water_weight` | the water's weight shows up in the force on the pot's support |
| | `f6_transfer` | pouring from one container into another moves >= 90% of the water |
| | `f7_faucet` | a running faucet gives a steady stream a container can catch |
| | `p1_particle_add_remove` | adding / removing particles leaves the other particles' velocities unchanged |
| `test_physics_granular.py` | `g1_repose` | poured grains form a pile at the angle of repose |
| | `g1_static_container` | a pot pre-filled with rice keeps it and keeps Filled |
| | `m1_diced` | diced food in a bowl: count conserved, masses positive, no creep |
| | `x3_water_rice` | water and rice in one pot: stable, both counts conserved |
| `test_physics_cloth.py` | `c1_rest` | cloth lying on a table does not sink, jitter, stretch or slide off |
| | `c2_hang` | cloth hanging from two corners stretches <= 3% |
| | `c3_drape` | cloth dropped over a table edge settles; Draped / Overlaid are right and stable |
| | `c4_fold` | a cloth folded in half is Folded and stays folded |
| | `c5_grasp` | a two-finger pinch lifts and holds a towel without slipping |
| | `c6_inside` | a towel in a drawer pushed shut: no explosion, Inside, the drawer closes |
| | `x1_soak` | a towel absorbs only water that actually touches it |
| | `x2_wipe` | wiping a wet table removes the water; none goes through the table |
| `test_physics_predicates.py` | `s1_filled_calibration` | Filled is true exactly above 20% of the interior volume |
| | `s2_count_threshold` | Contains / Covered with 0, 1, 5, 50 particles match the geometry |
| | `s3_flicker` | with nothing moving, no predicate changes value |
| `test_physics_visual_particles.py` | `d1_dust_follow` | dust on a carried plate moves with it; Covered stays true |
| | `d2_dust_wipe` | a wiper removes the dust it passes over, and only that dust |
| | `d3_covered_threshold` | Covered is true exactly from the particle-count threshold on |
| `test_physics_robot.py` | `b1_robot_stand` | R1Pro stands still, drives 1 m and turns 90 deg as commanded |
| | `b2_robot_grasp` | R1Pro grasps and lifts objects with the action primitives; they do not slip |
| `test_physics_scene.py` | `i1_scene_rest` | a full room left alone for 30 s stays as loaded |
| | `i2_task_init` | the :init conditions of challenge task instances hold after 10 s |

The cloth tests need the Newton VBD cloth (on main since #2400). On an older checkout they are skipped.

## Reading a result

Each plan entry says what is expected of its configuration:

- `expect: pass` (default): a **gate**. The configuration must pass.
- `expect: fail` with `fail_rules: [ids]`: a **negative control**. The test is deliberately broken (e.g. a table with
  no collision), and the rules must catch it. This checks that the test can fail at all.
- `expect: info`: reported only, never gates (e.g. rendered videos, parameter sweeps).

Outcome of a gate over its repeats (FLAKY when the repeats disagree, otherwise the worst):

| verdict | test outcome |
|---|---|
| PASS | passed |
| XFAIL | xfailed: a known backend gap (`xfail` in `thresholds.yaml`), reason shown |
| FAIL | **failed**: the message lists each failed rule, observed vs threshold (also a failed H rule: NaN, explosion, test apparatus) |
| XPASS | **failed** (strict): a known gap no longer fails; remove its `xfail` |
| INVALID | **failed**: the scene was not built as intended (a test problem, not physics) |
| ERROR | **failed**: the case crashed, a gated metric is missing, or a param is unknown (a test bug) |
| NOT_MEASURED | **failed**: the requirement could not be measured (e.g. no samples in the window) |
| UNJUDGED | **failed**: no G rule applied, so no requirement was checked (mark such a configuration `expect: info`) |
| FLAKY | **failed**: the repeats disagree |

A negative control passes only if every run fails at least one of its `fail_rules` (CAUGHT). It is xfailed
(NOT_INFORMATIVE) when those rules also fail without the break because they are known gaps on this backend. It fails
otherwise. An information configuration always passes; its verdict is reported.

A failure message lists each failed rule with the observed value and the threshold:

```
verdict FAIL
run r0: FAIL  (95 s)  <dir>/r1_rest/r1_rest/main_newton/supporttable/r0
    G1 (G) metrics.max_drift_mm = 3.2, needs <= 1.0
```

Rule levels: `H` hard invariant (NaN, particle count, test apparatus), `G` the requirement, `I` information only. A
metric the case could not measure is stored as `{"not_measured": "<reason>"}`; a rule on it fails unless the rule
says `if_not_measured: info`. Open the run's `run.log` for the simulator output and its videos to see what happened.

## Repeats (`--physics-mode`)

- `regression` (default): one run per configuration. It is repeated (up to the plan's `repeat`) only when the first
  run is not decisive: a G rule within 25% of its threshold (for `in` bands: of the half-width, from the nearest
  edge; a passing `==` rule or a passing rule with a zero threshold, such as an event count at 0, is never decisive),
  or the run was ERROR / INVALID / NOT_MEASURED, or the plan says `repeat_policy: always`. Negative controls,
  information configurations and rendered-video configurations are skipped.
- `full`: every backend in the plans, the negative controls and the information configurations, with the same repeat
  rule. `PHYSICS_SUITE_FULL_REPEATS=1` runs every repeat.

Note: Newton is not bitwise repeatable for rigid bodies (two identical runs can end in slightly different states);
PhysX rigid runs are. The thresholds and the repeat rule allow for this.

## Outputs

One directory per case under `--physics-out`, in the layout of physics_suite's results (so its dashboard can read it):

```
<dir>/<case>/plan.yaml, meta.yaml, summary.json
<dir>/<case>/<case>/main_<backend>/<params>/r<repeat>/result.json, run.log, final.png, particles.mp4, rgb.mp4, state.npz
```

`result.json` holds the measured metrics, the validity checks, every judged rule (observed value, threshold, passed)
and the verdict. The end of the pytest output lists every run and its verdict ("physics runs").

## GPU, memory and CPU

- Runs of different sessions never overlap on the GPU: every run takes a file lock
  (`~/.cache/omnigibson/physics_gpu.lock`, or `$OMNIGIBSON_PHYSICS_GPU_LOCK`), so a test may wait for another physics
  run to finish. With `--physics-jobs N` the session holds the lock and runs up to N simulations itself.
- Each run is capped at the available memory minus 20% of the total, with no swap, on 90% of the CPU cores, at
  `nice 10` (through `systemd-run --user --scope`; set `OMNIGIBSON_PHYSICS_LIMITS=0` where that is not available).
- A run does not start below a memory floor (7 GB when Kit renders, 6 GB otherwise; heavy plan entries set
  `memory_mb`, and `PHYSICS_SUITE_MEMORY_FLOOR_MB` overrides it). It waits for memory (`PHYSICS_SUITE_MEMORY_WAIT_S`,
  default 1800 s) and then reports INSUFFICIENT_MEMORY.
- A run that times out is killed together with everything it started before the GPU lock is released.
- The cap and the peak memory are recorded in `result.json` (`resources`).

## Where the code comes from

`_lib/`, `cases/`, `plans/`, `thresholds.yaml` and `perf_hints.json` are generated from `physics_suite/` (a working directory outside
this repo that also holds `run_suite.py` and the results dashboard) by `physics_suite/tools/sync_to_repo.py`. Do not
edit them here; edit the source and sync. `conftest.py`, `physics_utils.py`, the `test_*.py` files and this README are
maintained here.
