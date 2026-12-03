# Physics tests (`tests/physics`)

Checks that OmniGibson's physics backends (Newton, with PhysX as the reference) give physically sensible results for
what BEHAVIOR tasks need: objects at rest, water in containers, cloth, grains, predicates such as Filled.

Each test runs one *case* (a scripted scene, `cases/<case>.py`) in its own subprocess, measures it, and judges the
measurements against `thresholds.yaml`. The configurations of a case (backend, parameters) come from
`plans/<case>.yaml`.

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

The cloth tests are skipped unless the OmniGibson under test has the Newton VBD cloth of PR #2400
(`NewtonBackend._CLOTH_DEFAULT_TRI_KE`); run them from a PR #2400 checkout.

## How to run

From `OmniGibson/`, with the backend chosen by environment variables (as for the other tests):

```bash
export OMNIGIBSON_HEADLESS=1
# Newton
OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=none OMNIGIBSON_DEVICE=cuda \
  pytest tests/physics/test_physics_rigid.py
# PhysX (OmniGibson's default backend)
pytest tests/physics/test_physics_rigid.py
# one configuration, shortened (any case param can be overridden)
pytest "tests/physics/test_physics_rigid.py::test_r1_rest[newton-support=table]" --physics-param duration=12
# by keyword / marker
pytest tests/physics -k "r1_rest and not kit"
pytest tests/physics --physics-video          # also the rendered-video configurations (never gates)
pytest tests/physics --physics-mode=full --physics-backends=newton   # full checks, Newton only (no PhysX reference)
pytest tests/physics/test_physics_rigid.py -k r1_rest   # one case (standard pytest selection)
```

Test ids are `<backend>-<param>=<value>-...` (`newton-default` when the plan sets nothing).

Runs never overlap on the GPU: every run takes a file lock (`~/.cache/omnigibson/physics_gpu.lock`, or
`$OMNIGIBSON_PHYSICS_GPU_LOCK`), so a test may wait for another physics run to finish. Each run is capped at the
memory available minus 20% of the total, no swap, 90% of the CPU cores, `nice 10` (through `systemd-run --user
--scope`; set `OMNIGIBSON_PHYSICS_LIMITS=0` where that is not available). A run never starts below a memory floor
(7 GB when Kit renders, 6 GB otherwise; the heavy plan entries (B2 PhysX, I1 / I2 PhysX) set `memory_mb: 9500`; the entry's `memory_mb` or `PHYSICS_SUITE_MEMORY_FLOOR_MB` override it): it waits for memory
(`PHYSICS_SUITE_MEMORY_WAIT_S`, default 1800 s) and then reports INSUFFICIENT_MEMORY. A run that times out is killed
with everything it started before the GPU lock is released. The cap and the peak memory are in `result.json`
(`resources`).

At session start the copy is compared with `physics_suite/` when that checkout sits next to the repo
(`--physics-sync warn|fail|off`, default warn).

## Two modes (`--physics-mode`)

- `regression` (default): the backend under test only, one run per configuration. A configuration is repeated (up to
  its plan's `repeat`) only when the first run is not decisive: a G rule within 25% of its threshold (for `in` bands:
  of the half-width, from the nearest edge; a passing `==` rule or a passing rule with a zero threshold, such as an
  event count at 0, is never decisive), or the run was ERROR / INVALID / NOT_MEASURED, or the plan says
  `repeat_policy: always`. Negative controls, information configurations and rendered-video configurations are
  collected but skipped.
- `full`: every backend in the plans (Newton and the PhysX reference), the negative controls and the information
  configurations, with the same repeat rule. `PHYSICS_SUITE_FULL_REPEATS=1` runs every repeat.

## Outputs

`--physics-out <dir>` (default: a pytest tmp dir, printed at the end) holds one directory per case in the layout of
physics_suite's results (so its dashboard can read it):

```
<dir>/<case>/plan.yaml, meta.yaml, summary.json
<dir>/<case>/<case>/main_<backend>/<params>/r<repeat>/result.json, run.log, final.png, particles.mp4, rgb.mp4, state.npz
```

`result.json` has the measured metrics, the validity checks, every judged rule (observed value, threshold, passed)
and the verdict. The end of the pytest output lists every run and its verdicts ("physics runs").

## Reading a result

Every configuration's expectation is in its plan entry: `expect: pass` (default, a gate), `expect: fail` with
`fail_rules: [ids]` (a negative control), or `expect: info` (reported only). The outcome over the repeats is computed
by `_lib/suite_policy.py` (`group_outcome`), the same code `physics_suite/run_suite.py` uses.

Gating configuration (`expect: pass`), verdict over its repeats (FLAKY when the repeats fall in different classes:
pass / xfail / xpass / unjudged / not-pass; otherwise the worst):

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

Negative control (`expect: fail`): passed only if EVERY run fails at least one of its `fail_rules` (CAUGHT); xfailed
(NOT_INFORMATIVE) when the target rules fail only where they are known gaps on this backend (they fail without the
break too); failed otherwise (missed, crashed, invalid, test apparatus failed). Information configuration
(`expect: info`): always passes, verdict reported.

A metric the case could not measure is stored as `{"not_measured": "<reason>"}`; a rule on it fails by default
(`if_not_measured: fail`), or is reported only with `if_not_measured: info`.

A failure message looks like

```
verdict FAIL
run r0: FAIL  (95 s)  <dir>/r1_rest/r1_rest/main_newton/supporttable/r0
    G1 (G) metrics.max_drift_mm = 3.2, needs <= 1.0
```

Rule levels: `H` hard invariant (NaN, particle count), `G` the requirement, `I` information only. Open `run.log` for
the simulator output and the videos to see what happened.

## Where the code comes from

`_lib/`, `cases/`, `plans/` and `thresholds.yaml` are generated from `physics_suite/` (outside this repo) by
`physics_suite/tools/sync_to_repo.py`; do not edit them here. `conftest.py`, `physics_utils.py`, the `test_*.py` files
and this README are maintained here.
