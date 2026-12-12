# Generated from physics_suite/framework/__init__.py by tools/sync_to_repo.py; edit the source.
# source sha256: cea180c248e4e6d5
"""BEHAVIOR physics test suite framework (uses OmniGibson's public API only).

One run = one case x one variant x one backend x one OmniGibson checkout = one process (the simulator is a
per-process singleton, and macros such as the MPM voxel size or dt must be fixed before launch).

    _lib.runner   entry point of a single run (python -m _lib.runner --case ... --out ...)
    _lib.case     case registry and the Context handed to a case
    _lib.scene    env, objects, containers, validity checks
    _lib.particles particle generation, per-particle tracking, water-level metrics
    _lib.recorder frames -> diagnostic particle video + final image
    _lib.judge    thresholds.yaml -> per-rule results -> verdict
    _lib.variants robustness variants applied before launch (voxel size, dt)
"""

from _lib.case import NotMeasured, is_not_measured  # noqa: E402,F401  (_lib.NotMeasured)
