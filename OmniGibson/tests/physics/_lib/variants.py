# Generated from physics_suite/framework/variants.py by tools/sync_to_repo.py; edit the source.
# source sha256: 7d2b9b1a979ea79e
"""Robustness variants (TEST_PLAN V-series) that must be applied before / at launch.

A variant is a dict of keys from the run's params:
    voxel=<m>        Newton MPM voxel size (overrides NewtonBackend._FLUID_VOXEL_SIZE in-process; repo untouched)
    physics_freq=<Hz> physics frequency (dt = 1/physics_freq); default OmniGibson 120 Hz
Backend (V4) and OmniGibson checkout are chosen by the orchestrator (env vars / PYTHONPATH), not here.
"""

import os


def apply_pre_launch(params, applied):
    if "physics_freq" in params:
        os.environ["PHYSICS_SUITE_PHYSICS_FREQ"] = str(int(params["physics_freq"]))
        applied["physics_freq"] = int(params["physics_freq"])


def apply_post_import(params, applied):
    from omnigibson.macros import gm

    # Kit doesn't draw Newton fluids on its own (see framework/kit_fluid_patch.py): on by default when rendering
    # with Kit on Newton; pass kit_fluid_patch=false to see the unpatched behaviour.
    if params.get("kit_fluid_patch", params.get("render") == "kit" and gm.PHYSICS_BACKEND == "newton"):
        from _lib import kit_fluid_patch

        kit_fluid_patch.install(
            mode=params.get("kit_fluid_mode", "beads"),
            extrapolate=params.get("kit_fluid_extrapolate", False),
            kernel=params.get("kit_fluid_kernel"),
            surface_voxel=params.get("kit_fluid_surface_voxel"),
        )
        applied["kit_fluid_patch"] = True

    if "voxel" in params:
        if gm.PHYSICS_BACKEND != "newton":
            applied["voxel"] = "ignored (not newton)"
            return
        from omnigibson.physics_backends.newton_backend import NewtonBackend

        if not hasattr(NewtonBackend, "_FLUID_VOXEL_SIZE"):
            applied["voxel"] = "ignored (NewtonBackend has no _FLUID_VOXEL_SIZE in this checkout)"
            return
        applied["voxel_default"] = NewtonBackend._FLUID_VOXEL_SIZE
        NewtonBackend._FLUID_VOXEL_SIZE = float(params["voxel"])
        applied["voxel"] = float(params["voxel"])


def current_voxel():
    try:
        from omnigibson.macros import gm

        if gm.PHYSICS_BACKEND == "newton":
            from omnigibson.physics_backends.newton_backend import NewtonBackend

            return float(NewtonBackend._FLUID_VOXEL_SIZE)
    except Exception:  # noqa: BLE001
        pass
    return None
