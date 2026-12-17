# Generated from physics_suite/framework/variants.py by tools/sync_to_repo.py; edit the source.
# source sha256: 3e7d419d187c28af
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
        default = float(NewtonBackend._FLUID_VOXEL_SIZE)
        voxel = float(params["voxel"])
        applied["voxel_default"] = default
        NewtonBackend._FLUID_VOXEL_SIZE = voxel
        applied["voxel"] = voxel
        # NewtonBackend derives these from the voxel size when the class is defined: scale them with it (keeping
        # whatever ratio this checkout uses), or they stay at the default voxel's values. _FLUID_PROJECTION_THRESHOLD
        # is kept: scaled with a coarser voxel it exceeds _FLUID_COLLIDER_THICKNESS (12.5 mm > 11 mm at 5 cm) and
        # particles get projected through thin container bases
        for name in ("particle_contact_slack", "_FLUID_SURFACE_VOXEL_SIZE"):
            if hasattr(NewtonBackend, name):
                value = getattr(NewtonBackend, name) * voxel / default
                setattr(NewtonBackend, name, value)
                applied[name] = value


def current_voxel():
    try:
        from omnigibson.macros import gm

        if gm.PHYSICS_BACKEND == "newton":
            from omnigibson.physics_backends.newton_backend import NewtonBackend

            return float(NewtonBackend._FLUID_VOXEL_SIZE)
    except Exception:  # noqa: BLE001
        pass
    return None
