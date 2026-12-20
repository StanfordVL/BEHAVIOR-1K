# Generated from physics_suite/cases/_rigid_extra.py by tools/sync_to_repo.py; edit the source.
# source sha256: 97668379e9f4b59e
"""Helpers shared by the R3-R7 cases (friction readout, mass properties, Newton internals). Not a case.

Everything that touches backend internals returns None / {"error": ...} instead of raising: diagnostics must never
fail a run.
"""

import math

import torch as th


def backend_name():
    from omnigibson.macros import gm

    return gm.PHYSICS_BACKEND


def quat_axis_angle(axis, angle_rad):
    """(x, y, z, w) quaternion for a rotation of @angle_rad about unit @axis."""
    s = math.sin(angle_rad / 2)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle_rad / 2))


def quat_to_mat(q):
    x, y, z, w = [float(v) for v in q]
    return th.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _newton_backend():
    import omnigibson as og

    b = og.sim.physics_backend
    return b if hasattr(b, "_path_body_map") else None


def newton_body_indices(obj):
    """Newton body indices of every link of @obj (empty if not Newton / not found)."""
    b = _newton_backend()
    if b is None:
        return []
    pre = obj.prim_path + "/"
    return sorted({int(i) for p, i in b._path_body_map.items() if p == obj.prim_path or p.startswith(pre)})


def usd_friction(obj):
    """Physics materials bound to @obj's collision meshes: [{mesh, static, dynamic, combine}] (None = unbound)."""
    out = []
    for lname, link in obj.links.items():
        for mname, mesh in link.collision_meshes.items():
            rec = {"link": lname, "mesh": mname, "static": None, "dynamic": None, "combine": None, "material": None}
            try:
                mat = mesh.get_applied_physics_material()
                if mat is not None:
                    prim = mat.prim if hasattr(mat, "prim") else mat.prim_path
                    if isinstance(prim, str):
                        import omnigibson as og

                        prim = og.sim.stage.GetPrimAtPath(prim)
                    rec["material"] = str(prim.GetPath())
                    for key, attr in (
                        ("static", "physics:staticFriction"),
                        ("dynamic", "physics:dynamicFriction"),
                        ("combine", "physxMaterial:frictionCombineMode"),
                    ):
                        a = prim.GetAttribute(attr)
                        v = a.Get() if a and a.IsValid() else None
                        rec[key] = float(v) if isinstance(v, (int, float)) else (str(v) if v is not None else None)
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)
            out.append(rec)
    return out


def newton_shape_mu(obj):
    """Friction (shape_material_mu) of every Newton collision shape attached to @obj's bodies, and what MuJoCo uses
    (geom_friction[:, 0] of the converted geoms, when the mapping is available)."""
    b = _newton_backend()
    if b is None:
        return None
    try:
        m = b._model
        bodies = set(newton_body_indices(obj))
        mu = m.shape_material_mu.numpy()
        sb = m.shape_body.numpy()
        flags = m.shape_flags.numpy() if hasattr(m, "shape_flags") else None
        import newton

        coll = int(newton.ShapeFlags.COLLIDE_SHAPES)
        shapes = [i for i in range(len(mu)) if int(sb[i]) in bodies and (flags is None or int(flags[i]) & coll)]
        out = {"bodies": sorted(bodies), "shapes": shapes, "mu": [float(mu[i]) for i in shapes]}
        try:
            solver = b._get_mujoco_solver()
            g2s = solver.mjc_geom_to_newton_shape.numpy().reshape(-1)
            gf = (
                solver.mjw_model.geom_friction.numpy().reshape(-1, solver.mjw_model.geom_friction.shape[-1], 3)[0]
                if solver.mjw_model.geom_friction.ndim == 2
                else solver.mjw_model.geom_friction.numpy()[0]
            )
            out["mujoco_geom_mu"] = [float(gf[g, 0]) for g in range(len(g2s)) if int(g2s[g]) in set(shapes)]
        except Exception as e:  # noqa: BLE001
            out["mujoco_error"] = repr(e)
        return out
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def newton_ground_mu():
    b = _newton_backend()
    if b is None:
        return None
    try:
        m = b._model
        mu = m.shape_material_mu.numpy()
        sb = m.shape_body.numpy()
        return sorted({float(mu[i]) for i in range(len(mu)) if int(sb[i]) == -1})
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def mass_props(link):
    """(mass kg, com in link frame (3,), inertia about the com in the link frame (3, 3) or None)."""
    mass = float(link.mass)
    com = link.center_of_mass.float().cpu().reshape(3)
    inertia = None
    b = _newton_backend()
    try:
        if b is not None:
            idx = b._path_body_map.get(link.prim_path)
            if idx is not None:
                inertia = th.as_tensor(b._model.body_inertia.numpy()[idx]).float().reshape(3, 3)
        else:
            view = link._rigid_prim_view
            if hasattr(view, "get_inertias"):
                inertia = th.as_tensor(view.get_inertias()).float().reshape(-1)[:9].reshape(3, 3).cpu()
    except Exception:  # noqa: BLE001
        inertia = None
    return mass, com, inertia


def com_world(link, com_local):
    p, q = link.get_position_orientation()
    return p.float().cpu() + quat_to_mat(q.float().cpu()) @ com_local


def make_env_fine(step_hz=120):
    """_lib.scene.make_env with og.sim.step() = one physics step (action and rendering frequency = physics
    frequency, default 120 Hz instead of 30 Hz), so fast events (impacts) are sampled at every physics step."""
    import os

    import omnigibson as og
    from omnigibson.macros import gm

    phys = int(os.environ.get("PHYSICS_SUITE_PHYSICS_FREQ") or gm.DEFAULT_PHYSICS_FREQ)
    hz = min(int(step_hz), phys)
    env_cfg = {"physics_frequency": phys, "action_frequency": hz, "rendering_frequency": hz}
    if os.environ.get("OMNIGIBSON_DEVICE"):
        env_cfg["device"] = os.environ["OMNIGIBSON_DEVICE"]
    env = og.Environment(configs=[{"scene": {"type": "Scene"}}, {"env": env_cfg}])
    og.sim.stop()
    return env
