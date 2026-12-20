# Generated from physics_suite/framework/kit_fluid_patch.py by tools/sync_to_repo.py; edit the source.
# source sha256: d626bb103afd43f5
"""Prototype fix (test-side monkeypatch, repo untouched): render Newton fluid/granular particles in Kit.

Problem: with gm.PHYSICS_BACKEND="newton" and gm.RENDER_BACKEND="kit", fluid particles are invisible. Newton keeps
them only in memory (NewtonParticleInstancer has no USD prim), and NewtonBackend.sync_to_render_layer() only pushes
rigid-body poses to Kit. Newton's own viewers (gl/ovrtx) draw fluids from the model state; Kit only draws USD/Fabric.

Prototype: after every sync_to_render_layer(), mirror each fluid instancer into a UsdGeom.PointInstancer (one sphere
prototype of the particle radius, child of the instancer so Hydra doesn't draw it on its own) and write the
current particle positions. The sphere gets the system's OmniSurface material preset (what PhysX binds to its
prototypes), falling back to a plain blue preview material. This mirrors PhysX's default (non-HQ) look: particles
drawn as shaded spheres. Enable with run param ``kit_fluid_patch=true``.

MODE selects the look (run param ``kit_fluid_mode``):
    beads    particles as spheres (diagnostic: every leaked droplet is visible)
    surface  the surface Newton reconstructs from the particles (NewtonBackend.get_fluid_surface_meshes(), the same
             mesh the gl viewer draws) as a UsdGeom.Mesh with the system's water material: looks like a liquid
    both     surface plus beads
"""

import time

MODE = "beads"
STATS = {"frames": 0, "write_ms": 0.0, "instancers": {}, "material": {}, "errors": []}


def _bind_material(system, prim_path, color_fallback=(0.1, 0.45, 0.95)):
    """Bind the system's OmniSurface preset (ClearWater for water) to @prim_path; plain preview material fallback."""
    import omnigibson as og
    from pxr import Gf, Sdf, UsdShade

    stage = og.sim.stage
    try:
        get_tmpl = getattr(system, "_get_particle_material_template", None)
        if get_tmpl is None:
            raise RuntimeError("system has no material template")
        material = get_tmpl()
        if not material.loaded:
            material.load()
        material.bind(prim_path)
        return f"preset:{getattr(system, '_material_mtl_name', None)}"
    except Exception as e:  # noqa: BLE001
        with og.sim.editing_usd():
            mpath = f"{prim_path}_preview_mat"
            mat = UsdShade.Material.Define(stage, mpath)
            shader = UsdShade.Shader.Define(stage, f"{mpath}/shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            color = tuple(float(c) for c in getattr(system, "color", color_fallback))[:3]
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.05)
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.6)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(prim_path)).Bind(mat)
        return f"fallback preview material ({e!r})"


def _ensure_surface(instancer_path, system):
    import omnigibson as og
    from pxr import UsdGeom

    stage = og.sim.stage
    path = f"{instancer_path}_kit_surface"
    prim = stage.GetPrimAtPath(path)
    if prim.IsValid():
        return UsdGeom.Mesh(prim)
    with og.sim.editing_usd():
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr().Set(True)
    STATS["material"][path] = _bind_material(system, path)
    return mesh


# chosen 2026-12-02 by eye (kernel 7 cm bulged through walls); run params kit_fluid_kernel (m),
# kit_fluid_surface_voxel (m): tighter than the backend's
SURFACE_OVERRIDES = {"kernel": 0.015, "voxel": 0.005}
EXTRAPOLATE = False  # run param kit_fluid_extrapolate; True = backend default (surface pushed into colliders)


def _surface_meshes(backend):
    """Like NewtonBackend.get_fluid_surface_meshes(), but by default WITHOUT extrapolating the field into colliders:
    with it, particles embedded in a thin pot wall make the water surface wrap the pot's outside."""
    if EXTRAPOLATE and not SURFACE_OVERRIDES:
        return backend.get_fluid_surface_meshes()
    if not backend._mpm_in_place:
        return {}
    mpm = backend._solver.solver("mpm") if hasattr(backend._solver, "solver") else backend._solver
    cache = STATS.setdefault("_surface_cache", {})
    if cache.get("solver") is not mpm:
        cache.clear()
        cache["solver"] = mpm
    meshes = {}
    for instancer_path, (start, end) in backend._path_fluid_particle_map.items():
        if end <= start:
            continue
        if instancer_path not in cache:
            kwargs = dict(backend._FLUID_SURFACE_KWARGS)
            voxel = SURFACE_OVERRIDES.get("voxel", backend._FLUID_SURFACE_VOXEL_SIZE)
            if "kernel" in SURFACE_OVERRIDES:
                kwargs["kernel_radius"] = SURFACE_OVERRIDES["kernel"]
            STATS["surface_params"] = {"voxel": voxel, "kernel_radius": kwargs["kernel_radius"]}
            cache[instancer_path] = mpm.create_particle_surface(voxel_size=voxel, **kwargs)
        mesh = mpm.extract_particle_surface(
            backend._state_0, cache[instancer_path], extrapolate_into_colliders=EXTRAPOLATE
        )
        v, i, n = mesh.to_arrays()
        meshes[instancer_path] = None if v is None else (v, i, n)
    return meshes


def _sync_surfaces(backend):
    from pxr import UsdGeom, Vt

    meshes = _surface_meshes(backend)
    for instancer_path, instancer in list(backend._fluid_instancers.items()):
        mesh = meshes.get(instancer_path)
        usd = _ensure_surface(instancer_path, instancer.system)
        if mesh is None:
            usd.GetPrim().GetAttribute("visibility").Set(UsdGeom.Tokens.invisible)
            continue
        v, i, n = (a.numpy() for a in mesh)
        v = v.reshape(-1, 3).astype("float32")
        i = i.reshape(-1).astype("int32")
        usd.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v))
        usd.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(i))
        usd.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy((i[: len(i) // 3] * 0 + 3).astype("int32")))
        if n is not None:
            usd.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(n.reshape(-1, 3).astype("float32")))
            usd.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        usd.GetPrim().GetAttribute("visibility").Set(UsdGeom.Tokens.inherited)
        STATS.setdefault("surface_tris", {})[instancer_path] = int(len(i) // 3)


def _ensure_instancer(backend, instancer_path, system):
    import omnigibson as og
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    stage = og.sim.stage
    path = f"{instancer_path}_kit_render"
    prim = stage.GetPrimAtPath(path)
    if prim.IsValid():
        return UsdGeom.PointInstancer(prim)
    with og.sim.editing_usd():
        inst = UsdGeom.PointInstancer.Define(stage, path)
        proto = UsdGeom.Sphere.Define(stage, f"{path}/prototypes/sphere")
        r = float(getattr(system, "particle_radius", 0.01))
        proto.GetRadiusAttr().Set(r)
        proto.GetExtentAttr().Set([Gf.Vec3f(-r, -r, -r), Gf.Vec3f(r, r, r)])
        inst.CreatePrototypesRel().SetTargets([proto.GetPath()])
    how = None
    try:
        get_tmpl = getattr(system, "_get_particle_material_template", None)
        if get_tmpl is None:
            raise RuntimeError("system has no material template")
        material = get_tmpl()
        if not material.loaded:
            material.load()
        material.bind(str(proto.GetPath()))
        how = f"preset:{getattr(system, '_material_mtl_name', None)}"
    except Exception as e:  # noqa: BLE001
        with og.sim.editing_usd():
            mpath = f"{path}/prototypes/water_preview"
            mat = UsdShade.Material.Define(stage, mpath)
            shader = UsdShade.Shader.Define(stage, f"{mpath}/shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            color = tuple(float(c) for c in getattr(system, "color", (0.1, 0.45, 0.95)))[:3]
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.15)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(proto.GetPrim()).Bind(mat)
        how = f"fallback preview material ({e!r})"
    STATS["material"][path] = how
    return inst


def _sync_fluids(backend):
    from pxr import Vt

    t0 = time.perf_counter()
    if MODE in ("surface", "both"):
        _sync_surfaces(backend)
    if MODE == "surface":
        STATS["frames"] += 1
        STATS["write_ms"] += 1000 * (time.perf_counter() - t0)
        return
    for instancer_path, instancer in list(backend._fluid_instancers.items()):
        pos = backend._get_fluid_positions(instancer_path)
        if pos is None:
            continue
        pos = pos.detach().float().cpu().numpy()
        inst = _ensure_instancer(backend, instancer_path, instancer.system)
        inst.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(pos))
        inst.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(pos[:, 0].astype("int32") * 0))
        STATS["instancers"][instancer_path] = int(pos.shape[0])
    STATS["frames"] += 1
    STATS["write_ms"] += 1000 * (time.perf_counter() - t0)


def install(mode="beads", extrapolate=False, kernel=None, surface_voxel=None):
    global MODE, EXTRAPOLATE
    EXTRAPOLATE = bool(extrapolate)
    if kernel is not None:
        SURFACE_OVERRIDES["kernel"] = float(kernel)
    if surface_voxel is not None:
        SURFACE_OVERRIDES["voxel"] = float(surface_voxel)
    if mode not in ("beads", "surface", "both"):
        raise ValueError(f"kit_fluid_mode must be beads|surface|both, got {mode!r}")
    MODE = mode
    STATS["mode"] = mode
    from omnigibson.physics_backends.newton_backend import NewtonBackend

    if getattr(NewtonBackend, "_kit_fluid_patch_installed", False):
        return
    orig = NewtonBackend.sync_to_render_layer

    def sync_to_render_layer(self):
        orig(self)
        if not self.sim.render_backend.needs_pose_updates or self._rebuilding or self._state_0 is None:
            return
        try:
            _sync_fluids(self)
        except Exception as e:  # noqa: BLE001  never break the physics run
            if len(STATS["errors"]) < 5:
                STATS["errors"].append(repr(e))

    NewtonBackend.sync_to_render_layer = sync_to_render_layer
    NewtonBackend._kit_fluid_patch_installed = True


def stats():
    s = {k: v for k, v in STATS.items() if not k.startswith("_")}
    s["write_ms_per_frame"] = s["write_ms"] / s["frames"] if s["frames"] else None
    return s
