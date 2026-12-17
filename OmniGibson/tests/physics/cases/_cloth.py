# Generated from physics_suite/cases/_cloth.py by tools/sync_to_repo.py; edit the source.
# source sha256: d53ffb275641bfe7
"""Shared helpers for the C (cloth) and X (cloth + water) cases. Not a case itself (no @case).

Cloth on Newton exists only on BEHAVIOR-1K PR #2400 (VBD cloth): run these cases with the `pr2400` checkout.
On that branch the cloth particles live in the Newton state (world frame) while playing; the mesh's USD points are
not updated, so Kit (which renders the USD stage) does not see the cloth move. `sync_cloth_to_usd()` writes the
particles back into the USD points before a Kit frame is grabbed (test-side, for the video; it DOES change the
physics, see sync_cloth_to_usd), and every case also writes the renderer independent particle video (particles.mp4).
"""

import math

import torch as th

from _lib import rgb as RGB

CLOTHS = {
    "dishtowel": ("dishtowel", "dtfspn"),  # 15 x 21 cm hand towel
    "carpet": ("carpet", "ctclvd"),  # 78 x 122 cm rug (tests/conftest.py carpet: test_draped / test_overlaid)
}
# Newton cloth parameters on PR #2400 (class attributes of NewtonBackend), recorded in info and sweepable by param
STIFFNESS_PARAMS = {
    "tri_ke": "_CLOTH_DEFAULT_TRI_KE",  # stretch (membrane) stiffness
    "tri_ka": "_CLOTH_DEFAULT_TRI_KA",  # area stiffness
    "tri_kd": "_CLOTH_DEFAULT_TRI_KD",
    "edge_ke": "_CLOTH_DEFAULT_EDGE_KE",  # bending
    "edge_kd": "_CLOTH_DEFAULT_EDGE_KD",
    "soft_contact_ke": "_CLOTH_SOFT_CONTACT_KE",
    "vbd_iterations": "_CLOTH_VBD_ITERATIONS",
    "substeps": "_PARTICLE_SUBSTEPS",
}
# optional params of every cloth case (apply_cloth_overrides): declared with @case(..., accepts=CL.OVERRIDE_PARAMS)
OVERRIDE_PARAMS = tuple(f"cloth_{k}" for k in STIFFNESS_PARAMS)

# ---- private PR #2400 internals these helpers touch (review2 M11) ----
# PR #2400 has no public API for pinning cloth particles, reading their radii / masses or the cloth stiffness. The
# helpers below write / read NewtonBackend internals instead. Any PR update can rename them; check_pr_api() records
# which are present and the checkout's HEAD in every result (info["pr2400_api"]), and the cases make a missing one
# INVALID (ctx.check) instead of silently skipping the pin / override.
PR2400_TESTED_HEAD = "83c1592dc"  # worktrees/pr2400 HEAD these helpers were written / last checked against
PR_PRIVATE_API = {
    # instance attributes of og.sim.physics_backend (NewtonBackend), while playing
    "backend": ("_path_cloth_particle_map", "_model", "_state_0", "_state_1", "_cloth_stiffness_scale"),
    # attributes of NewtonBackend._model (warp arrays)
    "model": ("particle_mass", "particle_inv_mass", "particle_radius"),
    # class attributes overridden by apply_cloth_overrides (STIFFNESS_PARAMS)
    "class": tuple(STIFFNESS_PARAMS.values()),
}
# Behaviour relied on (not an attribute): ClothPrim.set_particle_positions() is held by NewtonBackend through the
# cloth substeps of ONE physics step only (newton_backend.py step() clears _held_cloth_particles after it, at
# 83c1592dc); og.sim.step() runs 4 physics steps (30 Hz sim step, 120 Hz physics), so the particles are free for the
# other 3 (smoke fix2_cloth/x1_held: a towel held in the air sagged 3.2 mm per sim step). Mass-0 pins (Pins) make
# particles kinematic only while the backend steps the cloth with a plain SolverVBD on _model (cloth alone, C2 / C4).
# With rigid bodies or fluid in the scene it uses SolverCoupled / SolverCoupledProxy, whose VBD runs on a view model
# that the test's mass writes do not reach (C5; smoke fix2_cloth/x2_press_noremover: a pinned towel in the air still
# sagged 7 mm). Cases that rely on a placed cloth (C4 grab, X1 held control, X2 towel) assert the result with
# ctx.apparatus (the particles are where they were put, after every step).


def check_pr_api(ctx):
    """Record which PR_PRIVATE_API names exist and the OmniGibson checkout HEAD (info["pr2400_api"]); a missing name
    is a failed validity check (INVALID: the test cannot do what it says). Call while playing (the model exists)."""
    import subprocess
    from pathlib import Path

    import omnigibson as og
    from omnigibson.physics_backends.newton_backend import NewtonBackend

    be = og.sim.physics_backend
    missing = [f"backend.{a}" for a in PR_PRIVATE_API["backend"] if not hasattr(be, a)]
    model = getattr(be, "_model", None)
    missing += [f"model.{a}" for a in PR_PRIVATE_API["model"] if model is None or not hasattr(model, a)]
    missing += [f"class.{a}" for a in PR_PRIVATE_API["class"] if not hasattr(NewtonBackend, a)]
    try:
        head = (
            subprocess.run(
                ["git", "-C", str(Path(og.__file__).resolve().parent), "rev-parse", "--short=9", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            or None
        )
    except Exception:  # noqa: BLE001  provenance only
        head = None
    rec = {
        "tested_head": PR2400_TESTED_HEAD,
        "head": head,
        "head_matches_tested": bool(head) and head.startswith(PR2400_TESTED_HEAD),
        "missing": missing,
    }
    ctx.info["pr2400_api"] = rec
    ctx.check("pr2400_private_api_present", not missing, rec)
    return rec


def cloth_radius(nc):
    """Median Newton particle radius of a cloth from newton_cloth_info(); raises if the model lookup failed (no
    silent fallback: every "in r" metric depends on it, review2 m4)."""
    r = nc.get("radius_median_m")
    if not r or not math.isfinite(r) or r <= 0:
        raise RuntimeError(f"cloth particle radius unavailable from the Newton model: {nc}")
    return float(r)


def apply_cloth_overrides(params, info):
    """Override NewtonBackend cloth class attributes from params named cloth_<key> (before play builds the model).
    Records defaults and overrides in @info["cloth_params"]."""
    from omnigibson.macros import gm

    if "kit_cloth_sync" in params:
        # Record the EFFECTIVE write-back (only Kit renders USD): thresholds gate G rules on kit_cloth_sync == false,
        # because writing the cloth points back to USD changes the physics (X12, c1_x12_kit_sync_1202_0608: Kit alone
        # is bitwise identical to render none; Kit + write-back is not, and in C2 it dropped the mass-0 pins)
        params["kit_cloth_sync"] = bool(params["kit_cloth_sync"]) and gm.RENDER_BACKEND == "kit"
    out = {"backend": gm.PHYSICS_BACKEND}
    if gm.PHYSICS_BACKEND != "newton":
        info["cloth_params"] = out
        return out
    from omnigibson.physics_backends.newton_backend import NewtonBackend

    for key, attr in STIFFNESS_PARAMS.items():
        if not hasattr(NewtonBackend, attr):
            out[key] = "missing (no Newton cloth in this checkout?)"
            continue
        default = getattr(NewtonBackend, attr)
        out[key] = default
        if params.get(f"cloth_{key}") is not None:
            val = type(default)(params[f"cloth_{key}"])
            setattr(NewtonBackend, attr, val)
            out[key] = val
            out[f"{key}_default"] = default
    info["cloth_params"] = out
    return out


def add_cloth(env, name, kind, position=(5.0, 5.0, 1.0), orientation=(0, 0, 0, 1), config="default", abilities=None):
    """Add a cloth DatasetObject while stopped (as tests/conftest.py's carpet fixture on non-PhysX backends)."""
    from omnigibson.objects import DatasetObject
    from omnigibson.utils.constants import PrimType

    cat, model = CLOTHS[kind]
    obj = DatasetObject(
        name=name,
        category=cat,
        model=model,
        prim_type=PrimType.CLOTH,
        abilities={"cloth": {}, **(abilities or {})},
        load_config={"default_point_configuration": config},
    )
    env.scene.add_object(obj)
    obj.set_position_orientation(
        position=th.tensor(position, dtype=th.float32), orientation=th.tensor(orientation, dtype=th.float32)
    )
    return obj


def place_cloth_on(obj, top_z, xy, gap=0.005):
    """Move cloth @obj (sim stopped) so its particle AABB bottom is @gap above @top_z, centred over @xy."""
    p = particles(obj)
    lo, hi = p.min(dim=0).values, p.max(dim=0).values
    pos = obj.get_position_orientation()[0].float().cpu()
    shift = th.tensor(
        [xy[0] - (lo[0] + hi[0]).item() / 2, xy[1] - (lo[1] + hi[1]).item() / 2, top_z + gap - lo[2].item()]
    )
    obj.set_position_orientation(position=pos + shift)


def particles(obj):
    return obj.root_link.compute_particle_positions().detach().float().cpu()


def velocities(obj):
    return obj.root_link.particle_velocities.detach().float().cpu()


def edges(obj):
    """Unique undirected mesh edges (E, 2) in particle indices (Newton cloth particles = mesh vertices, in order)."""
    f = obj.root_link.faces.long()
    e = th.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = th.sort(e, dim=1).values
    return th.unique(e, dim=0)


def edge_lengths(p, e):
    return (p[e[:, 0]] - p[e[:, 1]]).norm(dim=1)


def newton_cloth_info(obj):
    """Particle range, radii and masses of @obj in the Newton model (PR #2400), or {} if unavailable."""
    import omnigibson as og

    be = og.sim.physics_backend
    m = getattr(be, "_path_cloth_particle_map", None)
    if not m or obj.root_link.prim_path not in m:
        return {"in_newton_model": False}
    s, e = m[obj.root_link.prim_path]
    model = be._model
    r = th.as_tensor(model.particle_radius.numpy()[s:e])
    mass = th.as_tensor(model.particle_mass.numpy()[s:e])
    k = getattr(be, "_cloth_stiffness_scale", {}).get(obj.root_link.prim_path)
    return {
        "in_newton_model": True,
        "n_particles": e - s,
        "radius_median_m": float(r.median()),
        "radius_min_m": float(r.min()),
        "radius_max_m": float(r.max()),
        "mass_total_kg": float(mass.sum()),
        "bend_density_scale_k": k,
        "stiffness_reported": be.get_cloth_stiffness(obj.root_link.prim_path),
        "set_cloth_stiffness_is_noop": True,  # NewtonBackend.set_cloth_stiffness() is `pass` on PR #2400
    }


def sync_cloth_to_usd(obj):
    """Write the cloth's simulated particles into its mesh's USD points so Kit renders the current shape.
    Test side, for the video only. NOT physics-neutral (X12): Kit rendering alone leaves the physics bitwise
    unchanged, but with this write-back C1 gets a different state and a 2 mm/s "pop" at ~25 s, and C2's mass-0 pins
    are lost (c1_x12_kit_sync_1202_0608, c2_hang_1202_0416). So runs with the write-back are video-only: their G
    rules are skipped (thresholds `when: {kit_cloth_sync: false}`), H rules still apply."""
    import numpy as np

    import omnigibson.lazy as lazy

    import omnigibson as og

    local = obj.root_link.points.detach().float().cpu().numpy().astype(np.float32)
    with og.sim.editing_usd():
        obj.root_link.prim.GetAttribute("points").Set(lazy.pxr.Vt.Vec3fArray.FromNumpy(local))


class ClothRGB:
    """RGBRecorder plus (optionally) the USD point sync for Kit before each grabbed frame."""

    def __init__(self, out_path, fps, every, cloths, sync=True, width=960, height=540):
        from omnigibson.macros import gm

        self.rgb = RGB.RGBRecorder(out_path, fps=fps, every=every, width=width, height=height, tint=False)
        self.cloths = list(cloths)
        self.sync = bool(sync) and gm.RENDER_BACKEND == "kit"
        self.every = max(1, int(every))
        self.sync_error = None

    @property
    def enabled(self):
        return self.rgb.enabled

    def aim(self, eye, target):
        self._sync()
        self.rgb.aim(eye, target)

    def _sync(self):
        if not self.sync or self.sync_error:
            return
        try:
            for c in self.cloths:
                sync_cloth_to_usd(c)
        except Exception as e:  # noqa: BLE001  rendering must never fail the physics test
            self.sync_error = repr(e)

    def maybe(self, step_idx, force=False):
        if not self.rgb.enabled or not (force or step_idx % self.every == 0):
            return
        self._sync()
        if self.sync:
            import omnigibson as og

            og.sim.render()
        self.rgb.maybe(step_idx, force=True)

    def close(self):
        out = self.rgb.close()
        out.update({"cloth_usd_sync": self.sync, "cloth_usd_sync_error": self.sync_error})
        return out


def aim_box(rgb, lo, hi, elevation_deg=30.0, azimuth_deg=-60.0, fill=0.75):
    """Point the camera at the axis-aligned box [@lo, @hi] (lists) so it spans about @fill of the frame."""
    if not rgb.enabled:
        return None
    target = [(a + b) / 2 for a, b in zip(lo, hi)]
    size = max(math.dist(lo, hi), 0.15)
    dist = size / fill / (2 * math.tan(math.radians(30))) + 0.1
    eye = RGB.orbit_eye(target, dist, azimuth_deg, elevation_deg)
    rgb.aim(eye, target)
    return {"eye": list(eye), "target": target, "distance_m": dist}


def stretch_stats(p, e, L0):
    """Edge strain statistics (positive = stretched) of positions @p vs. rest lengths @L0."""
    strain = edge_lengths(p, e) / L0 - 1.0
    i = int(strain.argmax())
    regular = L0 >= 0.5 * L0.median()  # edges at least half the median rest length (remeshing leaves slivers)
    return {
        "max": float(strain.max()),
        "p99": float(th.quantile(strain, 0.99)),
        "mean": float(strain.mean()),
        "min": float(strain.min()),
        "max_edge_rest_len_over_median": float(L0[i] / L0.median()),
        "max_regular_edges": float(strain[regular].max()),
        "n_short_edges": int((~regular).sum()),
    }


def nonfinite(p):
    return int((~th.isfinite(p).all(dim=1)).sum())


def render_video(rec, colour, out, title, boxes, names, palette, video=True):
    from _lib import recorder as REC

    return REC.render(rec, colour, None, out, title, video=video, boxes=boxes, palette=palette, names=names)


def pin_particles(obj, idx):
    """Fix cloth particles @idx (local indices) in place the Newton-native way: particle mass and inverse mass 0,
    velocity 0 (SolverVBD skips zero-mass particles, as newton's own cloth examples pin cloth). Test-side write into
    NewtonBackend._model (PR #2400 has no pin API). Returns what unpin_particles() needs to undo it."""
    import omnigibson as og
    import warp as wp

    be = og.sim.physics_backend
    s, _ = be._path_cloth_particle_map[obj.root_link.prim_path]
    m = wp.to_torch(be._model.particle_mass)
    im = wp.to_torch(be._model.particle_inv_mass)
    gi = th.as_tensor(idx, dtype=th.long, device=m.device) + s
    saved = (gi, m[gi].clone(), im[gi].clone())
    m[gi] = 0.0
    im[gi] = 0.0
    for st in (be._state_0, be._state_1):
        if st is not None and st.particle_qd is not None:
            wp.to_torch(st.particle_qd)[gi] = 0.0
    return saved


class Pins:
    """Mass-0 pins (pin_particles) that survive a NewtonBackend model rebuild: a rebuild re-reads the particle masses
    from USD and drops test-side mass-0 writes. With Kit rendering the PR rebuilds the model once after the run's
    setup (the viewer camera is set up), so C2's pins were lost from t = 0 with or without the cloth write-back
    (c1_x12_kit_sync_1202_0608). Call ensure() before every step: it re-applies the pins to a new model object."""

    def __init__(self, obj, idx, pos=None):
        """@pos: optional (len(idx), 3) world positions the pinned particles are put back to when re-applied."""
        import omnigibson as og

        self.obj, self.idx, self.pos, self.n_reapplied = obj, idx, pos, 0
        self.saved = pin_particles(obj, idx)
        self.model = og.sim.physics_backend._model

    def ensure(self):
        import omnigibson as og

        if og.sim.physics_backend._model is not self.model:
            if self.pos is not None:
                import warp as wp

                be = og.sim.physics_backend
                s, _ = be._path_cloth_particle_map[self.obj.root_link.prim_path]
                q = wp.to_torch(be._state_0.particle_q)
                gi = th.as_tensor(self.idx, dtype=th.long, device=q.device) + s
                q[gi, :3] = th.as_tensor(self.pos, dtype=q.dtype, device=q.device)
            self.saved = pin_particles(self.obj, self.idx)
            self.model = og.sim.physics_backend._model
            self.n_reapplied += 1

    def release(self):
        if self.saved is not None:
            self.ensure()
            unpin_particles(self.saved)
            self.saved = None


def unpin_particles(saved):
    import omnigibson as og
    import warp as wp

    be = og.sim.physics_backend
    gi, m0, im0 = saved
    wp.to_torch(be._model.particle_mass)[gi] = m0
    wp.to_torch(be._model.particle_inv_mass)[gi] = im0


PHYSX_SKIP = (
    "SKIP on PhysX: cloth is not supported on the PhysX backend (OmniGibson #2042); the C and X cloth cases "
    "test PR #2400's Newton VBD cloth and are not run on PhysX"
)


def require_newton():
    """Cloth cases run on Newton only (PhysX cloth is broken, #2042): fail loudly with the reason anywhere else.
    The cloth plans list only `backends: [newton]` (TEST_PLAN 4.8's strict xfail on PhysX is not used: a PhysX run
    would produce no metric to xfail, only this error, and the PR's cloth code paths are Newton-only)."""
    from omnigibson.macros import gm

    if gm.PHYSICS_BACKEND != "newton":
        raise RuntimeError(PHYSX_SKIP)


def window_speed_p99(snaps):
    """[(t, positions)] snapshots -> per window: 99th percentile particle speed (net displacement / actual dt)."""
    out = []
    for (ta, qa), (tb, qb) in zip(snaps, snaps[1:]):
        out.append(float(th.quantile((qb - qa).norm(dim=1) / (tb - ta), 0.99)))
    return out


def removal_gaps(pw_prev, pw_now, pc_prev, rw, rc, pw_prev2=None, pc_now=None, assign="nn"):
    """Water particles that disappeared between two steps (count drop) and how far each was from the cloth surface
    on the step before: identify the k = n_prev - n_now previous particles with no current particle nearby (largest
    nearest-neighbour distance), then gap = distance to the nearest cloth particle - water radius - cloth radius,
    minus how far that particle had moved over the step before that (@pw_prev2, same count: nearest-neighbour
    match), i.e. the distance it could close during the removal step. If @pc_now (the cloth after the removal step)
    is given, the cloth's own motion over the step counts too: the distance is the smaller of the distances to the
    cloth before and after the step (a moving towel closes the gap itself). Returns a list of gaps [m].
    @assign="closest" skips the nearest-neighbour identification and charges the removal to the k previous particles
    closest to the cloth (smallest gaps). The nearest-neighbour match mis-identifies the removed particles when other
    water moves several cm in the same step (water falling through a table), so "closest" is the charitable, robust
    choice: its gaps are lower bounds and a gap > tolerance means at least that many particles were removed out of
    contact whichever particles they were."""
    k = pw_prev.shape[0] - pw_now.shape[0]
    if k <= 0 or pc_prev.shape[0] == 0:
        return []
    if assign == "closest":
        gone = th.arange(pw_prev.shape[0])
    elif pw_now.shape[0]:
        nn = th.cdist(pw_prev, pw_now).min(dim=1).values
        gone = th.argsort(nn, descending=True)[:k]
    else:
        gone = th.arange(pw_prev.shape[0])
    dc = th.cdist(pw_prev[gone], pc_prev).min(dim=1).values
    if pc_now is not None and pc_now.shape[0]:
        dc = th.minimum(dc, th.cdist(pw_prev[gone], pc_now).min(dim=1).values)
    d = dc - rw - rc
    if pw_prev2 is not None and pw_prev2.shape[0] == pw_prev.shape[0]:
        d = d - th.cdist(pw_prev[gone], pw_prev2).min(dim=1).values
    if assign == "closest":
        d = th.sort(d).values[:k]
    return d.tolist()


def grid_coverage(pxy, lo, hi, cell=0.02):
    """Fraction of the rectangle [lo, hi] (xy) whose grid cells (@cell) contain at least one point of @pxy."""
    nx, ny = max(1, int(round((hi[0] - lo[0]) / cell))), max(1, int(round((hi[1] - lo[1]) / cell)))
    m = (pxy[:, 0] >= lo[0]) & (pxy[:, 0] < hi[0]) & (pxy[:, 1] >= lo[1]) & (pxy[:, 1] < hi[1])
    if not m.any():
        return 0.0
    ix = ((pxy[m, 0] - lo[0]) / (hi[0] - lo[0]) * nx).long().clamp(0, nx - 1)
    iy = ((pxy[m, 1] - lo[1]) / (hi[1] - lo[1]) * ny).long().clamp(0, ny - 1)
    return float(th.unique(ix * ny + iy).numel()) / (nx * ny)


def xy_area_grid(pxy, cell=0.01):
    """Area [m^2] of the occupied @cell grid cells of points @pxy (projected footprint, no convex hull)."""
    ij = th.floor(pxy / cell).long()
    return float(th.unique(ij[:, 0] * 100003 + ij[:, 1]).numel()) * cell * cell
