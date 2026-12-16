# Generated from physics_suite/cases/_gm_common.py by tools/sync_to_repo.py; edit the source.
# source sha256: c234faa6e0191603
"""Helpers shared by the granular / macro-particle / mixed-particle / count-threshold cases (g1_*, m1_*, x3_*, s2_*).

No @case here. Heavy imports stay inside functions so importing the cases package stays cheap and safe.
"""

import math
import time

import torch as th

from _lib import particles as P
from _lib import rgb as RGB


def timed_step(step_ms):
    import omnigibson as og

    t0 = time.perf_counter()
    og.sim.step()
    if th.cuda.is_available():
        th.cuda.synchronize()
    step_ms.append(1000 * (time.perf_counter() - t0))


def perf(step_ms):
    st = sorted(step_ms)
    if not st:
        return {}
    return {
        "ms_per_step_mean": sum(st) / len(st),
        "ms_per_step_p95": st[int(0.95 * (len(st) - 1))],
        "ms_per_step_max": st[-1],
    }


class _NoRGB:
    def maybe(self, *a, **k):
        pass

    def close(self):
        return {"enabled": False, "frames": 0, "error": None, "path": None}


def make_rgb(ctx, prm, dt, target, distance):
    """Kit / gl RGB video, camera on an orbit around @target. Only when the run asks for it with the param `render`
    (PhysX always runs with the Kit renderer; capturing every run there would cost GPU time for nothing)."""
    if not prm.get("render"):
        return _NoRGB()
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm.get("rgb_tint", True),
    )
    rgb.aim(RGB.orbit_eye(target, distance=distance, azimuth_deg=prm["rgb_az"], elevation_deg=prm["rgb_elev"]), target)
    return rgb


def lattice_in_container(c, n, spacing, z_min=None, clear_radius=None, info=None):
    """The @n lowest points of a cubic lattice (spacing @spacing) inside the container interior (OmniGibson's own
    interior test), optionally only at z >= @z_min. Raises if there is not enough room.

    @clear_radius [m]: also drop points whose sphere of that radius overlaps the container's collision mesh
    (_lib.particles.clear_of_meshes: geometric, backend-independent; review2 M8: a die centred inside the hull
    can still overlap a curved wall). @info receives {lattice_inside, clear_capacity, contact_dropped}."""
    lo, hi = c.inner_lo, c.inner_hi
    s = spacing
    z0 = lo[2] + s / 2 if z_min is None else max(float(lo[2] + s / 2), float(z_min))
    xs = th.arange(float(lo[0]) + s / 2, float(hi[0]), s)
    ys = th.arange(float(lo[1]) + s / 2, float(hi[1]), s)
    zs = th.arange(z0, float(hi[2]), s)
    grid = th.stack(th.meshgrid(xs, ys, zs, indexing="ij"), dim=-1).reshape(-1, 3)
    pts = grid[c.in_volume(grid)]
    pts = pts[th.argsort(pts[:, 2], stable=True)]
    n_inside = int(pts.shape[0])
    if clear_radius is not None:
        t, R = P._pose_np(c.obj)
        obj_pts = (pts.double().numpy() - t) @ R  # R^T (p - t), row form
        clear, _ = P.clear_of_meshes(obj_pts, P.container_meshes_object_frame(c)["collision"], float(clear_radius))
        pts = pts[clear.to(th.bool)]
    if info is not None:
        info.update(
            {
                "lattice_inside": n_inside,
                "clear_capacity": int(pts.shape[0]),
                "contact_dropped": n_inside - int(pts.shape[0]),
                "clear_radius_m": clear_radius,
            }
        )
    if n > pts.shape[0]:
        raise ValueError(f"need {n} lattice points, only {pts.shape[0]} fit in the interior (z_min={z_min})")
    return pts[:n]


def nonfinite(p):
    return int((~th.isfinite(p).all(dim=1)).sum()) if p.numel() else 0


def flips(xs):
    return sum(1 for a, b in zip(xs, xs[1:]) if a != b)


def system_info(system):
    import omnigibson as og

    info = {
        "name": system.name,
        "class": type(system).__name__,
        "particle_radius_m": float(system.particle_radius) if system.particle_radius is not None else None,
        "particle_density_kg_m3": float(getattr(system, "particle_density", float("nan"))),
    }
    try:
        info["particle_contact_radius_m"] = float(system.particle_contact_radius)
    except Exception:  # noqa: BLE001
        pass
    try:
        backend = og.sim.physics_backend
        if hasattr(backend, "_fluid_material") and hasattr(system, "is_fluid"):
            info["newton_mpm_material"] = backend._fluid_material(system)
            info["is_fluid"] = bool(system.is_fluid)
    except Exception as e:  # noqa: BLE001
        info["newton_mpm_material_error"] = repr(e)
    return info


def shape_friction(obj):
    """Newton collider friction (model.shape_material_mu) of the shapes of @obj's bodies; best effort."""
    import omnigibson as og

    try:
        backend = og.sim.physics_backend
        model = backend._model
        idxs = {i for path, i in backend._path_body_map.items() if path.startswith(obj.prim_path)}
        body = model.shape_body.numpy()
        mu = model.shape_material_mu.numpy()
        vals = sorted({round(float(mu[k]), 4) for k in range(len(body)) if int(body[k]) in idxs})
        return vals or None
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def bisect_distance(backend, pos, body_prefix, hi=0.1, tol=5e-4):
    """Smallest sphere radius around @pos whose overlap query reports a body whose path starts with @body_prefix
    (the query ContactParticles uses), by bisection; None if nothing within @hi."""

    def hits(rad):
        found = [False]

        def cb(hit):
            if hit.rigid_body.startswith(body_prefix):
                found[0] = True
                return False
            return True

        import numpy as np

        backend.overlap_sphere(rad, np.asarray(pos, dtype=np.float32), cb, False)
        return found[0]

    if not hits(hi):
        return None
    lo_, hi_ = 0.0, hi
    while hi_ - lo_ > tol:
        mid = 0.5 * (lo_ + hi_)
        if hits(mid):
            hi_ = mid
        else:
            lo_ = mid
    return hi_


def surface_z_below(points_xy, z_from, body_prefix, max_dist=1.0):
    """Per (x, y): z of the first surface hit by a ray cast straight down from @z_from if that surface belongs to a body
    whose path starts with @body_prefix, else nan. Geometric ground truth for "on top of" (backend raycast; it is
    not the overlap query ContactParticles uses)."""
    import omnigibson as og

    backend = og.sim.physics_backend
    origins = [[float(x), float(y), float(z_from)] for x, y in points_xy]
    if not origins:
        return th.zeros(0)
    hits = backend.raycast_closest_batch(origins, [[0.0, 0.0, -1.0]] * len(origins), [max_dist] * len(origins))
    out = []
    for h in hits:
        body = (h.get("rigidBody") or h.get("collision") or "") if h.get("hit") else ""
        out.append(float(h["position"][2]) if h.get("hit") and str(body).startswith(body_prefix) else float("nan"))
    return th.tensor(out)


def mesh_volume(geom):
    """Signed volume (m^3, in the prim's scaled local frame) of a UsdGeom.Mesh GeomPrim; None if unavailable."""
    try:
        pts = th.tensor(geom.get_attribute("points"), dtype=th.float64)
        counts = list(geom.get_attribute("faceVertexCounts"))
        idx = list(geom.get_attribute("faceVertexIndices"))
        tris, k = [], 0
        for cnt in counts:
            f = idx[k : k + cnt]
            for j in range(1, cnt - 1):
                tris.append((f[0], f[j], f[j + 1]))
            k += cnt
        t = th.tensor(tris, dtype=th.long)
        a, b, c = pts[t[:, 0]], pts[t[:, 1]], pts[t[:, 2]]
        return float((a * th.linalg.cross(b, c)).sum() / 6.0)
    except Exception:  # noqa: BLE001
        return None


def quantile(t, q):
    return float(th.quantile(t.float(), q)) if t.numel() else None


def deg(x):
    return math.degrees(x)
