# Generated from physics_suite/framework/mpm_debug.py by tools/sync_to_repo.py; edit the source.
# source sha256: 8a8d2fab09dde883
"""Read-only introspection of Newton's MPM solver inside OmniGibson's Newton backend (debugging aid).

colliders() lists the colliders SolverImplicitMPM actually uses, with the world AABB of each collider mesh at the
current body pose, so a case can check that a given object really is an MPM collider (a scene problem if not, not a
physics failure). Uses private attributes of newton / the backend; returns {"error": ...} instead of raising.
"""

import numpy as np


def _mpm_solver(backend):
    solver = getattr(backend, "_solver", None)
    entries = getattr(solver, "_entries", None)
    if entries and "mpm" in entries:  # SolverCoupledProxy (fluid + rigid bodies)
        return entries["mpm"].solver
    return solver if hasattr(solver, "_mpm_model") else None


def _quat_rotate(q, v):
    """Rotate points v[n,3] by quaternion q = (x, y, z, w)."""
    u, w = np.asarray(q[:3]), float(q[3])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def colliders(backend):
    try:
        mpm = _mpm_solver(backend)
        if mpm is None:
            return {"error": "no SolverImplicitMPM found"}
        m = mpm._mpm_model
        col = m.collider
        body_idx = col.collider_body_index.numpy()
        thick = col.collider_max_thickness.numpy()
        body_q = m.collider_body_q.numpy() if m.collider_body_q is not None else None
        body_mass = m.collider_body_mass.numpy() if m.collider_body_mass is not None else None
        out = []
        for i, mesh in enumerate(m._collider_meshes):
            pts = mesh.points.numpy()
            b = int(body_idx[i])
            if b >= 0 and body_q is not None:
                pts = _quat_rotate(body_q[b][3:7], pts) + body_q[b][:3]
            out.append(
                {
                    "id": i,
                    "body": b,
                    "body_mass": float(body_mass[b]) if (b >= 0 and body_mass is not None) else None,
                    "max_thickness_m": float(thick[i]),
                    "n_points": int(pts.shape[0]),
                    "aabb_lo": pts.min(axis=0).tolist() if len(pts) else None,
                    "aabb_hi": pts.max(axis=0).tolist() if len(pts) else None,
                }
            )
        return {"voxel_size": float(m.voxel_size), "query_max_dist": float(col.query_max_dist), "colliders": out}
    except Exception as e:  # noqa: BLE001  debugging aid only
        return {"error": repr(e)}


def find_box(info, lo, hi, tol=2e-3):
    """Ids of colliders whose world AABB matches the box [lo, hi] within @tol (metres)."""
    hits = []
    for c in info.get("colliders", []):
        if c["aabb_lo"] is None:
            continue
        err = max(np.abs(np.subtract(c["aabb_lo"], lo)).max(), np.abs(np.subtract(c["aabb_hi"], hi)).max())
        if err < tol:
            hits.append(c["id"])
    return hits


def collider_mesh_world(backend, collider_id):
    """(points[n,3], triangles[m,3]) of one MPM collider mesh in world coordinates at the current body pose."""
    mpm = _mpm_solver(backend)
    m = mpm._mpm_model
    mesh = m._collider_meshes[collider_id]
    pts = mesh.points.numpy().astype(np.float64)
    tris = mesh.indices.numpy().reshape(-1, 3)
    b = int(m.collider.collider_body_index.numpy()[collider_id])
    if b >= 0 and m.collider_body_q is not None:
        q = m.collider_body_q.numpy()[b]
        pts = _quat_rotate(q[3:7], pts) + q[:3]
    return pts, tris


def ray_crossings(pts, tris, origin, direction, eps=1e-9):
    """Sorted distances along the ray at which it crosses mesh triangles (Moller-Trumbore, all hits)."""
    o, d = np.asarray(origin, dtype=np.float64), np.asarray(direction, dtype=np.float64)
    v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    h = np.cross(d, e2)
    a = (e1 * h).sum(1)
    ok = np.abs(a) > eps
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = o - v0
    u = f * (s * h).sum(1)
    q = np.cross(s, e1)
    v = f * (q * d).sum(1)
    t = f * (e2 * q).sum(1)
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return np.unique(np.round(t[hit], 5)).tolist()


def find_collider(info, lo, hi, tol):
    """Id of the collider whose world AABB best matches [lo, hi] (max corner error < @tol), else None."""
    best, best_err = None, tol
    for c in info.get("colliders", []):
        if c["aabb_lo"] is None:
            continue
        err = max(np.abs(np.subtract(c["aabb_lo"], lo)).max(), np.abs(np.subtract(c["aabb_hi"], hi)).max())
        if err < best_err:
            best, best_err = c["id"], err
    return best


def thickness_profile(backend, collider_id, cx, cy, z_top, radii, heights, x_far):
    """Solid thicknesses of a collider mesh as the MPM sees it.

    vertical: for each radius r, a ray straight down at (cx + r, cy) from @z_top; reports the z of every surface
    crossing and the thickness of the first (topmost) solid layer = crossing[1] - crossing[0].
    horizontal: for each height z, a ray along -x from (cx + x_far, cy, z); thickness of the first solid layer met
    from outside (e.g. a container wall)."""
    pts, tris = collider_mesh_world(backend, collider_id)
    out = {"vertical": [], "horizontal": []}
    for r in radii:
        ts = ray_crossings(pts, tris, (cx + r, cy, z_top), (0.0, 0.0, -1.0))
        zs = [z_top - t for t in ts]
        out["vertical"].append(
            {"r_m": r, "crossing_z_m": zs[:8], "first_layer_thickness_m": (zs[0] - zs[1]) if len(zs) >= 2 else None}
        )
    for z in heights:
        ts = ray_crossings(pts, tris, (cx + x_far, cy, z), (-1.0, 0.0, 0.0))
        xs = [cx + x_far - t for t in ts]
        out["horizontal"].append(
            {"z_m": z, "crossing_x_m": xs[:8], "first_layer_thickness_m": (xs[0] - xs[1]) if len(xs) >= 2 else None}
        )
    return out
