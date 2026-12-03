# Generated from physics_suite/cases/_pred_common.py by tools/sync_to_repo.py; edit the source.
# source sha256: 319bf9712a1a588f
"""Helpers shared by the predicate cases (S1-S3).

MeshCavity: the open cavity of a container measured from its USD COLLISION meshes (trimesh rays, CPU), independent of
the fillable meta link that Filled / Contains use (TEST_PLAN 4.6c: the truth must not share the predicate's geometry).
"""

import math

import numpy as np
import torch as th

from _lib import particles as P


class MeshCavity:
    """Cavity of an open container (pot, bowl) from its collision meshes, in the object frame.

    Construction (once, the container must not move afterwards; fixed-base containers only):
      - rim height: horizontal rays from the container's vertical axis (centre of the collision bounds) in @n_az
        azimuths at heights every @h/2; per azimuth the highest height that still hits a wall; rim = the LOWEST of
        those (water spills at the lowest point of the wall; a handle above the rim on one side cannot raise it).
      - columns: a (x, y) grid of spacing @h over the collision bounds; a ray straight down from above the object gives
        the first collision surface (the interior floor inside the opening). A column is cavity if that surface is
        below the rim and @n_lat horizontal rays from halfway between floor and rim all hit the container (enclosed
        laterally: excludes handles, flanges, the floor beside the object).
      - volume = sum over cavity columns of (rim - floor) h^2.
    A particle centre is in the cavity if its column is cavity and floor - @floor_tol <= z <= rim.
    """

    def __init__(self, container, h=0.004, n_az=16, n_lat=8, floor_tol=0.0):
        import trimesh

        geo = P.container_meshes_object_frame(container)
        mesh = trimesh.util.concatenate(geo["collision"])
        self.container, self.mesh, self.h, self.floor_tol = container, mesh, float(h), float(floor_tol)
        lo, hi = mesh.bounds
        cx, cy = (lo[:2] + hi[:2]) / 2
        ray = mesh.ray

        # rim: lowest wall top over azimuths
        az = np.linspace(0, 2 * math.pi, n_az, endpoint=False)
        dirs = np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=1)
        zs = np.arange(lo[2] + h / 4, hi[2], h / 2)
        org = np.array([[cx, cy, z] for z in zs for _ in az])
        dd = np.tile(dirs, (len(zs), 1))
        hit = ray.intersects_any(org, dd).reshape(len(zs), n_az)
        top_per_az = np.array([zs[hit[:, j]].max() if hit[:, j].any() else np.nan for j in range(n_az)])
        if np.isnan(top_per_az).any():
            raise RuntimeError(
                f"cavity: no wall in {int(np.isnan(top_per_az).sum())} of {n_az} azimuths (not a container?)"
            )
        self.rim = float(top_per_az.min())
        self.rim_per_azimuth = top_per_az

        # floor per column (first hit straight down)
        nx, ny = int(math.ceil((hi[0] - lo[0]) / h)), int(math.ceil((hi[1] - lo[1]) / h))
        self.x0, self.y0, self.nx, self.ny = float(lo[0]), float(lo[1]), nx, ny
        gx = lo[0] + (np.arange(nx) + 0.5) * h
        gy = lo[1] + (np.arange(ny) + 0.5) * h
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        org = np.stack([GX.ravel(), GY.ravel(), np.full(GX.size, hi[2] + 0.01)], axis=1)
        loc, idx_ray, _ = ray.intersects_location(
            org, np.tile([0.0, 0.0, -1.0], (org.shape[0], 1)), multiple_hits=False
        )
        floor = np.full(org.shape[0], np.nan)
        floor[idx_ray] = loc[:, 2]
        cand = np.isfinite(floor) & (floor < self.rim - 1e-6)
        # lateral enclosure at mid-height
        ci = np.nonzero(cand)[0]
        lat = np.linspace(0, 2 * math.pi, n_lat, endpoint=False)
        ldirs = np.stack([np.cos(lat), np.sin(lat), np.zeros_like(lat)], axis=1)
        mid = np.stack([org[ci, 0], org[ci, 1], 0.5 * (floor[ci] + self.rim)], axis=1)
        o2 = np.repeat(mid, n_lat, axis=0)
        d2 = np.tile(ldirs, (len(ci), 1))
        enclosed = ray.intersects_any(o2, d2).reshape(len(ci), n_lat).all(axis=1) if len(ci) else np.zeros(0, bool)
        cav = np.zeros(org.shape[0], dtype=bool)
        cav[ci[enclosed]] = True
        self.floor_map = np.where(cav, floor, np.nan).reshape(nx, ny)
        if not cav.any():
            raise RuntimeError("cavity: no enclosed column found")
        self.volume = float(np.nansum(self.rim - self.floor_map) * h * h)
        self.n_columns = int(cav.sum())
        self.floor_min = float(np.nanmin(self.floor_map))
        self.bottom = float(lo[2])
        self._hull = mesh.convex_hull

    def _obj(self, p_world):
        t, R = P._pose_np(self.container.obj)
        return (np.asarray(p_world, dtype=np.float64) - t) @ R

    def classify(self, p_world):
        """(in_cavity, in_walls_or_base) boolean tensors for world positions (N, 3).
        in_walls_or_base: inside the convex hull of the collision meshes, below the rim, not in the cavity (water in the
        wall thickness or sunk into the base)."""
        if len(p_world) == 0:
            z = th.zeros(0, dtype=th.bool)
            return z, z
        q = self._obj(p_world)
        ix = np.floor((q[:, 0] - self.x0) / self.h).astype(int)
        iy = np.floor((q[:, 1] - self.y0) / self.h).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        fl = np.full(q.shape[0], np.nan)
        fl[ok] = self.floor_map[ix[ok], iy[ok]]
        with np.errstate(invalid="ignore"):
            cav = np.isfinite(fl) & (q[:, 2] >= fl - self.floor_tol) & (q[:, 2] <= self.rim)
        solid = self._hull.contains(q) & ~cav & (q[:, 2] <= self.rim)
        return th.as_tensor(cav), th.as_tensor(solid)

    def lattice(self, spacing, clearance):
        """World positions of a cubic lattice (spacing @spacing, anchored at the collision bounds in the object frame,
        bottom-up) whose nodes are in the cavity and whose sphere of radius @clearance overlaps no collision mesh
        (particles.clear_of_meshes: the same geometric test as fill_container_lattice, but on the cavity instead of the
        fillable hull). Returns (points (N, 3) float32, info dict)."""
        lo, hi = self.mesh.bounds
        lat = P.lattice_nodes(lo, hi, spacing)
        t, R = P._pose_np(self.container.obj)
        world = th.as_tensor(lat.numpy() @ R.T + t)
        in_cav, _ = self.classify(world)
        lat, world = lat[in_cav], world[in_cav]
        geo = P.container_meshes_object_frame(self.container)
        clear, _ = P.clear_of_meshes(lat, geo["collision"], clearance)
        return world[clear].float(), {
            "cavity_nodes": int(in_cav.sum()),
            "clear_nodes": int(clear.sum()),
            "clearance_m": float(clearance),
            "spacing_m": float(spacing),
        }

    def geometry(self):
        return {
            "method": "collision-mesh rays (trimesh): lowest wall top over azimuths, per-column floor + lateral "
            "enclosure; independent of the fillable meta link",
            "grid_m": self.h,
            "rim_z_obj_m": self.rim,
            "rim_per_azimuth_spread_m": float(np.nanmax(self.rim_per_azimuth) - np.nanmin(self.rim_per_azimuth)),
            "floor_min_z_obj_m": self.floor_min,
            "bottom_z_obj_m": self.bottom,
            "floor_tol_m": self.floor_tol,
            "n_columns": self.n_columns,
            "volume_m3": self.volume,
        }
