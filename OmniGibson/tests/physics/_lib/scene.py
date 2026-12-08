# Generated from physics_suite/framework/scene.py by tools/sync_to_repo.py; edit the source.
# source sha256: ca7ef43921717b0d
"""Scene helpers: env, objects, containers, settling and validity checks."""

import math
import os

import torch as th


def make_env():
    """Empty scene (floor plane), stopped. gm must already be configured (_lib.runner does it)."""
    import omnigibson as og

    configs = [{"scene": {"type": "Scene"}}]
    env_overrides = {}
    if os.environ.get("OMNIGIBSON_DEVICE"):
        env_overrides["device"] = os.environ["OMNIGIBSON_DEVICE"]
    if os.environ.get("PHYSICS_SUITE_PHYSICS_FREQ"):  # set by _lib.variants (dt variant)
        env_overrides["physics_frequency"] = int(os.environ["PHYSICS_SUITE_PHYSICS_FREQ"])
    if env_overrides:
        configs.append({"env": env_overrides})
    env = og.Environment(configs=configs)
    og.sim.stop()
    return env


def add_object(env, name, category, model, position, orientation=(0, 0, 0, 1), fixed_base=False, abilities=None):
    """Add a dataset object while the sim is stopped (moving fixed-base objects after play left a stale AABB)."""
    from omnigibson.objects import DatasetObject

    kwargs = dict(name=name, category=category, model=model, fixed_base=fixed_base)
    if abilities is not None:
        kwargs["abilities"] = abilities
    obj = DatasetObject(**kwargs)
    env.scene.add_object(obj)
    obj.set_position_orientation(
        position=th.tensor(position, dtype=th.float32), orientation=th.tensor(orientation, dtype=th.float32)
    )
    return obj


def step(n=1):
    import omnigibson as og

    for _ in range(n):
        og.sim.step()


def tilt_deg(obj):
    """Angle between the object's local +z and world +z."""
    q = obj.get_position_orientation()[1].float().cpu()
    x, y, z, w = q.tolist()
    # z-axis of the rotation matrix, third column: (2(xz+wy), 2(yz-wx), 1-2(x^2+y^2))
    zz = 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


def _quat_angle_deg(a, b):
    d = abs(float((a * b).sum()) / (float(a.norm()) * float(b.norm())))
    return math.degrees(2 * math.acos(max(-1.0, min(1.0, d))))


def settle(obj, ctx, max_steps=90, speed_tol=5e-3, name="settled", window=10, ang_tol_deg_s=2.0, min_steps=10):
    """Step until @obj is still; records a validity check (it runs before scoring starts).

    "Still" is measured from POSES, not from the engine's reported velocity (unreliable on PhysX, rigid review X11):
    net displacement over the last @window steps / (window * dt) < @speed_tol [m/s] and the rotation over the same
    window / (window * dt) < @ang_tol_deg_s. Returns that windowed speed (m/s)."""
    import omnigibson as og

    dt = og.sim.get_sim_step_dt()
    hist = []
    v, w, i = float("inf"), float("inf"), -1
    for i in range(max_steps):
        og.sim.step()
        pos, quat = obj.get_position_orientation()
        hist.append((pos.double().cpu(), quat.double().cpu()))
        if len(hist) > window:
            p0, q0 = hist[-window - 1]
            v = float((hist[-1][0] - p0).norm()) / (window * dt)
            w = _quat_angle_deg(q0, hist[-1][1]) / (window * dt)
            if i + 1 >= min_steps and v < speed_tol and w < ang_tol_deg_s:
                break
    ok = v < speed_tol and w < ang_tol_deg_s
    ctx.check(
        name,
        ok,
        {"speed_m_s": v, "ang_speed_deg_s": w, "steps": i + 1, "method": f"pose difference over {window} steps"},
    )
    return v


def _qmat(q):
    x, y, z, w = [float(t) for t in q]
    return th.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=th.float64,
    )


class Container:
    """A fillable object: its interior (the 'fillable' meta link OmniGibson uses for Filled/Contains), measured once at
    a REFERENCE pose (the pose when the Container is built / refreshed).

    Two geometric descriptions, both in the reference frame:
      * interior region (what the trackers use; fluid review X-1): OmniGibson's own interior test
        (link.check_points_in_volume, i.e. what Filled/Contains use) sampled on a lattice (5 mm in x/y, 2.5 mm in z)
        over the object's AABB + 3 cm. region() reports per point:
            inside   the sampled interior, widened HORIZONTALLY by @band (a particle centre touching a side wall sits
                     about one radius from it) and DOWNWARD by half of it: the interior floor and the collision base
                     need not agree (stockpot dcleem's tilted collision base dips 2.3 mm below its interior floor on
                     one side), so water resting on the base may sit just under the floor. A centre deeper than that
                     is in or under the base, i.e. it went through the bottom, whatever supports the container;
            above    not inside, within the footprint (r < R), at/above the interior's top (heaped / splashing water
                     over the opening);
            escaped  neither (in or beyond a wall, in or under the base, or outside the footprint).
      * outer body cylinder (cyl(); kept for callers that need geometry independent of OmniGibson's interior test,
        e.g. S1 ground truth): axis at the AABB centre, radius R, between the leak plane and the rim.
    R = max(half the smaller horizontal AABB extent, interior radius) so the footprint always covers the interior
    (fluid review X-2: bowl ajzltc's interior reaches 0.0568 m, half its AABB width is 0.0524 m).

    The container may move: to_ref() maps world points into the reference frame with the CURRENT pose (re-centring,
    X-2); the trackers in _lib.particles / _lib.liquid_motion use it."""

    GRID_XY = 0.005
    GRID_Z = 0.0025
    PAD = 0.03

    def __init__(self, obj):
        from omnigibson.object_states import ContainedParticles

        self.obj = obj
        self.link = obj.states[ContainedParticles].link
        self.refresh()

    def refresh(self):
        lo, hi = [t.float().cpu() for t in self.obj.aabb]
        self.cx, self.cy = ((lo[:2] + hi[:2]) / 2).tolist()
        R_aabb = min((hi[0] - lo[0]).item(), (hi[1] - lo[1]).item()) / 2
        self.z_bot, self.z_rim = lo[2].item(), hi[2].item()
        self.lo, self.hi = lo, hi
        pos, quat = self.obj.get_position_orientation()
        self.pos0, self.quat0 = pos.double().cpu(), quat.double().cpu()
        self._R0 = _qmat(self.quat0)
        # The fillable meta link has no collision geometry, so its AABB is degenerate. Sample OmniGibson's own interior
        # test on a lattice over the object's AABB (+ PAD: the interior hull may stick out of the collision AABB).
        gx, gz = self.GRID_XY, self.GRID_Z
        glo = th.tensor([lo[0].item() - self.PAD, lo[1].item() - self.PAD, lo[2].item() - 4 * gz], dtype=th.float64)
        ghi = th.tensor([hi[0].item() + self.PAD, hi[1].item() + self.PAD, hi[2].item() + 4 * gz], dtype=th.float64)
        step = th.tensor([gx, gx, gz], dtype=th.float64)
        shape = [int(math.ceil(((ghi - glo)[i] / step[i]).item())) for i in range(3)]
        axes = [glo[i] + (th.arange(shape[i], dtype=th.float64) + 0.5) * step[i] for i in range(3)]
        grid = th.stack(th.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        occ = th.zeros(grid.shape[0], dtype=th.bool)
        for k in range(0, grid.shape[0], 200000):
            occ[k : k + 200000] = self.in_volume(grid[k : k + 200000].float())
        if not occ.any():
            raise RuntimeError("container interior test found no points inside the object's AABB")
        self._glo, self._gstep, self._gshape = glo, step, shape
        self._occ = occ.reshape(*shape)
        pts = grid[occ]
        half = step / 2
        self.inner_lo, self.inner_hi = (pts.min(dim=0).values - half).float(), (pts.max(dim=0).values + half).float()
        r = th.sqrt((pts[:, 0] - self.cx) ** 2 + (pts[:, 1] - self.cy) ** 2)
        self.inner_R = r.max().item() + gx / 2
        self.R_aabb = R_aabb
        self.R = max(R_aabb, self.inner_R)
        self.interior_sample_volume = pts.shape[0] * gx * gx * gz
        # per-column interior floor (lower edge of the lowest interior cell; nan where the column has no interior)
        kz = th.arange(shape[2], dtype=th.float64)
        first = th.where(self._occ, kz.view(1, 1, -1), th.full_like(kz.view(1, 1, -1), float("inf"))).amin(dim=2)
        self._floor_map = glo[2] + first * gz  # inf where empty
        self.floor_z = float(self.inner_lo[2])
        self.top_z = float(self.inner_hi[2])
        # interior volume below each z-slice boundary (for the flat-reference water height)
        self._slice_vol = self._occ.sum(dim=(0, 1)).double() * gx * gx * gz
        # Bottom-leak plane (outer body cylinder only): halfway through the base.
        self.leak_z = 0.5 * (self.z_bot + self.inner_lo[2].item())

    # ------------------------------------------------------------------ frames
    def follow(self, pose_fn):
        """Use @pose_fn() -> (pos, quat) as the container's current pose (e.g. a kinematic driver's current_pose(),
        which is right at the physics time while the simulator's readout of a driven body lags one substep)."""
        self._pose_source = pose_fn

    def pose_now(self):
        src = getattr(self, "_pose_source", None)
        if src is not None:
            pos, quat = src()
            return th.as_tensor(pos, dtype=th.float64), th.as_tensor(quat, dtype=th.float64)
        pos, quat = self.obj.get_position_orientation()
        return pos.double().cpu(), quat.double().cpu()

    def to_ref(self, p, pose=None):
        """World points (N, 3) -> where they would be if the container were still at its reference pose."""
        pos, quat = self.pose_now() if pose is None else pose
        R = _qmat(quat)
        local = (p.double() - pos) @ R  # R^T (p - pos)
        return (local @ self._R0.T + self.pos0).float()

    def displacement(self):
        """(translation m, rotation deg) of the container since the reference pose."""
        pos, quat = self.pose_now()
        return float((pos - self.pos0).norm()), _quat_angle_deg(self.quat0, quat)

    # ------------------------------------------------------------------ interior region (reference frame)
    def _cells(self, p_ref):
        idx = th.floor((p_ref.double() - self._glo) / self._gstep).long()
        valid = th.ones(p_ref.shape[0], dtype=th.bool)
        for i in range(3):
            valid &= (idx[:, i] >= 0) & (idx[:, i] < self._gshape[i])
        idx = idx.clamp(min=th.zeros(3, dtype=th.long), max=th.tensor(self._gshape) - 1)
        return idx, valid

    def _within_band(self, p_ref, idx, valid_z, band):
        """Points within @band (horizontal distance, same z layer) of an interior cell (the union of the sampled
        interior cells as boxes). Continuous in @band: not rounded to the 5 mm grid (a 4 mm band widens by 4 mm, a
        7.1 mm band by 7.1 mm), so the same particle radius gives the same region whatever the grid."""
        g = self.GRID_XY
        k = int(math.ceil(band / g))
        nx, ny = self._gshape[0], self._gshape[1]
        hit = th.zeros(p_ref.shape[0], dtype=th.bool)
        px = p_ref[:, 0].double()
        py = p_ref[:, 1].double()
        # unclamped xy cell index (points beyond the grid can still be within band of an edge cell)
        ix = th.floor((px - self._glo[0]) / g).long()
        iy = th.floor((py - self._glo[1]) / g).long()
        iz = idx[:, 2]
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                jx, jy = ix + dx, iy + dy
                ok = valid_z & (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
                if not ok.any():
                    continue
                occ = th.zeros_like(ok)
                occ[ok] = self._occ[jx[ok], jy[ok], iz[ok]]
                if not occ.any():
                    continue
                cx = self._glo[0] + (jx.double() + 0.5) * g
                cy = self._glo[1] + (jy.double() + 0.5) * g
                ddx = ((px - cx).abs() - g / 2).clamp(min=0)
                ddy = ((py - cy).abs() - g / 2).clamp(min=0)
                hit |= occ & (ddx * ddx + ddy * ddy <= band * band + 1e-15)
        return hit

    def region(self, p_ref, band):
        """Per point (reference frame): r (distance from the axis), z, and the masks inside / above / escaped (see the
        class doc). @band (required, metres) widens the interior horizontally, and by half of it downward: pass the
        particle radius (a centre touching a side wall sits one radius from it), or 0 for OmniGibson's interior test
        as sampled."""
        p_ref = p_ref.float()
        r = th.sqrt((p_ref[:, 0] - self.cx) ** 2 + (p_ref[:, 1] - self.cy) ** 2)
        z = p_ref[:, 2]
        idx, valid = self._cells(p_ref)
        inside = valid & self._occ[idx[:, 0], idx[:, 1], idx[:, 2]]
        if band > 0:
            kz = th.floor((p_ref[:, 2].double() - self._glo[2]) / self._gstep[2]).long()
            valid_z = (kz >= 0) & (kz < self._gshape[2])
            inside |= ~inside & self._within_band(p_ref, idx, valid_z, float(band))
            lifted = p_ref.clone()
            lifted[:, 2] += 0.5 * float(band)
            up_idx, up_valid = self._cells(lifted)
            inside |= up_valid & self._occ[up_idx[:, 0], up_idx[:, 1], up_idx[:, 2]]
        above = ~inside & (r < self.R) & (z >= self.top_z)
        escaped = ~inside & ~above
        return r, z, inside, above, escaped

    def over_opening(self, r, z, above, band):
        """The one 'over the rim' definition shared by ExitTracker and SpillTracker: over the opening (above the
        interior top within the footprint) or at/above the lip (z >= z_rim - band) within the footprint."""
        return above | ((z >= self.z_rim - band) & (r < self.R))

    def map_points(self, p_world=None, p_ref=None, pose=None):
        """Explicit-frame input for the trackers: exactly one of @p_world (mapped with @pose, default pose_now()) or
        @p_ref (already in the reference frame). Returns reference-frame points (float32)."""
        if (p_world is None) == (p_ref is None):
            raise TypeError("pass exactly one of p_world= or p_ref=")
        if p_ref is not None:
            if pose is not None:
                raise TypeError("pose= only applies to p_world=")
            return p_ref.float()
        return self.to_ref(p_world, pose=pose)

    def floor_at(self, p_ref):
        """Interior floor height under each point's column (the global interior floor where the column has none)."""
        idx, valid = self._cells(p_ref.float())
        f = self._floor_map[idx[:, 0], idx[:, 1]]
        f = th.where(valid & th.isfinite(f), f, th.full_like(f, self.floor_z))
        return f.float()

    def flat_level(self, volume):
        """Height above the interior floor at which a flat liquid surface of @volume [m^3] would sit (from the sampled
        interior cross-sections; above the interior top the top slice's area is extrapolated)."""
        cum = th.cumsum(self._slice_vol, 0)
        k = int(th.searchsorted(cum, th.tensor([volume], dtype=th.float64))[0])
        z0 = float(self._glo[2])
        if k >= cum.numel():
            top_area = float(self._slice_vol[self._slice_vol > 0][-1]) / self.GRID_Z
            z = z0 + cum.numel() * self.GRID_Z + (volume - float(cum[-1])) / top_area
        else:
            prev = float(cum[k - 1]) if k > 0 else 0.0
            frac = (volume - prev) / max(float(self._slice_vol[k]), 1e-15)
            z = z0 + (k + frac) * self.GRID_Z
        return z - self.floor_z

    def inside_mask(self, p_world, band):
        """In the container (inside its interior region, widened by @band, required) for WORLD points, following the
        container's current pose (pose_now(): follow() a driver for a driven container)."""
        return self.region(self.to_ref(p_world), band)[2]

    @property
    def volume(self):
        return float(self.link.volume)

    def in_volume(self, positions):
        """OmniGibson's own interior test (what Filled/Contains use), world frame, current pose."""
        return self.link.check_points_in_volume(positions.float().to(self.obj.aabb[0].device)).cpu()

    def cyl(self, p):
        """Outer body cylinder (independent of OmniGibson's interior test): per-point (r, z) and masks inside the pot
        body (r < R, leak plane < z < rim) and escaped (outside the footprint or below the leak plane). Points are
        taken as given (pass reference-frame points for a moving container)."""
        r = th.sqrt((p[:, 0] - self.cx) ** 2 + (p[:, 1] - self.cy) ** 2)
        z = p[:, 2]
        inside = (r < self.R) & (z > self.leak_z) & (z < self.z_rim)
        escaped = (r >= self.R) | (z <= self.leak_z)
        return r, z, inside, escaped

    def geometry(self):
        return {
            "center_xy": [self.cx, self.cy],
            "outer_radius_m": self.R,
            "outer_radius_aabb_m": self.R_aabb,
            "z_bottom_m": self.z_bot,
            "z_rim_m": self.z_rim,
            "leak_plane_z_m": self.leak_z,
            "inner_aabb": [self.inner_lo.tolist(), self.inner_hi.tolist()],
            "inner_radius_m": self.inner_R,
            "interior_floor_z_m": self.floor_z,
            "interior_top_z_m": self.top_z,
            "interior_volume_m3": self.volume,
            "interior_volume_from_samples_m3": self.interior_sample_volume,
            "interior_sampling_m": [self.GRID_XY, self.GRID_XY, self.GRID_Z],
            "reference_pose": [self.pos0.tolist(), self.quat0.tolist()],
        }


def add_box(env, name, size, center, fixed_base=True, rgba=(0.6, 0.6, 0.6, 1.0), visual_only=False):
    """Add a box PrimitiveObject (unit cube scaled to @size = (x, y, z) metres) centred at @center, while the sim is
    stopped. Check its real extents with box_bounds() after play. visual_only=True: no collision (negative controls)."""
    from omnigibson.objects import PrimitiveObject

    obj = PrimitiveObject(
        name=name,
        primitive_type="Cube",
        fixed_base=fixed_base,
        scale=list(size),
        rgba=list(rgba),
        visual_only=visual_only,
    )
    env.scene.add_object(obj)
    obj.set_position_orientation(
        position=th.tensor(center, dtype=th.float32), orientation=th.tensor([0, 0, 0, 1], dtype=th.float32)
    )
    return obj


def box_bounds(obj):
    """{"lo": [x, y, z], "hi": [x, y, z]} from the object's collision AABB (the form _lib.recorder draws)."""
    lo, hi = [t.float().cpu() for t in obj.aabb]
    return {"lo": lo.tolist(), "hi": hi.tolist()}


def place_on(obj, top_z, xy, gap=0.005):
    """Move @obj (sim stopped) so its AABB bottom sits @gap above @top_z with its AABB centre over @xy."""
    lo, hi = [t.float().cpu() for t in obj.aabb]
    pos = obj.get_position_orientation()[0].float().cpu()
    shift = th.tensor(
        [xy[0] - (lo[0] + hi[0]).item() / 2, xy[1] - (lo[1] + hi[1]).item() / 2, top_z + gap - lo[2].item()]
    )
    obj.set_position_orientation(position=pos + shift)
