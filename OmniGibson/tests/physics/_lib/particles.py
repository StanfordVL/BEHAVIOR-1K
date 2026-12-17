# Generated from physics_suite/framework/particles.py by tools/sync_to_repo.py; edit the source.
# source sha256: 377dfc42db88472c
"""Particle helpers: generation, tracking, level metrics."""

import math

import torch as th

from _lib.case import NotMeasured


def particle_radius(system):
    """The system's particle radius. Raises if the system has none (a silent default would change every lattice and
    volume; fluid review X-12)."""
    r = getattr(system, "particle_radius", None)
    if r is None:
        raise AttributeError(f"particle system {getattr(system, 'name', system)!r} has no particle_radius")
    r = float(r)
    if not (r > 0 and math.isfinite(r)):
        raise ValueError(f"particle system {getattr(system, 'name', system)!r} has particle_radius {r}")
    return r


def particle_volume(system):
    """The volume OmniGibson's Filled state assigns to one particle: (2 r)^3 (filled.py)."""
    return (2 * particle_radius(system)) ** 3


def lattice_nodes(lo, hi, s):
    """Cubic lattice of spacing @s filling the box [lo, hi] (float64, (N, 3)), first node at lo + s/2 on every axis,
    ordered bottom-up: by z index, then x, then y (deterministic; no float sort)."""
    lo, hi = th.as_tensor(lo, dtype=th.float64), th.as_tensor(hi, dtype=th.float64)
    axes = [
        lo[i] + s / 2 + s * th.arange(int(math.floor(float(hi[i] - lo[i]) / s + 1e-9)), dtype=th.float64)
        for i in range(3)
    ]
    gz, gx, gy = th.meshgrid(axes[2], axes[0], axes[1], indexing="ij")
    return th.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


def clear_of_meshes(points, meshes, radius):
    """Backend-independent clearance test: True where a sphere of @radius at the point overlaps none of @meshes
    (trimesh.Trimesh, same frame as @points): unsigned distance to every triangle >= @radius, and not inside any
    watertight mesh. Returns (clear mask (N,), distance to the nearest triangle (N,))."""
    import numpy as np
    import trimesh

    q = np.asarray(points, dtype=np.float64)
    dmin = np.full(q.shape[0], np.inf)
    inside = np.zeros(q.shape[0], dtype=bool)
    for m in meshes:
        if len(m.faces) == 0 or q.shape[0] == 0:
            continue
        _, d, _ = trimesh.proximity.closest_point(m, q)
        dmin = np.minimum(dmin, d)
        if m.is_watertight:
            inside |= m.contains(q)
    return th.as_tensor((dmin >= radius) & ~inside), th.as_tensor(dmin)


def _pose_np(obj):
    from _lib.scene import _qmat

    pos, quat = obj.get_position_orientation()
    return pos.double().cpu().numpy(), _qmat(quat.double().cpu()).numpy()


def container_meshes_object_frame(container):
    """The container's collision meshes and its fillable volume's (visual, convex) meshes as trimesh, in the OBJECT
    frame (cached on the container). Built from the USD geometry with OmniGibson's live world pose of each mesh and of
    the object, so they are the same on every backend."""
    cache = getattr(container, "_obj_frame_meshes", None)
    if cache is not None:
        return cache
    from omnigibson.utils.usd_utils import mesh_prim_to_trimesh_mesh

    t, R = _pose_np(container.obj)

    def to_obj(prim):
        m = mesh_prim_to_trimesh_mesh(prim, include_normals=False, include_texcoord=False, world_frame=True)
        m.vertices = (m.vertices - t) @ R  # R^T (v - t), row form
        return m

    collision = []
    for link in container.obj.links.values():
        for cm in link.collision_meshes.values():
            collision.append(to_obj(cm.prim))
    volume = [to_obj(vm.prim) for vm in container.link.visual_meshes.values()]
    if not collision:
        raise RuntimeError(f"{container.obj.name}: no collision meshes found for the clearance test")
    if not volume:
        raise RuntimeError(f"{container.obj.name}: fillable link {container.link.name} has no visual mesh")
    container._obj_frame_meshes = {"collision": collision, "volume": volume}
    return container._obj_frame_meshes


def fill_container_lattice(container, system, fraction, check_contact=True, info=None, survey_radii=(), z_min=None):
    """Positions that fill @fraction of the container's interior volume from the bottom up, on a cubic lattice of
    spacing 2r restricted to OmniGibson's own interior test. Returns (positions (world), achieved_fraction).
    achieved_fraction = n (2r)^3 / V_interior, i.e. exactly the quantity Filled thresholds (at 0.2).
    @fraction "full" (or None): every lattice point that passes.

    The scene is the same on every backend (fix round 2, A7): the lattice is anchored in the container's OBJECT frame
    (at the fillable volume's bounding box from the USD geometry, not the backend's AABB), and the clearance test is
    geometric (clear_of_meshes against the USD collision meshes), not the backend's overlap query (PhysX's collision
    approximation and Newton's SDF disagree: stockpot "full" was 2077 vs 2347 points, bowl 37 vs 47).

    @check_contact (default True): drop lattice points whose particle sphere would overlap a collider: True = a sphere
    of the system's particle contact radius (what Filled.set_value -> generate_particles_from_link(check_contact=True)
    uses), a number = that radius [m], False = no check (water may start inside the walls: PhysX ejects such
    particles, Newton leaks them; explicit opt-out only).
    @info: dict that receives {lattice_inside, contact_radius_m, contact_test, clear_capacity, contact_dropped,
    n_collision_meshes, backend_overlap_of_chosen (diagnostic: how many chosen points the BACKEND's own overlap test
    flags; needs a playing sim), achieved_fraction, n}.
    @survey_radii: radii [m] for which @info["clear_capacity_by_radius"] gets the number of inside points clear.
    @z_min (world z [m], optional): only lattice points with centre z >= @z_min (e.g. a second system layered on top of
    a first one); @fraction still counts against the whole interior volume."""
    s = 2 * particle_radius(system)
    geo = container_meshes_object_frame(container)
    import numpy as np

    vb = np.concatenate([m.bounds for m in geo["volume"]], axis=0)
    lat_obj = lattice_nodes(vb.min(axis=0), vb.max(axis=0), s)
    t, R = _pose_np(container.obj)
    world = th.as_tensor(lat_obj.numpy() @ R.T + t)  # R p + t
    inside = container.in_volume(world.float())
    if z_min is not None:
        inside &= world[:, 2] >= float(z_min)
    lat_obj, world = lat_obj[inside], world[inside]
    full = fraction in (None, "full")
    n = None if full else int(round(fraction * container.volume / s**3))
    rad = None
    if check_contact is True:
        rad = float(system.particle_contact_radius)
    elif check_contact not in (False, None):
        rad = float(check_contact)
    n_inside = int(lat_obj.shape[0])
    if info is not None and survey_radii:
        info["clear_capacity_by_radius"] = {
            f"{float(sr):.5f}": int(clear_of_meshes(lat_obj, geo["collision"], float(sr))[0].sum())
            for sr in survey_radii
        }
    dropped = 0
    if rad is not None:
        clear, _ = clear_of_meshes(lat_obj, geo["collision"], rad)
        dropped = int((~clear).sum())
        lat_obj, world = lat_obj[clear], world[clear]
    capacity = int(lat_obj.shape[0])
    if full:
        n = capacity
    if n > capacity:
        raise ValueError(
            f"requested fraction {fraction} needs {n} lattice points, only {capacity} inside"
            + (f" and clear of colliders ({dropped} of {n_inside} overlap a {rad} m sphere)" if rad else "")
        )
    pts = world[:n].float()
    if info is not None:
        info.update(
            {
                "lattice_inside": n_inside,
                "contact_radius_m": rad,
                "contact_test": "geometric: USD collision meshes, object frame" if rad else "none",
                "clear_capacity": capacity,
                "contact_dropped": dropped,
                "n_collision_meshes": len(geo["collision"]),
                "n": n,
                "achieved_fraction": n * s**3 / container.volume,
            }
        )
        try:
            import omnigibson as og

            if og.sim.is_playing() and rad is not None:
                hit = [bool(og.sim.physics_backend.overlap_sphere_any(rad, x.tolist())) for x in pts]
                info["backend_overlap_of_chosen"] = int(sum(hit))
        except Exception as e:  # noqa: BLE001  diagnostic only
            info["backend_overlap_of_chosen"] = f"not available: {e!r}"
    return pts, n * s**3 / container.volume


def positions(system):
    return system.get_particles_position_orientation()[0].detach().float().cpu()


def velocities(system):
    """The instancer's particle velocity attribute (Newton only). Raises on PhysX: there the attribute is not updated
    by the simulation (it reads back the spawn velocity; f3_pour_1202_1238). Use SpeedFromPositions (a position
    difference over a step) for speeds on every backend."""
    from omnigibson.macros import gm

    if gm.PHYSICS_BACKEND != "newton":
        raise RuntimeError(f"particle velocities are stale on {gm.PHYSICS_BACKEND}; use particles.SpeedFromPositions")
    v = system.default_particle_instancer.particle_velocities
    return th.as_tensor(v).detach().float().cpu()


class SpeedFromPositions:
    """Per-particle speed from positions, the same on every backend: call update(positions, t) every sample;
    speed() is |p(t) - p(t_prev)| / (t - t_prev) of the last two samples (NotMeasured before two samples or when
    the particle count changed)."""

    def __init__(self):
        self.prev = None
        self.cur = None

    def update(self, p, t):
        self.prev, self.cur = self.cur, (p.detach().double().cpu().clone(), float(t))

    def speed(self):
        if self.prev is None or self.cur is None:
            return NotMeasured("fewer than two position samples")
        (p0, t0), (p1, t1) = self.prev, self.cur
        if p0.shape != p1.shape or t1 <= t0:
            return NotMeasured("particle count changed between samples" if p0.shape != p1.shape else "same time")
        return ((p1 - p0).norm(dim=1) / (t1 - t0)).float()


def crossing_points(region_fn, p_prev, p_now, iters=8):
    """For segments p_prev -> p_now whose start is NOT escaped and end IS escaped (per region_fn(points) -> escaped
    mask), the first escaped point along the segment (bisection, 8 halvings = 1/256 of a step). Used to classify an
    exit where it happened, not where the particle was at the next 30 Hz sample (fluid review X-13)."""
    lo, hi = p_prev.clone(), p_now.clone()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        esc = region_fn(mid)
        hi = th.where(esc.unsqueeze(1), mid, hi)
        lo = th.where(esc.unsqueeze(1), lo, mid)
    return hi


class ExitTracker:
    """Follows every particle against a Container's interior region (scene.Container.region: OmniGibson's interior
    test widened horizontally by @band, not downward). Arrays grow when particles are appended.

    Positions are mapped into the container's reference frame with its current pose at every update (the container
    may slide or tilt a little; fluid review X-2). A particle's exit is classified once (sticky), at the point where
    its path between two samples crossed out of the container (interpolated, X-13):
        over_rim  it was over the opening (z >= interior top, within the footprint) at some point since it entered,
                  or it crossed out at/above the interior top
        bottom    crossed out below the interior floor of its column, within the footprint (into / through the base;
                  water under the container counts here whatever the support is; X-1)
        walls     anything else (through / into a side wall)
    Buckets at the end: in_pot (inside now), bottom / walls / over_rim (exited and not back inside), above (never
    escaped, over the opening now), missed (never inside, escaped).

    @particle_radius (preferred) sets the band; without it a 7.5 mm band is used (the Newton water radius is 7.1 mm).
    Call update() once with the spawn positions BEFORE the first physics step: water that leaves during the first step
    is otherwise never seen inside and ends up 'missed' instead of in its exit bucket."""

    EXIT = {1: "bottom", 2: "walls", 3: "over_rim"}
    DEFAULT_BAND = 0.0075

    def __init__(self, container, particle_radius=None, band=None, follow_pose=True):
        self.c = container
        self.band = (
            band if band is not None else (particle_radius if particle_radius is not None else self.DEFAULT_BAND)
        )
        self.follow_pose = follow_pose
        self.entered = th.zeros(0, dtype=th.bool)
        self.rimmed = th.zeros(0, dtype=th.bool)
        self.exit_cls = th.zeros(0, dtype=th.int8)
        self.exit_r = th.zeros(0)  # distance from the container axis at the crossing (nan: not yet)
        self.exit_z = th.zeros(0)  # height of the crossing minus the interior floor (nan: not yet)
        self.last_inside = None
        self.last_above = None
        self.last_escaped = None
        self.last_p_ref = None

    def _grow(self, n):
        g = n - self.entered.shape[0]
        if g <= 0:
            return
        self.entered = th.cat([self.entered, th.zeros(g, dtype=th.bool)])
        self.rimmed = th.cat([self.rimmed, th.zeros(g, dtype=th.bool)])
        self.exit_cls = th.cat([self.exit_cls, th.zeros(g, dtype=th.int8)])
        self.exit_r = th.cat([self.exit_r, th.full((g,), float("nan"))])
        self.exit_z = th.cat([self.exit_z, th.full((g,), float("nan"))])
        if self.last_p_ref is not None:
            self.last_p_ref = th.cat([self.last_p_ref, th.full((g, 3), float("nan"))])

    def update(self, p=None, *, p_world=None, p_ref=None, pose=None):
        """Positions in an EXPLICIT frame: p_world= (mapped into the reference frame with @pose, default the
        container's pose_now(); follow_pose=False: taken as is) or p_ref= (already mapped). A bare positional @p is
        WORLD positions (backward compatible). Same contract as liquid_motion.SpillTracker.update."""
        if p is not None:
            if p_world is not None or p_ref is not None:
                raise TypeError("positional positions are world positions; do not also pass p_world= / p_ref=")
            p_world = p
        if p_world is not None and not self.follow_pose:
            p_ref, p_world = p_world.float(), None
        p_ref = self.c.map_points(p_world=p_world, p_ref=p_ref, pose=pose)
        self._grow(p_ref.shape[0])
        r, z, inside, above, escaped = self.c.region(p_ref, self.band)
        self.entered |= inside
        self.rimmed |= self.entered & self.c.over_opening(r, z, above, self.band)
        new = self.entered & escaped & (self.exit_cls == 0)
        if new.any():
            idx = th.nonzero(new).squeeze(1)
            cur = p_ref[idx]
            if self.last_p_ref is not None:
                prev = self.last_p_ref[idx]
                ok = th.isfinite(prev).all(dim=1)
                prev = th.where(ok.unsqueeze(1), prev, cur)
                cross = crossing_points(lambda q: self.c.region(q, self.band)[4], prev, cur)
            else:
                cross = cur
            rc = th.sqrt((cross[:, 0] - self.c.cx) ** 2 + (cross[:, 1] - self.c.cy) ** 2)
            zc = cross[:, 2]
            floor = self.c.floor_at(cross)
            cls = th.where(
                self.rimmed[idx] | (zc >= self.c.top_z),
                th.tensor(3, dtype=th.int8),
                th.where(
                    (zc < floor + 0.5 * self.c.GRID_Z) & (rc < self.c.R),
                    th.tensor(1, dtype=th.int8),
                    th.tensor(2, dtype=th.int8),
                ),
            )
            self.exit_cls[idx] = cls
            self.exit_r[idx] = rc
            self.exit_z[idx] = zc - floor
        self.last_inside, self.last_above, self.last_escaped = inside, above, escaped
        self.last_p_ref = p_ref

    def buckets(self):
        ins, esc = self.last_inside, self.last_escaped
        out = {
            "in_pot": int(ins.sum()),
            "bottom": int(((self.exit_cls == 1) & ~ins).sum()),
            "walls": int(((self.exit_cls == 2) & ~ins).sum()),
            "over_rim": int(((self.exit_cls == 3) & ~ins).sum()),
            "above": int((~ins & ~esc & (self.exit_cls == 0)).sum()),
            "missed": int((~self.entered & ~ins & esc).sum()),
        }
        out["unaccounted"] = int(ins.shape[0]) - sum(out.values())
        return out

    def lost_fraction(self):
        """Particles that left the container (bottom + walls + over_rim) or were never in it (missed), over all."""
        if self.last_inside is None or int(self.last_inside.shape[0]) == 0:
            return NotMeasured("no particle tracked")
        b = self.buckets()
        n = int(self.last_inside.shape[0])
        return (b["bottom"] + b["walls"] + b["over_rim"] + b["missed"]) / n

    def lost_count(self):
        """Number of particles that left the container (bottom + walls + over_rim) or were never in it (missed): the
        COUNT behind lost_fraction (leak rules are counts: 0 particles; the band is measurement tolerance only)."""
        if self.last_inside is None or int(self.last_inside.shape[0]) == 0:
            return NotMeasured("no particle tracked")
        b = self.buckets()
        return b["bottom"] + b["walls"] + b["over_rim"] + b["missed"]

    def exit_radius_quantiles(self, cls=1, qs=(0.1, 0.5, 0.9)):
        """Quantiles of the distance from the container axis at which particles of exit class @cls (1 = bottom)
        crossed out, in units of the container's outer radius R; None if there are none."""
        r = self.exit_r[(self.exit_cls == cls) & th.isfinite(self.exit_r)]
        if r.numel() == 0:
            return None
        return {f"q{int(q * 100)}": float(th.quantile(r, q)) / self.c.R for q in qs}

    def colour_index(self):
        """0 in_pot, 1 bottom, 2 walls, 3 over_rim, 4 missed/above: by FINAL bucket (for the video)."""
        ins = self.last_inside
        col = th.zeros(ins.shape[0], dtype=th.long)
        for k in (1, 2, 3):
            col[(self.exit_cls == k) & ~ins] = k
        col[(self.exit_cls == 0) & ~ins] = 4
        return col


def water_level(p, mask, container, system, voxel=None):
    """Level metrics of the particles in @mask (positions @p in the container's reference frame; world is fine for a
    container that has not moved), fluid review X-7:
        surface_m                 top of the water (98th percentile centre + r) above the interior floor
        flat_reference_height_m   where a flat surface of the same volume (n (2r)^3) would sit above the interior
                                  floor, from the sampled interior cross-sections (bowls included)
        height_over_flat_reference = surface_m / flat_reference_height_m (1 = flat, incompressible)
        height_m                  layer thickness (q98 + r) - (q02 - r), centres +- one radius
    Heights also in voxel units when @voxel is given.
    Returns NotMeasured when @mask selects no particle (lvl.get(k) / lvl[k] then give NotMeasured too)."""
    if mask is None or int(mask.sum()) == 0:
        return NotMeasured("no particle in the mask (nothing left to measure a level from)")
    rp = particle_radius(system)
    z = p[mask, 2]
    r = th.sqrt((p[mask, 0] - container.cx) ** 2 + (p[mask, 1] - container.cy) ** 2)
    q = lambda t, f: float(th.quantile(t.float(), f))  # noqa: E731
    lo, hi = q(z, 0.02), q(z, 0.98)
    height = (hi + rp) - (lo - rp)
    surface = hi + rp - container.floor_z
    flat = container.flat_level(int(mask.sum()) * particle_volume(system))
    out = {
        "surface_m": surface,
        "height_m": height,
        "flat_reference_height_m": flat,
        "height_over_flat_reference": surface / flat if flat > 0 else None,
        "floor_gap_to_interior_bottom_m": lo - container.floor_z,
        "spread_r_p95_over_inner_r": q(r, 0.95) / container.inner_R,
        "n": int(mask.sum()),
    }
    if voxel:
        out["floor_gap_voxels"] = out["floor_gap_to_interior_bottom_m"] / voxel
        out["height_voxels"] = height / voxel
    return out


def window_stats(t, xs, last_s, t_end=None):
    """Mean / max / min of the samples @xs taken at times @t within the last @last_s seconds (None samples skipped).
    G metrics should gate on these, not on a single end-of-run snapshot (fluid review X-11).
    Returns NotMeasured when there is no usable sample in the window (NotMeasured samples are skipped like None)."""
    from _lib.case import is_not_measured

    if not t:
        return NotMeasured("no samples")
    t_end = t[-1] if t_end is None else t_end
    v = [x for tt, x in zip(t, xs) if tt >= t_end - last_s - 1e-9 and x is not None and not is_not_measured(x)]
    if not v:
        return NotMeasured(f"no sample in the last {last_s} s")
    return {"mean": sum(v) / len(v), "max": max(v), "min": min(v), "n": len(v), "from_s": t_end - last_s, "to_s": t_end}


# ---------------------------------------------------------------------------------------------------------------------
# Particle add / remove events and the velocity of the particles NOT touched by them (p1_particle_add_remove; the same
# invariant in every case that adds or removes particles while it is scored: F3 emitter, F7 faucet + drain, X1 / X2
# remover, G1 batch pours).
# ---------------------------------------------------------------------------------------------------------------------
GRAVITY = 9.81


class ParticleEventSpy:
    """Records every generate_particles / remove_particles call on @system: the case's own calls and OmniGibson's
    (ParticleSource / ParticleSink / ParticleRemover call these methods on the system object). The originals are
    called unchanged (the spy only records which indices were added / removed, so particle identities can be followed
    across the event); close() restores them. It does not touch the simulation."""

    def __init__(self, system):
        self.system = system
        self.events = []  # (kind, n_before, n_added | removed-index tensor)
        self.n_calls = {"add": 0, "remove": 0}
        gen, rem = system.generate_particles, system.remove_particles

        def generate_particles(*a, **k):
            n0 = int(system.n_particles)
            out = gen(*a, **k)
            n_add = int(system.n_particles) - n0
            if n_add:
                self.events.append(("add", n0, n_add))
            self.n_calls["add"] += 1
            return out

        def remove_particles(*a, **k):
            idxs = k.get("idxs", a[0] if a else None)
            n0 = int(system.n_particles)
            idx = th.as_tensor(idxs if idxs is not None else [], dtype=th.long).reshape(-1).cpu()
            out = rem(*a, **k)
            if idx.numel():
                self.events.append(("remove", n0, idx))
            self.n_calls["remove"] += 1
            return out

        system.generate_particles = generate_particles  # instance attribute: shadows the class method
        system.remove_particles = remove_particles

    def take(self):
        ev, self.events = self.events, []
        return ev

    def close(self):
        for name in ("generate_particles", "remove_particles"):
            self.system.__dict__.pop(name, None)


def index_map(n_prev, events):
    """For the particle array after @events (ParticleEventSpy.take()), the index each particle had before them
    (-1: added by an event). None if the events do not chain onto @n_prev particles (bookkeeping lost)."""
    src = th.arange(int(n_prev))
    for kind, n_before, x in events:
        if n_before != src.shape[0]:
            return None
        if kind == "add":
            src = th.cat([src, th.full((int(x),), -1, dtype=src.dtype)])
        else:
            keep = th.ones(src.shape[0], dtype=th.bool)
            keep[x[(x >= 0) & (x < src.shape[0])]] = False
            src = src[keep]
    return src


def interaction_radius(system):
    """Distance within which a particle feels another one: Newton MPM 2 grid cells (quadratic B-spline transfer
    spans 1.5 cells), PhysX PBD 2 particle contact radii."""
    from omnigibson.macros import gm

    if gm.PHYSICS_BACKEND == "newton":
        from _lib.variants import current_voxel

        v = current_voxel()
        if v:
            return 2.0 * float(v)
    return 2.0 * float(getattr(system, "particle_contact_radius", 2 * particle_radius(system)))


class EventVelocityCheck:
    """Particles NOT touched by an add / remove event must keep their velocity across it (TEST_PLAN P1).

    Every step's positions go to sample(p) (world frame, right after og.sim.step()). For every step s during which
    particles were added or removed (or the step before it: the engine may apply an event made after the physics of
    step s-1 only in step s), the particles that existed in all three samples s-2, s-1, s and were in the free-flight
    zone (@zone(p) -> bool mask, at all three samples) give velocities FROM POSITIONS
        v_before = (p[s-1] - p[s-2]) / dt,   v_after = (p[s] - p[s-1]) / dt
    In free flight v_after_z - v_before_z = -g dt exactly (uniform gravity, any number of substeps), so
        error = |median(dv_z) + g dt| / (g dt)
    is 0 when velocities are kept and >= 1 when they are reset (a one-off reset to rest gives dv_z = +|v_before|; an
    event every step that resets every step gives dv_z ~ 0). The gate is error <= TOL = 0.5: half the free-fall gain
    of one step, midway between the two. An event pair with fewer than @min_particles free-flying untouched particles
    is not judged (counted in n_event_pairs_unmeasured).
    @min_fall_speed (m/s, optional): only particles that were already falling at least that fast before the event
    (v_before_z <= -min_fall_speed) are used; for streams that end in a pool inside the zone (resting water would pull
    the median to dv = 0). If the backend resets velocities at every event, nothing may reach that speed: then no pair
    is judged and the metric is NotMeasured (the rule fails unless if_not_measured: info).
    Untouched also means out of reach of the event: particles within @exclude_r of an added particle (its first
    sample) or of a removed one (its last sample) are not used, because sharing momentum with a particle that appears
    at rest next to them is physics, not a reset (Newton MPM couples everything within ~2 grid cells: a new particle
    in the same voxel slows a falling one). interaction_radius(system) gives the default.
    """

    TOL = 0.5

    def __init__(self, system, dt, zone, min_particles=5, g=GRAVITY, min_fall_speed=None, exclude_r=None):
        self.spy = ParticleEventSpy(system)
        self.dt, self.zone, self.min_n, self.g = float(dt), zone, int(min_particles), float(g)
        self.min_fall_speed = min_fall_speed
        self.exclude_r = interaction_radius(system) if exclude_r is None else float(exclude_r)
        self.hist = []  # last three (p, src-index map from the previous sample or None, had_events)
        self.pairs = []  # per judged event pair: {t_s, n, dv_z_median, v_before_z_median, v_after_z_median, error}
        self.n_unmeasured = 0
        self.n_event_steps = 0
        self.bookkeeping_lost = 0

    def sample(self, p, t=None):
        ev = self.spy.take()
        p = p.detach().double().cpu()
        if ev:
            self.n_event_steps += 1
        src = index_map(self.hist[-1][0].shape[0], ev) if self.hist else None
        if self.hist and src is None:
            self.bookkeeping_lost += 1
        if src is not None and src.shape[0] != p.shape[0]:
            src = None
            self.bookkeeping_lost += 1
        self.hist = (self.hist + [(p, src, bool(ev))])[-3:]
        if len(self.hist) < 3:
            return
        (p0, _, _), (p1, m1, e1), (p2, m2, e2) = self.hist
        if not (e1 or e2):
            return
        if m1 is None or m2 is None:
            self.n_unmeasured += 1
            return
        i1 = m2  # index in sample s-1 of every particle of sample s
        ok = i1 >= 0
        i0 = th.full_like(i1, -1)
        i0[ok] = m1[i1[ok]]
        ok &= i0 >= 0
        j2 = th.nonzero(ok).squeeze(1)
        j1, j0 = i1[j2], i0[j2]
        a, b, c = p0[j0], p1[j1], p2[j2]
        fin = th.isfinite(a).all(1) & th.isfinite(b).all(1) & th.isfinite(c).all(1)
        sel = fin & self.zone(a) & self.zone(b) & self.zone(c)
        # out of reach of the event particles: added ones (src -1) at their first sample, removed ones at their last
        ev_pts = []
        for (pa, _, _), (pb, mb, _) in ((self.hist[0], self.hist[1]), (self.hist[1], self.hist[2])):
            ev_pts.append(pb[mb < 0])
            gone = th.ones(pa.shape[0], dtype=th.bool)
            gone[mb[mb >= 0]] = False
            ev_pts.append(pa[gone])
        ev_pts = th.cat(ev_pts)
        if self.exclude_r > 0 and ev_pts.shape[0] and bool(sel.any()):
            ii = th.nonzero(sel).squeeze(1)
            near = th.zeros(ii.shape[0], dtype=th.bool)
            for k in range(0, ev_pts.shape[0], 4096):
                e = ev_pts[k : k + 4096]
                near |= (th.cdist(b[ii], e) < self.exclude_r).any(1) | (th.cdist(c[ii], e) < self.exclude_r).any(1)
            sel[ii[near]] = False
        if self.min_fall_speed is not None:
            sel &= (b[:, 2] - a[:, 2]) / self.dt <= -float(self.min_fall_speed)
        n = int(sel.sum())
        if n < self.min_n:
            self.n_unmeasured += 1
            return
        vb = (b[sel, 2] - a[sel, 2]) / self.dt
        va = (c[sel, 2] - b[sel, 2]) / self.dt
        dv = float((va - vb).median())
        gdt = self.g * self.dt
        self.pairs.append(
            {
                "t_s": t,
                "n": n,
                "dv_z_median_m_s": dv,
                "v_before_z_median_m_s": float(vb.median()),
                "v_after_z_median_m_s": float(va.median()),
                "expected_dv_z_m_s": -gdt,
                "error_over_g_dt": abs(dv + gdt) / gdt,
            }
        )

    def metrics(self):
        """error_over_g_dt_max (NotMeasured if no event pair could be judged) and the bookkeeping."""
        errs = [x["error_over_g_dt"] for x in self.pairs]
        worst = max(self.pairs, key=lambda x: x["error_over_g_dt"]) if self.pairs else None
        return {
            "error_over_g_dt_max": max(errs)
            if errs
            else NotMeasured(
                f"no add/remove event with >= {self.min_n} untouched particles in free flight "
                f"({self.n_event_steps} event steps)"
            ),
            "n_event_pairs_judged": len(self.pairs),
            "n_event_pairs_unmeasured": self.n_unmeasured,
            "n_event_steps": self.n_event_steps,
            "n_calls": dict(self.spy.n_calls),
            "bookkeeping_lost": self.bookkeeping_lost,
            "worst_pair": worst,
            "first_pairs": self.pairs[:5],
            "tolerance_over_g_dt": self.TOL,
            "min_fall_speed_m_s": self.min_fall_speed,
            "exclude_r_m": self.exclude_r,
            "g_dt_m_s": self.g * self.dt,
        }

    def close(self):
        self.spy.close()
