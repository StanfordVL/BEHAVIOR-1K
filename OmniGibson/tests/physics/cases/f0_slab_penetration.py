# Generated from physics_suite/cases/f0_slab_penetration.py by tools/sync_to_repo.py; edit the source.
# source sha256: 303566813dff6596
"""F0: water resting on a thin fixed slab, no container (isolates the F1 leak mechanism).

Hypothesis under test: Newton's MPM water passes through colliders thinner than about one voxel (container bases and
walls are a few mm thick, the default voxel is 5 cm). A flat slab has no corners, rims or interior test, so any water
found below it went through it.

Scene: empty scene; a fixed box slab (@slab_size x @slab_size x @t) whose bottom is @slab_bottom_z above the floor.
A block of water (cubic lattice, spacing 2r, footprint @water_size x @water_size, @h tall) rests just above the slab
top at its centre, zero velocity. Then wait @duration.

Ground truth (independent of OmniGibson predicates): every particle is classified the first time it drops below the
slab bottom plane: inside the slab footprint -> penetrated (went through the slab), outside -> off_edge (ran over the
edge). Water that runs off and spreads on the floor under the slab therefore never counts as penetrated. Penetrations
are split by where they happened: through the face (more than one voxel from every slab edge; on PhysX 4 particle radii)
or near an edge (water running over the edge can be smeared around it by the grid).

Gate (G1): water that went through the face PLUS water whose centre is inside the slab volume (worst over the last
@window_s). G1 applies only to the gating configuration (t 10 mm, slab bottom 0.30 m, voxel 2.5 cm: thresholds.yaml
`when`); every other thickness / height / voxel is a characterisation sweep (I). @voxel is a case default (0.025, the
Newton default since #2403; was 0.05) so the `when` can name it; on Newton the run checks that the solver really uses it. A centre inside the solid means the water sank more than one radius into it; on Newton that happens when the
slab's top face falls between MPM grid sample planes (fluid review F0-1: two runs had 100% of the water inside a
2-3 cm slab and used to PASS).

@control (negative control, TEST_PLAN 4.9):
    none          normal run
    no_collision  the slab is visual only (no collider): the water falls through it, G1 must FAIL. The collider
                  validity check then expects NO matching MPM collider.
Backends: Newton (MPM) and PhysX (PBD particles). The MPM-collider check and voxel-based numbers are Newton-only.
"""

import time

import torch as th

from _lib import mpm_debug as MD
from _lib import particles as P
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import scene as S
from _lib.case import case
from _lib.variants import current_voxel

# Final bucket of each particle (colour index of the particle video)
BUCKETS = ["on_slab", "penetrated", "off_edge", "in_slab"]
PALETTE = ["#2b7bba", "#d62728", "#ff7f0e", "#9467bd"]
NAMES = ["on slab", "penetrated (below slab, inside footprint)", "off edge", "inside slab"]


@case(
    id="f0_slab_penetration",
    family="F",
    layer="L0",
    priority="P0",
    requirement="Water resting on a fixed solid slab stays on top of it whatever the slab's thickness: BEHAVIOR "
    "containers have bases and walls a few mm thick, so MPM water must not pass through thin colliders.",
    defaults={
        "t": 0.01,
        "h": 0.03,
        "slab_size": 2.0,
        "water_size": 0.3,
        "slab_bottom_z": 0.3,
        "duration": 10.0,
        "frame_every": 1,
        "series_every_s": 0.1,
        "rgb_every": 2,
        "rgb_elev": 12,
        "rgb_az": -60,
        "rgb_distance": 1.2,
        "rgb_target_z_frac": 0.6,
        "rgb_tint": True,
        "window_s": 2.0,
        "control": "none",
        "voxel": 0.025,
    },
)
def run(ctx):
    import omnigibson as og

    prm = ctx.params
    t, L, z0 = float(prm["t"]), float(prm["slab_size"]), float(prm["slab_bottom_z"])
    env = ctx.env = S.make_env()
    if prm["control"] not in ("none", "no_collision"):
        raise ValueError(f"unknown control {prm['control']!r}")
    no_col = prm["control"] == "no_collision"
    slab = S.add_box(env, "slab", (L, L, t), (0.0, 0.0, z0 + t / 2), fixed_base=True, visual_only=no_col)
    from omnigibson.macros import gm

    if gm.PHYSICS_BACKEND != "newton":
        # Scene-construction workaround: OmniGibson on PhysX fails in og.sim.play() (RigidBodyViewAPI: the rigid body
        # view is None) when the scene has no dynamic rigid body at all. A 5 cm cube resting on the floor 3 m away.
        S.add_box(env, "physx_view_dummy", (0.05, 0.05, 0.05), (3.0, 3.0, 0.025), fixed_base=False)
    og.sim.play()
    S.step(5)
    sb = S.box_bounds(slab)
    if no_col:  # a visual-only prim may report a degenerate collision AABB: use the requested geometry
        sb = {"lo": [-L / 2, -L / 2, z0], "hi": [L / 2, L / 2, z0 + t]}
    lo, hi = th.tensor(sb["lo"]), th.tensor(sb["hi"])
    ext = (hi - lo).tolist()
    ctx.check(
        "slab_dimensions",
        max(abs(ext[0] - L), abs(ext[1] - L), abs(ext[2] - t)) < 1e-3,
        {"extent_m": ext, "requested_m": [L, L, t]},
    )
    ctx.check("slab_raised", lo[2].item() >= 0.3 - 1e-3, {"bottom_z_m": lo[2].item()})  # room to fall below it
    top, bot = hi[2].item(), lo[2].item()
    cx, cy = ((lo[:2] + hi[:2]) / 2).tolist()
    pose0 = slab.get_position_orientation()[0].float().cpu()

    # ---- water block on a 2r lattice, resting 1 mm above the slab top ----
    water = env.scene.get_system("water")
    r = P.particle_radius(water)
    s = 2 * r
    n_xy = max(1, round(float(prm["water_size"]) / s))
    n_z = max(1, round(float(prm["h"]) / s))
    off = (th.arange(n_xy) - (n_xy - 1) / 2) * s
    zs = top + 0.001 + s / 2 + th.arange(n_z) * s
    pts = th.stack(th.meshgrid(cx + off, cy + off, zs, indexing="ij"), dim=-1).reshape(-1, 3).float()
    footprint_xy = n_xy * s
    inside_fp = lambda q: (q[:, 0] - cx).abs().lt(L / 2) & (q[:, 1] - cy).abs().lt(L / 2)  # noqa: E731
    edge_dist = lambda q: th.minimum(L / 2 - (q[:, 0] - cx).abs(), L / 2 - (q[:, 1] - cy).abs())  # noqa: E731
    ctx.check(
        "spawned_above_slab",
        bool(((pts[:, 2] - r) > top).all() and inside_fp(pts).all()),
        {"lowest_particle_bottom_minus_slab_top_m": (pts[:, 2] - r).min().item() - top},
    )
    water.generate_particles(positions=pts, velocities=th.zeros_like(pts))
    og.sim.step()
    n = water.n_particles
    voxel = current_voxel()
    ctx.check("all_particles_spawned", n == pts.shape[0], {"spawned": n, "requested": int(pts.shape[0])})
    newton = gm.PHYSICS_BACKEND == "newton"
    if newton:
        # @voxel is a case default (so G1's `when` can name it) but only an explicit param reaches the solver
        # (_lib.variants): the solver's voxel must be the one the params claim.
        ctx.check(
            "voxel_as_params",
            voxel is not None and abs(voxel - float(prm["voxel"])) < 1e-9,
            {"solver_voxel_m": voxel, "params_voxel_m": prm["voxel"]},
        )
        # The slab must be one of the colliders the MPM solver uses, at the right place (else: scene problem); the
        # no_collision control must have none.
        mpm = MD.colliders(og.sim.physics_backend)
        ctx.info["mpm_colliders"] = mpm
        hits = MD.find_box(mpm, sb["lo"], sb["hi"])
        ctx.check(
            "slab_is_mpm_collider",
            bool(hits) != no_col,
            {"matching_collider_ids": hits, "error": mpm.get("error"), "expected": not no_col},
        )
    else:
        ctx.info["mpm_colliders"] = f"n/a ({gm.PHYSICS_BACKEND})"
    edge_margin = voxel if voxel else 4 * r  # "near an edge": one MPM voxel (Newton), 4 particle radii (PhysX)
    flat0 = n * s**3 / footprint_xy**2  # = n_z * 2r: the layer height before anything moves
    ctx.info.update(
        {
            "particle_radius_m": r,
            "particle_volume_m3": s**3,
            "n_particles": n,
            "lattice": {"n_xy": n_xy, "n_z": n_z, "footprint_m": footprint_xy, "height_m": n_z * s},
            "slab": {**sb, "top_z_m": top, "bottom_z_m": bot, "thickness_m": t, "size_m": L},
            "thickness_over_voxel": t / voxel if voxel else None,
            "edge_margin_m": edge_margin,
            "control": prm["control"],
            # MPM grid nodes sit at integer multiples of the voxel size (newton's fixed Grid3D rounds the particle
            # bounds to whole voxels), so the slab's position relative to the node planes is known exactly.
            "grid": _node_alignment(bot, top, voxel) if voxel else None,
            "water_height_over_voxel": n_z * s / voxel if voxel else None,
        }
    )

    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    ctx.begin_scoring()
    series_every = max(1, int(round(prm["series_every_s"] / dt)))
    cls = th.zeros(n, dtype=th.int8)  # 0 not below the slab yet, 1 penetrated, 2 off_edge (fixed at first crossing)
    cross_edge_dist = th.full((n,), float("nan"))  # distance to the nearest slab edge where a particle penetrated
    first_pen_t = None
    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm["rgb_tint"],
    )
    # Rendered video (only with a render backend, e.g. render=kit): a low side view aimed between the floor and the
    # slab, so the water on top and anything that went through (falling / spreading on the floor) are both in frame.
    target = (cx, cy, prm["rgb_target_z_frac"] * top)
    rgb.aim(
        RGB.orbit_eye(target, distance=prm["rgb_distance"], azimuth_deg=prm["rgb_az"], elevation_deg=prm["rgb_elev"]),
        target,
    )
    series = {"t": [], "penetrated": [], "off_edge": [], "in_slab": [], "on_slab": [], "face_or_in_slab": []}
    face_now = lambda: int((cls == 1).logical_and(cross_edge_dist > edge_margin).sum()) / n  # noqa: E731
    count_drift, nonfinite, step_ms = 0, 0, []
    p = P.positions(water)
    p_prev = p
    for k in range(n_steps):
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        p_prev, p = p, P.positions(water)
        count_drift = max(count_drift, abs(p.shape[0] - n))
        if p.shape[0] != n:
            break
        nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum()))
        tt = (k + 1) * dt
        below = (p[:, 2] < bot) & (cls == 0)
        if below.any():
            fp = inside_fp(p)
            cls = th.where(below & fp, th.tensor(1, dtype=th.int8), cls)
            cross_edge_dist = th.where(below & fp, edge_dist(p), cross_edge_dist)
            cls = th.where(below & ~fp, th.tensor(2, dtype=th.int8), cls)
            if first_pen_t is None and bool((below & fp).any()):
                first_pen_t = tt
        col = _buckets(p, cls, inside_fp, top, bot)
        if k % series_every == 0 or k == n_steps - 1:
            series["t"].append(tt)
            for i, name in enumerate(BUCKETS):
                series[name].append(int((col == i).sum()) / n)
            series["face_or_in_slab"].append(face_now() + series["in_slab"][-1])
        rec.maybe(k, tt, p, {"penetrated": int((cls == 1).sum())})
        rgb.maybe(k)
    ctx.info["rgb_video"] = rgb.close()

    # ---- invariants (H) ----
    ctx.invariants = {"count_drift_max": count_drift, "nonfinite_max": nonfinite}

    # ---- metrics (G / I) ----
    col = _buckets(p, cls, inside_fp, top, bot)
    counts = {name: int((col == i).sum()) for i, name in enumerate(BUCKETS)}
    on = col == 0
    layer = _layer(p[on], top, r, s, voxel, cx, cy) if on.any() else {}
    if layer:
        layer["flat_reference_initial_footprint_m"] = flat0
        layer["height_over_flat_reference_initial_footprint"] = layer["height_m"] / flat0
    # speed from the last two positions: the PhysX particle velocity attribute is not updated by the simulation
    vel = (p - p_prev) / dt if p_prev.shape[0] == p.shape[0] else None
    ts = series["t"]

    def time_to(frac):
        return next((x for x, y in zip(ts, series["penetrated"]) if y >= frac), None)

    pen = cls == 1
    face = pen & (cross_edge_dist > edge_margin)  # went through the slab face, away from every edge
    in_slab = col == 3
    w_lost = P.window_stats(ts, series["face_or_in_slab"], prm["window_s"])
    w_in = P.window_stats(ts, series["in_slab"], prm["window_s"])
    ctx.metrics = {
        # G1: through the face + inside the solid, worst over the last @window_s
        "lost_into_or_through_slab_fraction": w_lost["max"],
        "in_slab_fraction_window_max": w_in["max"],
        "retained_layer_volume_ratio": _retained_volume(p, (cls == 0) & inside_fp(p) & (p[:, 2] >= bot), s, n),
        "buckets": counts,
        "penetrated_fraction": counts["penetrated"] / n,
        "penetrated_through_face_fraction": int(face.sum()) / n,
        "penetrated_near_edge_fraction": int((pen & ~face).sum()) / n,
        "penetration_edge_dist_m": {
            "min": float(cross_edge_dist[pen].min()),
            "median": float(cross_edge_dist[pen].median()),
            "max": float(cross_edge_dist[pen].max()),
        }
        if pen.any()
        else None,
        "in_slab_edge_dist_max_m": float(edge_dist(p[in_slab]).max()) if in_slab.any() else None,
        "off_edge_fraction": counts["off_edge"] / n,
        "in_slab_fraction_end": counts["in_slab"] / n,
        "on_slab_fraction_end": counts["on_slab"] / n,
        "first_penetration_s": first_pen_t,
        "time_to_10pct_penetrated_s": time_to(0.10),
        "time_to_50pct_penetrated_s": time_to(0.50),
        "water_layer": layer,
        "height_over_flat_reference": layer.get("height_over_flat_reference"),
        "mean_speed_end_m_s": float(vel.norm(dim=1).mean()) if vel is not None and vel.shape[0] == n else None,
        "slab_displacement_m": float((slab.get_position_orientation()[0].float().cpu() - pose0).norm()),
    }
    # the fixed slab moving is a physics result (H3 in thresholds.yaml), not a scene check (TEST_PLAN 4.6b)
    ctx.invariants["slab_displacement_m"] = ctx.metrics["slab_displacement_m"]
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.info["series"] = series
    ctx.state_arrays = {"particles": p.numpy()}
    title = (
        "" if prm["control"] == "none" else f"[{prm['control']}] "
    ) + f"F0 slab t={t * 1000:g}mm h={n_z * s * 100:.1f}cm {gm.PHYSICS_BACKEND} voxel={voxel}"
    slab_box = {**sb, "color": "#8c564b", "fill": True, "alpha": 0.35}
    floor_box = {"lo": [cx - L, cy - L, -0.01], "hi": [cx + L, cy + L, 0.0], "color": "#555555"}
    REC.render(
        rec,
        col,
        None,
        ctx.out,
        title,
        video=ctx.info.get("video", True),
        boxes=[slab_box, floor_box],
        palette=PALETTE,
        names=NAMES,
    )


def _retained_volume(p, keep, s, n):
    """Volume of the water still on / in the slab, from its columns: sum over occupied (2r x 2r) columns of
    (highest centre - lowest centre + 2r) * (2r)^2, over the volume of ALL the water n (2r)^3. ~1 for an intact layer,
    lower when water left (through / off the slab) or was squeezed flat (informational: volume conservation)."""
    q = p[keep]
    if q.shape[0] == 0:
        return 0.0
    ij = th.floor(q[:, :2] / s).long()
    key = (ij[:, 0] - ij[:, 0].min()) * 1000003 + (ij[:, 1] - ij[:, 1].min())
    u, inv = th.unique(key, return_inverse=True)
    zmax = th.full((u.numel(),), -1e9).scatter_reduce(0, inv, q[:, 2], reduce="amax")
    zmin = th.full((u.numel(),), 1e9).scatter_reduce(0, inv, q[:, 2], reduce="amin")
    return float(((zmax - zmin + s) * s * s).sum()) / (n * s**3)


def _buckets(p, cls, inside_fp, top, bot):
    """Current bucket index per particle (see BUCKETS); crossing class (penetrated / off_edge) is sticky."""
    col = th.zeros(p.shape[0], dtype=th.long)
    col[(cls == 0) & inside_fp(p) & (p[:, 2] <= top) & (p[:, 2] >= bot)] = 3
    col[cls == 1] = 1
    col[cls == 2] = 2
    return col


def _layer(q, top, r, s, voxel, cx, cy):
    """Height of the water resting on the slab vs a flat layer of the same volume over the area it covers.

    height = top of the water (98th percentile particle centre + r) above the slab top; covered area = number of
    occupied (2r x 2r) columns; a perfect lattice block gives height / flat = 1. Also the reference over the
    occupied area at voxel resolution (robust to holes in a spread-out film) and how far the water spread."""
    z = q[:, 2]
    height = float(th.quantile(z, 0.98)) + r - top
    floor_gap = float(th.quantile(z, 0.02)) - r - top

    def occupied_area(cell):
        ij = th.floor(q[:, :2] / cell).long()
        return th.unique(ij, dim=0).shape[0] * cell**2

    vol = q.shape[0] * s**3
    a_fine = occupied_area(s)
    a_vox = occupied_area(voxel) if voxel else None
    rad = th.sqrt((q[:, 0] - cx) ** 2 + (q[:, 1] - cy) ** 2)
    out = {
        "height_m": height,
        "covered_area_m2": a_fine,
        "flat_reference_height_m": vol / a_fine,
        "height_over_flat_reference": height / (vol / a_fine),
        "lowest_bottom_minus_slab_top_m": floor_gap,
        "spread_r_p95_m": float(th.quantile(rad, 0.95)),
    }
    if a_vox:
        out["covered_area_voxel_res_m2"] = a_vox
        out["height_over_flat_reference_voxel_res"] = height / (vol / a_vox)
        out["height_voxels"] = height / voxel
    return out


def _node_alignment(bot, top, voxel, eps=1e-6):
    """Horizontal MPM node planes (z = k * voxel) relative to the slab: how many lie strictly inside it, on its
    faces, and where the slab bottom sits within its voxel (0 = on a node plane)."""
    import math as _m

    ks = range(_m.floor(bot / voxel) - 1, _m.ceil(top / voxel) + 2)
    zs = [k * voxel for k in ks]
    return {
        "node_planes_strictly_inside": sum(1 for z in zs if bot + eps < z < top - eps),
        "node_planes_on_faces": sum(1 for z in zs if abs(z - bot) <= eps or abs(z - top) <= eps),
        "bottom_offset_voxels": (bot / voxel) % 1.0,
        "top_offset_voxels": (top / voxel) % 1.0,
    }
