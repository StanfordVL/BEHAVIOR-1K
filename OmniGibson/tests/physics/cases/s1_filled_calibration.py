# Generated from physics_suite/cases/s1_filled_calibration.py by tools/sync_to_repo.py; edit the source.
# source sha256: b437e957eb655122
"""S1: is Filled right? Calibrate the Filled predicate against the geometric fill (TEST_PLAN.md section 6, S1).

What Filled computes (omnigibson/object_states/filled.py, commit d9933a807):

    particle_volume = (system.particle_radius * 2) ** 3                                   # filled.py:25
    n_particles = self.obj.states[ContainedParticles].get_value(system).n_in_volume       # filled.py:26
    prop_filled = particle_volume * n_particles / self.obj.states[ContainedParticles].link.volume   # filled.py:27
    value = bool(prop_filled > m.VOLUME_FILL_PROPORTION)    # m.VOLUME_FILL_PROPORTION = 0.2, filled.py:10/31
    (n_particles == 0 -> False)

  - which particles: ALL particles of the system whose centre passes link.check_points_in_volume (contains.py:154)
    for the container's "fillable" (or "openfillable") meta link. That test is a Delaunay find_simplex on each
    visual mesh of the meta link (geom_prim.py check_local_points_in_volume), i.e. "inside the convex hull of the
    meta-link mesh". Particles anywhere else (floor, under the base, in the walls) are not counted.
  - which volume: link.volume = sum over the meta link's visual meshes of trimesh volume in the world frame
    (rigid_prim.py volume, cached_property; the convex hull's volume if the mesh is not watertight).
  - threshold: strictly greater than 0.2 (the BDDL "filled" threshold).

Ground truth (gated, independent of Filled's geometry; fix round 2, review B4):
    truth = n_cavity (2r)^3 / V_cavity
  - the CAVITY is measured from the container's USD COLLISION meshes with trimesh rays (cases/_pred_common.MeshCavity):
    rim = the lowest wall top over 16 azimuths, per (x, y) column on a 4 mm grid the floor = first collision surface
    straight down, column kept if it is enclosed laterally (8 horizontal rays hit the container); V_cavity = sum of
    (rim - floor) over the columns. Neither the fillable meta link nor check_points_in_volume is used, so a
    mis-authored fillable (too big / too small / too low) moves Filled but not the truth.
  - n_cavity: particles whose centre is in a cavity column between floor - r/2 and the rim.
  - (2r)^3: the lattice cell the water was placed on, i.e. the physical volume one particle stands for.
  Recomputed at every checkpoint. Water that sank into the base or sits in the wall thickness is NOT in the cavity:
  it is reported as its own physics metric: water_left_cavity_fraction (placed water no longer in the cavity: in the
  walls / base or through to the floor) gated by G5 ("the water stays in the container", F0/F1's subject), with
  water_in_walls_or_base_fraction (inside the collision meshes' convex hull, below the rim, not in the cavity) as
  detail; the truth drops accordingly (Filled saying "not filled" for water that sank into the base is right).
The water is placed in the CAVITY (bottom-up 2r lattice, contact sphere clear of the collision meshes), not in
Filled's hull. Cavity vs fillable (CPU, at setup): cavity_over_fillable_volume = V_cavity / link.volume and the number
of placed particles that are not in Filled's hull, so a mis-authored fillable is visible.
Diagnostics (not gated): truth_hull = n_hull (2r)^3 / link.volume is Filled's own prop_filled (consistency of the
implementation); the denominator ratio link.volume / hull sampled volume.

Negative control (@neg_control): "threshold_0.3" sets filled.m.VOLUME_FILL_PROPORTION = 0.3 in-process, "volume_x1.5"
scales Filled's denominator by 1.5 (a fillable volume authored 1.5x too big). At true fill 0.25 a correct S1 must
FAIL G1. Both are in-process overrides of OmniGibson module state: they inject the fault into the predicate only.

Scene: empty scene; the container has a fixed base (it cannot move or tip), resting on the floor. Water on a cubic
lattice (spacing 2r) fills @true_fill of the cavity from the bottom up, zero velocity. Checkpoints at 2 steps,
1 s and 5 s (truth recomputed each time: water may leak on Newton).

Outside-water variant (@outside_fraction > 0): of the n = round(true_fill V / (2r)^3) particles, only
(1 - outside_fraction) n go inside; the rest go just OUTSIDE the container:
    outside_where=beside  a compact lattice block on the floor right next to the container
    outside_where=under   the container is raised @under_gap above the floor and the block is a layer under its base
This checks whether Filled counts water that is not in the container.
"""

import time

import torch as th

from cases import _gm_common as GC
from cases._pred_common import MeshCavity
from _lib import particles as P
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import case
from _lib.variants import current_voxel

CONTAINERS = {"stockpot": ("stockpot", "dcleem"), "bowl": ("bowl", "ajzltc")}
THRESH = 0.2
BAND = 0.03  # +-3% around the threshold: no requirement inside the band
PALETTE = ["#2b7bba", "#ff7f0e", "#7f7f7f"]
NAMES = ["in cavity", "in walls / base", "outside container"]


def _outside_positions(c, s, n_out, where, floor_z=0.0):
    """Lattice positions (spacing @s) for @n_out particles just outside container @c."""
    if n_out <= 0:
        return th.zeros((0, 3))
    if where == "beside":
        w = max(2 * s, 1.2 * c.R)
        x0 = c.cx + c.R + 0.02
        xs = th.arange(x0 + s / 2, x0 + w, s)
        ys = th.arange(c.cy - w / 2 + s / 2, c.cy + w / 2, s)
        zs = th.arange(floor_z + s / 2 + 0.002, floor_z + 1.0, s)
    elif where == "under":
        rr = 0.9 * c.R
        xs = th.arange(c.cx - rr + s / 2, c.cx + rr, s)
        ys = th.arange(c.cy - rr + s / 2, c.cy + rr, s)
        zs = th.arange(floor_z + s / 2 + 0.002, c.z_bot - s / 2, s)
    else:
        raise ValueError(f"outside_where must be beside|under, got {where!r}")
    g = th.stack(th.meshgrid(xs, ys, zs, indexing="ij"), dim=-1).reshape(-1, 3)
    if where == "under":
        g = g[((g[:, 0] - c.cx) ** 2 + (g[:, 1] - c.cy) ** 2) < rr**2]
    g = g[th.argsort(g[:, 2], stable=True)]
    if g.shape[0] < n_out:
        raise ValueError(f"only {g.shape[0]} outside lattice points for {n_out} particles ({where})")
    return g[:n_out]


@case(
    id="s1_filled_calibration",
    family="S",
    layer="L3",
    priority="P0",
    requirement="Filled (406 tasks) is true exactly when the container holds more than 20% of its interior volume "
    "of water; water outside the container must not count.",
    defaults={
        "container": "stockpot",
        "true_fill": 0.3,
        "outside_fraction": 0.0,
        "outside_where": "beside",
        "under_gap": 0.065,
        "checkpoints_s": [1.0, 5.0],
        "neg_control": "none",
        "frame_every": 2,
        "rgb_every": 2,
        "rgb_elev": 50,
        "rgb_az": -60,
        "rgb_tint": True,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import ContainedParticles, Contains, Filled

    prm = ctx.params
    neg = str(prm.get("neg_control") or "none")
    if neg == "threshold_0.3":
        import omnigibson.object_states.filled as filled_mod

        with filled_mod.m.unlocked():  # the macro dict is locked after its first read (an earlier run in the process)
            filled_mod.m.VOLUME_FILL_PROPORTION = 0.3
    elif neg not in ("none", "volume_x1.5"):
        raise ValueError(f"neg_control must be none|threshold_0.3|volume_x1.5, got {neg!r}")
    ctx.info["neg_control"] = neg
    cat, model = CONTAINERS[prm["container"]]
    f_out = float(prm["outside_fraction"])
    where = prm["outside_where"]
    env = ctx.env = S.make_env()
    obj = S.add_object(
        env, "container", cat, model, position=(0.0, 0.0, 0.5), fixed_base=True, abilities={"fillable": {}}
    )
    # Fixed base: position it before play (moving fixed-base objects after play left a stale AABB).
    lift = prm["under_gap"] if (f_out > 0 and where == "under") else 0.0
    S.place_on(obj, 0.0, (0.0, 0.0), gap=lift)
    og.sim.play()
    S.step(5)
    c = S.Container(obj)
    if neg == "volume_x1.5":
        # cached_property on the meta link: overwrite the cached value Filled divides by
        c.link.__dict__["volume"] = 1.5 * float(c.link.volume)
    ctx.info["container"] = c.geometry()
    ctx.info["container_lift_m"] = lift
    ctx.check("container_on_floor_or_lifted", abs(c.z_bot - lift) < 0.01, {"z_bottom_m": c.z_bot, "lift_m": lift})
    pose0 = obj.get_position_orientation()[0].float().cpu()

    water = env.scene.get_system("water")
    r = P.particle_radius(water)
    s = 2 * r
    pv = P.particle_volume(water)
    V = c.volume  # Filled's denominator (fillable meta link)
    Vs = c.interior_sample_volume  # Filled's hull sampled on a lattice (diagnostic only)
    cav = MeshCavity(c, floor_tol=0.5 * r)  # the truth's geometry: collision meshes, not the fillable
    Vc = cav.volume
    ctx.info["cavity"] = cav.geometry()
    n_total = int(round(prm["true_fill"] * Vc / s**3))
    n_out = int(round(f_out * n_total))
    n_in = n_total - n_out
    # placed in the CAVITY (not Filled's hull), bottom-up on a 2r lattice, each particle's contact sphere clear of the
    # collision meshes (the A7 clearance, same test as fill_container_lattice): the water a user would pour in
    pts_in = th.zeros((0, 3))
    if n_in > 0:
        cav_lat, lat_info = cav.lattice(s, float(water.particle_contact_radius))
        ctx.info["cavity_lattice"] = lat_info
        if cav_lat.shape[0] < n_in:
            raise ValueError(
                f"true_fill needs {n_in} particles in the cavity, only {cav_lat.shape[0]} lattice points "
                f"are in it and clear of the collision meshes ({lat_info})"
            )
        pts_in = cav_lat[:n_in]
    pts_out = _outside_positions(c, s, n_out, where)
    # water placed in the cavity that Filled's fillable hull does not contain (a fillable authored smaller / lower than
    # the cavity shows here; recorded, not a validity check)
    placed_not_in_fillable = int((~c.in_volume(pts_in)).sum()) if pts_in.shape[0] else 0
    if pts_out.shape[0]:
        # Construction check against the CAVITY and the container solid only: outside water inside the meta-link hull
        # is exactly what this control must catch, so it must FAIL (G1/G3), not make the run INVALID.
        out_in = c.in_volume(pts_out)
        oc, osol = cav.classify(pts_out)
        ctx.check(
            "outside_part_not_in_container",
            not bool((oc | osol).any()),
            {
                "n": int(pts_out.shape[0]),
                "in_cavity": int(oc.sum()),
                "in_walls_or_base": int(osol.sum()),
                "in_hull": int(out_in.sum()),
            },
        )
    pts = th.cat([pts_in, pts_out])
    is_out = th.cat([th.zeros(pts_in.shape[0], dtype=th.bool), th.ones(pts_out.shape[0], dtype=th.bool)])
    if pts.shape[0]:
        water.generate_particles(positions=pts, velocities=th.zeros_like(pts))
    n = water.n_particles
    ctx.check("all_particles_spawned", n == pts.shape[0], {"spawned": n, "requested": int(pts.shape[0])})
    ctx.info.update(
        {
            "particle_radius_m": P.particle_radius(water),
            "particle_volume_m3": pv,
            "n_particles": n,
            "n_inside_placed": int(pts_in.shape[0]),
            "n_outside_placed": int(pts_out.shape[0]),
            "requested_total_fill_fraction": n_total * pv / Vc,
            "placed_inside_fill_fraction": n_in * pv / Vc,
            "placed_inside_not_in_fillable": placed_not_in_fillable,
            "filled_threshold": THRESH,
            "filled_denominator": {
                "what": "ContainedParticles.link.volume = sum of trimesh volumes of the fillable meta link's visual meshes",
                "link_volume_m3": V,
                "hull_sampled_volume_m3": c.interior_sample_volume,
                "ratio_link_over_sampled": V / c.interior_sample_volume,
                "cavity_volume_m3": Vc,
                "ratio_cavity_over_link": Vc / V,
            },
            "voxel_m": current_voxel(),
        }
    )

    dt = og.sim.get_sim_step_dt()
    checkpoints = [(2, "2 steps")] + [(max(3, int(round(t / dt))), f"{t:g} s") for t in prm["checkpoints_s"]]
    n_steps = max(k for k, _ in checkpoints)
    rec = REC.FrameRecorder(prm["frame_every"])
    beside = f_out > 0 and where == "beside"
    target = (c.cx + (1.0 * c.R if beside else 0.0), c.cy, c.z_bot + 0.3 * (c.z_rim - c.z_bot))
    rgb = GC.make_rgb(ctx, prm, dt, target, (4.4 if beside else 3.4) * c.R + 0.3)  # only with the `render` param

    def classify(p):
        """(in Filled's hull, in the cavity, in walls / base)"""
        if p.shape[0] == 0:
            z = th.zeros(0, dtype=th.bool)
            return z, z, z
        return (c.in_volume(p), *cav.classify(p))

    rows, count_drift, nonfinite, step_ms = [], 0, 0, []
    p = P.positions(water) if n else th.zeros((0, 3))
    ctx.begin_scoring()
    for k in range(1, n_steps + 1):
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        if n:
            p = P.positions(water)
            count_drift = max(count_drift, abs(p.shape[0] - n))
            nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum()))
        for kk, label in checkpoints:
            if k != kk:
                continue
            hull, in_cav, solid = classify(p) if n else classify(th.zeros((0, 3)))
            filled = bool(obj.states[Filled].get_value(water))
            contains = bool(obj.states[Contains].get_value(water))
            n_cp = int(obj.states[ContainedParticles].get_value(water).n_in_volume) if n else 0
            n_hull, n_cav, n_solid = int(hull.sum()), int(in_cav.sum()), int(solid.sum())
            truth = n_cav * pv / Vc  # gated truth: collision-mesh cavity, independent of Filled's hull
            row = {
                "label": label,
                "step": k,
                "t_s": k * dt,
                "filled": filled,
                "contains": contains,
                "truth": truth,
                "truth_hull": n_hull * pv / V,
                "truth_sampled_den": n_hull * pv / Vs,
                "n_in_hull": n_hull,
                "n_in_cavity": n_cav,
                "n_in_walls_or_base": n_solid,
                "n_contained_particles_state": n_cp,
                "walls_or_base_fraction": n_solid / max(1, int(pts_in.shape[0])),
                # water placed in the cavity that is no longer in it (in the walls / base, or through to the floor)
                "left_cavity_fraction": int((~in_cav & ~is_out[: in_cav.shape[0]]).sum()) / max(1, int(pts_in.shape[0]))
                if n
                else 0.0,
                "left_cavity_count": int((~in_cav & ~is_out[: in_cav.shape[0]]).sum()) if n else 0,
                "n_outside_placed_now_in_hull": int((hull & is_out[: hull.shape[0]]).sum()) if n else 0,
                "n_inside_placed_left_hull": int((~hull & ~is_out[: hull.shape[0]]).sum()) if n else 0,
                "expected": truth >= THRESH,
                "correct": filled == (truth >= THRESH),
                "filled_matches_own_count": filled == (n_hull * pv / float(c.link.volume) > THRESH),
                "in_band": abs(truth - THRESH) <= BAND,
            }
            rows.append(row)
        if n:
            rec.maybe(k, k * dt, p, {"Filled": rows[-1]["filled"] if rows else None})
        rgb.maybe(k)
    ctx.info["rgb_video"] = rgb.close()
    ctx.info["checkpoints"] = rows

    ctx.invariants = {"count_drift_max": count_drift, "nonfinite_max": nonfinite}
    outside_band = [r for r in rows if not r["in_band"]]
    false_full = sum(1 for r in rows if r["filled"] and r["truth"] < THRESH - BAND)
    false_empty = sum(1 for r in rows if not r["filled"] and r["truth"] > THRESH + BAND)
    disp = float((obj.get_position_orientation()[0].float().cpu() - pose0).norm())
    ctx.predicates = {
        "n_checkpoints": len(rows),
        "n_checkpoints_outside_band": len(outside_band),
        # vacuously 1.0 when every checkpoint is inside the band (no requirement there)
        "accuracy_outside_band": (sum(r["correct"] for r in outside_band) / len(outside_band)) if outside_band else 1.0,
        "accuracy_all": sum(r["correct"] for r in rows) / len(rows),
        "accuracy_vs_hull_truth_outside_band": (
            sum(r["filled"] == (r["truth_hull"] >= THRESH) for r in outside_band) / len(outside_band)
        )
        if outside_band
        else 1.0,
        "filled_matches_own_count_fraction": sum(r["filled_matches_own_count"] for r in rows) / len(rows),
        "false_full": false_full,
        "false_empty": false_empty,
        "filled": [r["filled"] for r in rows],
        "contains": [r["contains"] for r in rows],
    }
    ctx.metrics = {
        "truth": [r["truth"] for r in rows],
        "truth_hull": [r["truth_hull"] for r in rows],
        "truth_first": rows[0]["truth"],
        "truth_end": rows[-1]["truth"],
        "truth_hull_end": rows[-1]["truth_hull"],
        "lost_from_hull_fraction_end": (rows[0]["n_in_hull"] - rows[-1]["n_in_hull"]) / max(1, rows[0]["n_in_hull"]),
        "outside_now_in_hull_max": max(r["n_outside_placed_now_in_hull"] for r in rows),
        "denominator_ratio_link_over_sampled": V / c.interior_sample_volume,
        # cavity (collision meshes) vs Filled's fillable volume: a mis-authored fillable is visible here
        "cavity_over_fillable_volume": Vc / V,
        "placed_inside_not_in_fillable": placed_not_in_fillable,
        # physics: water placed in the container that ended in the wall thickness / sank into the base (worst checkpoint)
        "water_in_walls_or_base_fraction_max": max(r_["walls_or_base_fraction"] for r_ in rows),
        "water_in_walls_or_base_fraction_end": rows[-1]["walls_or_base_fraction"],
        "water_left_cavity_fraction_max": max(r_["left_cavity_fraction"] for r_ in rows),
        "water_left_cavity_count_max": max(r_["left_cavity_count"] for r_ in rows),  # G5: 0 particles
        "container_displacement_m": disp,
    }
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.state_arrays = {"particles": p.numpy()}
    if n:
        _, in_cav, solid = classify(p)
        col = th.full((p.shape[0],), 2, dtype=th.long)
        col[solid] = 1
        col[in_cav] = 0
        from omnigibson.macros import gm

        title = (
            f"S1 {prm['container']} fill={prm['true_fill']} out={f_out}"
            f"{('/' + where) if f_out > 0 else ''} {gm.PHYSICS_BACKEND}"
        )
        REC.render(rec, col, c, ctx.out, title, video=ctx.info.get("video", True), palette=PALETTE, names=NAMES)
