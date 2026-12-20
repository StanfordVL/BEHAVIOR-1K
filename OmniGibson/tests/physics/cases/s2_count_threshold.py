# Generated from physics_suite/cases/s2_count_threshold.py by tools/sync_to_repo.py; edit the source.
# source sha256: 1beb588110841f1c
"""S2 particle-count thresholds of Contains and Covered (TEST_PLAN.md section 6, S2).

Purpose: is "1 particle is enough" a sensible threshold? Record the predicates for 0, 1, 5, 50 particles.

Thresholds in OmniGibson (main):
    contains.py           Contains = ContainedParticles.n_in_volume > 0, i.e. >= 1 particle inside the container's
                          fillable volume (no count, no volume fraction)
    covered.py:18         m.PHYSICAL_PARTICLE_THRESHOLD = 1: Covered = len(ContactParticles) >= 1
    contact_particles.py  a particle is in contact if a sphere of radius particle_contact_radius + CONTACT_TOLERANCE
                          (m.CONTACT_TOLERANCE = 5e-3 m) around its centre overlaps the object's collision shapes
                          (water: contact radius = contact offset 0.012 m -> query radius 0.017 m); candidates are
                          pre-filtered by the object's AABB grown by r + CONTACT_AABB_TOLERANCE (2.5 cm)

Scene: empty scene; bowl/ajzltc (fillable) at x=-0.25 and, at x=+0.25, @surface:
    plate  plate/aynjhg (non-fixed, on the floor)
    slab   a fixed 24 x 24 x 10 cm box (thick enough that MPM water cannot pass through it, see F0)
The bowl is non-fixed on the floor.
@count particles of @system go on the lowest points of a 2r lattice inside the bowl interior, and another @count
as a compact 2r lattice patch on the plate centre, released 2 mm above the plate's AABB top. Wait @duration.

Recorded every 0.1 s: Contains(bowl), Covered(plate), ContainedParticles.n_in_volume, len(ContactParticles(plate)).
Every 0.5 s: for each plate particle, the smallest overlap-query radius that reaches the plate (bisection with the
same backend query ContactParticles uses) -> distance from particle centre to the plate collider, compared with the
query radius of Covered.

Geometric truth for Covered (independent of the predicate's overlap query AND of its query radius): a ray cast straight
down from above the plate at each plate particle's (x, y) gives the plate's TOP surface there; h = particle centre z -
that surface. A particle "rests on top of" the plate if the ray hits the plate and
    rest_h - r/4 <= h <= rest_h + r
where rest_h is the height at which the backend keeps a resting particle's centre above a rigid surface and r the
particle radius: up to one radius above the resting height (the first layer of water on the face) and at most a
quarter radius of numerical penetration below it (a centre further inside the face is in / under the solid):
    PhysX   rest_h = the particle contact offset (system.particle_contact_radius; OmniGibson sets only that offset and
            PhysX derives the rest offsets from it). Smoke: centres at 11.88 mm on the plate.
    Newton  rest_h = 0 (MPM material points stop at the collider surface). Smoke: 0.2-0.4 mm on the 10 cm slab.
The band depends on the backend's particle size and rest offset only, not on the plate's thickness and not on Covered's
query radius (17 mm). Water (r = 7.1 mm): PhysX [10.2, 19.1] mm, Newton [-1.8, 7.1] mm.
h quantiles are recorded (truth_series.h_q05_q50_q95_m) so a band that misses the real resting height is visible.
covered_truth = at least the stock COVERED threshold (1) such particles. Water that went THROUGH the plate and touches
it from below is reported as n_contact_from_below and is not covering it.
Count 0: there is no water at all, so the truth is False for Covered AND Contains at every 0.1 s sample.
G1: Covered equals that truth at every 0.5 s sample after the first (count 0: at every 0.1 s sample),
    covered_matches_truth_fraction == 1.
G2 (count 0): Contains(bowl) is False at every sample (contains_matches_truth_fraction == 1).
The particle-count questions themselves stay I-level (the point of S2 is the table + recommendation).

@negative_control:
    none               (default)
    covered_threshold  injected fault (control, expect: fail on G1): covered.py's PHYSICAL_PARTICLE_THRESHOLD is set to
                       @count + 1 in this process, so Covered stays False while water rests on the plate; the truth
                       keeps the stock threshold. Run on the thick slab (water stays on top on both backends).
    under_plate        NOT a control (expect: info): the plate particles are spawned on the floor UNDER the plate. It
                       documents an OmniGibson design point: ContactParticles is an overlap query with no side test,
                       so water touching the plate from below counts as Covered.
"""

import math

import torch as th

from cases import _gm_common as GC
from _lib import NotMeasured
from _lib import particles as P
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import case

PLATE = ("plate", "aynjhg")
BOWL = ("bowl", "ajzltc")


@case(
    id="s2_count_threshold",
    family="S",
    layer="L3",
    priority="P1",
    requirement="Contains / Covered with 0, 1, 5, 50 particles: is the 1-particle threshold sensible?",
    defaults={
        "system": "water",
        "count": 1,
        "surface": "plate",
        "duration": 5.0,
        "frame_every": 4,
        "rgb_every": 2,
        "rgb_elev": 45,
        "rgb_az": -90,
        "rgb_tint": False,
        "negative_control": "none",
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import ContactParticles, ContainedParticles, Contains, Covered
    from omnigibson.object_states import contact_particles as CPmod
    from omnigibson.object_states import covered as COVmod

    prm = ctx.params
    k = int(prm["count"])
    env = ctx.env = S.make_env()
    bowl = S.add_object(env, "bowl", *BOWL, position=(-0.25, 0.0, 0.1), abilities={"fillable": {}})
    if prm["surface"] == "plate":
        plate = S.add_object(env, "plate", *PLATE, position=(0.25, 0.0, 0.1))
    else:  # thick fixed slab: MPM water cannot fall through it (F0), so Covered is tested without that confound
        plate = S.add_box(env, "plate", (0.24, 0.24, 0.1), (0.25, 0.0, 0.05), fixed_base=True)
    og.sim.play()
    S.settle(bowl, ctx, max_steps=150, name="bowl_settled")
    if prm["surface"] == "plate":
        S.settle(plate, ctx, max_steps=150, name="plate_settled")
    c = S.Container(bowl)
    plo, phi = [t.float().cpu() for t in plate.aabb]
    pc = ((plo + phi) / 2).tolist()
    ctx.info.update({"bowl": c.geometry(), "plate_aabb": [plo.tolist(), phi.tolist()]})

    system = env.scene.get_system(prm["system"])
    sinfo = GC.system_info(system)
    r = P.particle_radius(system)
    query_r = float(system.particle_contact_radius) + CPmod.m.CONTACT_TOLERANCE
    from omnigibson.macros import gm

    # resting height of a particle centre above a rigid face (see docstring); truth band = rest_h +- r
    rest_h = float(system.particle_contact_radius) if gm.PHYSICS_BACKEND == "physx" else 0.0
    band = (rest_h - r / 4, rest_h + r)
    cov_threshold = int(COVmod.m.PHYSICAL_PARTICLE_THRESHOLD)  # stock value: the truth always uses it
    ctx.info["truth_band_h_m"] = {
        "rest_h_m": rest_h,
        "lo_m": band[0],
        "hi_m": band[1],
        "rule": "PhysX: rest_h = particle contact offset; Newton: rest_h = 0; band [rest_h - r/4, rest_h + r]",
    }
    ctx.info.update(
        {
            "system": sinfo,
            "covered_threshold_particles": COVmod.m.PHYSICAL_PARTICLE_THRESHOLD,
            "contact_tolerance_m": CPmod.m.CONTACT_TOLERANCE,
            "covered_query_radius_m": query_r,
            "contact_aabb_tolerance_m": CPmod.m.CONTACT_AABB_TOLERANCE,
            "count": k,
        }
    )
    if prm["negative_control"] == "covered_threshold":
        with COVmod.m.unlocked():  # OmniGibson macros lock once read
            COVmod.m.PHYSICAL_PARTICLE_THRESHOLD = k + 1  # injected fault: Covered can never be True
        ctx.info["negative_control"] = {"covered_threshold_override": k + 1, "stock": cov_threshold}
    elif prm["negative_control"] not in ("none", "under_plate"):
        raise ValueError(f"unknown negative_control {prm['negative_control']!r}")
    n_bowl = n_plate = 0
    if k > 0:
        bowl_pts = GC.lattice_in_container(c, k, 2 * r)
        side = int(math.ceil(math.sqrt(k)))
        g = (th.arange(side, dtype=th.float32) - (side - 1) / 2) * 2 * r
        gx, gy = th.meshgrid(g, g, indexing="ij")
        patch = th.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
        patch = patch[th.argsort((patch**2).sum(dim=1), stable=True)][:k]
        z_spawn = float(phi[2]) + r + 0.002
        if prm["negative_control"] == "under_plate":
            z_spawn = float(plo[2]) + 0.002  # on the floor under the plate
            ctx.info["negative_control"] = {"plate_particles_spawn_z_m": z_spawn}
        plate_pts = th.cat([patch + th.tensor(pc[:2]), th.full((k, 1), z_spawn)], dim=1)
        pts = th.cat([bowl_pts, plate_pts])
        system.generate_particles(positions=pts, velocities=th.zeros_like(pts))
        n_bowl, n_plate = k, k
    og.sim.step()
    n = system.n_particles
    ctx.check("all_particles_spawned", n == n_bowl + n_plate, {"n": n, "requested": n_bowl + n_plate})

    backend = og.sim.physics_backend
    dt = og.sim.get_sim_step_dt()
    ctx.begin_scoring()
    n_steps = int(round(prm["duration"] / dt))
    every = max(1, int(round(0.1 / dt)))
    dist_every = max(1, int(round(0.5 / dt)))
    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = GC.make_rgb(ctx, prm, dt, (0.0, 0.0, 0.03), 0.9)
    series = {"t": [], "contains": [], "covered": [], "n_in_volume": [], "n_contact": []}
    truth_series = {
        "t": [],
        "n_on_top": [],
        "n_below_surface": [],
        "covered_truth": [],
        "covered": [],
        "n_contact": [],
        "h_q05_q50_q95_m": [],
        "surface_z_median_m": [],
    }
    dist_series = {
        "t": [],
        "plate_dist_min_m": [],
        "plate_dist_median_m": [],
        "plate_dist_max_m": [],
        "plate_within_query_fraction": [],
        "bowl_floor_dist_median_m": [],
    }
    nonfinite, count_drift, step_ms = 0, 0, []
    p = P.positions(system) if n else th.zeros((0, 3))
    for st in range(n_steps):
        GC.timed_step(step_ms)
        if n:
            p = P.positions(system)
            nonfinite = max(nonfinite, GC.nonfinite(p))
            count_drift = max(count_drift, abs(p.shape[0] - n))
            rec.maybe(st, (st + 1) * dt, p)
        rgb.maybe(st)  # rendered video (only with the `render` param; display only)
        if st % every == 0 or st == n_steps - 1:
            series["t"].append((st + 1) * dt)
            series["contains"].append(bool(bowl.states[Contains].get_value(system)))
            series["covered"].append(bool(plate.states[Covered].get_value(system)))
            series["n_in_volume"].append(int(bowl.states[ContainedParticles].get_value(system).n_in_volume) if n else 0)
            series["n_contact"].append(len(plate.states[ContactParticles].get_value(system)) if n else 0)
        if not n and (st % dist_every == 0 or st == n_steps - 1):  # no water: truth False
            truth_series["t"].append((st + 1) * dt)
            for key in ("n_on_top", "n_below_surface", "n_contact"):
                truth_series[key].append(0)
            truth_series["covered_truth"].append(False)
            truth_series["covered"].append(bool(plate.states[Covered].get_value(system)))
            truth_series["h_q05_q50_q95_m"].append(None)
            truth_series["surface_z_median_m"].append(None)
        if n and (st % dist_every == 0 or st == n_steps - 1):
            d = [GC.bisect_distance(backend, p[i].tolist(), plate.prim_path) for i in range(n_bowl, n)]
            dd = th.tensor([x if x is not None else float("inf") for x in d])
            db = [GC.bisect_distance(backend, p[i].tolist(), bowl.prim_path) for i in range(0, n_bowl)]
            dbt = th.tensor([x if x is not None else float("inf") for x in db])
            dist_series["t"].append((st + 1) * dt)
            dist_series["plate_dist_min_m"].append(float(dd.min()))
            dist_series["plate_dist_median_m"].append(float(dd.median()))
            dist_series["plate_dist_max_m"].append(float(dd.max()))
            dist_series["plate_within_query_fraction"].append(float((dd <= query_r).float().mean()))
            dist_series["bowl_floor_dist_median_m"].append(float(dbt.median()) if dbt.numel() else None)
            pp = p[n_bowl:]
            surf = GC.surface_z_below(pp[:, :2].tolist(), float(phi[2]) + 0.2, plate.prim_path)
            h = pp[:, 2] - surf  # nan where the downward ray does not hit the plate first
            on_top = th.isfinite(h) & (h >= band[0]) & (h <= band[1])
            below = th.isfinite(h) & (h < band[0])
            h_last = [round(float(x), 5) for x in h]  # per plate particle (nan: ray missed the plate)
            truth_series["t"].append((st + 1) * dt)
            truth_series["n_on_top"].append(int(on_top.sum()))
            truth_series["n_below_surface"].append(int(below.sum()))
            truth_series["covered_truth"].append(int(on_top.sum()) >= cov_threshold)
            truth_series["covered"].append(bool(plate.states[Covered].get_value(system)))
            truth_series["n_contact"].append(len(plate.states[ContactParticles].get_value(system)))
            hf = h[th.isfinite(h)]
            truth_series["h_q05_q50_q95_m"].append(
                [float(x) for x in th.quantile(hf, th.tensor([0.05, 0.5, 0.95], dtype=hf.dtype))]
                if hf.numel()
                else None
            )
            sf = surf[th.isfinite(surf)]
            truth_series["surface_z_median_m"].append(float(sf.median()) if sf.numel() else None)
    ctx.info["rgb_video"] = rgb.close()
    if prm["negative_control"] == "covered_threshold":
        with COVmod.m.unlocked():
            COVmod.m.PHYSICAL_PARTICLE_THRESHOLD = cov_threshold

    half = len(series["t"]) // 2
    if n:  # 0.5 s samples after the first (the patch is still falling at the first)
        tm = [a == b for a, b in zip(truth_series["covered"][1:], truth_series["covered_truth"][1:])]
        contains_truth = NotMeasured("no Contains truth with particles in the bowl (that is S1's subject)")
    else:  # no water at all: every 0.1 s sample must be False, for Covered and for Contains
        tm = [not c for c in series["covered"]]
        contains_truth = sum(not c for c in series["contains"]) / len(series["contains"])
    ctx.invariants = {"count_drift_max": count_drift, "nonfinite_max": nonfinite}
    ctx.predicates = {
        "contains_end": series["contains"][-1],
        "covered_end": series["covered"][-1],
        "contains_true_fraction": sum(series["contains"]) / len(series["contains"]),
        "covered_true_fraction": sum(series["covered"]) / len(series["covered"]),
        "covered_true_fraction_after_half": sum(series["covered"][half:]) / max(1, len(series["covered"][half:])),
        "contains_flips": GC.flips(series["contains"]),
        "covered_flips": GC.flips(series["covered"]),
        # Covered vs geometric truth (resting on top of the plate); count 0: truth False at every sample
        "covered_matches_truth_fraction": sum(tm) / len(tm),
        "contains_matches_truth_fraction": contains_truth,
        "covered_truth_end": truth_series["covered_truth"][-1],
    }
    _NM = NotMeasured("no particles (count 0)")
    ctx.metrics = {
        "count": k,
        "n_in_volume_end": series["n_in_volume"][-1],
        "n_contact_end": series["n_contact"][-1],
        "n_contact_max": max(series["n_contact"]),
        "plate_dist_median_end_m": dist_series["plate_dist_median_m"][-1] if dist_series["t"] else _NM,
        "plate_dist_min_end_m": dist_series["plate_dist_min_m"][-1] if dist_series["t"] else _NM,
        "plate_dist_median_end_over_query": (dist_series["plate_dist_median_m"][-1] / query_r)
        if dist_series["t"]
        else _NM,
        "plate_within_query_fraction_end": dist_series["plate_within_query_fraction"][-1] if dist_series["t"] else _NM,
        "bowl_dist_median_end_m": dist_series["bowl_floor_dist_median_m"][-1] if dist_series["t"] else _NM,
        # where the particles ended up: below the bowl's leak plane (through the base) / at the plate's AABB bottom
        # (fell through the plate onto the floor, under it)
        # not in the bowl interior (framework region, band r) and below its interior floor within the footprint
        "bowl_particles_through_base_end": int(
            (
                ~c.inside_mask(p[:n_bowl], band=r)
                & (c.to_ref(p[:n_bowl])[:, 2] < c.floor_z)
                & (th.sqrt((c.to_ref(p[:n_bowl])[:, 0] - c.cx) ** 2 + (c.to_ref(p[:n_bowl])[:, 1] - c.cy) ** 2) < c.R)
            ).sum()
        )
        if n
        else 0,
        "bowl_particles_below_floor_end": int((p[:n_bowl, 2] < 0.0).sum()) if n else 0,
        "plate_particles_under_plate_end": int((p[n_bowl:, 2] < float(plo[2]) + 0.003).sum()) if n else 0,
        "plate_particles_z_median_end_m": float(p[n_bowl:, 2].median()) if n else _NM,
        "n_on_top_end": truth_series["n_on_top"][-1] if truth_series["t"] else 0,
        "n_below_plate_surface_end": truth_series["n_below_surface"][-1] if truth_series["t"] else 0,
        # contacts the predicate counts that are not resting on top (touching from below / inside, or not in the
        # first layer)
        "n_contact_from_below_end": max(0, truth_series["n_contact"][-1] - truth_series["n_on_top"][-1])
        if truth_series["t"]
        else 0,
        "plate_particles_on_plate_end": int(((p[n_bowl:, 0] - pc[0]).abs() < (phi[0] - plo[0]) / 2).sum()) if n else 0,
    }
    ctx.info["series"] = series
    ctx.info["dist_series"] = dist_series
    ctx.info["truth_series"] = truth_series
    if n:  # which plate particles end where (h = centre - plate top face below it; nan = not over the plate)
        ctx.info["plate_particles_h_end_m"] = h_last
    ctx.perf = GC.perf(step_ms)
    ctx.state_arrays = {"particles": p.numpy()}
    if n:
        col = th.zeros(n, dtype=th.long)
        col[n_bowl:] = 2
        REC.render(
            rec,
            col,
            c,
            ctx.out,
            f"S2 {prm['system']} x{k} (bowl left, plate right) {gm.PHYSICS_BACKEND}",
            video=ctx.info.get("video", True),
            boxes=[{"lo": plo.tolist(), "hi": phi.tolist(), "color": "#8c564b"}],
            names=["bowl", "", "plate", "", ""],
        )
