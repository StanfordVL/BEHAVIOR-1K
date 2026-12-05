# Generated from physics_suite/cases/x2_wipe.py by tools/sync_to_repo.py; edit the source.
# source sha256: d197229cb04dab35
"""X2: wipe water off a table with a cloth towel (TEST_PLAN.md section 6, X2).

Requirement: drying_table-like tasks. PR #2400 reports R1Pro wipes 107-108 of 108 water particles, but in about half
of the wipes 1-2 particles go through the tabletop on the first stroke.

Scene: fixed breakfast_table (skczfi). @n_water water particles (default 108 = 6 x 6 x 3 lattice, spacing 2r) are
spawned as a block on the table top at the table centre (+@puddle_y along its long axis) and settle for @settle_s.
A dishtowel
cloth with a ParticleRemover for water (tests/conftest.py remover_dishtowel abilities, Saturated limit 400 default)
lies flat on the table at (0, -@stroke/2 + puddle_y) from its centre. Simple kinematic wipe along the table's long
(y) axis: every particle of the towel is put at its settled shape translated along +y (ClothPrim.set_particle_positions
every step. The PR's hold covers only 1 of the 4 physics steps of a sim step and mass-0 pins do not reach the
coupled solver used with fluid (_cloth.PR_PRIVATE_API), so the towel is free in between; lying on the table it
follows its pose within 0.07 mm (smoke fix2_cloth/x2_default), in the air (press = -0.05) it sags up to 7 mm.
Checked by apparatus `towel_followed_pose`: every towel particle within @hold_tol_m of its commanded position after
every wipe step. The towel is a (nearly) kinematic sheet, which is the deviation from a robot wipe), @press below its settled
height, at @speed, for @n_strokes strokes back and forth over the puddle. Then the towel stops and the run continues
for 1 s. The towel moves by position updates only: PR #2400 has no velocity input for cloth particles (the held
particles get zero velocity in every substep), so contact sees a 5 mm step every 1/30 s (water radius 7 mm).
The cloth ParticleRemover removes water inside the cloth AABB + 2 cm without a contact test (as X1, D2), so the
approaching towel removes water before touching it (x2_wipe_gapfix_1202_1035: 58 particles removed > 5 mm away,
removed_in_contact_fraction 0). What is judged, and where:
    OmniGibson's remover   G3 removed_without_contact == 0 isolates it: strict xfail tagged [OmniGibson].
    the wipe outcome       G2 removed_fraction >= 0.98 (drying_table: the water is gone, however the remover took it).
    physics: contact       remover=false: every water particle in the towel's swept path comes within contact range
                           (5 mm) of the towel at least once during the wipe (G5 contacted_in_path_fraction).
    physics: no leak       G4 through_table == 0 in every run.
Variants / controls:
    remover=false    no ParticleRemover: the towel pushes the water (contact gate G5; displaced_fraction, I)
    speed=0          negative control: the towel stays at the start for the stroke time; must FAIL (G1)
    press=-0.05      negative control: the towel wipes 5 cm above the table; must FAIL (G2 with the remover, G5
                     without it)
PhysX: not run (cloth unsupported on PhysX, #2042).

Metrics:
    removed_fraction        water particles removed (absorbed) / n
    removed_in_contact_fraction   removed particles whose removal gap (CL.removal_gaps: distance to the nearest towel
                            particle minus both radii, on the step before removal, minus that particle's previous
                            step of motion) was <= 5 mm, over n (gated). The k particles removed in a step are
                            charged to the k water particles closest to the towel (assign="closest"): water pushed
                            through the table falls several cm per step and the nearest-neighbour match then picks
                            falling particles as the removed ones (first full run: gaps up to 0.49 m). The charitable
                            assignment makes removed_without_contact a lower bound.
    removed_without_contact removed particles with removal gap > 5 mm (lower bound, see above)
    contacted_in_path_fraction  (remover=false) water particles in the swept path at the start of the wipe (x inside the
                            towel's x-extent, y from its start to its end position) and never below the table top
                            during the wipe, that came within 5 mm of the towel (nearest towel particle distance minus
                            both radii) after at least one wipe step (water that went through the table is G4's
                            failure; contacted_in_path_fraction_all counts it too, I)
    through_table           water particles below the table top inside its footprint, more than 1 cm in from its
                            edges (water running off an edge is not through the top) (max over time)
    through_table_first_stroke   the same, max during the first stroke
    towel_travel_error_m    |towel centroid y displacement over the first stroke - @stroke| (gated: the wipe
                            actually happened)
    remaining_on_table      particles left on the top
    displaced_fraction      (remover=false) water particles that ended > 2 cm from every water position at the start
                            of the wipe
"""

import time

import torch as th

from cases import _cloth as CL
from _lib import particles as P
from _lib import recorder as REC
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

NAMES = ["towel", "water"]
PALETTE = ["#ff7f0e", "#2b7bba"]


@case(
    id="x2_wipe",
    family="X",
    layer="L3",
    priority="P2",
    requirement="Wiping a wet table with a towel removes the water; none goes through the tabletop.",
    defaults={
        "n_x": 6,
        "n_y": 6,
        "n_z": 3,
        "puddle_y": 0.0,
        "stroke": 0.5,
        "speed": 0.15,
        "n_strokes": 2,
        "press": 0.0,
        "remover": True,
        "settle_s": 1.0,
        "hold_tol_m": 0.001,
        "frame_dt": 0.05,
        "rgb_every": 4,
        "rgb_elev": 35,
        "rgb_az": -60,
        "kit_cloth_sync": True,
    },
    accepts=CL.OVERRIDE_PARAMS,
)
def run(ctx):
    import omnigibson as og
    from omnigibson.utils.constants import ParticleModifyMethod

    CL.require_newton()
    prm = ctx.params
    env = ctx.env = S.make_env()
    CL.apply_cloth_overrides(prm, ctx.info)
    sup = RG.add_support(env, "table")
    table = sup.pop("_obj")
    ab = (
        {"particleRemover": {"method": ParticleModifyMethod.ADJACENCY, "conditions": {"water": []}}}
        if prm["remover"]
        else None
    )
    cloth = CL.add_cloth(env, "cloth", "dishtowel", abilities=ab)
    top = sup["top_z_m"]
    cx, cy = sup["center_xy"]
    # along y (the table is 1.19 m long): a 0.5 m stroke starts the towel's edge ~10 cm from the puddle, beyond the
    # remover's reach while the puddle settles (a 0.3 m stroke along x lost 6 particles before the wipe: smoke 1202_0321)
    y_start = cy + prm["puddle_y"] - prm["stroke"] / 2
    og.sim.play()  # cloth poses only take effect while playing (PR #2400 moves the particles)
    CL.place_cloth_on(cloth, top, (cx, y_start), gap=0.003)
    sup["bounds"] = S.box_bounds(table)
    ctx.info["support"] = sup
    nc = CL.newton_cloth_info(cloth)
    ctx.info["cloth"] = {"object": "dishtowel/dtfspn", **nc}
    ctx.check("cloth_in_newton_model", nc.get("in_newton_model", False), nc)
    CL.check_pr_api(ctx)
    dt = og.sim.get_sim_step_dt()
    water = env.scene.get_system("water")
    rw = P.particle_radius(water)
    s2 = 2 * rw
    ix = (th.arange(prm["n_x"]) - (prm["n_x"] - 1) / 2) * s2
    iy = (th.arange(prm["n_y"]) - (prm["n_y"] - 1) / 2) * s2
    iz = top + rw + 0.001 + th.arange(prm["n_z"]) * s2
    grid = th.stack(th.meshgrid(cx + ix, cy + prm["puddle_y"] + iy, iz, indexing="ij"), dim=-1).reshape(-1, 3)
    water.generate_particles(positions=grid, velocities=th.zeros_like(grid))
    n = water.n_particles
    ctx.check("all_particles_spawned", n == grid.shape[0], {"spawned": n, "requested": int(grid.shape[0])})
    blo, bhi = sup["bounds"]["lo"], sup["bounds"]["hi"]

    def through(pw):
        m = 0.01  # water running off an edge is not through the top
        fp = (pw[:, 0] > blo[0] + m) & (pw[:, 0] < bhi[0] - m) & (pw[:, 1] > blo[1] + m) & (pw[:, 1] < bhi[1] - m)
        return int((fp & (pw[:, 2] < top - rw)).sum())

    frame_every = max(1, int(round(prm["frame_dt"] / dt)))
    rec = REC.FrameRecorder(frame_every)
    rgb = CL.ClothRGB(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        cloths=[cloth],
        sync=prm["kit_cloth_sync"],
    )
    ctx.info["camera"] = CL.aim_box(
        rgb,
        [cx - 0.15, y_start - 0.12, top - 0.02],
        [cx + 0.15, y_start + prm["stroke"] + 0.12, top + 0.06],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
        fill=0.85,
    )
    ncloth = CL.particles(cloth).shape[0]
    st = {
        "s": 0,
        "through": 0,
        "nonfin": 0,
        "step_ms": [],
        "rgaps": [],
        "pc": CL.particles(cloth),
        "pw": P.positions(water),
        "pw2": None,
        "hold_dev": 0.0,
        "contacted": None,
    }
    rc = CL.cloth_radius(nc)
    dev = cloth.root_link.compute_particle_positions().device

    def step(hold=None):
        if hold is not None:
            cloth.root_link.set_particle_positions(hold.to(dev))
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        st["step_ms"].append(1000 * (time.perf_counter() - t0))
        st["s"] += 1
        pc = CL.particles(cloth)
        nw = water.n_particles
        pw = P.positions(water) if nw else th.zeros((0, 3))
        if nw < st["pw"].shape[0]:
            st["rgaps"] += CL.removal_gaps(st["pw"], pw, st["pc"], rw, rc, st["pw2"], pc_now=pc, assign="closest")
        if st.get("vchk") is not None:
            st["vchk"].sample(pw, t=st["s"] * dt)
        st["pw2"] = st["pw"] if nw == st["pw"].shape[0] else None
        st["pc"], st["pw"] = pc, pw
        if hold is not None:
            st["hold_dev"] = max(st["hold_dev"], float((pc - hold).norm(dim=1).max()))
            if st["contacted"] is not None and nw == st["contacted"].shape[0]:
                st["contacted"] |= th.cdist(pw, pc).min(dim=1).values - rw - rc <= 0.005
                st["below"] |= pw[:, 2] < top - rw
        st["nonfin"] = max(st["nonfin"], CL.nonfinite(pc) + (CL.nonfinite(pw) if nw else 0))
        st["through"] = max(st["through"], through(pw) if nw else 0)
        allp = th.cat([pc, pw])
        rec.maybe(st["s"], st["s"] * dt, th.cat([allp, th.full((ncloth + n - allp.shape[0], 3), float("nan"))]))
        rgb.maybe(st["s"])
        return pc, pw

    rgb.maybe(0, force=True)
    for _ in range(int(round(prm["settle_s"] / dt))):
        pc, pw = step()
    n_settled = water.n_particles
    ctx.check("water_not_absorbed_before_wipe", n_settled == n, {"n_after_settle": n_settled})
    ctx.info["water_through_before_wipe"] = st["through"]
    shape = CL.particles(cloth)
    shape[:, 2] -= prm["press"]
    pw_start = P.positions(water)
    stroke_len = prm["stroke"] if prm["speed"] else 0.0
    in_path = (
        (pw_start[:, 0] >= shape[:, 0].min())
        & (pw_start[:, 0] <= shape[:, 0].max())
        & (pw_start[:, 1] >= shape[:, 1].min())
        & (pw_start[:, 1] <= shape[:, 1].max() + stroke_len)
    )
    st["contacted"] = th.zeros(pw_start.shape[0], dtype=th.bool)
    st["below"] = th.zeros(pw_start.shape[0], dtype=th.bool)
    # velocity invariant at remover events (TEST_PLAN P1): water above the table top in free flight (rarely any: the
    # water rests on the table), out of reach of the removed particles
    st["vchk"] = P.EventVelocityCheck(water, dt, lambda q: q[:, 2] > top + 0.03, min_particles=3, min_fall_speed=0.5)
    st["vchk"].sample(pw_start)
    ctx.begin_scoring()
    # speed = 0 (negative control): the towel stays put for as long as a 0.15 m/s stroke takes
    n_stroke = max(1, int(round(prm["stroke"] / (prm["speed"] or 0.15) / dt)))
    stroke = prm["stroke"] if prm["speed"] else 0.0
    cy0 = float(shape[:, 1].mean())
    through_first = None
    removed_after_stroke = []
    for k in range(prm["n_strokes"]):
        for j in range(n_stroke):
            a = (j + 1) / n_stroke
            dy = stroke * (a if k % 2 == 0 else 1 - a)
            pc, pw = step(shape + th.tensor([0.0, dy, 0.0]))
        if k == 0:
            through_first = st["through"]
            travel_err = abs(float(pc[:, 1].mean()) - cy0 - prm["stroke"])
        removed_after_stroke.append(n - water.n_particles)
    for _ in range(int(round(1.0 / dt))):
        pc, pw = step()
    ctx.info["rgb_video"] = rgb.close()
    ctx.apparatus(
        "towel_followed_pose",
        st["hold_dev"] <= prm["hold_tol_m"],
        {"max_deviation_m": st["hold_dev"], "tol_m": prm["hold_tol_m"]},
    )
    nw = water.n_particles
    from _lib.case import NotMeasured

    if prm["remover"]:
        contacted = None  # removal changes the particle set; contact is judged without the remover
    elif nw != pw_start.shape[0]:
        contacted = NotMeasured("water particle count changed without a remover")
    elif not bool((in_path & ~st["below"]).any()):
        contacted = NotMeasured("no water particle in the towel's swept path stayed above the table top")
    else:  # water that went through the table is G4's failure; G5 asks whether the rest came within contact range
        contacted = float(st["contacted"][in_path & ~st["below"]].float().mean())
    on_top = int(((pw[:, 2] >= top - rw) & (pw[:, 2] < top + 0.1)).sum()) if nw else 0
    rg = th.tensor(st["rgaps"]) if st["rgaps"] else None
    displaced = None
    if not prm["remover"] and nw == pw_start.shape[0]:
        displaced = float((th.cdist(pw_start, pw).min(dim=0).values > 0.02).float().mean())
    ctx.invariants = {"nonfinite_max": st["nonfin"]}
    vm = st["vchk"].metrics()
    st["vchk"].close()
    ctx.metrics = {
        "event_velocity_error_over_g_dt": vm["error_over_g_dt_max"],
        "event_velocity_check": vm,
        "n_water": n,
        "removed": n - nw,
        "removed_fraction": (n - nw) / n if prm["remover"] else None,
        "removed_in_contact_fraction": (int((rg <= 0.005).sum()) if rg is not None else 0) / n
        if prm["remover"]
        else None,
        "removed_without_contact": int((rg > 0.005).sum()) if rg is not None else 0,
        "removal_gap_median_mm": 1000 * float(rg.median()) if rg is not None else None,
        "removal_gap_max_mm": 1000 * float(rg.max()) if rg is not None else None,
        "towel_travel_error_m": travel_err,
        "displaced_fraction": displaced,
        "contacted_in_path_fraction": contacted,
        "water_in_path": int(in_path.sum()),
        "water_in_path_through_table": int((in_path & st["below"]).sum()),
        "contacted_in_path_fraction_all": float(st["contacted"][in_path].float().mean())
        if not prm["remover"] and nw == pw_start.shape[0] and bool(in_path.any())
        else None,
        "towel_hold_max_deviation_m": st["hold_dev"],
        "removed_after_each_stroke": removed_after_stroke,
        "through_table": st["through"],
        "through_table_first_stroke": through_first,
        "remaining_on_table": on_top,
        "remaining_elsewhere": nw - on_top,
    }
    stt = sorted(st["step_ms"])
    ctx.perf = {"ms_per_step_mean": sum(stt) / len(stt), "ms_per_step_p95": stt[int(0.95 * (len(stt) - 1))]}
    col = th.cat([th.zeros(ncloth, dtype=th.long), th.ones(n, dtype=th.long)])
    from omnigibson.macros import gm

    title = f"X2 wipe {n} water particles  {gm.PHYSICS_BACKEND}"
    CL.render_video(
        rec,
        col,
        ctx.out,
        title,
        [{"lo": [*sup["bounds"]["lo"][:2], top - 0.02], "hi": sup["bounds"]["hi"], "color": "#8c564b"}],
        NAMES,
        PALETTE,
        video=ctx.info.get("video", True),
    )
