# Generated from physics_suite/cases/x1_soak.py by tools/sync_to_repo.py; edit the source.
# source sha256: e59d2dbd4f987095
"""X1: a towel soaks up water (TEST_PLAN.md section 6, X1).

Requirement: `saturated`. On Newton, test_saturated is skipped: MPM water rests ~1.5 cm above colliders, outside the
towel's particle-contact range. That test uses a rigid towel; on PR #2400 the towel can be cloth, whose
ParticleRemover (ADJACENCY) removes water inside the cloth's AABB + 2 cm (particle_modifier.py, cloth branch,
m.PARTICLE_MODIFIER_ADJACENCY_AREA_MARGIN), without a contact test. So "absorbed" alone does not show the physics.
What is judged, and where:
    OmniGibson's remover   water=top (dropped from 5 cm), absorb: every particle is removed while still falling,
                           2-5 cm above the towel (x1_soak_1202_0531: 18/18 out of contact). Rule G2 isolates this
                           and is a strict xfail on both backends tagged [OmniGibson]: it is OG behaviour, not physics.
    physics: contact       absorb=false (no remover): the dropped water must come to rest within contact range of the
                           cloth surface (G1 gap) and not pass through towel and table (G5).
    Saturated on cloth     water=contact: one layer spawned resting on the towel (each particle's lower surface
                           @contact_gap above the highest cloth particle under it), so removal by contact and by the
                           AABB rule coincide: every particle must be removed within contact range (G2C, G3) and
                           Saturated must become true (G4).

Scene: fixed breakfast_table (skczfi); a dishtowel/dtfspn cloth lies on the top (C1 placement) and settles for
@settle_s; validity: it is flat (z-extent < @flat_max_m = 2 cm; the authored dishtowel is crumpled, 3.1 cm thick, and lies
13-15 mm thick on a table: C1) before any water appears.
    water=top    a block of @n_x x @n_y x @n_z water particles (lattice spacing 2r) spawned @water_drop (5 cm) above the
                 towel centre (test_saturated drops a column of 5 onto the towel)
    water=contact  one @n_x x @n_y layer at the towel centre, each particle's lower surface @contact_gap (1 mm) above
                 the cloth surface under it (highest cloth particle top within the water radius in xy)
    water=held   negative control: a one-layer puddle (@n_x x @n_y) on the table top and the towel held still
                 (ClothPrim.set_particle_positions of all its particles every step) @hold_gap (1 cm) above the
                 water surface, i.e. out of contact but within the remover's AABB + 2 cm. Absorption there is not
                 contact, so the run must FAIL (G2H). The PR's hold covers only 1 of the 4 physics steps of a sim
                 step (_cloth.PR_PRIVATE_API; mass-0 pins do not reach the coupled solver with fluid), so the towel
                 sags between holds (3.2 mm in smoke fix2_cloth/x1_held). The control's premise is checked:
                 apparatus `towel_held`: every cloth particle stays within @hold_tol_m (4 mm = hold_gap - contact
                 tolerance - 1 mm) of where it is held, after every step, i.e. the towel never reaches contact range.
@absorb=true gives the towel a ParticleRemover for water (as tests/conftest.py remover_dishtowel), Saturated limit =
number of particles (as test_saturated). @absorb=false is the control: no remover, water just sits on the towel, and
its distance to the cloth surface is measured.

Metrics:
    gap_mm / gap_over_contact_tol   (control) median over the last @gap_window_s (sampled every frame) of the median
                                    vertical gap between a water particle's surface and the cloth surface (cloth
                                    particles' mean z under it minus the cloth particle radius; >= 3 cloth particles
                                    within 1 cm in xy), over water above the towel and above the table top; contact
                                    tolerance = 5 mm; gated two-sided (|gap| <= tol: negative = sunk into the cloth)
                                    (contact_particles.py CONTACT_TOLERANCE)
    removal_gap_*_mm                for every absorbed particle: its distance to the nearest cloth particle minus both
                                    radii, on the step before it vanished, minus how far it had moved over the step
                                    before (CL.removal_gaps)
    absorbed_in_contact_fraction    absorbed particles whose removal gap was <= the contact tolerance, over n (gated)
    absorbed_without_contact        absorbed particles with removal gap > the contact tolerance (gated == 0)
    absorbed_fraction, first_absorb_t_s, all_absorbed_t_s, saturated_end (Saturated(water) with limit = n)
    through_table_max               water particles below the table top inside its footprint (gated == 0: water
                                    dropped on the towel must not pass through towel and table; review smoke 1202_0321:
                                    10 of 18 did and fell to the floor)
    water_below_top_end_fraction    water below the table top at the end (I)
    water_lost_control              particles that vanished in a control run (must be 0)
    If no water qualifies for the gap (all of it fell through or off), gap_* is _lib.NotMeasured (G1 fails).
PhysX: not run (cloth unsupported on PhysX, #2042).
"""

import time

import torch as th

from cases import _cloth as CL
from _lib import particles as P
from _lib import recorder as REC
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

NAMES = ["cloth", "water"]
PALETTE = ["#ff7f0e", "#2b7bba"]
CONTACT_TOL = 5e-3


def _cloth_surface_gap(pc, pw, rw, rc, top):
    """Per water particle over the cloth and still above the table top @top: gap between the water's lower surface
    and the cloth's upper surface (negative = water sunk into / below the cloth surface)."""
    pw = pw[pw[:, 2] > top]
    if pw.shape[0] == 0:
        return th.tensor([])
    d = th.cdist(pw[:, :2], pc[:, :2])
    k = min(4, pc.shape[0])
    nn = d.topk(k, largest=False).indices
    zc = pc[nn, 2].mean(dim=1)
    near = (d < 0.01).sum(dim=1) >= 3
    gap = pw[:, 2] - rw - zc - rc
    return gap[near]


@case(
    id="x1_soak",
    family="X",
    layer="L2",
    priority="P1",
    requirement="Saturated: a cloth towel touching water absorbs it; water must come within contact range of cloth.",
    defaults={
        "water": "top",
        "absorb": True,
        "n_x": 3,
        "n_y": 3,
        "n_z": 2,
        "water_drop": 0.05,
        "hold_gap": 0.01,
        "contact_gap": 0.001,
        "hold_tol_m": 0.004,
        "settle_s": 1.0,
        "flat_max_m": 0.02,
        "duration": 5.0,
        "gap_window_s": 2.0,
        "frame_dt": 0.05,
        "rgb_every": 4,
        "rgb_elev": 30,
        "rgb_az": -60,
        "kit_cloth_sync": True,
    },
    accepts=CL.OVERRIDE_PARAMS,
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import Saturated
    from omnigibson.utils.constants import ParticleModifyMethod

    CL.require_newton()
    prm = ctx.params
    held = prm["water"] == "held"
    contact = prm["water"] == "contact"
    if prm["water"] not in ("top", "contact", "held"):
        raise ValueError(f"water must be top, contact or held, got {prm['water']!r}")
    env = ctx.env = S.make_env()
    CL.apply_cloth_overrides(prm, ctx.info)
    sup = RG.add_support(env, "table")
    table = sup.pop("_obj")
    ab = (
        {"particleRemover": {"method": ParticleModifyMethod.ADJACENCY, "conditions": {"water": []}}}
        if prm["absorb"]
        else None
    )
    cloth = CL.add_cloth(env, "cloth", "dishtowel", abilities=ab)
    top = sup["top_z_m"]
    cxy = sup["center_xy"]
    og.sim.play()  # cloth poses only take effect while playing (PR #2400 moves the particles)
    water = env.scene.get_system("water")
    rw = P.particle_radius(water)
    CL.place_cloth_on(cloth, top, cxy, gap=0.003 if not held else 2 * rw + prm["hold_gap"])
    sup["bounds"] = S.box_bounds(table)
    ctx.info["support"] = sup
    nc = CL.newton_cloth_info(cloth)
    ctx.info["cloth"] = {"object": "dishtowel/dtfspn", **nc}
    ctx.check("cloth_in_newton_model", nc.get("in_newton_model", False), nc)
    CL.check_pr_api(ctx)
    rc = CL.cloth_radius(nc)
    dt = og.sim.get_sim_step_dt()
    dev = cloth.root_link.compute_particle_positions().device
    hold_pos = CL.particles(cloth) if held else None

    def hold():
        if held:
            cloth.root_link.set_particle_positions(hold_pos.to(dev))

    for _ in range(int(round(prm["settle_s"] / dt))):
        hold()
        og.sim.step()
    pc = CL.particles(cloth)
    if not held:
        ctx.check(
            "towel_flat_before_water",
            float(pc[:, 2].max() - pc[:, 2].min()) < prm["flat_max_m"],
            {"z_extent_m": float(pc[:, 2].max() - pc[:, 2].min())},
        )
    s2 = 2 * rw
    ix = (th.arange(prm["n_x"]) - (prm["n_x"] - 1) / 2) * s2
    iy = (th.arange(prm["n_y"]) - (prm["n_y"] - 1) / 2) * s2
    nz = prm["n_z"] if prm["water"] == "top" else 1
    z0 = (pc[:, 2].max().item() + rc + rw + prm["water_drop"]) if not held else (top + rw + 0.001)
    iz = z0 + th.arange(nz) * s2
    cc = pc.mean(dim=0)
    grid = th.stack(th.meshgrid(cc[0] + ix, cc[1] + iy, iz, indexing="ij"), dim=-1).reshape(-1, 3)
    if contact:  # rest each particle on the cloth surface under it (highest cloth particle within rw in xy)
        dxy = th.cdist(grid[:, :2], pc[:, :2])
        under = th.where(dxy <= rw, pc[:, 2].unsqueeze(0).expand_as(dxy), th.full_like(dxy, -1e9)).max(dim=1).values
        ctx.check(
            "cloth_under_every_contact_particle",
            bool((under > -1e8).all()),
            {"n_without_cloth": int((under <= -1e8).sum())},
        )
        grid[:, 2] = under + rc + rw + prm["contact_gap"]
    water.generate_particles(positions=grid, velocities=th.zeros_like(grid))
    n = water.n_particles
    ctx.check("all_particles_spawned", n == grid.shape[0], {"spawned": n, "requested": int(grid.shape[0])})
    if prm["absorb"]:
        cloth.states[Saturated].set_limit(water, n)
    ctx.info.update(
        {
            "water_radius_m": rw,
            "cloth_radius_m": rc,
            "n_water": n,
            "water_spawn_z": grid[:, 2].unique().tolist(),
            "cloth_top_z_at_spawn": pc[:, 2].max().item(),
            "cloth_bottom_z_at_spawn": pc[:, 2].min().item(),
            "table_top_z": top,
        }
    )

    n_steps = int(round(prm["duration"] / dt))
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
        [cxy[0] - 0.15, cxy[1] - 0.15, top - 0.02],
        [cxy[0] + 0.15, cxy[1] + 0.15, top + 0.08],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
        fill=0.8,
    )
    blo, bhi = sup["bounds"]["lo"], sup["bounds"]["hi"]
    series = {"t": [], "n_water": [], "gap_median_mm": []}
    first_abs, all_abs, through, nonfin, step_ms = None, None, 0, 0, []
    rgaps = []
    ncloth = pc.shape[0]
    pw = P.positions(water)
    pw_prev2 = None
    hold_dev = 0.0
    # velocity invariant at remover events (TEST_PLAN P1): free-falling water above the towel, out of reach of the
    # removed particles, keeps falling freely
    vchk = P.EventVelocityCheck(
        water, dt, lambda q: q[:, 2] > float(pc[:, 2].max()) + 0.02, min_particles=3, min_fall_speed=0.5
    )
    vchk.sample(pw)
    ctx.begin_scoring()
    for s in range(n_steps):
        pc_prev, pw_prev = pc, pw
        hold()
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        t = (s + 1) * dt
        pc = CL.particles(cloth)
        if held:
            hold_dev = max(hold_dev, float((pc - hold_pos).norm(dim=1).max()))
        nw = water.n_particles
        pw = P.positions(water) if nw else th.zeros((0, 3))
        vchk.sample(pw, t=t)
        nonfin = max(nonfin, CL.nonfinite(pc) + (CL.nonfinite(pw) if nw else 0))
        if nw < pw_prev.shape[0]:
            rgaps += CL.removal_gaps(pw_prev, pw, pc_prev, rw, rc, pw_prev2, pc_now=pc)
        pw_prev2 = pw_prev if nw == pw_prev.shape[0] else None
        if nw < n and first_abs is None:
            first_abs = t
        if nw == 0 and all_abs is None:
            all_abs = t
        if nw:
            fp = (pw[:, 0] > blo[0]) & (pw[:, 0] < bhi[0]) & (pw[:, 1] > blo[1]) & (pw[:, 1] < bhi[1])
            through = max(through, int((fp & (pw[:, 2] < top - rw)).sum()))
        if s % frame_every == 0 or s == n_steps - 1:
            g = _cloth_surface_gap(pc, pw, rw, rc, top) if nw else th.tensor([])
            series["t"].append(t)
            series["n_water"].append(nw)
            series["gap_median_mm"].append(1000 * float(g.median()) if g.numel() else None)
        allp = th.cat([pc, pw]) if nw else pc
        rec.maybe(s, t, th.cat([allp, th.full((ncloth + n - allp.shape[0], 3), float("nan"))]))
        rgb.maybe(s)
    ctx.info["rgb_video"] = rgb.close()
    if held:  # the control's premise: the towel really stayed where it is held (PR's set_particle_positions hold)
        ctx.apparatus(
            "towel_held", hold_dev <= prm["hold_tol_m"], {"max_deviation_m": hold_dev, "tol_m": prm["hold_tol_m"]}
        )

    nw = water.n_particles
    from _lib.case import NotMeasured

    no_gap = NotMeasured("no water particle above the table top with cloth under it in the gap window")
    t_end = series["t"][-1]
    win = [
        x for tt, x in zip(series["t"], series["gap_median_mm"]) if tt >= t_end - prm["gap_window_s"] and x is not None
    ]
    rg = th.tensor(rgaps) if rgaps else None
    absorbed = n - nw
    ctx.invariants = {"nonfinite_max": nonfin}
    vm = vchk.metrics()
    vchk.close()
    ctx.metrics = {
        "event_velocity_error_over_g_dt": vm["error_over_g_dt_max"],
        "event_velocity_check": vm,
        "n_water": n,
        "absorbed": absorbed if prm["absorb"] else None,
        "absorbed_fraction": absorbed / n if prm["absorb"] else None,
        "absorbed_in_contact_fraction": (int((rg <= CONTACT_TOL).sum()) if rg is not None else 0) / n
        if prm["absorb"]
        else None,
        "absorbed_without_contact": int((rg > CONTACT_TOL).sum()) if rg is not None else 0,
        "removal_gap_median_mm": 1000 * float(rg.median()) if rg is not None else None,
        "removal_gap_max_mm": 1000 * float(rg.max()) if rg is not None else None,
        "water_lost_control": None if prm["absorb"] else absorbed,
        "first_absorb_t_s": first_abs if prm["absorb"] else None,
        "all_absorbed_t_s": all_abs if prm["absorb"] else None,
        "gap_mm": float(th.tensor(win).median()) if win else no_gap,
        "gap_over_contact_tol": float(th.tensor(win).median()) / 1000 / CONTACT_TOL if win else no_gap,
        "gap_samples": len(win),
        "through_table_max": through,
        "water_below_top_end_fraction": float((pw[:, 2] < top - rw).float().mean()) if nw else None,
        "cloth_top_z_end": float(pc[:, 2].max()),
        "water_z_median_end": float(pw[:, 2].median()) if nw else None,
    }
    ctx.predicates = {"saturated_end": bool(cloth.states[Saturated].get_value(water)) if prm["absorb"] else None}
    ctx.info["series"] = series
    ctx.info["removal_gaps_mm"] = [1000 * x for x in rgaps]
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    col = th.cat([th.zeros(ncloth, dtype=th.long), th.ones(n, dtype=th.long)])
    from omnigibson.macros import gm

    title = f"X1 towel + water ({prm['water']}) absorb={prm['absorb']}  {gm.PHYSICS_BACKEND}"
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
