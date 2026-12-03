# Generated from physics_suite/cases/x3_water_rice.py by tools/sync_to_repo.py; edit the source.
# source sha256: afe6a5e9410e2ef2
"""X3 water and grains in one container (TEST_PLAN.md section 6, X3).

Requirement: 64 tasks have a fluid and a granular system in the same scene (e.g. rice and water in a pot). The two
particle systems must coexist: no NaN / explosion, both counts conserved, and no particle of either leaks (counts == 0,
mixed and alone).

Newton: water and grains are both SolverImplicitMPM particles in ONE MPM grid, with a per-particle material
(water: friction 0, tensile_yield_ratio 1; grains: friction 0.68, tensile_yield_ratio 0). So they interact through
the shared grid (no separate coupling).

Scene: empty scene, @container pots (default stockpot) standing on the floor. Rice on a lattice (spacing 2 r_rice)
fills @rice_fill of the interior from the bottom; water on a lattice (spacing 2 r_water) fills @water_fill of the
interior volume starting just above the rice lattice's top layer. Both lattices drop every point whose particle
sphere would overlap the container's collision mesh (fill_container_lattice, geometric clearance: the same particle
set on both backends; a particle spawned inside a wall is launched by PhysX / leaks on Newton, review2 B1).
Water is added at t = @water_at_s (rice has settled); then the run lasts @duration more seconds.

@mode:
    trio (default, the gating layout) THREE identical pots in one scene, @spacing apart along x (a whole number of
         MPM voxels, so each pot sits at the same offset from the fixed MPM grid):
             mixed       rice + water (the configuration under test)
             rice_only   the same rice, no water
             water_only  the same water at the same positions and time, no rice (falls onto the empty bottom)
         The gates (2026-12-03, leak = 0 particles): rice and water leak COUNTS of the mixed pot (G1 / G2) and of
         the single-system pots (G3 / G4) are 0. The excess over the single-system pot, judged inside one run
         (same engine state, same seed), is info (I7 / I8):
             rice_leak_excess  = rice leak(mixed)  - rice leak(rice_only)
             water_leak_excess = water leak(mixed) - water leak(water_only)
    both / rice_only / water_only   one pot (video / diagnostics; not gating).
Leak = fraction of the system's particles of that pot that left it (bottom, walls, over the rim) or never entered
(_lib.particles.ExitTracker, interior test + one particle radius horizontally).

H rules: no NaN, both counts conserved, no explosion. Explosion = any particle further than 1 m from ITS pot's
centre, or faster than 10 m/s as net displacement over 0.1 s (TEST_PLAN 4.6c). A simulation step that raises is
H4 (crashed); an exception anywhere else is a test bug (ERROR).

@negative_control:
    none         (default)
    launch       the mixed pot's water is spawned with 30 m/s upwards (a blown-up solver state); H3 must FAIL.
    leak_inject  10% of the mixed pot's rice and water lattice points are moved to the floor beside the pot (they are
                 never inside it: "missed" = leaked); the mixed-pot leak counts G1 / G2 must FAIL.
"""

import torch as th

from cases import _gm_common as GC
from cases.f1_static_container import CONTAINERS
from _lib import particles as P
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import NotMeasured, case

PALETTE = ["#b8860b", "#d62728", "#2b7bba", "#9467bd", "#7f7f7f"]
NAMES = ["rice in", "rice out", "water in", "water out", "-"]
POTS = {
    "trio": [("mixed", True, True), ("rice_only", True, False), ("water_only", False, True)],
    "both": [("mixed", True, True)],
    "rice_only": [("rice_only", True, False)],
    "water_only": [("water_only", False, True)],
}
INJECT_FRACTION = 0.1


class _Pot:
    def __init__(self, name, obj, use_rice, use_water):
        self.name, self.obj, self.use_rice, self.use_water = name, obj, use_rice, use_water
        self.c = None
        self.rice_sl = self.water_sl = slice(0, 0)
        self.tr_r = self.tr_w = None


@case(
    id="x3_water_rice",
    family="X",
    layer="L2",
    priority="P2",
    requirement="Fluid + granular in one container (64 tasks): stable, both counts conserved, no extra leaking.",
    defaults={
        "mode": "trio",
        "granular": "white_rice",
        "fluid": "water",
        "container": "stockpot",
        "rice_fill": 0.2,
        "water_fill": 0.2,
        "water_at_s": 1.0,
        "duration": 20.0,
        "spacing": 0.8,
        "frame_every": 4,
        "rgb_every": 2,
        "rgb_elev": 40,
        "rgb_az": -60,
        "rgb_tint": False,
        "negative_control": "none",
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import Contains, Filled

    prm = ctx.params
    mode = prm["mode"]
    if mode not in POTS:
        raise ValueError(f"unknown mode {mode!r}")
    if prm["negative_control"] not in ("none", "launch", "leak_inject"):
        raise ValueError(f"unknown negative_control {prm['negative_control']!r}")
    cat, model = CONTAINERS[prm["container"]]
    env = ctx.env = S.make_env()
    pots = []
    for k, (name, ur, uw) in enumerate(POTS[mode]):
        obj = S.add_object(
            env, f"pot_{name}", cat, model, position=(k * prm["spacing"], 0.0, 0.3), abilities={"fillable": {}}
        )
        pots.append(_Pot(name, obj, ur, uw))
    og.sim.play()
    for p in pots:  # setup: the pots stand still before particles are added
        S.settle(p.obj, ctx, max_steps=120, name=f"container_settled_{p.name}")
    for p in pots:
        p.c = S.Container(p.obj)
    ctx.info["containers"] = {p.name: p.c.geometry() for p in pots}

    rice = env.scene.get_system(prm["granular"])
    water = env.scene.get_system(prm["fluid"])
    ctx.info["systems"] = {"granular": GC.system_info(rice), "fluid": GC.system_info(water)}
    rr, rw = P.particle_radius(rice), P.particle_radius(water)
    rice_parts, water_parts, spawn_info = [], [], {}
    nr = nw = 0
    for p in pots:  # every pot gets the same lattices (pots are identical); unused ones are simply not spawned
        ri, wi = {}, {}
        rice_pts, rice_frac = P.fill_container_lattice(p.c, rice, prm["rice_fill"], info=ri)
        z_top = float(rice_pts[:, 2].max()) + rr + rw
        water_pts, water_frac = P.fill_container_lattice(p.c, water, prm["water_fill"], info=wi, z_min=z_top)
        if p.name == "mixed" and prm["negative_control"] == "leak_inject":
            for pts, r, dy in ((rice_pts, rr, 0.15), (water_pts, rw, 0.45)):  # two separate floor patches
                beside = th.tensor([p.c.cx, p.c.cy + p.c.R + dy, 0.0])
                m = max(1, int(round(INJECT_FRACTION * pts.shape[0])))
                pts[-m:] = (
                    beside
                    + th.tensor([0.0, 0.0, r + 0.002])
                    + th.stack([(th.arange(m) % 10) * 2.2 * r, (th.arange(m) // 10) * 2.2 * r, th.zeros(m)], 1)
                )
        spawn_info[p.name] = {
            "rice": ri,
            "water": wi,
            "rice_fill_true": rice_frac,
            "water_fill_true": water_frac,
            "water_lattice_z_min_m": z_top,
        }
        if p.use_rice:
            p.rice_sl = slice(nr, nr + rice_pts.shape[0])
            nr += rice_pts.shape[0]
            rice_parts.append(rice_pts)
        if p.use_water:
            p.water_sl = slice(nw, nw + water_pts.shape[0])
            nw += water_pts.shape[0]
            water_parts.append(water_pts)
        p.tr_r = P.ExitTracker(p.c, particle_radius=rr) if p.use_rice else None
        p.tr_w = P.ExitTracker(p.c, particle_radius=rw) if p.use_water else None
    ctx.info["spawn"] = spawn_info
    ctx.info.update({"n_rice": nr, "n_water": nw, "pots": [p.name for p in pots], "spacing_m": prm["spacing"]})
    rice_all = th.cat(rice_parts) if rice_parts else th.zeros((0, 3))
    water_all = th.cat(water_parts) if water_parts else th.zeros((0, 3))
    water_vel = th.zeros_like(water_all)
    if prm["negative_control"] == "launch":
        for p in pots:
            if p.name == "mixed":
                water_vel[p.water_sl, 2] = 30.0
        ctx.info["negative_control"] = "launch: mixed pot water spawned at 30 m/s upwards"
    elif prm["negative_control"] == "leak_inject":
        ctx.info["negative_control"] = (
            f"leak_inject: {INJECT_FRACTION:.0%} of the mixed pot's rice and water spawned beside it"
        )

    # owner pot centre per particle (explosion = far from ITS pot)
    def centres(attr, n):
        out = th.zeros((n, 3))
        for p in pots:
            sl = getattr(p, attr)
            out[sl] = th.tensor([p.c.cx, p.c.cy, 0.5 * (p.c.z_bot + p.c.z_rim)])
        return out

    cen_r, cen_w = centres("rice_sl", nr), centres("water_sl", nw)

    dt = og.sim.get_sim_step_dt()
    add_step = int(round(prm["water_at_s"] / dt))
    n_steps = add_step + int(round(prm["duration"] / dt))
    rec = REC.FrameRecorder(prm["frame_every"])
    mid = pots[len(pots) // 2].c
    target = (mid.cx, mid.cy, mid.z_bot + 0.4 * (mid.z_rim - mid.z_bot))
    rgb = GC.make_rgb(ctx, prm, dt, target, 3.2 * mid.R + 0.25 + 0.6 * (len(pots) - 1) * prm["spacing"])
    mixed = next((p for p in pots if p.name == "mixed"), None)
    step_ms, nonfinite, drift_r, drift_w = [], 0, 0, 0
    max_dist, max_speed = 0.0, 0.0
    win = max(1, int(round(0.1 / dt)))
    hist = []
    series = {"t": [], "contains_rice": [], "contains_water": [], "filled_water": [], "filled_rice": []}
    pr = pw = th.zeros((0, 3))
    crash = None

    if nr:
        rice.generate_particles(positions=rice_all, velocities=th.zeros_like(rice_all))
        for p in pots:  # spawn positions, BEFORE the first step (framework API)
            if p.use_rice:
                p.tr_r.update(p_world=rice_all[p.rice_sl].float())
    ctx.begin_scoring()
    for st in range(n_steps):
        if st == add_step and nw:
            water.generate_particles(positions=water_all, velocities=water_vel)
            for p in pots:  # spawn positions, once, before the first step with water
                if p.use_water:
                    p.tr_w.update(p_world=water_all[p.water_sl].float())
        try:
            GC.timed_step(step_ms)
        except Exception:  # noqa: BLE001  a solver blow-up that breaks the step is an H failure (H4), not a test ERROR
            import traceback

            crash = traceback.format_exc()
            ctx.info["crash"] = crash[-2000:]
            break
        if nr:
            pr = P.positions(rice)
            drift_r = max(drift_r, abs(pr.shape[0] - nr))
            nonfinite = max(nonfinite, GC.nonfinite(pr))
            if pr.shape[0] == nr:
                for p in pots:
                    if p.use_rice:
                        p.tr_r.update(p_world=pr[p.rice_sl])
        if nw and st >= add_step:
            pw = P.positions(water)
            drift_w = max(drift_w, abs(pw.shape[0] - nw))
            nonfinite = max(nonfinite, GC.nonfinite(pw))
            if pw.shape[0] == nw:
                for p in pots:
                    if p.use_water:
                        p.tr_w.update(p_world=pw[p.water_sl])
        t = (st + 1) * dt
        if mixed is not None and (st % int(round(0.5 / dt)) == 0 or st == n_steps - 1):
            series["t"].append(t)
            series["contains_rice"].append(bool(mixed.obj.states[Contains].get_value(rice)))
            series["filled_rice"].append(bool(mixed.obj.states[Filled].get_value(rice)))
            has_w = st >= add_step
            series["contains_water"].append(bool(mixed.obj.states[Contains].get_value(water)) if has_w else None)
            series["filled_water"].append(bool(mixed.obj.states[Filled].get_value(water)) if has_w else None)
        parts, cens = [], []
        if pr.shape[0] == nr and nr:
            parts.append(pr)
            cens.append(cen_r)
        if pw.shape[0] == nw and nw and st >= add_step:
            parts.append(pw)
            cens.append(cen_w)
        if parts:
            allp, allc = th.cat(parts), th.cat(cens)
            fin = th.nan_to_num(allp, nan=0.0, posinf=1e6, neginf=-1e6)
            max_dist = max(max_dist, float((fin - allc).norm(dim=1).max()))
            hist.append(fin)
            if len(hist) > win:
                if hist[-1 - win].shape == fin.shape:
                    max_speed = max(max_speed, float((fin - hist[-1 - win]).norm(dim=1).max()) / (win * dt))
                hist = hist[-win - 1 :]
            show = pots[0]  # video: the first pot's particles only (rice then water)
            sel = []
            if show.use_rice and pr.shape[0] == nr:
                sel.append(pr[show.rice_sl])
            if show.use_water and pw.shape[0] == nw and st >= add_step:
                sel.append(pw[show.water_sl])
            if sel:
                rec.maybe(st, t, th.cat(sel))
        rgb.maybe(st)
    ctx.info["rgb_video"] = rgb.close()

    out, per_pot = {}, {}
    for p in pots:
        d = {}
        if p.use_rice and p.tr_r.last_inside is not None:
            b = p.tr_r.buckets()
            n = p.rice_sl.stop - p.rice_sl.start
            d.update(
                {
                    "rice_buckets": b,
                    "rice_leak_fraction": p.tr_r.lost_fraction(),
                    "rice_leak_count": p.tr_r.lost_count(),
                    "rice_above_rim_fraction": b["above"] / n,
                }
            )
        if p.use_water and p.tr_w.last_inside is not None:
            b = p.tr_w.buckets()
            n = p.water_sl.stop - p.water_sl.start
            d.update(
                {
                    "water_buckets": b,
                    "water_leak_fraction": p.tr_w.lost_fraction(),
                    "water_leak_count": p.tr_w.lost_count(),
                    "water_above_rim_fraction": b["above"] / n,
                }
            )
        per_pot[p.name] = d
    out["per_pot"] = per_pot
    if mixed is not None:  # the mixed pot's numbers keep the old top-level names
        out.update(per_pot["mixed"])
        if (
            pr.shape[0] == nr
            and pw.shape[0] == nw
            and mixed.tr_r.last_inside is not None
            and mixed.tr_w.last_inside is not None
        ):
            rin = pr[mixed.rice_sl][mixed.tr_r.last_inside]
            wmix = pw[mixed.water_sl]
            wi = mixed.tr_w.last_inside
            rice_top = float(th.quantile(rin[:, 2], 0.98)) if rin.shape[0] else None
            out["rice_top_z_m"] = rice_top
            out["water_below_rice_top_fraction"] = (
                float((wmix[wi, 2] < rice_top).float().mean()) if (rice_top is not None and wi.any()) else None
            )
            out["water_mean_z_minus_rice_mean_z_m"] = float(wmix[:, 2].mean() - pr[mixed.rice_sl][:, 2].mean())
    if mode == "trio":

        def excess(sysname, alone):
            a, b = per_pot["mixed"].get(f"{sysname}_leak_fraction"), per_pot[alone].get(f"{sysname}_leak_fraction")
            if a is None or b is None:  # tracker never updated (crash in the first step): not measured
                from _lib import NotMeasured

                return NotMeasured(f"{sysname} leak not tracked (crash before the first sample)")
            return a - b

        out["rice_leak_excess"] = excess("rice", "rice_only")
        out["water_leak_excess"] = excess("water", "water_only")
        out["rice_leak_alone"] = per_pot["rice_only"].get("rice_leak_fraction")
        out["water_leak_alone"] = per_pot["water_only"].get("water_leak_fraction")
        out["rice_leak_count_alone"] = per_pot["rice_only"].get(
            "rice_leak_count", NotMeasured("rice-only pot not tracked")
        )
        out["water_leak_count_alone"] = per_pot["water_only"].get(
            "water_leak_count", NotMeasured("water-only pot not tracked")
        )
    out["max_dist_from_container_m"] = max_dist
    out["max_speed_m_s"] = max_speed
    ctx.invariants = {
        "count_drift_rice": drift_r,
        "count_drift_water": drift_w,
        "count_drift_max": max(drift_r, drift_w),
        "nonfinite_max": nonfinite,
        "exploded": bool(max_dist > 1.0 or max_speed > 10.0),
        "crashed": crash is not None,
    }
    ctx.metrics = out
    ser = {k: [x for x in v if x is not None] for k, v in series.items()}
    ctx.predicates = {k + "_true_fraction": (sum(v) / len(v) if v else None) for k, v in ser.items() if k != "t"}
    ctx.info["series"] = series
    ctx.perf = GC.perf(step_ms)
    ctx.state_arrays = {"rice": pr.numpy(), "water": pw.numpy()}
    # colours of the video pot: rice in / out, water in / out (final bucket)
    show, col = pots[0], []
    if show.use_rice and show.tr_r.last_inside is not None:
        col.append(th.where(show.tr_r.last_inside, 0, 1))
    if show.use_water and show.tr_w.last_inside is not None:
        col.append(th.where(show.tr_w.last_inside, 2, 3))
    col = th.cat(col) if col else th.zeros(0, dtype=th.long)
    from omnigibson.macros import gm

    title = f"X3 {mode} ({show.name} pot) {prm['granular']}+{prm['fluid']} in {prm['container']} {gm.PHYSICS_BACKEND}"
    try:
        REC.render(
            rec, col.long(), show.c, ctx.out, title, video=ctx.info.get("video", True), palette=PALETTE, names=NAMES
        )
    except Exception as e:  # noqa: BLE001  video only (e.g. after a crash the colours do not match the frames)
        ctx.info["video_error"] = repr(e)
