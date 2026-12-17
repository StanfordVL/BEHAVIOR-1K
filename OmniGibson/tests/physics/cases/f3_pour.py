# Generated from physics_suite/cases/f3_pour.py by tools/sync_to_repo.py; edit the source.
# source sha256: c4d11cd5761e6e11
"""F3: pour a water stream into a stockpot and account for every particle (TEST_PLAN.md section 6, F3).

Port of the prototype physics_suite/pour_stockpot.py (stream mode) into the framework.

Scene: empty scene; stockpot/dcleem either
    support=air    fixed-base, hanging with its bottom @pot_height (0.5 m) above the floor (the prototype's setup:
                   whatever leaks through the base falls clear of it), or
    support=table  non-fixed, resting on the centre of a fixed breakfast_table/skczfi.
Nozzle: a square patch of lattice points (spacing 2r) @nozzle_height (0.15 m) above the rim, centred over the pot
axis. @rate (20) particles are emitted per step with velocity (0, 0, -@speed) until @n (1620) have been emitted,
then the water rests for @settle_s (5 s).

Per-particle fate (_lib.particles.ExitTracker against the pot's interior region: OmniGibson's interior test
widened horizontally by r, not downward; positions mapped into the pot's reference frame with its current pose):
    in_pot / bottom (through the base) / walls (through the side wall) / over_rim (left over the rim after having
    been inside) / splash (= 'missed': never got inside, e.g. bounced off while falling in) / above (still above the
    rim inside the footprint at the end).
G rules (decision 2026-12-03: leak rules are 0 particles): through the base or the wall = 0 particles (COUNT of exits not
back inside at the end; G1 at the spec speed 0.3 m/s, G4 at every speed: the old 1% wall / 3% base+wall budgets are info); in pot
>= 90% at 0.3 m/s (G3, the pour's own requirement, TEST_PLAN F3; mean over the last 1 s). Over the rim / splash are
judged by G3 only (no leak budget).
Velocity invariant (G5 / G5p; TEST_PLAN P1): at every emission step, untouched stream particles above the rim and out
of reach of the newly emitted batch keep falling freely (_lib.particles.EventVelocityCheck, error <= 0.5 g dt).
PhysX resets every particle's velocity at every generate_particles (p1_particle_add_remove): strict xfail there. The water level is measured in the pot's reference frame (tracker.last_p_ref; the pot on the
table moves a few mm on Newton).
Negative control (@nozzle_offset_m > 0): the nozzle is moved that far along +x, outside the rim; the stream misses
the pot: in pot ~0, G3 must FAIL (the nozzle-over-opening check is skipped for it).
"""

import math
import time

import torch as th

from _lib import particles as P
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import scene as S
from _lib.case import case
from _lib.variants import current_voxel

POT = ("stockpot", "dcleem")
TABLE = ("breakfast_table", "skczfi")


def _nozzle_patch(c, rate, spacing, height):
    side = max(1, int(math.ceil(math.sqrt(rate))))
    pts = [
        [c.cx + (i - (side - 1) / 2) * spacing, c.cy + (j - (side - 1) / 2) * spacing, c.z_rim + height]
        for i in range(side)
        for j in range(side)
    ][:rate]
    return th.tensor(pts, dtype=th.float32)


@case(
    id="f3_pour",
    family="F",
    layer="L1",
    priority="P1",
    requirement="Water poured into a pot stays in it (contains / 'pour X into Y' tasks); every particle accounted "
    "for: in pot, through the base, through the wall, over the rim, splashed.",
    defaults={
        "speed": 0.3,
        "n": 1620,
        "rate": 20,
        "nozzle_height": 0.15,
        "settle_s": 5.0,
        "support": "air",
        "pot_height": 0.5,
        "nozzle_offset_m": 0.0,
        "frame_every": 1,
        "rgb_every": 1,
        "rgb_elev": 45,
        "rgb_az": -60,
        "rgb_tint": True,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import Contains, Filled

    prm = ctx.params
    if prm["support"] not in ("air", "table"):
        raise ValueError("support must be air or table")
    env = ctx.env = S.make_env()
    fixed = prm["support"] == "air"
    # origin sits ~0.09 m above the AABB bottom (prototype measurement); refined below with place_on for the table
    pot = S.add_object(
        env,
        "stockpot",
        *POT,
        position=(0.0, 0.0, prm["pot_height"] + 0.09),
        fixed_base=fixed,
        abilities={"fillable": {}},
    )
    boxes, table_top = [], None
    if not fixed:
        table = S.add_object(env, "table", *TABLE, position=(0.0, 0.0, 1.0), fixed_base=True)
        lo, hi = [t.float().cpu() for t in table.aabb]
        pos = table.get_position_orientation()[0].float().cpu()
        table.set_position_orientation(position=pos - th.tensor([0.0, 0.0, lo[2].item()]))
        lo, hi = [t.float().cpu() for t in table.aabb]
        table_top = hi[2].item()
        S.place_on(pot, table_top, ((lo[0] + hi[0]).item() / 2, (lo[1] + hi[1]).item() / 2))
    og.sim.play()
    if fixed:
        S.step(5)
    else:
        S.settle(pot, ctx, max_steps=120, name="pot_settled")
        tb = S.box_bounds(table)
        boxes = [{**tb, "color": "#8c564b"}]
        ctx.info["support"] = {"type": "table", "model": "/".join(TABLE), "top_z_m": table_top, "bounds": tb}
    ctx.check("pot_upright", S.tilt_deg(pot) < 2.0, {"tilt_deg": S.tilt_deg(pot)})
    c = S.Container(pot)
    ctx.info["container"] = c.geometry()
    pos0 = pot.get_position_orientation()[0].float().cpu()
    if fixed:
        ctx.info["support"] = {"type": "air (fixed base)", "pot_bottom_z_m": c.z_bot}
    else:
        gap = c.z_bot - table_top
        ctx.check("pot_on_table", abs(gap) < 0.01, {"bottom_minus_table_top_m": gap})

    water = env.scene.get_system("water")
    rp = P.particle_radius(water)
    spacing = 2 * rp
    patch = _nozzle_patch(c, prm["rate"], spacing, prm["nozzle_height"])
    patch[:, 0] += float(prm["nozzle_offset_m"])
    if not prm["nozzle_offset_m"]:
        ctx.check(
            "nozzle_over_opening",
            bool(((patch[:, 0] - c.cx) ** 2 + (patch[:, 1] - c.cy) ** 2).sqrt().max() < c.inner_R),
            {"nozzle_half_width_m": float((patch[:, 0] - c.cx).abs().max()), "inner_radius_m": c.inner_R},
        )
    batches, remaining = [], int(prm["n"])
    while remaining > 0:
        k = min(int(prm["rate"]), remaining)
        batches.append(patch[:k])
        remaining -= k

    dt = og.sim.get_sim_step_dt()
    n_steps = len(batches) + int(round(prm["settle_s"] / dt))
    voxel = current_voxel()
    tracker = P.ExitTracker(c, particle_radius=rp)
    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm["rgb_tint"],
    )
    target = (c.cx, c.cy, c.z_bot + 0.6 * (c.z_rim + prm["nozzle_height"] - c.z_bot))
    rgb.aim(
        RGB.orbit_eye(target, distance=3.6 * c.R + 0.35, azimuth_deg=prm["rgb_az"], elevation_deg=prm["rgb_elev"]),
        target,
    )
    expected, count_drift, nonfinite = 0, 0, 0
    add_ms, step_ms = [], []
    series = {"t": [], "n": [], "in_pot": [], "escaped": []}
    p, p_prev = None, None
    in_t, in_n = [], []
    leak_max = 0  # base + wall exits (not back inside), max over the run

    def above_rim(q):  # free-flight zone of the stream: above the rim, within the nozzle's column
        rxy = ((q[:, 0] - float(patch[:, 0].mean())) ** 2 + (q[:, 1] - float(patch[:, 1].mean())) ** 2).sqrt()
        return (q[:, 2] > c.z_rim + 2 * rp) & (rxy < c.inner_R)

    vchk = P.EventVelocityCheck(water, dt, above_rim, min_particles=5)
    vchk.sample(P.positions(water) if water.n_particles else th.zeros(0, 3))
    ctx.begin_scoring()
    for s in range(n_steps):
        t0 = time.perf_counter()
        if s < len(batches):
            b = batches[s]
            vel = th.zeros_like(b)
            vel[:, 2] = -float(prm["speed"])
            water.generate_particles(positions=b, velocities=vel)
            expected += b.shape[0]
        p_prev = p
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        (add_ms if s < len(batches) else step_ms).append(1000 * (time.perf_counter() - t0))
        p = P.positions(water)
        count_drift = max(count_drift, abs(p.shape[0] - expected))
        if p.shape[0] < tracker.entered.shape[0]:
            break  # particles vanished: reported through count_drift
        nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum()))
        tracker.update(p)
        vchk.sample(p, t=(s + 1) * dt)
        bb = tracker.buckets()
        leak_max = max(leak_max, bb["bottom"] + bb["walls"])
        t = (s + 1) * dt
        in_t.append(t)
        in_n.append(int(tracker.last_inside.sum()))
        if s % 3 == 0 or s == n_steps - 1:
            series["t"].append(t)
            series["n"].append(int(p.shape[0]))
            series["in_pot"].append(int(tracker.last_inside.sum()))
            series["escaped"].append(int((tracker.exit_cls > 0).sum()))
        rec.maybe(s, t, p, {"emitted": expected})
        rgb.maybe(s)
    ctx.info["rgb_video"] = rgb.close()
    vm = vchk.metrics()
    vchk.close()
    n = int(p.shape[0])
    ctx.info.update(
        {
            "particle_radius_m": rp,
            "n_particles": n,
            "emission_steps": len(batches),
            "dt_s": dt,
            "nozzle_patch": patch.tolist(),
        }
    )
    ctx.invariants = {"count_drift_max": count_drift, "nonfinite_max": nonfinite}

    b = tracker.buckets()
    b["splash"] = b.pop("missed")
    frac = {k: v / max(1, n) for k, v in b.items()}
    # speed from the last two positions (the PhysX particle velocity attribute is not updated by the simulation: it
    # read back the pour speed exactly in f3_pour_1202_1238)
    vel = ((p - p_prev) / dt) if p_prev is not None and p_prev.shape[0] == p.shape[0] else None
    win = P.window_stats(in_t, in_n, 1.0)
    lvl = P.water_level(tracker.last_p_ref, tracker.last_inside, c, water, voxel=voxel)
    ctx.metrics = {
        "buckets": b,
        "fractions": frac,
        "in_pot_fraction": win["mean"] / max(1, n),
        "in_pot_fraction_end": frac["in_pot"],
        "in_pot_fraction_last1s_min_max": [win["min"] / max(1, n), win["max"] / max(1, n)],
        "leak_fraction": frac["bottom"] + frac["walls"],
        "base_wall_count_end": b["bottom"] + b["walls"],  # G1 / G4: through the base or the wall, 0 particles
        "base_wall_count_max": leak_max,  # I8: same, max over the run
        "event_velocity_error_over_g_dt": vm["error_over_g_dt_max"],
        "event_velocity_check": vm,
        "bottom_fraction": frac["bottom"],
        "walls_fraction": frac["walls"],
        "over_rim_fraction": frac["over_rim"],
        "splash_fraction": frac["splash"],
        "exits_that_reentered": {
            name: int(((tracker.exit_cls == k) & tracker.last_inside).sum()) for k, name in tracker.EXIT.items()
        },
        "water_level": lvl,
        "height_over_flat_reference": lvl.get("height_over_flat_reference"),
        "mean_speed_in_pot_end_m_s": float(vel[tracker.last_inside].norm(dim=1).mean())
        if vel is not None and vel.shape[0] == n and tracker.last_inside.any()
        else None,
        "pot_displacement_m": float((pot.get_position_orientation()[0].float().cpu() - pos0).norm()),
        "bottom_exit_r_over_R": tracker.exit_radius_quantiles(1),
    }
    ctx.predicates = {
        "filled_end": bool(pot.states[Filled].get_value(water)),
        "contains_end": bool(pot.states[Contains].get_value(water)),
    }
    sa, ss = sorted(add_ms), sorted(step_ms)
    ctx.perf = {
        "ms_per_add_step_mean": sum(sa) / len(sa),
        "ms_per_add_step_p95": sa[int(0.95 * (len(sa) - 1))],
        "ms_per_step_mean": sum(ss) / max(1, len(ss)),
        "ms_per_step_p95": ss[int(0.95 * (len(ss) - 1))] if ss else None,
    }
    ctx.info["series"] = series
    ctx.state_arrays = {"particles": p.numpy()}
    from omnigibson.macros import gm

    title = f"F3 pour v={prm['speed']} m/s {prm['support']} {gm.PHYSICS_BACKEND} voxel={voxel}"
    names = ["in_pot", "bottom", "walls", "over_rim", "splash/above"]
    REC.render(
        rec, tracker.colour_index(), c, ctx.out, title, video=ctx.info.get("video", True), boxes=boxes, names=names
    )
