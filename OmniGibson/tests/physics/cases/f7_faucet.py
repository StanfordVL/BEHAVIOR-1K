# Generated from physics_suite/cases/f7_faucet.py by tools/sync_to_repo.py; edit the source.
# source sha256: 0b34ba039fa89de8
"""F7: a sink faucet runs into a container below (TEST_PLAN.md section 6, F7).

Scene: empty scene; furniture_sink/bnpjjy (fixed base, standing on the floor; the model tests/conftest.py uses), with
its own ParticleSource (faucet, 'insource') and ParticleSink (drain) states. A catch container (@catch) is dropped
into the basin right under the faucet outlet (non-fixed, settles on the basin floor). The faucet is toggled on
(ToggledOn) for @flow_s, then off, then @settle_s more.

Counting: water.generate_particles / remove_particles are wrapped (in-process, repo untouched) to count what the
source emits and what the drain removes; the drain compacts the particle arrays, so fates are aggregate counts,
not per-particle tracks.
    stream flux        the physics of the stream, not the emitter's schedule (review F7-1): water that has left the
                       outlet zone, L(t) = (particles that have EVER been below z_out) + (removed by the drain so far),
                       z_out = lowest spawn position the source has used so far - 2 r (spawn positions are captured
                       from the source's generate_particles calls; the spawn zone reaches ~5 cm under the outlet,
                       i.e. below this bowl's rim, so a plain "below z_out now" count would drop once the caught
                       water rises above z_out). The sticky flag follows the particle arrays: new particles are
                       appended, the drain's remove_particles(idxs) deletes entries in order (as OmniGibson's
                       torch_delete does). Flux = growth of L per second; mean and coefficient of
                       variation over 0.5 s bins of the flow phase (first 1 s skipped). Water stuck at the outlet,
                       or deleted before it falls, gives 0. The emitter's own per-second counts are info only.
                       (Replaces a plane-crossing count: with this catch the bowl rim is only ~1.3 cm under the
                       outlet, the plane sat 6.5 mm under it, inside the spawn zone, and read 0 on Newton and 13/s of
                       48/s on PhysX; the velocity-slab estimate read the PhysX velocity attribute, which is not
                       updated by the simulation, and gave 0 there.)
    catch fraction     particles inside the catch container's interior region (Container.inside_mask, band r) at the
                       end / emitted
    particle count     max particles alive; H: alive == emitted - removed at every step
G1: the faucet delivers a stream, flux > 0 (checks the emitter + gravity, not much physics).
G2: the container below catches the stream: catch fraction >= 0.8 (the requirement says "a container below can
catch"; review M7: Newton passed G1 while catching 15-19%, PhysX 92%). No water emitted: NotMeasured (fails).
H3: og.sim.step() raised. The exception is caught and reported as a physics failure (FAIL), not as a test ERROR; a
crash of the process itself shows as NO_RESULT(rc) in run_suite. The final colour mask is padded to the largest
frame (the drain shrinks the particle arrays after earlier frames were recorded; an unpadded mask was the
'intermittent crash' of the first full batch, f7_faucet_1202_1141 r1/r2: an IndexError in the recorder).
Stepping: plain og.sim.step() on both backends, as env.step does (n_render_iterations=1); the per-step og.sim.render()
of fix round 2 is gone: PhysX particles do not depend on rendering (render_dep probe, 2026-12-03: bit-identical
positions with / without it). The failing PhysX runs it seemed to fix were the drain overlap below.
Drain clearance (setup): the sink's drain (ParticleSink: a sphere of diameter ~10 cm at the sink's `particlesink` meta
link) is ~13-16 cm from the outlet axis, and the catch bowl (inner radius 12 cm) slides on the sloped basin floor
towards it while it settles (PhysX f7_faucet_1202_1937: axis 9.2 cm from the drain): then the drain deletes water that
is IN the bowl. After the catch has settled, interior points of the catch (5 mm grid, Container.in_volume) are tested
with the drain's own volume test (link.check_points_in_volume, what ParticleSink uses); if any is inside, the catch is
placed again 1 cm further from the drain (up to @place_attempts times). Validity check drain_clear_of_catch: no
interior point of the settled catch in the drain volume (before scoring). The same overlap at the end is info
(metrics.drain_overlap_points_end: the catch may slide during the run, physics).
Velocity invariant (G3 / G3p; TEST_PLAN P1): at every step with an emission or a drain removal, untouched particles of
the stream that were already falling >= 0.5 m/s below the spawn zone keep falling freely across the event
(_lib.particles.EventVelocityCheck, error <= 0.5 g dt; particles within the interaction range of an
added / removed one excluded). G3 (Newton) is info only for now: with the 2.5 cm MPM grid (#2403) the exclusion is 5 cm,
pairs are judged again, and the judged particles are those already hitting the water in the bowl (the same error shows
at steps with no add / remove), so it does not test the add / remove; the zone has to exclude particles near the
caught water before it gates again. PhysX resets every particle's velocity at every
generate / remove (see p1_particle_add_remove): strict xfail there (G3p).
Negative controls: (@faucet_on = false) the faucet is never turned on: flux 0, G1 must FAIL. (@catch_offset_m > 0)
the catch container is moved that far horizontally, at right angles to the outlet-drain line (towards the sink's AABB
centre side), so the stream misses it and the bowl stays clear of the drain: catch ~0, G2 must FAIL (the
catch-under-outlet check is inverted). If the settled control bowl rides up the basin wall (rim above the outlet: on
PhysX in f7_faucet_1203_0315 it slid 11 cm up the slope), it is placed on the other side of the stream instead.
"""

import math
import time

import torch as th

from _lib import particles as P
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import scene as S
from _lib.case import NotMeasured, case

CATCH = {
    "mug": ("mug", "dhnxww"),
    "bowl_shallow": ("bowl", "pihjqa"),
    "bowl_large": ("bowl", "byzaxy"),
    "pot_small": ("stockpot", "fuzmdd"),
}


def _interior_points(c, step=0.005):
    """Points of a 5 mm grid (z: 2.5 mm) inside the container's interior (Container.in_volume), world frame."""
    g = th.arange(-c.R, c.R + 1e-9, step)
    gz = th.arange(c.z_bot, c.z_rim + 1e-9, step / 2)
    X, Y, Z = th.meshgrid(g + c.cx, g + c.cy, gz, indexing="ij")
    q = th.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=1)
    return q[c.in_volume(q)]


@case(
    id="f7_faucet",
    family="F",
    layer="L1",
    priority="P2",
    requirement="A running faucet (insource, 291 tasks) gives a steady stream that a container below can catch; the "
    "particle count stays bounded.",
    defaults={
        "catch": "bowl_shallow",
        "flow_s": 8.0,
        "settle_s": 2.0,
        "faucet_on": True,
        "catch_offset_m": 0.0,
        "place_attempts": 6,
        "frame_every": 2,
        "rgb_every": 2,
        "rgb_elev": 55,
        "rgb_az": -150,
        "rgb_tint": True,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import ParticleSink, ParticleSource, ToggledOn

    prm = ctx.params
    env = ctx.env = S.make_env()
    sink = S.add_object(env, "sink", "furniture_sink", "bnpjjy", position=(0.0, 0.0, 1.0), fixed_base=True)
    lo, hi = [t.float().cpu() for t in sink.aabb]
    pos = sink.get_position_orientation()[0].float().cpu()
    sink.set_position_orientation(position=pos - th.tensor([0.0, 0.0, lo[2].item()]))
    cup = S.add_object(env, "catch", *CATCH[prm["catch"]], position=(3.0, 0.0, 0.3), abilities={"fillable": {}})
    og.sim.play()
    S.step(3)
    ok = ParticleSource in sink.states and ToggledOn in sink.states
    ctx.check(
        "sink_has_source_and_toggle",
        ok,
        {k.__name__: k in sink.states for k in (ParticleSource, ToggledOn, ParticleSink)},
    )
    if not ok:
        return
    src_pos = sink.states[ParticleSource].link.get_position_orientation()[0].float().cpu()
    drain_pos = (
        sink.states[ParticleSink].link.get_position_orientation()[0].float().cpu()
        if ParticleSink in sink.states
        else None
    )
    ctx.info["faucet_outlet"] = src_pos.tolist()
    ctx.info["drain"] = None if drain_pos is None else drain_pos.tolist()
    # basin floor under the outlet: raycast straight down from just below the outlet; fall back to the drain height
    floor_z = None
    try:
        hit = og.sim.physics_backend.raycast_closest(
            (src_pos - th.tensor([0.0, 0.0, 0.03])).tolist(), [0.0, 0.0, -1.0], 1.0
        )
        if hit and hit.get("hit"):
            floor_z = float(hit["position"][2])
        ctx.info["basin_raycast"] = {
            k: (v.tolist() if hasattr(v, "tolist") else v)
            for k, v in (hit or {}).items()
            if k in ("hit", "position", "distance", "rigidBody")
        }
    except Exception as e:  # noqa: BLE001
        ctx.info["basin_raycast"] = repr(e)
    if floor_z is None:
        floor_z = float(drain_pos[2]) if drain_pos is not None else float(src_pos[2]) - 0.2
    ctx.info["basin_floor_z_m"] = floor_z
    # the catch container is non-fixed: moving it while playing just rewrites its free joint
    off = float(prm["catch_offset_m"])
    # unit vector (xy) from the drain to the outlet: "away from the drain"
    away = (src_pos[:2] - drain_pos[:2]) if drain_pos is not None else th.tensor([1.0, 0.0])
    away = away / away.norm() if float(away.norm()) > 1e-3 else th.tensor([1.0, 0.0])
    target = src_pos[:2].clone()
    sides = []
    if off:  # negative control: off the stream, at right angles to the outlet-drain line, towards the sink centre side
        slo, shi = [t.float().cpu() for t in sink.aabb]
        side = th.tensor([-float(away[1]), float(away[0])])
        if float(((slo[:2] + shi[:2]) / 2 - src_pos[:2]) @ side) < 0:
            side = -side
        sides = [side, -side]  # the second side is tried if the bowl rides up the basin wall on the first
        target = target + off * side
        ctx.info["catch_offset"] = {"m": off, "direction_xy": side.tolist()}
    in_drain = None
    if ParticleSink in sink.states:
        dst = sink.states[ParticleSink]
        ctx.info["drain_volume"] = {
            k: (v.tolist() if hasattr(v, "tolist") else v)
            for k, v in (getattr(dst, "_projection_mesh_params", None) or {}).items()
        }

        def in_drain(q):  # the drain's own test (ParticleSink -> ParticleRemover._check_in_mesh, PROJECTION)
            return dst.link.check_points_in_volume(q.to(og.sim.device)).bool().cpu()

    attempts = []
    for k in range(max(1, int(prm["place_attempts"]))):
        lo, hi = [t.float().cpu() for t in cup.aabb]
        cpos = cup.get_position_orientation()[0].float().cpu()
        cup.set_position_orientation(
            position=cpos
            + th.tensor(
                [
                    float(target[0]) - (lo[0] + hi[0]).item() / 2,
                    float(target[1]) - (lo[1] + hi[1]).item() / 2,
                    floor_z + 0.01 - lo[2].item(),
                ]
            ),
            orientation=th.tensor([0.0, 0.0, 0.0, 1.0]),
        )
        cup.set_linear_velocity(th.zeros(3))
        cup.set_angular_velocity(th.zeros(3))
        S.settle(cup, ctx, max_steps=120, name="catch_settled")
        c = S.Container(cup)
        pts_in = _interior_points(c)
        n_ov = int(in_drain(pts_in).sum()) if in_drain is not None else 0
        rim_ok = float(src_pos[2]) > c.z_rim
        attempts.append(
            {
                "target_xy": target.tolist(),
                "axis_xy": [c.cx, c.cy],
                "interior_points": int(pts_in.shape[0]),
                "in_drain": n_ov,
                "rim_z_m": c.z_rim,
                "outlet_above_rim": rim_ok,
            }
        )
        if n_ov == 0 and (rim_ok or not off):
            break
        if off and not rim_ok and len(sides) > 1:
            # control only: the settled bowl ended up on the basin wall (rim above the outlet, PhysX f7_faucet_1203_0315):
            # place it on the other side of the stream instead
            sides.pop(0)
            target = src_pos[:2] + off * sides[0]
            ctx.info["catch_offset"]["direction_xy"] = sides[0].tolist()
            continue
        target = target + 0.01 * away
    ctx.info["catch_placement_attempts"] = attempts
    ctx.check(
        "drain_clear_of_catch",
        attempts[-1]["in_drain"] == 0 and attempts[-1]["interior_points"] > 0,
        {
            "attempts": len(attempts),
            **attempts[-1],
            "axis_to_drain_m": (
                math.hypot(c.cx - float(drain_pos[0]), c.cy - float(drain_pos[1])) if drain_pos is not None else None
            ),
        },
    )
    ctx.info["catch"] = {"model": "/".join(CATCH[prm["catch"]]), **c.geometry()}
    r_off = math.hypot(c.cx - float(src_pos[0]), c.cy - float(src_pos[1]))
    if off:  # the control must really move the opening away from the stream
        ctx.check("catch_away_from_outlet", r_off > c.R, {"outlet_to_axis_m": r_off, "R_m": c.R})
    else:
        ctx.check("catch_under_outlet", r_off < c.inner_R, {"outlet_to_axis_m": r_off, "inner_R_m": c.inner_R})
    ctx.check("outlet_above_rim", float(src_pos[2]) > c.z_rim, {"outlet_z_m": float(src_pos[2]), "rim_z_m": c.z_rim})

    water = env.scene.get_system("water")
    rp = P.particle_radius(water)
    counts = {"emitted": 0, "removed": 0, "gen_calls": 0, "rm_calls": 0, "spawn_z_min": None, "spawn_z_max": None}
    gen0, rm0 = water.generate_particles, water.remove_particles
    flag = {"left": th.zeros(water.n_particles, dtype=th.bool), "size_mismatch_steps": 0}

    def gen(*a, **kw):
        n_before = water.n_particles
        sp = kw.get("positions", a[0] if a else None)
        if sp is not None and len(sp):
            zz = th.as_tensor(sp).float().cpu()[:, 2]
            lo_, hi_ = float(zz.min()), float(zz.max())
            counts["spawn_z_min"] = lo_ if counts["spawn_z_min"] is None else min(counts["spawn_z_min"], lo_)
            counts["spawn_z_max"] = hi_ if counts["spawn_z_max"] is None else max(counts["spawn_z_max"], hi_)
        out = gen0(*a, **kw)
        flag["left"] = th.cat([flag["left"], th.zeros(max(0, water.n_particles - n_before), dtype=th.bool)])
        counts["emitted"] += water.n_particles - n_before
        counts["gen_calls"] += 1
        return out

    def rm(*a, **kw):
        n_before = water.n_particles
        idx = kw.get("idxs", a[0] if a else None)
        if idx is not None and len(idx):
            keep = th.ones(flag["left"].shape[0], dtype=th.bool)
            ii = th.as_tensor(idx).long().cpu()
            keep[ii[(ii >= 0) & (ii < keep.shape[0])]] = False
            flag["left"] = flag["left"][keep]
        out = rm0(*a, **kw)
        counts["removed"] += n_before - water.n_particles
        counts["rm_calls"] += 1
        return out

    water.generate_particles, water.remove_particles = gen, rm
    dt = og.sim.get_sim_step_dt()
    # velocity invariant: stream particles below the spawn zone (known after the first emission), within the column
    # under the outlet, above the interior floor, already falling >= 0.5 m/s (excludes water resting in the bowl)
    col_r = 0.03

    def stream_zone(q):
        z_lo = counts["spawn_z_min"]
        if z_lo is None:
            return th.zeros(q.shape[0], dtype=th.bool)
        rxy = ((q[:, 0] - float(src_pos[0])) ** 2 + (q[:, 1] - float(src_pos[1])) ** 2).sqrt()
        return (rxy < col_r) & (q[:, 2] < z_lo - 2 * rp) & (q[:, 2] > c.floor_z + 2 * rp)

    vchk = P.EventVelocityCheck(water, dt, stream_zone, min_particles=3, min_fall_speed=0.5)
    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm["rgb_tint"],
    )
    aim = (c.cx, c.cy, 0.5 * (c.z_bot + float(src_pos[2])))
    rgb.aim(RGB.orbit_eye(aim, distance=0.9, azimuth_deg=prm["rgb_az"], elevation_deg=prm["rgb_elev"]), aim)
    ctx.begin_scoring()
    if prm["faucet_on"]:
        sink.states[ToggledOn].set_value(True)
    cpos0 = cup.get_position_orientation()[0].double().cpu()
    n_flow, n_set = int(round(prm["flow_s"] / dt)), int(round(prm["settle_s"] / dt))
    series = {"t": [], "alive": [], "emitted": [], "removed": [], "in_catch": []}
    left = []  # L(t): ever below the outlet zone + drained
    drift, nonfinite, max_alive, step_ms = 0, 0, 0, []
    sim_exc = None
    p = th.zeros(0, 3)
    for s in range(n_flow + n_set):
        if s == n_flow and prm["faucet_on"]:
            sink.states[ToggledOn].set_value(False)
        t0 = time.perf_counter()
        try:
            og.sim.step()
        except Exception:  # noqa: BLE001  a simulator exception is a physics failure (H3), not a test error
            import traceback

            sim_exc = {"step": s, "t_s": (s + 1) * dt, "traceback": traceback.format_exc()[-3000:]}
            print(sim_exc["traceback"])
            break
        step_ms.append(1000 * (time.perf_counter() - t0))
        alive = water.n_particles
        drift = max(drift, abs(alive - (counts["emitted"] - counts["removed"])))
        max_alive = max(max_alive, alive)
        n_in = 0
        if alive:
            p = P.positions(water)
            if flag["left"].shape[0] != p.shape[0]:  # bookkeeping lost track (should not happen): restart the flags
                flag["size_mismatch_steps"] += 1
                flag["left"] = th.zeros(p.shape[0], dtype=th.bool)
            if counts["spawn_z_min"] is not None:
                flag["left"] |= p[:, 2] < counts["spawn_z_min"] - 2 * rp
            nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum()))
            n_in = int(c.inside_mask(p, band=rp).sum())
            rec.maybe(s, (s + 1) * dt, p)
        vchk.sample(p if alive else th.zeros(0, 3), t=(s + 1) * dt)
        left.append(int(flag["left"].sum()) + counts["removed"])
        series["t"].append((s + 1) * dt)
        series["alive"].append(alive)
        series["emitted"].append(counts["emitted"])
        series["removed"].append(counts["removed"])
        series["in_catch"].append(n_in)
        rgb.maybe(s)
    ctx.info["rgb_video"] = rgb.close()
    vm = vchk.metrics()
    vchk.close()
    water.generate_particles, water.remove_particles = gen0, rm0
    ov_end = int(in_drain(_interior_points(S.Container(cup))).sum()) if in_drain is not None else None

    # flux = growth of L(t) in 0.5 s bins of the flow phase after 1 s
    z_out = (counts["spawn_z_min"] - 2 * rp) if counts["spawn_z_min"] is not None else None
    series["left_outlet"] = left
    per_b = max(1, int(round(0.5 / dt)))
    s0, s1 = int(round(1 / dt)), min(n_flow, len(left))
    fbins = [(left[i + per_b - 1] - left[i - 1]) / (per_b * dt) for i in range(s0, s1 - per_b + 1, per_b)]
    f_mean = sum(fbins) / len(fbins) if fbins else 0.0
    f_std = (sum((b - f_mean) ** 2 for b in fbins) / len(fbins)) ** 0.5 if fbins else None
    # emitter schedule (info): emitted per second in 1 s bins
    per_s = max(1, int(round(1 / dt)))
    em = series["emitted"][:n_flow]
    bins = [em[min(i + per_s, len(em)) - 1] - em[i - 1] for i in range(per_s, len(em) - per_s + 1, per_s)]
    mean = sum(bins) / len(bins) if bins else None
    std = (sum((b - mean) ** 2 for b in bins) / len(bins)) ** 0.5 if bins else None
    emitted = counts["emitted"]
    ctx.invariants = {
        "count_drift_max": drift,
        "nonfinite_max": nonfinite,
        "sim_step_exceptions": int(sim_exc is not None),
    }
    if sim_exc is not None:
        ctx.info["sim_exception"] = sim_exc
    cdisp = float((cup.get_position_orientation()[0].double().cpu() - cpos0).norm())
    drain_off = math.hypot(float(drain_pos[0]) - c.cx, float(drain_pos[1]) - c.cy) if drain_pos is not None else None
    ctx.metrics = {
        "flux_particles_per_s": f_mean,
        "flux_l_per_min": f_mean * P.particle_volume(water) * 1000 * 60,
        "flux_cv": (f_std / f_mean) if f_mean else None,
        "flux_bins_per_s": fbins,
        "flux_over_emitter": (f_mean / mean) if mean else None,
        "outlet_zone_z_m": z_out,
        "flag_size_mismatch_steps": flag["size_mismatch_steps"],
        "spawn_z_range_m": [counts["spawn_z_min"], counts["spawn_z_max"]],
        "catch_rim_below_outlet_m": float(src_pos[2]) - c.z_rim,
        "emitted": emitted,
        "removed_by_drain": counts["removed"],
        "emitter_particles_per_s": mean,
        "emitter_cv": (std / mean) if mean else None,
        "emitter_bins_per_s": bins,
        "catch_fraction": (
            series["in_catch"][-1] / emitted if emitted and series["in_catch"] else NotMeasured("no water emitted")
        ),
        "in_catch_end": series["in_catch"][-1] if series["in_catch"] else None,
        "max_alive": max_alive,
        "alive_end": series["alive"][-1] if series["alive"] else None,
        "catch_displacement_m": cdisp,
        "drain_to_catch_axis_m": drain_off,
        "drain_under_catch": (drain_off < c.R) if drain_off is not None else None,
        "drain_overlap_points_end": ov_end,
        "event_velocity_error_over_g_dt": vm["error_over_g_dt_max"],
        "event_velocity_check": vm,
    }
    st = sorted(step_ms) or [float("nan")]
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.info.update({"series": series, "counts": counts, "particle_radius_m": P.particle_radius(water)})
    if p.shape[0]:
        ctx.state_arrays = {"particles": p.numpy()}
        # final bucket per particle; padded to the largest recorded frame (the drain shrinks the arrays, and indices
        # of earlier frames do not map onto the final ones anyway: colours are exact for the final frame only)
        n_max = max([p.shape[0]] + [f[1].shape[0] for f in rec.frames])
        col = th.full((n_max,), 4, dtype=th.long)
        col[: p.shape[0]] = th.where(c.inside_mask(p, band=rp), th.tensor(0), th.tensor(4))
        REC.render(
            rec,
            col,
            c,
            ctx.out,
            f"F7 faucet -> {prm['catch']}",
            video=ctx.info.get("video", True),
            names=["in catch (final)", "-", "-", "-", "elsewhere"],
        )
