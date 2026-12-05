# Generated from physics_suite/cases/c2_hang.py by tools/sync_to_repo.py; edit the source.
# source sha256: cd6e3467e43104bc
"""C2: cloth hanging from two pinned corners (TEST_PLAN.md section 6, C2).

Requirement: cloth stretch must stay plausible. #2377 (PhysX) reported 28% max stretch at stretch stiffness 1 and 1%
at 100. On Newton (PR #2400) the USD cloth stiffness is ignored (set_cloth_stiffness() is a no-op): every cloth uses
NewtonBackend._CLOTH_DEFAULT_TRI_KE (1e3), so the sweep variable here is that constant (param cloth_tri_ke, applied
in-process before the model is built; repo untouched).

Scene: empty scene (floor only). The cloth (authored configuration, roughly flat and horizontal) is lifted so its
pinned edge is at @pin_height. The two corners on its +y edge (argmax of +-x + y) are pinned: every particle within
@pin_radius of a corner is put back at its start position before every step (ClothPrim.set_particle_positions(),
which PR #2400 holds through all cloth substeps, as test_folded_unfolded moves particles). The rest swings down and
hangs for @duration.

Metrics (strain = edge length / rest length - 1, rest = authored mesh; evaluated every step):
    stretch_max_regular_free_edges   max over time of the max strain over regular edges (rest length >= half the
                          median; remeshing leaves slivers) with no pinned endpoint: the gate
    stretch_max_regular_far_from_pins   the same over regular edges whose rest midpoint is > @far_from_pins_m (3 cm)
                          from every pinned particle (I: tells pin stress concentration from the sheet's own stretch)
    stretch_max           max over time and all edges (I: decided by pin-patch and sliver edges)
    stretch_p99_max       max over time of the 99th percentile edge strain
    stretch_end_max/p99   the same at the end (static hanging load)
    stretch_max_excl_pins max over edges with no pinned endpoint (pin stress concentration excluded)
    settle_time_s         start of the first 0.25 s window after which every window's 99th percentile particle speed
                          (net displacement / window) stays < @settle_speed
    sag_m                 lowest particle below the pin height at the end, over the unstretched hang length
    pin_error_max_m       max distance of a pinned particle from its pin position (gated: the pins must hold)
    analytic_strain_estimate   order of magnitude of the static strain at the top edge: weight / (width * 2 tri_ke)
                          (uniform tension, StVK mu = lambda = tri_ke; corner pins concentrate it further) (I)
PhysX: not run (cloth unsupported on PhysX, #2042).

@pin_mode:
    mass0  (default) Newton-native pins: the pinned particles get mass 0 in NewtonBackend._model (SolverVBD leaves
           zero-mass particles where they are; newton's own cloth examples pin this way). Test-side model write.
    hold   the PR's API: ClothPrim.set_particle_positions(pins) before every step (held through the substeps), as
           test_folded_unfolded moves particles.

Deviation from TEST_PLAN C2: "two corners" are pinned as small patches (all particles within @pin_radius, default
1 cm) rather than one particle each, to avoid a single-vertex singularity deciding the max strain; edges touching
pinned particles are reported separately.
"""

import time

import torch as th

from cases import _cloth as CL
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import case

NAMES = ["free", "pinned"]
PALETTE = ["#2b7bba", "#d62728"]


@case(
    id="c2_hang",
    family="C",
    layer="L1",
    priority="P0",
    requirement="Hanging cloth stretches plausibly (<= 3%); #2377: 28% at stiffness 1 vs 1% at 100 on PhysX.",
    defaults={
        "cloth": "dishtowel",
        "config": "default",
        "duration": 15.0,
        "pin_height": 1.5,
        "pin_radius": 0.01,
        "far_from_pins_m": 0.03,
        "pin_mode": "mass0",
        "settle_speed": 0.005,
        "frame_dt": 0.05,
        "rgb_every": 4,
        "rgb_elev": 10,
        "rgb_az": -30,
        "kit_cloth_sync": True,
    },
    accepts=CL.OVERRIDE_PARAMS,
)
def run(ctx):
    import omnigibson as og

    CL.require_newton()
    prm = ctx.params
    env = ctx.env = S.make_env()
    CL.apply_cloth_overrides(prm, ctx.info)
    cloth = CL.add_cloth(env, "cloth", prm["cloth"], config=prm["config"])
    og.sim.play()  # cloth poses only take effect while playing (PR #2400 moves the particles)
    # lift: highest y edge to pin_height, cloth centred at x=y=0
    p = CL.particles(cloth)
    lo, hi = p.min(dim=0).values, p.max(dim=0).values
    pos = cloth.get_position_orientation()[0].float().cpu()
    cloth.set_position_orientation(
        position=pos
        + th.tensor([-(lo[0] + hi[0]).item() / 2, -(lo[1] + hi[1]).item() / 2, prm["pin_height"] - hi[2].item()])
    )
    og.sim.step()  # the placement is held through this step: the cloth starts at rest where it was put
    nc = CL.newton_cloth_info(cloth)
    ctx.info["cloth"] = {"object": "/".join(CL.CLOTHS[prm["cloth"]]), **nc}
    ctx.check("cloth_in_newton_model", nc.get("in_newton_model", False), nc)
    CL.check_pr_api(ctx)

    p0 = CL.particles(cloth)
    n = p0.shape[0]
    e = CL.edges(cloth)
    L0 = CL.edge_lengths(p0, e)
    corners = [int(th.argmax(p0[:, 0] + p0[:, 1])), int(th.argmax(-p0[:, 0] + p0[:, 1]))]
    pin_mask = th.zeros(n, dtype=th.bool)
    for ci in corners:
        pin_mask |= (p0 - p0[ci]).norm(dim=1) <= prm["pin_radius"]
    pin_idx = th.nonzero(pin_mask).squeeze(1)
    pin_pos = p0[pin_idx].clone()
    free_edges = ~(pin_mask[e[:, 0]] | pin_mask[e[:, 1]])
    mid0 = (p0[e[:, 0]] + p0[e[:, 1]]) / 2
    far_edges = th.cdist(mid0, p0[pin_mask]).min(dim=1).values > prm["far_from_pins_m"]
    lo0, hi0 = p0.min(dim=0).values, p0.max(dim=0).values
    hang_len = (hi0[1] - lo0[1]).item()  # unstretched length below the pinned edge once hanging
    ctx.info["cloth"].update(
        {
            "n_vertices": n,
            "n_edges": int(e.shape[0]),
            "corners": corners,
            "corner_positions": p0[corners].tolist(),
            "n_pinned": int(pin_idx.numel()),
            "corner_distance_m": float((p0[corners[0]] - p0[corners[1]]).norm()),
            "initial_extent_m": (hi0 - lo0).tolist(),
            "hang_length_m": hang_len,
        }
    )
    ctx.check("two_separate_pins", float((p0[corners[0]] - p0[corners[1]]).norm()) > 4 * prm["pin_radius"])
    ctx.check("pins_small", int(pin_idx.numel()) <= max(10, n // 20), {"n_pinned": int(pin_idx.numel()), "n": n})
    ctx.begin_scoring()  # setup checks end here; everything after is scored
    dev = cloth.root_link.compute_particle_positions().device

    pins = CL.Pins(cloth, pin_idx, pos=pin_pos) if prm["pin_mode"] == "mass0" else None

    def hold():
        if pins is not None:
            pins.ensure()  # re-applied if the model was rebuilt (Kit rendering rebuilds it once after setup)
        if prm["pin_mode"] == "hold":
            cloth.root_link.set_particle_positions(pin_pos.to(dev), idxs=pin_idx.to(dev))

    dt = og.sim.get_sim_step_dt()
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
    span = max((hi0 - lo0)[:2].tolist())
    ctx.info["camera"] = CL.aim_box(
        rgb,
        [-span / 2, -span / 2, prm["pin_height"] - span * 1.05],
        [span / 2, span / 2, prm["pin_height"] + 0.02],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
        fill=0.8,
    )
    rgb.maybe(0, force=True)

    series = {"t": [], "max": [], "p99": [], "max_free": [], "max_regular": [], "speed_p99": []}
    peak = {"max": -1.0, "p99": -1.0, "max_free": -1.0, "max_regular": -1.0, "max_regular_far": -1.0}
    regular = L0 >= 0.5 * L0.median()  # edges at least half the median rest length (remeshing leaves slivers)
    nonfin, step_ms, pin_err = 0, [], 0.0
    snap_every = max(1, int(round(0.25 / dt)))
    snaps = [(0.0, p0)]
    for s in range(n_steps):
        hold()
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        if pins is not None:
            pins.ensure()  # a rebuild inside this step (Kit) left the pins free for it: put them back before measuring
        p = CL.particles(cloth)
        t = (s + 1) * dt
        bad = CL.nonfinite(p)
        nonfin = max(nonfin, bad)
        if bad:
            break
        pin_err = max(pin_err, float((p[pin_idx] - pin_pos).norm(dim=1).max()))
        strain = CL.edge_lengths(p, e) / L0 - 1.0
        cur = {
            "max": float(strain.max()),
            "p99": float(th.quantile(strain, 0.99)),
            "max_free": float(strain[free_edges].max()) if free_edges.any() else -1.0,
            "max_regular": float(strain[regular & free_edges].max()),
            "max_regular_far": float(strain[regular & far_edges].max()),
        }
        for k in peak:
            peak[k] = max(peak[k], cur[k])
        if (s + 1) % snap_every == 0:
            snaps.append((t, p.clone()))
        if s % frame_every == 0 or s == n_steps - 1:
            series["t"].append(t)
            for k in ("max", "p99", "max_free", "max_regular"):
                series[k].append(cur[k])
        rec.maybe(s, t, p)
        rgb.maybe(s)
    ctx.info["rgb_video"] = rgb.close()

    ctx.invariants = {"nonfinite_max": nonfin, "steps_done": s + 1, "steps_planned": n_steps}
    v99 = CL.window_speed_p99(snaps)
    series["speed_p99_windows"] = v99
    settle_t = None
    for i in range(len(v99)):
        if all(v < prm["settle_speed"] for v in v99[i:]):
            settle_t = snaps[i][0]
            break
    end = CL.stretch_stats(p, e, L0)
    tri_ke = ctx.info.get("cloth_params", {}).get("tri_ke")
    width = float((hi0 - lo0)[0])
    ana = (nc.get("mass_total_kg") or 0.0) * 9.81 / (width * 2 * tri_ke) if tri_ke and width > 0 else None
    sag = prm["pin_height"] - p[:, 2].min().item()
    ctx.metrics = {
        "stretch_max": peak["max"],
        "stretch_p99_max": peak["p99"],
        "stretch_max_excl_pins": peak["max_free"],
        "stretch_max_regular_free_edges": peak["max_regular"],
        "stretch_max_regular_far_from_pins": peak["max_regular_far"],
        "analytic_strain_estimate": ana,
        "stretch_end_max": end["max"],
        "stretch_end_max_regular_edges": end["max_regular_edges"],
        "n_short_edges": end["n_short_edges"],
        "stretch_end_p99": end["p99"],
        "stretch_end_mean": end["mean"],
        "settle_time_s": settle_t,
        "settled": settle_t is not None,
        "speed_p99_end_mm_s": 1000 * v99[-1] if v99 else None,
        "sag_m": sag,
        "sag_over_hang_length": sag / hang_len if hang_len > 0 else None,
        "pin_error_max_m": pin_err,
        "pins_reapplied_after_rebuild": pins.n_reapplied if pins is not None else None,
    }
    ctx.info["series"] = series
    st = sorted(step_ms)
    ctx.perf = {
        "ms_per_step_mean": sum(st) / len(st),
        "ms_per_step_p95": st[int(0.95 * (len(st) - 1))],
        "n_particles": n,
    }
    ctx.state_arrays = {"cloth_particles": p.numpy()}
    col = pin_mask.long()
    from omnigibson.macros import gm

    title = f"C2 {prm['cloth']} hang  tri_ke={ctx.info['cloth_params'].get('tri_ke')}  {gm.PHYSICS_BACKEND}"
    CL.render_video(rec, col, ctx.out, title, [], NAMES, PALETTE, video=ctx.info.get("video", True))
