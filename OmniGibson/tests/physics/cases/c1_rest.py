# Generated from physics_suite/cases/c1_rest.py by tools/sync_to_repo.py; edit the source.
# source sha256: adf2454255629333
"""C1: cloth lying on a table stays put (TEST_PLAN.md section 6, C1).

Requirement: 242 BDDL tasks start with cloth resting on a rigid object. The cloth must not sink into the support,
jitter, stretch, or slide off while nothing touches it.

Scene: empty scene, a fixed support and one cloth (@cloth: dishtowel/dtfspn 15 x 21 cm, or carpet/ctclvd
78 x 122 cm) in its authored ("default") configuration, centred on the support with its lowest particle @gap above
the top, zero velocity. Wait @duration.
@support: table = breakfast_table (skczfi, top 0.50 x 1.19 m, 0.48 m high);
          big_box = a fixed 1.0 x 1.4 x 0.5 m box, larger than the carpet, so all of the carpet rests flat (on the
          table the 78 cm carpet hangs ~14 cm over both long edges and that part drapes and swings: C3's domain).
PhysX: not run (cloth unsupported on PhysX, #2042; require_newton() raises with that reason).

Metrics (positions are Newton's cloth particles = mesh vertices; r = median Newton particle radius):
    penetration_r          max over time, from the first step (includes the 5 mm landing), of (top - particle centre
                           z) for particles over the top's footprint (1 cm in from its edges) and less than
                           @slab_band (3 cm) below the top, i.e. inside the top slab (a carpet flap swinging under
                           the table is not a penetration), in units of r. Centre-based: a particle sphere already
                           overlaps the top by r when this is 0, so "<= 2 r" allows up to 3 r of sphere overlap.
    rest_speed_p99_median_mm_s  over the 0.25 s windows of the last @speed_window_s: median of the windows' 99th
                           percentile particle speed (net displacement / actual window length; robust to one event)
    rest_pops              windows in the last @speed_window_s whose p99 speed exceeds max(1 mm/s, 5 x the median):
                           isolated jumps of a resting cloth ("pops"), gated separately
    rest_speed_p99_max_mm_s / rest_speed_max_mm_s   max window p99 / fastest particle (I)
    flatness_z_p99_mm      99th percentile height above the top of the particles over the footprint at the end (I;
                           the dishtowel's authored rest shape is crumpled, 3.1 cm thick, so it cannot lie flat
                           without strain)
    jitter_amplitude_p99_mm per-particle std of position over the last window, 99th percentile (I)
    stretch_regular_max    max over time (from t = @settle_s) of the max strain (edge length / rest length - 1,
                           rest = the authored mesh the Newton model is built from) over regular edges (rest length
                           >= half the median): the gate. Remeshing at load leaves sliver edges (dishtowel: 1818 of
                           5697 edges shorter than half the median, down to 0.08x) whose tiny absolute length
                           changes read as large strains.
    stretch_max            the same over all edges, and stretch_p99_max (I)
    centroid_drift_mm      centroid displacement from t = @settle_s to the end
    fell_off               the centroid left the table top (below top - 5 cm, or outside its footprint)

Deviations from TEST_PLAN C1: the speed gate uses the median over windows of the 99th percentile particle (max as I)
plus a separate pop count; stretch is gated on regular edges (all-edge max as I); the penetration unit is the Newton
particle radius (cloth has particles); the carpet is tested on a support larger than itself.
"""

import time

import torch as th

from cases import _cloth as CL
from _lib import recorder as REC
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

NAMES = ["on top", "overhang", "below top (in footprint)", "fell"]
PALETTE = ["#2b7bba", "#ff7f0e", "#d62728", "#7f7f7f"]


@case(
    id="c1_rest",
    family="C",
    layer="L0",
    priority="P0",
    requirement="Cloth resting on a table (242 tasks) does not sink, jitter, stretch or slide off.",
    defaults={
        "cloth": "dishtowel",
        "config": "default",
        "support": "table",
        "duration": 30.0,
        "settle_s": 1.0,
        "speed_window_s": 10.0,
        "pop_factor": 5.0,
        "big_box_size": [1.0, 1.4, 0.5],
        "gap": 0.005,
        "slab_band": 0.03,
        "frame_dt": 0.1,
        "rgb_every": 4,
        "rgb_elev": 35,
        "rgb_az": -60,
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
    if prm["support"] == "table":
        sup = RG.add_support(env, "table")
        table = sup.pop("_obj")
    elif prm["support"] == "big_box":
        bs = [float(x) for x in prm["big_box_size"]]
        table = S.add_box(env, "support_box", bs, (0.0, 0.0, bs[2] / 2), fixed_base=True)
        sup = {"type": "box", "size_m": bs, "top_z_m": bs[2], "center_xy": [0.0, 0.0]}
    else:
        raise ValueError(f"support must be table or big_box, got {prm['support']!r}")
    cloth = CL.add_cloth(env, "cloth", prm["cloth"], config=prm["config"])
    ctx.info["available_configurations"] = cloth.root_link.get_available_configurations()
    top = sup["top_z_m"]
    og.sim.play()  # cloth poses only take effect while playing (PR #2400 moves the particles)
    CL.place_cloth_on(cloth, top, sup["center_xy"], gap=prm["gap"])
    sup["bounds"] = S.box_bounds(table)
    ctx.info["support"] = sup
    nc = CL.newton_cloth_info(cloth)
    ctx.info["cloth"] = {"object": "/".join(CL.CLOTHS[prm["cloth"]]), **nc}
    ctx.check("cloth_in_newton_model", nc.get("in_newton_model", False), nc)
    CL.check_pr_api(ctx)

    p0 = CL.particles(cloth)
    n = p0.shape[0]
    e = CL.edges(cloth)
    L0 = CL.edge_lengths(p0, e)
    r = CL.cloth_radius(nc)
    lo0, hi0 = p0.min(dim=0).values, p0.max(dim=0).values
    ctx.info["cloth"].update(
        {
            "n_vertices": n,
            "n_edges": int(e.shape[0]),
            "rest_edge_median_m": float(L0.median()),
            "initial_extent_m": (hi0 - lo0).tolist(),
        }
    )
    blo, bhi = sup["bounds"]["lo"], sup["bounds"]["hi"]
    ctx.check(
        "cloth_starts_above_top",
        abs((lo0[2].item() - top) - prm["gap"]) < 0.003,
        {"lowest_particle_minus_top_m": lo0[2].item() - top},
    )
    ctx.check(
        "cloth_centred_on_top",
        blo[0] < (lo0[0] + hi0[0]).item() / 2 < bhi[0] and blo[1] < (lo0[1] + hi0[1]).item() / 2 < bhi[1],
    )
    ctx.begin_scoring()  # setup checks end here; everything after is scored
    margin = 0.01
    in_fp = lambda q: (
        (q[:, 0] > blo[0] + margin)
        & (q[:, 0] < bhi[0] - margin)  # noqa: E731
        & (q[:, 1] > blo[1] + margin)
        & (q[:, 1] < bhi[1] - margin)
    )

    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    frame_every = max(1, int(round(prm["frame_dt"] / dt)))
    snap_every = max(1, int(round(0.25 / dt)))
    rec = REC.FrameRecorder(frame_every)
    rgb = CL.ClothRGB(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        cloths=[cloth],
        sync=prm["kit_cloth_sync"],
    )
    c = sup["center_xy"]
    half = max(0.15, 0.7 * max((hi0 - lo0)[:2].tolist()))
    ctx.info["camera"] = CL.aim_box(
        rgb,
        [c[0] - half, c[1] - half, top - 0.15],
        [c[0] + half, c[1] + half, top + 0.05],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
    )
    rgb.maybe(0, force=True)

    pen_max, pen_t, stretch_hist, nonfin, step_ms = 0.0, None, [], 0, []
    stretch_max = {"max": -1.0}
    snaps = []  # (t, positions) every 0.25 s
    i_settle = int(round(prm["settle_s"] / dt))
    p = p0
    for s in range(n_steps):
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        p = CL.particles(cloth)
        t = (s + 1) * dt
        bad = CL.nonfinite(p)
        nonfin = max(nonfin, bad)
        if bad:
            break
        m = in_fp(p) & (p[:, 2] > top - prm["slab_band"])  # inside the top slab, not hanging under the table
        if m.any():
            d = (top - p[m, 2]).max().item()
            if d > pen_max:
                pen_max, pen_t = d, t
        if (s + 1) % snap_every == 0:
            snaps.append((t, p.clone()))
            if s + 1 >= i_settle:
                st = CL.stretch_stats(p, e, L0)
                stretch_hist.append((t, st["max"], st["p99"], st["max_regular_edges"]))
                if st["max"] > stretch_max["max"]:
                    stretch_max = {**st, "t": t}
        rec.maybe(s, t, p)
        rgb.maybe(s)
    ctx.info["rgb_video"] = rgb.close()

    ctx.invariants = {"nonfinite_max": nonfin, "steps_done": s + 1, "steps_planned": n_steps}
    # settle reference and last window
    t_settle = prm["settle_s"]
    ref = next((q for tt, q in snaps if tt >= t_settle - 1e-6), p0)
    t_end = snaps[-1][0] if snaps else 0.0
    win = [(tt, q) for tt, q in snaps if tt >= t_end - prm["speed_window_s"] - 1e-6]
    sp99 = CL.window_speed_p99(win)
    spmax = [float(((qb - qa).norm(dim=1) / (tb - ta)).max()) for (ta, qa), (tb, qb) in zip(win, win[1:])]
    sp_med = float(th.tensor(sp99).median()) if sp99 else None
    pops = sum(1 for v in sp99 if v > max(0.001, prm["pop_factor"] * sp_med)) if sp99 else None
    if len(win) > 1:
        stack = th.stack([q for _, q in win])
        jit = stack.std(dim=0).norm(dim=1)
        jitter = {"p99_mm": 1000 * float(th.quantile(jit, 0.99)), "max_mm": 1000 * float(jit.max())}
    else:
        jitter = {"p99_mm": None, "max_mm": None}
    cen0, cen1 = ref.mean(dim=0), p.mean(dim=0)
    fell = bool(cen1[2] < top - 0.05 or not (blo[0] < cen1[0] < bhi[0] and blo[1] < cen1[1] < bhi[1]))
    mfp = in_fp(p)
    height = (p[mfp, 2] - top) if mfp.any() else th.tensor([float("nan")])
    ctx.metrics = {
        "penetration_m": pen_max,
        "penetration_r": pen_max / r,
        "penetration_first_max_t_s": pen_t,
        "rest_speed_p99_median_mm_s": 1000 * sp_med if sp99 else None,
        "rest_pops": pops,
        "rest_speed_p99_max_mm_s": 1000 * max(sp99) if sp99 else None,
        "rest_speed_max_mm_s": 1000 * max(spmax) if spmax else None,
        "jitter_amplitude_p99_mm": jitter["p99_mm"],
        "jitter_amplitude_max_mm": jitter["max_mm"],
        "stretch_regular_max": max((x[3] for x in stretch_hist), default=None),
        "stretch_p99_max": max((x[2] for x in stretch_hist), default=None),
        "stretch_max": stretch_max["max"],
        "stretch_p99_at_max": stretch_max.get("p99"),
        "stretch_max_regular_edges": max((x[3] for x in stretch_hist), default=None),
        "stretch_max_edge_rest_len_over_median": stretch_max.get("max_edge_rest_len_over_median"),
        "n_short_edges": stretch_max.get("n_short_edges"),
        "stretch_max_t_s": stretch_max.get("t"),
        "stretch_end": CL.stretch_stats(p, e, L0),
        "compression_min_end": CL.stretch_stats(p, e, L0)["min"],
        "centroid_drift_mm": 1000 * float((cen1[:2] - cen0[:2]).norm()),
        "centroid_drop_mm": 1000 * float(cen0[2] - cen1[2]),
        "fell_off": fell,
        "rest_height_over_top_median_mm": 1000 * float(height.median()),
        "rest_height_over_top_min_mm": 1000 * float(height.min()),
        "flatness_z_p99_mm": 1000 * float(th.quantile(height, 0.99)),
        "overhang_fraction_end": float((~in_fp(p) & (p[:, 2] < top - 0.01)).float().mean()),
        "particle_radius_m": r,
    }
    ctx.info["stretch_series"] = stretch_hist
    ctx.info["speed_p99_series_mm_s"] = [1000 * x for x in sp99]
    st = sorted(step_ms)
    ctx.perf = {
        "ms_per_step_mean": sum(st) / len(st),
        "ms_per_step_p95": st[int(0.95 * (len(st) - 1))],
        "n_particles": n,
    }
    ctx.state_arrays = {"cloth_particles": p.numpy()}

    col = th.zeros(n, dtype=th.long)
    col[~in_fp(p)] = 1
    col[in_fp(p) & (p[:, 2] < top)] = 2
    col[p[:, 2] < top - 0.3] = 3
    from omnigibson.macros import gm

    title = f"C1 {prm['cloth']} on {prm['support']}  {gm.PHYSICS_BACKEND}"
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
