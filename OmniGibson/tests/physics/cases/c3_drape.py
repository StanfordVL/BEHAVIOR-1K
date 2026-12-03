# Generated from physics_suite/cases/c3_drape.py by tools/sync_to_repo.py; edit the source.
# source sha256: 2f94339650137f6c
"""C3: cloth dropped onto a table edge / over an object: Draped and Overlaid (TEST_PLAN.md section 6, C3).

Requirement: `draped` (18 tasks) and `overlaid` (21 tasks). The cloth must come to rest in a stable draped shape and
the predicates must say so, without flickering.

Scene (as tests/test_object_states.py test_draped / test_overlaid on PR #2400, plus an offset sweep):
    support=table  fixed breakfast_table (skczfi, top 0.50 x 1.19 m). The cloth is centred above the table's AABB
                   (place_objA_on_objB_bbox: lowest particle @drop_height above the top), then shifted by
                   @x_offset along the table's short (x) axis, so it hangs further over one long edge.
    support=box    a fixed 30 x 30 x 30 cm box on the floor, cloth centred above it (+ @x_offset).
The cloth (default carpet/ctclvd, 78 x 122 cm) falls freely, then the run continues to @duration.

Predicates are sampled every @pred_every_s (0.2 s) from @settle_s (5 s) on and every 1 s before (each sample costs
~1 s: get_contacts runs 1000 sphere overlaps for the carpet's keypoints).
Geometric truth (from all particles, independent of the predicates' keypoints / contact queries), at every sample:
    touching    >= 3 particles within r + @contact_tol of the support (table: its top slab, @slab_m thick; box: the box)
    draped      touching and cloth centroid z < mean z of the touching particles; ambiguous within @draped_band
                (this is Draped's own rule (draped.py docstring) evaluated on all particles and a geometric contact
                test: it checks the predicate's keypoint / contact-query implementation, not the definition itself;
                review2 m1)
    overlaid    touching and the cloth covers > 50% of the support's top (2 cm grid cells over the footprint holding a
                particle no lower than @slab_m below the top); ambiguous within 0.5 +- @overlaid_band
Metrics:
    draped_end / overlaid_end, *_true_fraction_after_settle, *_flips_after_settle
    draped_mismatch / overlaid_mismatch   samples from @settle_s on where predicate != unambiguous truth (gated)
    draped_truth_end, overlaid_truth_end, coverage_end
    overhang_fraction_end   particles outside the support's footprint and below its top
    touches_support_end     cloth keypoints in contact with the support (Draped / Overlaid both need contact)
    shape_rms_drift_mm      RMS particle displacement between t = @settle_s and the end (shape stability)
    shape_max_drift_mm      max particle displacement, same interval
    speed_p99_end_mm_s      99th percentile particle speed (net displacement) over the last 0.25 s: gated (the cloth
                            must come to rest in a stable shape)
    speed_p99_at_sample     per predicate sample, p99 speed since the previous sample (info.series), so a flip can be
                            told apart from a swing
    stretch_max             max edge strain from t = @settle_s on; fell_off: cloth centroid ended below the top
                            - 0.3 m (slid off)
Expected truth (from geometry, for the validity of predicate rules): with x_offset = 0 on the table, the carpet hangs
~14 cm over both long edges, its centroid lies below the contacts (Draped true) and it covers the whole top
(Overlaid true) -- exactly the configuration test_draped / test_overlaid assert.
Negative control: x_offset = 0.7 m: the carpet lands beside the table, so draped_end / overlaid_end must be false and
the run must FAIL. PhysX: not run (cloth unsupported on PhysX, #2042).
"""

import time

import torch as th

from cases import _cloth as CL
from _lib import recorder as REC
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

NAMES = ["on top", "overhang", "below top (in footprint)", "on floor"]
PALETTE = ["#2b7bba", "#ff7f0e", "#d62728", "#7f7f7f"]


def _flips(xs):
    return sum(1 for a, b in zip(xs, xs[1:]) if a != b)


@case(
    id="c3_drape",
    family="C",
    layer="L2",
    priority="P0",
    requirement="Cloth dropped over a table edge or an object settles stably; Draped (18 tasks) and Overlaid "
    "(21 tasks) hold without flicker.",
    defaults={
        "cloth": "carpet",
        "config": "default",
        "support": "table",
        "x_offset": 0.0,
        "drop_height": 0.001,
        "duration": 15.0,
        "settle_s": 5.0,
        "pred_every_s": 0.2,
        "pred_every_early_s": 1.0,
        "contact_tol": 0.005,
        "slab_m": 0.02,
        "draped_band": 0.005,
        "overlaid_band": 0.1,
        "frame_dt": 0.05,
        "box_size": 0.3,
        "rgb_every": 4,
        "rgb_elev": 25,
        "rgb_az": -70,
        "kit_cloth_sync": True,
    },
    accepts=CL.OVERRIDE_PARAMS,
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import Draped, Overlaid

    CL.require_newton()
    prm = ctx.params
    env = ctx.env = S.make_env()
    CL.apply_cloth_overrides(prm, ctx.info)
    if prm["support"] == "table":
        sup = RG.add_support(env, "table")
        sup_obj = sup.pop("_obj")
    elif prm["support"] == "box":
        b = prm["box_size"]
        sup_obj = S.add_box(env, "support_box", (b, b, b), (0.0, 0.0, b / 2), fixed_base=True)
        sup = {"type": "box", "size_m": b, "top_z_m": b, "center_xy": [0.0, 0.0]}
    else:
        raise ValueError(f"support must be table or box, got {prm['support']!r}")
    cloth = CL.add_cloth(env, "cloth", prm["cloth"], config=prm["config"])
    lo, hi = [t.float().cpu() for t in sup_obj.aabb]
    top = hi[2].item()
    sup["top_z_m"] = top
    xy = ((lo[0] + hi[0]).item() / 2 + prm["x_offset"], (lo[1] + hi[1]).item() / 2)
    og.sim.play()  # cloth poses only take effect while playing (PR #2400 moves the particles)
    CL.place_cloth_on(cloth, top, xy, gap=prm["drop_height"])
    sup["bounds"] = S.box_bounds(sup_obj)
    ctx.info["support"] = sup
    nc = CL.newton_cloth_info(cloth)
    ctx.info["cloth"] = {"object": "/".join(CL.CLOTHS[prm["cloth"]]), **nc}
    ctx.check("cloth_in_newton_model", nc.get("in_newton_model", False), nc)
    CL.check_pr_api(ctx)
    blo, bhi = sup["bounds"]["lo"], sup["bounds"]["hi"]

    p0 = CL.particles(cloth)
    n = p0.shape[0]
    e = CL.edges(cloth)
    L0 = CL.edge_lengths(p0, e)
    lo0, hi0 = p0.min(dim=0).values, p0.max(dim=0).values
    ctx.info["cloth"].update(
        {"n_vertices": n, "initial_extent_m": (hi0 - lo0).tolist(), "initial_centroid": p0.mean(dim=0).tolist()}
    )
    ctx.check(
        "cloth_starts_above_support",
        abs(lo0[2].item() - top - prm["drop_height"]) < 0.003,
        {"lowest_particle_minus_top_m": lo0[2].item() - top},
    )
    ctx.begin_scoring()  # setup checks end here; everything after is scored
    in_fp = lambda q: ((q[:, 0] > blo[0]) & (q[:, 0] < bhi[0]) & (q[:, 1] > blo[1]) & (q[:, 1] < bhi[1]))  # noqa: E731
    ctx.info["initial_cloth_over_support_fraction"] = float(in_fp(p0).float().mean())

    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    frame_every = max(1, int(round(prm["frame_dt"] / dt)))
    pred_every = max(1, int(round(prm["pred_every_s"] / dt)))
    pred_every_early = max(1, int(round(prm["pred_every_early_s"] / dt)))
    r = CL.cloth_radius(nc)
    if prm["support"] == "table":  # the top slab only: hanging beside the legs/apron is not touching
        slo, shi = th.tensor([blo[0], blo[1], top - prm["slab_m"]]), th.tensor([bhi[0], bhi[1], top])
    else:
        slo, shi = th.tensor(blo), th.tensor(bhi)

    def truth(q):
        d = th.clamp(th.maximum(slo - q, q - shi), min=0.0).norm(dim=1)
        tm = d <= r + prm["contact_tol"]
        touching = int(tm.sum()) >= 3
        cz = float(q[:, 2].mean())
        mcz = float(q[tm, 2].mean()) if touching else None
        upper = q[q[:, 2] > top - prm["slab_m"]]
        cov = CL.grid_coverage(upper[:, :2], blo[:2], bhi[:2], 0.02)
        dr = touching and cz < mcz
        dr_amb = touching and abs(cz - mcz) < prm["draped_band"]
        ov = touching and cov > 0.5
        ov_amb = touching and abs(cov - 0.5) < prm["overlaid_band"]
        return {
            "touching": touching,
            "n_touch": int(tm.sum()),
            "centroid_minus_contact_z": (cz - mcz) if touching else None,
            "coverage": cov,
            "draped": dr,
            "draped_ambiguous": dr_amb,
            "overlaid": ov,
            "overlaid_ambiguous": ov_amb,
        }

    rec = REC.FrameRecorder(frame_every)
    rgb = CL.ClothRGB(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        cloths=[cloth],
        sync=prm["kit_cloth_sync"],
    )
    half = 0.55 * max((hi0 - lo0)[:2].tolist()) + abs(prm["x_offset"])
    ctx.info["camera"] = CL.aim_box(
        rgb,
        [xy[0] - half, xy[1] - half, max(0.0, top - 0.6)],
        [xy[0] + half, xy[1] + half, top + 0.05],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
        fill=0.85,
    )
    rgb.maybe(0, force=True)

    series = {
        "t": [],
        "draped": [],
        "overlaid": [],
        "touching_kp": [],
        "stretch_max": [],
        "stretch_regular_max": [],
        "truth": [],
        "speed_p99_at_sample": [],
    }
    q_prev_s, t_prev_s = p0, 0.0
    nonfin, step_ms, pred_ms = 0, [], []
    p_settle, p_prev_q, t_prev_q = None, None, None
    sp_end = None
    i_settle = int(round(prm["settle_s"] / dt))
    sup_links = set(sup_obj.link_prim_paths)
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
        if s + 1 == i_settle:
            p_settle = p.clone()
        late = t >= prm["settle_s"] - 1e-6
        if (s + 1) % (pred_every if late else pred_every_early) == 0 or s == n_steps - 1:
            t1 = time.perf_counter()
            series["t"].append(t)
            series["draped"].append(bool(cloth.states[Draped].get_value(sup_obj)))
            series["overlaid"].append(bool(cloth.states[Overlaid].get_value(sup_obj)))
            series["touching_kp"].append(sum(1 for path, _ in cloth.root_link.get_contacts() if path in sup_links))
            pred_ms.append(1000 * (time.perf_counter() - t1))
            ss = CL.stretch_stats(p, e, L0)
            series["stretch_max"].append(ss["max"])
            series["stretch_regular_max"].append(ss["max_regular_edges"])
            series["truth"].append(truth(p))
            series["speed_p99_at_sample"].append(float(th.quantile((p - q_prev_s).norm(dim=1) / (t - t_prev_s), 0.99)))
            q_prev_s, t_prev_s = p.clone(), t
        if s == n_steps - 1 - max(1, int(round(0.25 / dt))):
            p_prev_q, t_prev_q = p.clone(), t
        rec.maybe(s, t, p)
        rgb.maybe(s)
    ctx.info["rgb_video"] = rgb.close()
    if p_prev_q is not None:
        sp_end = 1000 * float(th.quantile((p - p_prev_q).norm(dim=1) / (t - t_prev_q), 0.99))

    ctx.invariants = {"nonfinite_max": nonfin, "steps_done": s + 1, "steps_planned": n_steps}
    after = [i for i, tt in enumerate(series["t"]) if tt >= prm["settle_s"] - 1e-6]
    dr = [series["draped"][i] for i in after]
    ov = [series["overlaid"][i] for i in after]
    cen = p.mean(dim=0)
    d = (p - p_settle).norm(dim=1) if p_settle is not None else None
    st_after = [series["stretch_max"][i] for i in after]
    st_reg_after = [series["stretch_regular_max"][i] for i in after]
    tr = series["truth"]

    def mismatch(key):
        return sum(1 for i in after if not tr[i][key + "_ambiguous"] and series[key][i] != tr[i][key])

    ctx.metrics = {
        "overhang_fraction_end": float((~in_fp(p) & (p[:, 2] < top - 0.01)).float().mean()),
        "on_top_fraction_end": float((in_fp(p) & (p[:, 2] >= top - 0.01)).float().mean()),
        "touches_support_end": series["touching_kp"][-1] > 0,
        "touching_keypoints_end": series["touching_kp"][-1],
        "shape_rms_drift_mm": 1000 * float(d.pow(2).mean().sqrt()) if d is not None else None,
        "shape_max_drift_mm": 1000 * float(d.max()) if d is not None else None,
        "speed_p99_end_mm_s": sp_end,
        "stretch_max": max(st_after) if st_after else None,
        "stretch_regular_max": max(st_reg_after) if st_reg_after else None,
        "draped_mismatch": mismatch("draped"),
        "overlaid_mismatch": mismatch("overlaid"),
        "draped_truth_end": tr[-1]["draped"],
        "overlaid_truth_end": tr[-1]["overlaid"],
        "coverage_end": tr[-1]["coverage"],
        "centroid_minus_contact_z_end_m": tr[-1]["centroid_minus_contact_z"],
        "truth_ambiguous_samples": sum(1 for i in after if tr[i]["draped_ambiguous"] or tr[i]["overlaid_ambiguous"]),
        "n_samples_after_settle": len(after),
        "centroid_end": cen.tolist(),
        "centroid_below_top_m": top - cen[2].item(),
        "fell_off": bool(cen[2] < top - 0.3),
        "lowest_particle_z_end_m": p[:, 2].min().item(),
    }
    ctx.predicates = {
        "draped_end": series["draped"][-1],
        "overlaid_end": series["overlaid"][-1],
        "draped_true_fraction_after_settle": sum(dr) / len(dr) if dr else None,
        "overlaid_true_fraction_after_settle": sum(ov) / len(ov) if ov else None,
        "draped_flips_after_settle": _flips(dr),
        "overlaid_flips_after_settle": _flips(ov),
        "draped_first_true_t_s": next((tt for tt, v in zip(series["t"], series["draped"]) if v), None),
        "overlaid_first_true_t_s": next((tt for tt, v in zip(series["t"], series["overlaid"]) if v), None),
    }
    ctx.info["series"] = series
    st = sorted(step_ms)
    ctx.perf = {
        "ms_per_step_mean": sum(st) / len(st),
        "ms_per_step_p95": st[int(0.95 * (len(st) - 1))],
        "predicate_ms_mean": sum(pred_ms) / max(1, len(pred_ms)),
        "n_particles": n,
    }
    ctx.state_arrays = {"cloth_particles": p.numpy()}
    col = th.zeros(n, dtype=th.long)
    col[~in_fp(p)] = 1
    col[in_fp(p) & (p[:, 2] < top - 0.01)] = 2
    col[p[:, 2] < 0.05] = 3
    from omnigibson.macros import gm

    title = f"C3 {prm['cloth']} on {prm['support']} x_offset={prm['x_offset']}  {gm.PHYSICS_BACKEND}"
    CL.render_video(
        rec,
        col,
        ctx.out,
        title,
        [{**sup["bounds"], "color": "#8c564b"}],
        NAMES,
        PALETTE,
        video=ctx.info.get("video", True),
    )
