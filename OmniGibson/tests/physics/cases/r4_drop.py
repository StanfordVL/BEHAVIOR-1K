# Generated from physics_suite/cases/r4_drop.py by tools/sync_to_repo.py; edit the source.
# source sha256: 88aad9f8d4f8fa47
"""R4: objects dropped from 0.5 m onto a table (TEST_PLAN.md section 6, R4).

Requirement: objects are dropped, tossed and released onto furniture all the time (every place action ends with a
short fall). An impact must not push the object into the table (it would then be pushed out with a kick, or stay
stuck inside, breaking OnTop), and must not create energy (objects that bounce higher than they fell, or fly off).

Scene: empty scene, one fixed breakfast_table (skczfi) per object, 2 m apart, so the objects cannot hit each other.
Objects (real BEHAVIOR-1K assets, default orientation): box = box_of_cereal/ihedod (standing, 6 x 10.5 x 19 cm),
plate = plate/iawoof (thin, 20 cm), bowl = bowl/ajzltc, bottle = bottle_of_water/migvlt (standing, 23 cm). Each is
released at rest with its collision-hull bottom @drop_m above the table top, over the top's centre. Run @duration.
At 3.1 m/s an object moves 26 mm per 120 Hz step, so the depth reached in the first contact step (and whether a
soft-contact engine launches the object) depends on the release height modulo the step: the plan runs a FIXED grid
of release heights spanning one step of travel (0.5, 0.5065, 0.513, 0.5195 m, v dt / 4 apart), each gated. No
randomness (review2 B-1: a random jitter made the verdict depend on the draw).
og.sim.step() is one physics step here (action / rendering frequency = physics frequency, 120 Hz).

Metrics per object:
- penetration (gap = lowest collision-hull vertex z - table top z, over the hull vertices whose xy lies inside the
  table top's footprint, so an object hanging over the edge is not read as sunk in; None for an object that left the
  table, which G2 judges): peak = max(-gap) over the run; rest = p95 of -gap over the settled window (the last
  @rest_window_s of the run, after the object has stopped: G3 requires it); dynamic peak = peak - rest (removes the
  static contact / rest-offset bias of each engine); sustained = the depth below rest held through @pen_window_s
  (3 consecutive 120 Hz steps). TEST_PLAN: <= 1 mm or <= 10% of the thinnest part. Gated: sustained <= 1 mm and
  rest (p95 over the settled window) <= 1 mm (deviations: the single impact step is not gated, because without CCD any
  discrete-time solver
  overlaps by up to v dt = 26 mm in that step: the PhysX reference shows 1-20 mm for one step and 0.004 mm the next;
  the thinnest wall of a mesh is not measured). The dynamic peak is info.
- energy: E_k = m g (zmid_k - z_rest) + 1/2 m |v_k|^2 + 1/2 w^T I w with v_k = (c_k - c_{k-1}) / dt and zmid_k =
  (z_k + z_{k-1}) / 2 (c = world COM). With symplectic Euler (MuJoCo implicitfast, PhysX) this pair is exactly
  conserved in free fall (recorded: free_fall_energy_error), so it can be compared with the analytic E0 = m g
  (z0 - z_rest). Gated (H2): max E_t / E0 from the lowest point of the first impact on (no energy gain), with E_t the
  potential + translational part only: a lower bound of the total, so an error in the inertia frame (PhysX reports
  the principal-axis inertia, the angular velocity is in the link frame) cannot cause a false failure. The total
  including 1/2 w^T I w is info.
- fell off the table, still moving at the end (net displacement over the last 0.5 s / 0.5 s): physics outcomes ->
  rules (not validity).
Validity (construction only): released at the intended height.
Negative controls:
- @support = no_collision: each object falls on a visual-only slab (0.5 x 0.5 x 0.04 m, top at 0.75 m, no collision)
  instead of a table, i.e. it falls through the support: the fell-off rule must FAIL (total tunnelling).
- @support_rest_offset_m = -0.004: the table keeps its collision but its rest offset (PhysX restOffset; Newton reads
  it as the shape margin) is -4 mm, so the engine lets objects rest 4 mm inside the top: the rest-depth rule G5 must
  FAIL (a moderate sustained penetration, review2 M-12). Newton: effective (rest depth 4.16 mm, G5 FAIL, smoke 1202
  22:55). PhysX: RigidPrim.set_rest_offset has no visible effect (rest depth 0.0044 mm as without it), so the plan
  runs this control on Newton only. (@support = thin_slab, a fixed 2 mm slab, was the first control; Newton does not
  tunnel through it at 3.1 m/s,
so it is kept only as an option.)
"""

import time

import torch as th

from cases import _rigid_extra as X
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import NotMeasured, case

OBJECTS = {
    "box": ("box_of_cereal", "ihedod"),
    "plate": ("plate", "iawoof"),
    "bowl": ("bowl", "ajzltc"),
    "bottle": ("bottle_of_water", "migvlt"),
}
G = 9.81
GHOST = ((0.5, 0.5, 0.04), 0.73)  # size, centre z of the negative control's collision-free slab (top at 0.75 m)


def _add_support(env, i, prm):
    x = i * prm["table_spacing"]
    if prm["support"] == "thin_slab":
        return S.add_box(env, f"slab{i}", (0.5, 0.5, 0.002), (x, 0.0, 0.499), fixed_base=True)
    if prm["support"] == "no_collision":  # negative control: a slab with no collision (visual only)
        return S.add_box(env, f"ghost{i}", GHOST[0], (x, 0.0, GHOST[1]), fixed_base=True, visual_only=True)
    cat_t, model_t = RG.TABLE
    tb = S.add_object(env, f"table{i}", cat_t, model_t, position=(x, 0.0, 1.0), fixed_base=True)
    lo, hi = [t.float().cpu() for t in tb.aabb]
    pos = tb.get_position_orientation()[0].float().cpu()
    tb.set_position_orientation(position=pos - th.tensor([0.0, 0.0, lo[2].item()]))
    if prm["support_rest_offset_m"] is not None:  # negative control: the engine lets objects rest inside the top
        _set_rest_offset(tb, float(prm["support_rest_offset_m"]))
    return tb


def _set_rest_offset(obj, off):
    """Rest offset of every collision shape of @obj (sim stopped). PhysX: OmniGibson's RigidPrim.set_rest_offset
    (PhysxCollisionAPI). Newton: OmniGibson has no setter (get_collision_api is None, set_rest_offset is a no-op), so
    the attribute physxCollision:restOffset is authored on the collision prims; newton.usd.SchemaResolverPhysx reads it
    as the shape margin when the model is built at play()."""
    import omnigibson as og
    from omnigibson.macros import gm
    from pxr import Sdf, Usd, UsdPhysics

    if gm.PHYSICS_BACKEND != "newton":
        for link in obj.links.values():
            link.set_rest_offset(off)
        return
    with og.sim.editing_usd():
        for prim in Usd.PrimRange(og.sim.stage.GetPrimAtPath(obj.prim_path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(off)


@case(
    id="r4_drop",
    family="R",
    layer="L1",
    priority="P1",
    requirement="An object dropped 0.5 m onto a table does not sink into it (<= 1 mm), gains no energy, does not "
    "fly off and comes to rest.",
    defaults={
        "objects": ["box", "plate", "bowl", "bottle"],
        "drop_m": 0.5,
        "duration": 5.0,
        "pen_window_s": 0.025,
        "rest_window_s": 1.0,
        "table_spacing": 2.0,
        "support": "table",
        "support_rest_offset_m": None,
        "impact_tol_m": 0.002,
        "step_hz": 120,
        "rgb_every": 4,
        "rgb_elev": 12,
        "rgb_az": -90,
        "rgb_fill": 0.6,
    },
)
def run(ctx):
    import omnigibson as og

    prm = ctx.params
    names = list(prm["objects"]) if isinstance(prm["objects"], (list, tuple)) else [str(prm["objects"])]
    env = ctx.env = X.make_env_fine(prm["step_hz"])  # sample every physics step: impacts last a few steps
    sups, objs, tops, drops = [], [], [], []
    for i, n in enumerate(names):
        sp = _add_support(env, i, prm)
        if prm["support"] == "no_collision":  # no collision mesh -> no collision AABB: use the known box geometry
            (sx, sy, sz), zc = GHOST
            x = i * prm["table_spacing"]
            lo, hi = th.tensor([x - sx / 2, -sy / 2, zc - sz / 2]), th.tensor([x + sx / 2, sy / 2, zc + sz / 2])
        else:
            lo, hi = [t.float().cpu() for t in sp.aabb]
        sups.append(sp)
        tops.append(
            {
                "top_z": hi[2].item(),
                "lo": lo.tolist(),
                "hi": hi.tolist(),
                "cxy": [(lo[0] + hi[0]).item() / 2, (lo[1] + hi[1]).item() / 2],
            }
        )
        cat, model = OBJECTS[n]
        o = S.add_object(env, n, cat, model, position=(i * prm["table_spacing"], 3.0, 1.5))
        drop = float(prm["drop_m"])
        S.place_on(o, tops[-1]["top_z"], tops[-1]["cxy"], gap=drop)
        objs.append(o)
        drops.append(drop)
    ctx.info["objects"] = {n: "/".join(OBJECTS[n]) for n in names}
    ctx.info["supports"] = tops
    ctx.info["drop_m"] = dict(zip(names, drops))

    og.sim.play()
    for o in objs:
        o.set_linear_velocity(th.zeros(3))
        o.set_angular_velocity(th.zeros(3))
    props = [X.mass_props(o.root_link) for o in objs]
    ctx.info["mass_kg"] = {n: p[0] for n, p in zip(names, props)}
    ctx.info["inertia_available"] = {n: p[2] is not None for n, p in zip(names, props)}
    ctx.info["n_links"] = {n: len(o.links) for n, o in zip(names, objs)}
    lows0 = [o.aabb[0][2].item() for o in objs]
    ctx.check(
        "released_at_height",
        all(abs(l - t["top_z"] - d) < 0.005 for l, t, d in zip(lows0, tops, drops)),
        {n: round(l - t["top_z"], 4) for n, l, t in zip(names, lows0, tops)},
    )

    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    if rgb.enabled:  # frame the first object's fall: the support top plus the release height
        ctx.info["camera"] = RG.aim_at_objects(
            rgb, [sups[0], objs[0]], prm["rgb_elev"], prm["rgb_az"], prm["rgb_fill"], aim_frac=0.75
        )

    # collision-hull points in the link frame, once (transformed every step; R6 uses the same hull)
    hull_loc = [o.root_link.collision_boundary_points_local for o in objs]
    ctx.check(
        "hull_points_available",
        all(h is not None and len(h) > 0 for h in hull_loc),
        {n: (0 if h is None else len(h)) for n, h in zip(names, hull_loc)},
    )
    ctx.begin_scoring()

    k = len(objs)
    coms = [[X.com_world(o.root_link, p[1])] for o, p in zip(objs, props)]  # c_0 = release
    erot = [[0.0] for _ in range(k)]
    gaps = [[] for _ in range(k)]
    over = [[] for _ in range(k)]
    t_impact = [None] * k
    nonfinite, step_ms = 0, []
    for s in range(n_steps):
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        rgb.maybe(s)
        for i, (o, p) in enumerate(zip(objs, props)):
            c = X.com_world(o.root_link, p[1])
            nonfinite = max(nonfinite, int((~th.isfinite(c)).sum()))
            coms[i].append(c)
            tp = tops[i]
            pw = o.root_link.transform_local_points_to_world(hull_loc[i]).float().cpu()
            cx, cy = ((pw[:, :2].min(dim=0).values + pw[:, :2].max(dim=0).values) / 2).tolist()
            over[i].append(tp["lo"][0] < cx < tp["hi"][0] and tp["lo"][1] < cy < tp["hi"][1])
            # depth only from hull vertices above the top's footprint (an object tipping over the edge is not "in")
            ins = (
                (pw[:, 0] > tp["lo"][0])
                & (pw[:, 0] < tp["hi"][0])
                & (pw[:, 1] > tp["lo"][1])
                & (pw[:, 1] < tp["hi"][1])
            )
            gap = (pw[ins, 2].min().item() - tp["top_z"]) if bool(ins.any()) else float("nan")
            gaps[i].append(gap)
            if t_impact[i] is None and gap < prm["impact_tol_m"]:
                t_impact[i] = s + 1  # index into coms (coms[0] is the release)
            m, _, inertia = p
            e = 0.0
            if inertia is not None:
                w = o.root_link.get_angular_velocity().float().cpu()
                R = X.quat_to_mat(o.root_link.get_position_orientation()[1].float().cpu())
                wb = R.T @ w
                e = 0.5 * float(wb @ (inertia @ wb))
            erot[i].append(e)
    ctx.info["rgb_video"] = rgb.close()

    per = {}
    n_last = max(2, int(round(prm["rest_window_s"] / dt)))  # settled window: the last @rest_window_s
    n_win = max(1, int(round(prm["pen_window_s"] / dt)))
    for i, (n, o, p) in enumerate(zip(names, objs, props)):
        m = p[0]
        C = th.stack(coms[i])  # (n_steps + 1, 3)
        g_ = th.tensor(gaps[i])
        ov = th.tensor(over[i])
        fell = (not bool(ov[-n_last:].all())) or (C[-1, 2].item() < tops[i]["top_z"] - 0.05)
        # energy / bounce reference height: the resting COM; for an object that left the support, the COM height at
        # which its hull would touch the top in the release pose (else E0 would include the fall to the floor)
        z_ref = C[-n_last:, 2].mean().item() if not fell else C[0, 2].item() - (lows0[i] - tops[i]["top_z"])
        z_rest = z_ref
        e0 = m * G * (C[0, 2].item() - z_rest)
        E = _energy(C, [0.0] * len(erot[i]), m, z_rest, dt)  # potential + translational (gated, lower bound)
        E_tot = _energy(C, erot[i], m, z_rest, dt)  # + rotational (info: inertia frame not verified on PhysX)
        ti = t_impact[i]
        ff = (E[: ti - 1] / e0 - 1).abs().max().item() if (ti and ti > 2 and e0 > 0) else None
        after, after_tot, bounce = None, None, None
        if ti is not None:
            w_end = min(len(C), ti + max(2, int(round(0.1 / dt))))
            j = ti + int(th.argmin(C[ti:w_end, 2]).item())  # lowest COM of the first impact
            # E[k-1] uses the velocity C[k-1] -> C[k]: E[j - 1] still carries the incoming (free-fall) velocity, so the
            # window "after the lowest point" starts at E[j] (velocity C[j] -> C[j+1])
            after = (E[j:] / e0).max().item() if (e0 > 0 and j < len(E)) else None
            after_tot = (E_tot[j:] / e0).max().item() if (e0 > 0 and j < len(E)) else None
            bounce = C[j:, 2].max().item() - z_rest
        has = ~th.isnan(g_)
        pen_peak = (-g_[has]).max().item() if bool(has.any()) and not fell else None
        w = -g_[-n_last:]
        w = w[~th.isnan(w)]
        # resting depth: p95 / median over the settled window (G3 requires the object to have stopped); an object
        # that left the support has none (review2 M-11: it is judged by G2, not as "penetration")
        pen_rest = th.quantile(w, 0.95).item() if (not fell and len(w)) else None
        rest_med = th.median(w).item() if (not fell and len(w)) else None
        # sustained penetration: depth below the resting depth (or below the top for an object that did not come to
        # rest on it) that lasts @pen_window_s (3 steps at 120 Hz): the deepest level held in every step of a window
        # while over the top. A discrete-time solver without CCD (OmniGibson ships gm.ENABLE_CCD = False) overlaps by
        # up to one step of travel in the impact step (v dt = 26 mm at 3.1 m/s, 120 Hz) whatever it does next; what
        # breaks tasks is an object that stays inside, so the gate is on the sustained depth (peak kept as info)
        sustained = None
        if rest_med is not None:
            depth = th.where(has, -g_ - rest_med, th.full_like(g_, -1e9))
            sustained = depth.unfold(0, n_win, 1).min(dim=1).values.max().item() if len(depth) >= n_win else None
            sustained = sustained if (sustained is not None and sustained > -1e8) else None
        end_speed = (C[-1] - C[-n_last]).norm().item() / ((n_last - 1) * dt)
        ext = (o.aabb[1] - o.aabb[0]).float().cpu()
        per[n] = {
            "model": "/".join(OBJECTS[n]),
            "mass_kg": m,
            "drop_m": drops[i],
            "penetration_peak_mm": 1000 * pen_peak if pen_peak is not None else None,
            "penetration_rest_mm": 1000 * pen_rest if pen_rest is not None else None,
            "penetration_rest_median_mm": 1000 * rest_med if rest_med is not None else None,
            "penetration_dynamic_mm": (
                1000 * (pen_peak - rest_med) if (pen_peak is not None and rest_med is not None) else None
            ),
            "penetration_sustained_mm": 1000 * sustained if sustained is not None else None,
            "t_first_impact_s": ti * dt if ti is not None else None,
            "e0_J": e0,
            "free_fall_energy_error": ff,
            "energy_ratio_after_impact_max": after,
            "energy_ratio_after_impact_with_rotation_max": after_tot,
            "bounce_height_mm": 1000 * bounce if bounce is not None else None,
            "fell_off": bool(fell),
            "end_speed_mm_s": 1000 * end_speed,
            "smallest_extent_at_rest_mm": 1000 * ext.min().item(),
        }
    ctx.info["per_object"] = per
    ctx.invariants = {"nonfinite_max": nonfinite}

    def worst(key, on_support_only=False):
        """(object, max over objects). on_support_only: max over the objects that came to rest on the support (the
        others are G2's); NotMeasured if there is none. Otherwise every object must have a value (else None: bug)."""
        vals = [(n, x[key]) for n, x in per.items() if x[key] is not None]
        if on_support_only:
            if not vals:
                return None, NotMeasured("no object came to rest on the support")
            return max(vals, key=lambda kv: kv[1])
        return max(vals, key=lambda kv: kv[1]) if len(vals) == len(per) else (None, None)

    ctx.metrics = {
        "max_penetration_sustained_mm": worst("penetration_sustained_mm", True)[1],
        "max_penetration_object": worst("penetration_sustained_mm", True)[0],
        "max_penetration_dynamic_mm": worst("penetration_dynamic_mm", True)[1],
        "max_penetration_peak_mm": worst("penetration_peak_mm", True)[1],
        "max_penetration_rest_mm": worst("penetration_rest_mm", True)[1],
        # objects that came to rest on the support: still sunk in at the end? p95 over the settled window (G5)
        "max_rest_depth_on_support_mm": worst("penetration_rest_mm", True)[1],
        "max_energy_ratio_after_impact": worst("energy_ratio_after_impact_max")[1],
        "max_energy_ratio_with_rotation": worst("energy_ratio_after_impact_with_rotation_max")[1],
        "max_energy_ratio_object": worst("energy_ratio_after_impact_max")[0],
        "max_free_fall_energy_error": worst("free_fall_energy_error")[1],
        "max_bounce_height_mm": worst("bounce_height_mm")[1],
        "n_fell_off": sum(1 for x in per.values() if x["fell_off"]),
        "max_end_speed_mm_s": worst("end_speed_mm_s")[1],
        "n_not_impacted": sum(1 for t in t_impact if t is None),
        "n_objects": len(names),
        "penetration_dynamic_mm": {n: per[n]["penetration_dynamic_mm"] for n in names},
        "penetration_sustained_mm": {n: per[n]["penetration_sustained_mm"] for n in names},
        "energy_ratio_after_impact": {n: per[n]["energy_ratio_after_impact_max"] for n in names},
    }
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    stride = max(1, int(round(0.02 / dt)))
    ctx.info["series"] = {
        "names": names,
        "t": [round((s + 1) * dt, 4) for s in range(0, n_steps, stride)],
        "gap_mm": [
            [None if gaps[i][s] != gaps[i][s] else round(1000 * gaps[i][s], 3) for i in range(k)]
            for s in range(0, n_steps, stride)
        ],
    }
    p, q = RG.poses(objs)
    ctx.state_arrays = {"pos": p.numpy(), "quat": q.numpy()}
    _plot(ctx, names, coms, gaps, erot, props, dt, n_last)


def _energy(C, erot, m, z_rest, dt):
    """Mechanical energy per step from the COM track C[0..n]: midpoint height + finite-difference velocity (exactly
    conserved by symplectic Euler in free fall) + rotational energy averaged over the step."""
    v = (C[1:] - C[:-1]) / dt
    zmid = 0.5 * (C[1:, 2] + C[:-1, 2])
    er = th.tensor(erot)
    return m * G * (zmid - z_rest) + 0.5 * m * (v * v).sum(dim=1) + 0.5 * (er[1:] + er[:-1])


def _plot(ctx, names, coms, gaps, erot, props, dt, n_last):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from omnigibson.macros import gm

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for i, n in enumerate(names):
            m = props[i][0]
            C = th.stack(coms[i])
            z_rest = C[-n_last:, 2].mean().item()
            e0 = max(m * G * (C[0, 2].item() - z_rest), 1e-9)
            E = _energy(C, erot[i], m, z_rest, dt) / e0
            t = [(s + 1) * dt for s in range(len(E))]
            axes[0].plot(t, E.tolist(), label=n)
            axes[1].plot(t, [1000 * g for g in gaps[i]], label=n)
        axes[0].axhline(1.0, color="k", ls="--", lw=0.8)
        axes[0].set_ylabel("mechanical energy / energy at release")
        axes[0].set_ylim(-0.05, 1.3)
        axes[1].axhline(0.0, color="k", lw=0.8)
        axes[1].axhline(-1.0, color="#d62728", ls=":", lw=0.8, label="-1 mm")
        axes[1].set_ylabel("lowest hull point - support top [mm]")
        axes[1].set_ylim(-10, 20)
        for ax in axes:
            ax.set_xlabel("t [s]")
            ax.legend(fontsize=8)
        fig.suptitle(f"R4 drop 0.5 m, support={ctx.params['support']}, {gm.PHYSICS_BACKEND}")
        fig.tight_layout()
        fig.savefig(ctx.out / "final.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        ctx.info["plot_error"] = repr(e)
