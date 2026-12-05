# Generated from physics_suite/cases/r2_stack.py by tools/sync_to_repo.py; edit the source.
# source sha256: eee97cbfe9595f29
"""R2: stacked objects stay stacked (TEST_PLAN.md section 6, R2).

Requirement: tidying / storage tasks start with or build stacks (boxes on boxes, bowls nested in bowls). A stack that
slides apart, topples or creeps at rest breaks OnTop / Inside chains and makes "pick the top item" fail.

@kind:
    boxes  a straight column of @n non-fixed boxes (12 x 12 x 6 cm, @box_mass kg each) on the support, each placed
           @gap above the one below.
    bowls  @n identical bowls (@bowl_model) nested in each other; each is placed @bowl_gap above its nested rest
           height (BOWL_NEST_DZ[model]: bottom-to-bottom offset of two nested copies, from a drop probe; the same
           value on both backends, so the scene does not adapt to the engine under test).
One contact material (friction @mu, restitution 0) is bound to every item and the table on every backend; on PhysX
sleeping is disabled unless @physx_sleep (TEST_PLAN 4.8). Settle for @settle_s (not scored), then score to @duration.

Validity (construction only, TEST_PLAN 4.6b): items placed in order, material bound, box masses as requested, and no
item pushed up or sideways by the first physics step (it was placed overlapping its neighbour).
Rules (physics outcomes): collapsed (any item moved > @collapse_h horizontally from where it was placed, or tilted >
@collapse_tilt_deg, at any time including settling), settled by t=@settle_s (net speed over 0.25 s), max drift of any
item w.r.t. its pose at t=@settle_s; informational: top-item drift and rotation, max rotation, max tilt, max
horizontal offset, net speed at the end (pose change over the last 0.25 s).

@offset_step (negative control, TEST_PLAN 4.9, boxes only): box i is shifted by i * @offset_step along x, a staircase
whose upper part has its centre of mass beyond the edge below it. It must topple: collapsed -> FAIL.
"""

import time

import torch as th

from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

BOX_SIZE = (0.12, 0.12, 0.06)
BOX_COLORS = [
    (0.85, 0.33, 0.10, 1.0),
    (0.12, 0.47, 0.71, 1.0),
    (0.17, 0.63, 0.17, 1.0),
    (0.84, 0.15, 0.16, 1.0),
    (0.58, 0.40, 0.74, 1.0),
    (0.55, 0.34, 0.29, 1.0),
    (0.89, 0.47, 0.76, 1.0),
    (0.74, 0.74, 0.13, 1.0),
]
# Bottom-to-bottom height of a bowl nested in an identical one (drop probe 2026-12-02: three copies dropped into each
# other on the floor, settled 4 s). One backend-independent construction (review2 m-9): the scene must not adapt to the
# engine under test. ajzltc / jfvjep: PhysX (reference) and Newton give the same depth (0.0169-0.0183 / 0.0405);
# szgdpc / adciys / hitnkv were probed on Newton only and are not used by any gating plan. Models that did NOT nest on
# Newton (upper copy on the rim): fwdfeg, kasebx, eawgwj.
BOWL_NEST_DZ = {"ajzltc": 0.017, "jfvjep": 0.040, "szgdpc": 0.028, "adciys": 0.025, "hitnkv": 0.020}


@case(
    id="r2_stack",
    family="R",
    layer="L0",
    priority="P0",
    requirement="Stacks (boxes on boxes, bowls nested in bowls) stay stacked at rest: no toppling, sliding or creep.",
    defaults={
        "kind": "boxes",
        "n": 5,
        "support": "table",
        "duration": 30.0,
        "settle_s": 1.0,
        "gap": 0.003,
        "box_mass": 0.3,
        "bowl_model": "ajzltc",
        "bowl_gap": 0.01,
        "collapse_h": 0.02,
        "collapse_tilt_deg": 10.0,
        "mu": 0.5,
        "physx_sleep": False,
        "offset_step": 0.0,
        "rate_window_s": 0.25,
        "rgb_every": 4,
        "rgb_elev": 30,
        "rgb_az": 20,
        "rgb_fill": 0.65,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.macros import gm

    prm = ctx.params
    kind, n = prm["kind"], int(prm["n"])
    env = ctx.env = S.make_env()
    sup = RG.add_support(env, prm["support"])
    table = sup.pop("_obj")
    ctx.info["support"] = sup
    top = sup["top_z_m"]
    xy = tuple(sup["center_xy"])
    objs = []
    if kind == "boxes":
        z = top + prm["gap"]
        for i in range(n):
            c = (xy[0] + i * float(prm["offset_step"]), xy[1], z + BOX_SIZE[2] / 2)
            o = S.add_box(env, f"box{i}", BOX_SIZE, c, fixed_base=False, rgba=BOX_COLORS[i % len(BOX_COLORS)])
            objs.append(o)
            z += BOX_SIZE[2] + prm["gap"]
        ctx.info["items"] = {"type": "box", "size_m": list(BOX_SIZE), "offset_step_m": prm["offset_step"]}
    elif kind == "bowls":
        model = prm["bowl_model"]
        nest = prm.get("bowl_nest_dz") or BOWL_NEST_DZ.get(model)
        if nest is None:
            raise ValueError(
                f"no nesting depth for bowl/{model} on {gm.PHYSICS_BACKEND}; measure it or pass bowl_nest_dz"
            )
        for i in range(n):
            o = S.add_object(env, f"bowl{i}", "bowl", model, position=(3.0 + 0.5 * i, 3.0, 0.5))
            if i == 0:
                S.place_on(o, top, xy, gap=prm["gap"])
            else:
                S.place_on(o, objs[-1].aabb[0][2].item() + nest, xy, gap=prm["bowl_gap"])
            objs.append(o)
        ctx.info["items"] = {"type": "bowl", "model": f"bowl/{model}", "nest_dz_m": nest}
    else:
        raise ValueError(f"kind must be boxes or bowls, got {kind!r}")
    p_init, _ = RG.poses(objs)
    b0 = RG.bottoms(objs).tolist()
    ctx.info["placed_bottoms_m"] = b0
    ctx.check("placed_in_order", all(b > a for a, b in zip(b0, b0[1:])), {"bottoms_m": b0})
    bodies = objs + ([table] if table is not None else [])
    if str(prm["mu"]) != "native":
        n_bound = RG.bind_material(bodies, prm["mu"])
        ctx.check("material_bound", n_bound > 0, {"meshes": n_bound, "mu": prm["mu"]})
    ctx.info["physx_sleep"] = RG.set_physx_sleep(objs, prm["physx_sleep"])

    og.sim.play()
    if not prm["physx_sleep"]:
        ctx.info["physx_sleep_after_play"] = RG.set_physx_sleep(objs, False)
    if kind == "boxes" and prm.get("box_mass"):
        for o in objs:
            try:
                o.root_link.mass = float(prm["box_mass"])
            except Exception as e:  # noqa: BLE001
                ctx.info["mass_set_error"] = repr(e)
        masses = [float(o.mass) for o in objs]
        ctx.check(
            "box_mass_set",
            all(abs(m - float(prm["box_mass"])) <= 0.01 * float(prm["box_mass"]) for m in masses),
            {"masses_kg": masses},
        )
    ctx.info["masses_kg"] = [float(o.mass) for o in objs]
    ctx.info["materials"] = RG.material_report(bodies)

    dt = og.sim.get_sim_step_dt()
    n_settle = int(round(prm["settle_s"] / dt))
    n_steps = int(round(prm["duration"] / dt))
    w = max(1, int(round(prm["rate_window_s"] / dt)))
    ctx.info["timing"] = {"dt_s": dt, "rate_window_steps": w, "rate_window_s": w * dt}
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    ctx.info["camera"] = RG.aim_at_objects(rgb, objs, prm["rgb_elev"], prm["rgb_az"], prm["rgb_fill"], aim_frac=0.5)

    k = len(objs)
    nonfinite, step_ms = 0, []
    max_h = th.zeros(k)  # horizontal offset from the placed position (whole run)
    max_tilt = th.zeros(k)
    max_drift = th.zeros(k)  # from the pose at t=settle_s
    max_rot = th.zeros(k)
    t_collapse = None
    p_ref = q_ref = None
    hist = []
    n_end = int(round(5.0 / dt))  # end-creep window: the last 5 s
    p_end_ref = None
    settle_speed = None
    series = {"t": [], "h_mm": [], "tilt_deg": []}
    for s in range(n_steps):
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        rgb.maybe(s)
        p, q = RG.poses(objs)
        if s == 0:
            ok, det = RG.first_step_overlap(p_init, p)
            ctx.check("no_initial_overlap", ok, det)
            ctx.begin_scoring()  # construction ends with the first-step overlap check
        hist = (hist + [p])[-(w + 1) :]
        if s + 1 == n_steps - n_end:
            p_end_ref = p.clone()  # t = duration - 5 s: start of the end-creep window
        nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum() + (~th.isfinite(q).all(dim=1)).sum()))
        h = (p[:, :2] - p_init[:, :2]).norm(dim=1)
        tilt = th.tensor([RG.tilt_from_quat_deg(q[i]) for i in range(k)])
        max_h = th.maximum(max_h, h)
        max_tilt = th.maximum(max_tilt, tilt)
        if t_collapse is None and (
            bool((h > prm["collapse_h"]).any()) or bool((tilt > prm["collapse_tilt_deg"]).any())
        ):
            t_collapse = (s + 1) * dt
        if s + 1 == n_settle:
            p_ref, q_ref = p.clone(), q.clone()
            settle_speed = (hist[-1] - hist[0]).norm(dim=1) / ((len(hist) - 1) * dt) if len(hist) > 1 else th.zeros(k)
            ctx.info["at_settle"] = {
                "net_speed_mm_s": (1000 * settle_speed).tolist(),
                "tilt_deg": tilt.tolist(),
                "bottoms_m": RG.bottoms(objs).tolist(),
            }
        elif s + 1 > n_settle:
            max_drift = th.maximum(max_drift, (p - p_ref).norm(dim=1))
            max_rot = th.maximum(max_rot, th.tensor([RG.quat_angle_deg(q_ref[i], q[i]) for i in range(k)]))
        if (s + 1) % max(1, int(round(0.25 / dt))) == 0:
            series["t"].append(round((s + 1) * dt, 4))
            series["h_mm"].append([round(1000 * x, 3) for x in h.tolist()])
            series["tilt_deg"].append([round(x, 3) for x in tilt.tolist()])

    ctx.info["rgb_video"] = rgb.close()
    ctx.info["asleep_end"] = RG.asleep_report(objs)
    p_end, q_end = RG.poses(objs)
    v_end = (hist[-1] - hist[0]).norm(dim=1) / ((len(hist) - 1) * dt) if len(hist) > 1 else th.zeros(k)
    v_creep = (hist[-1] - p_end_ref).norm(dim=1) / (n_end * dt) if p_end_ref is not None else None
    ctx.info["per_item"] = [
        {
            "max_horizontal_mm": 1000 * max_h[i].item(),
            "max_tilt_deg": max_tilt[i].item(),
            "drift_from_settle_mm": 1000 * max_drift[i].item(),
            "rotation_from_settle_deg": max_rot[i].item(),
            "end_net_speed_mm_s": 1000 * v_end[i].item(),
            "end_net_rate_mm_s": None if v_creep is None else 1000 * v_creep[i].item(),
            "end_bottom_m": objs[i].aabb[0][2].item(),
        }
        for i in range(k)
    ]
    ctx.info["series"] = series
    ctx.invariants = {"nonfinite_max": nonfinite}
    ctx.metrics = {
        "collapsed": t_collapse is not None,
        "collapse_time_s": t_collapse,
        "max_item_drift_mm": 1000 * max_drift.max().item(),
        "top_drift_mm": 1000 * max_drift[-1].item(),
        "top_rotation_deg": max_rot[-1].item(),
        "max_rotation_deg": max_rot.max().item(),
        "max_tilt_deg": max_tilt.max().item(),
        "max_horizontal_mm": 1000 * max_h.max().item(),
        "end_net_speed_max_mm_s": 1000 * v_end.max().item(),
        "end_net_rate_mm_s": None if v_creep is None else 1000 * v_creep.max().item(),
        "stack_height_end_m": objs[-1].aabb[1][2].item() - top,
    }
    if settle_speed is not None:
        ctx.metrics["settle_speed_max_mm_s"] = 1000 * settle_speed.max().item()
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.state_arrays = {"pos": p_end.numpy(), "quat": q_end.numpy()}
