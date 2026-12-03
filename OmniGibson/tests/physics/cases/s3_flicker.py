# Generated from physics_suite/cases/s3_flicker.py by tools/sync_to_repo.py; edit the source.
# source sha256: 16013d90f4cfcd3c
"""S3: do predicates flicker when nothing moves? (TEST_PLAN.md section 6, S3)

Static scenes, @duration (10 s) each. Predicates are evaluated EVERY step (@pred_every_s defaults to one step; review
round 2026-12-02: 0.1 s sampling missed 1-2 step flickers). A flip is a change of value between two consecutive
evaluations; flips are counted after @dense_s (1 s, the settling period). A reversal is a flip that is undone within
@reversal_window_s (A -> B -> A): the signature of flicker, as opposed to a single change that follows a real change
of the scene (e.g. water leaking below the threshold).
Settling outcome (physics, gated, not a validity check: fix round 2, 4.6b): every rigid object has come to rest at
t = @dense_s, measured as net displacement over the last @rest_window_s divided by the window (G3: < 5 mm/s), not the
engine-reported velocity; objects_on_table: every object is still on the table top at t = @dense_s (G4). Scoring
(ctx.begin_scoring) starts at t = @dense_s. Setup checks before it: the empty pot settled on the floor before the fill.
RGB video only with the run param `render` (_lib.rgb gates the recorder; the PhysX handle refresh after aiming the
camera is inside RGBRecorder.aim()).

Near-threshold and disturbance variants (review: far-from-threshold scenes cannot show flicker):
    fill=0.21 (pot_water)      just above Filled's 20% threshold; an independent truth (water in the pot's cavity
                               measured from the collision meshes, see s1_filled_calibration / _pred_common.MeshCavity)
                               is tracked alongside.
    layout=near (table)        the bowl's AABB gap to the plate is NextTo's threshold minus @nextto_margin_mm
                               (threshold = sum of both AABB extents / 18, next_to.py), and the bagel overhangs the
                               table's long edge with its AABB centre @edge_margin_mm inside the edge (OnTop boundary).
    nudge_speed>0 (table)      at @nudge_t the bowl gets a sideways velocity (perpendicular to the plate axis): a small
                               bump that should not change any predicate of the far layout.
Negative control (objects_on_table only): jitter_mm>0 teleports the bowl across NextTo's distance threshold and back.
At t = @dense_s the case finds the bowl position y_ref at which the bowl-plate AABB gap equals the threshold (from the
collision-mesh AABBs, framework side: obj.aabb, not the predicate's tensor pipeline); then every @jitter_every steps
the bowl is set to y_ref -+ @jitter_mm along the plate axis (absolute targets: no drift of the straddle), first outside
(gap = threshold + jitter), then inside, alternating; wake() after every move. With layout=near, nextto_margin_mm=0
NextTo(bowl,plate) must flip every move and the case must FAIL G1 (reversals) and G2 (flips). Apparatus
A:jitter_straddles_threshold: at every evaluation of every jitter phase the measured gap is on the intended side of the
threshold by >= @jitter_mm / 2, so a teleport that did not reach the simulator is a loud apparatus failure, not a
MISSED control.
@mover_sleep (PhysX only; no-op on Newton, whose backend never reports a body asleep, newton_backend.py:2787):
False sets the bowl's PhysX sleep threshold to 0 (_lib.rigid.set_physx_sleep, before and after play), so PhysX
never puts it to sleep. The gated control runs with False on both backends. Reason (review 2026-12-03): OmniGibson's
kinematic predicate cache treats an object that the backend reports asleep as unchanged
(object_states/kinematics_mixin.py:41-44, checked in object_state_base.get_value:323), so a predicate of a sleeping
object is never recomputed, whatever its pose does; on PhysX the teleported bowl's NextTo stayed at its old value for
7 s in s3_flicker_jitter_physx_1202_1052 (flips only from t = 8 s, none in two 3 s smokes, with and without wake()).
The same jitter with sleeping left on (OmniGibson default) is kept as a PhysX info config (the finding). Jitter
diagnostics, per evaluation after @dense_s (info only): the measured gap minus threshold, NextTo as get_value returns
it, the tensorized NextTo value the cache holds (NextTo._get_value, bypassing the per-state cache), and whether the
bowl is reported asleep; metrics nextto_vs_geometry_mismatch_steps (get_value vs geometry), nextto_cache_stale_steps
(get_value vs tensor value: the per-state cache is stale), nextto_tensor_vs_geometry_mismatch_steps (the tensor
pipeline itself lags), mover_asleep_steps.

@scene:
    pot_water         the F1 stockpot (dcleem, non-fixed) on the floor, @fill (0.3) of its interior filled with water
                      on the lattice. Tracks Filled and Contains (and the true fill n_cavity (2r)^3 / V_cavity so a
                      flip can be told apart from water really leaving, see s1_filled_calibration).
    objects_on_table  breakfast_table skczfi (fixed base) with a bowl (ajzltc), a plate (aewthq) and a bagel
                      (zlxkry; a real apple rolls off) on its top: bowl 1.5 cm from the plate, bagel 15 cm from it.
                      Tracks
                      OnTop(obj, table) for the three objects and NextTo for the three pairs.
    bowl_in_cabinet   the setup of test_inside (tests/test_object_states.py): bottom_cabinet immwzb on the floor,
                      bowl at (0, 0, 0.08), dishtowel (rigid, as in the test) dropped from (0, 0, 0.5). Tracks
                      Inside(bowl, cabinet) and Inside(dishtowel, cabinet).
"""

import time

import torch as th

from cases._pred_common import MeshCavity
from _lib import particles as P
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

SCENES = ("pot_water", "objects_on_table", "bowl_in_cabinet")


def _pos(o):
    return o.get_position_orientation()[0].float().cpu()


def _build_pot(env, prm, ctx):
    import omnigibson as og

    obj = S.add_object(env, "container", "stockpot", "dcleem", position=(0.0, 0.0, 0.3), abilities={"fillable": {}})
    og.sim.play()
    S.settle(obj, ctx, max_steps=120, name="container_settled_before_fill")
    c = S.Container(obj)
    water = env.scene.get_system("water")
    pts, achieved = P.fill_container_lattice(c, water, prm["fill"])
    water.generate_particles(positions=pts, velocities=th.zeros_like(pts))
    ctx.info.update({"container": c.geometry(), "n_particles": int(pts.shape[0]), "true_fill_fraction": achieved})
    pv = P.particle_volume(water)
    cav = MeshCavity(c, floor_tol=0.5 * P.particle_radius(water))
    ctx.info["cavity"] = cav.geometry()
    ctx.info["truth_definition"] = (
        "n_in_cavity (2r)^3 / cavity volume, cavity from the pot's collision meshes "
        "(_pred_common.MeshCavity; independent of Filled's fillable hull)"
    )

    def evaluate():
        from omnigibson.object_states import Contains, Filled

        in_cav, _ = cav.classify(P.positions(water))
        return {
            "Filled(pot,water)": bool(obj.states[Filled].get_value(water)),
            "Contains(pot,water)": bool(obj.states[Contains].get_value(water)),
            "truth_fill>=0.2": bool(int(in_cav.sum()) * pv / cav.volume >= 0.2),
        }

    target = (c.cx, c.cy, c.z_bot + 0.4 * (c.z_rim - c.z_bot))
    cam = (RGB.orbit_eye(target, distance=3.2 * c.R + 0.25, azimuth_deg=-60, elevation_deg=35), target)
    return [obj], evaluate, cam, None, None, None


def _build_table(env, prm, ctx):
    import omnigibson as og
    from omnigibson.object_states import NextTo, OnTop

    table = S.add_object(env, "table", "breakfast_table", "skczfi", position=(0.0, 0.0, 1.0), fixed_base=True)
    lo, hi = [t.float().cpu() for t in table.aabb]
    pos = table.get_position_orientation()[0].float().cpu()
    table.set_position_orientation(position=pos - th.tensor([0.0, 0.0, lo[2].item()]))
    lo, hi = [t.float().cpu() for t in table.aabb]
    top, cx, cy = hi[2].item(), (lo[0] + hi[0]).item() / 2, (lo[1] + hi[1]).item() / 2
    objs = {
        "bowl": S.add_object(env, "bowl", "bowl", "ajzltc", position=(cx, cy - 0.3, top + 0.3)),
        "plate": S.add_object(env, "plate", "plate", "aewthq", position=(cx, cy, top + 0.3)),
        # A real apple (agveuv) rolls off the table on Newton before it settles (smoke run: 7 cm/s at 1 s), so the
        # third object is a bagel (zlxkry, the one tests/conftest.py uses): food-sized, rests flat.
        "bagel": S.add_object(env, "bagel", "bagel", "zlxkry", position=(cx, cy + 0.3, top + 0.3)),
    }
    # Lay the objects out along the table's long axis (y: skczfi is 0.51 m x 1.21 m).
    ext = {k: (o.aabb[1] - o.aabb[0]).float().cpu() for k, o in objs.items()}
    half = {k: e[1].item() / 2 for k, e in ext.items()}
    nextto_thr = float((ext["bowl"].sum() + ext["plate"].sum()) / 18.0)  # next_to.py: sum of dims / 3 * (1/6)
    if prm["layout"] == "near":
        gap = nextto_thr - prm["nextto_margin_mm"] / 1000.0
    elif prm["layout"] == "far":
        gap = 0.015
    else:
        raise ValueError(f"layout must be far|near, got {prm['layout']!r}")
    S.place_on(objs["plate"], top, (cx, cy))
    S.place_on(objs["bowl"], top, (cx, cy - half["plate"] - gap - half["bowl"]))
    if prm["layout"] == "near":
        # bagel overhanging the long edge (+x): AABB centre @edge_margin_mm inside the edge of the table TOP (taken
        # from the collision-mesh vertices within 1 cm of the top surface; ~2 mm inside the AABB). With a 10 mm margin
        # the bagel (half width ~8 cm) tipped off on both Newton and PhysX; 30 mm leaves ~60% of it overhanging.
        xs_top = []
        for link in table.links.values():
            for m in link.collision_meshes.values():
                try:
                    pts = m.points_in_world_frame.float().cpu()
                except Exception:  # noqa: BLE001  primitive shapes have no points
                    continue
                sel = pts[:, 2] > top - 0.01
                if sel.any():
                    xs_top.append(pts[sel, 0].max().item())
        edge_x = min(max(xs_top), hi[0].item()) if xs_top else hi[0].item()
        ctx.info["table_top_edge_x_m"] = edge_x
        ctx.info["table_aabb_hi_x_m"] = hi[0].item()
        S.place_on(
            objs["bagel"], top, (edge_x - prm["edge_margin_mm"] / 1000.0, cy + half["plate"] + 0.15 + half["bagel"])
        )
    else:
        S.place_on(objs["bagel"], top, (cx, cy + half["plate"] + 0.15 + half["bagel"]))
    ctx.info["table"] = {"top_z_m": top, "center_xy": [cx, cy], "bounds": S.box_bounds(table)}
    ctx.info["object_half_widths_m"] = half
    ctx.info["nextto_threshold_bowl_plate_m"] = nextto_thr
    ctx.info["bowl_plate_gap_placed_m"] = gap
    if not prm["mover_sleep"]:  # PhysX: the bowl never sleeps (no-op on Newton); r1_rest pattern: before and after play
        ctx.info["physx_sleep"] = RG.set_physx_sleep([objs["bowl"]], False)
    og.sim.play()
    if not prm["mover_sleep"]:
        ctx.info["physx_sleep_after_play"] = RG.set_physx_sleep([objs["bowl"]], False)
    names = list(objs)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]

    def evaluate():
        v = {f"OnTop({k},table)": bool(o.states[OnTop].get_value(table)) for k, o in objs.items()}
        v.update({f"NextTo({a},{b})": bool(objs[a].states[NextTo].get_value(objs[b])) for a, b in pairs})
        return v

    def gap_now():
        b, pl = [t.float().cpu() for t in objs["bowl"].aabb], [t.float().cpu() for t in objs["plate"].aabb]
        g = (th.clamp(th.maximum(b[0], pl[0]) - th.minimum(b[1], pl[1]), min=0.0)).norm().item()
        dims = float((b[1] - b[0]).sum() + (pl[1] - pl[0]).sum()) / 18.0
        return g, dims

    def settled_check():
        tl, th_ = [t.float().cpu() for t in table.aabb]
        d = {}
        for k, o in objs.items():
            lo_, hi_ = [t.float().cpu() for t in o.aabb]
            c_ = (lo_ + hi_) / 2
            on = abs(lo_[2].item() - top) < 0.02 and bool((c_[:2] > tl[:2]).all() and (c_[:2] < th_[:2]).all())
            d[k] = {"bottom_minus_table_top_m": lo_[2].item() - top, "on_table_top": on}
        # physics outcome of the settling second (G4), not a validity check
        ctx.info["objects_on_table_top_at_settle"] = d
        ctx.metrics["n_objects_off_table_top_at_settle"] = sum(1 for x in d.values() if not x["on_table_top"])
        g, thr = gap_now()
        ctx.info["bowl_plate_gap_at_settle_m"] = g
        ctx.info["bowl_plate_gap_minus_threshold_mm_at_settle"] = 1000 * (g - thr)

    def probe():
        # jitter diagnostics (framework side, not judged): the measured gap, the tensorized NextTo value behind the
        # per-state cache, and the sleep flag the cache consults (kinematics_mixin.py:43)
        g, thr = gap_now()
        st = objs["bowl"].states[NextTo]
        st.maybe_refresh_caches()  # what get_value does first (tensorized_state.py); a no-op right after a step
        dy = float(objs["plate"].aabb_center[1] - objs["bowl"].aabb_center[1])
        return {
            "gap_m": g,
            "thr_m": thr,
            "nextto_tensor": bool(st._get_value(objs["plate"])),
            "asleep": bool(objs["bowl"].is_asleep),
            "toward_plate": 1.0 if dy > 0 else -1.0,
        }

    target = (cx, cy, top + 0.05)
    cam = (RGB.orbit_eye(target, distance=1.2, azimuth_deg=-20, elevation_deg=35), target)
    return list(objs.values()), evaluate, cam, settled_check, objs["bowl"], probe


def _build_cabinet(env, prm, ctx):
    import omnigibson as og
    from omnigibson.object_states import Inside

    def place_cab():
        # place_obj_on_floor_plane (tests/utils.py): AABB centred at the origin, bottom 1 cm above the floor
        lo, hi = [t.float().cpu() for t in cab.aabb]
        pos = cab.get_position_orientation()[0].float().cpu()
        centre = (lo + hi) / 2
        cab.set_position_orientation(position=pos - centre + th.tensor([0.0, 0.0, (hi - lo)[2].item() / 2 + 0.01]))

    cab = S.add_object(env, "bottom_cabinet", "bottom_cabinet", "immwzb", position=(0.0, 0.0, 1.0))
    if prm["place_after_play"]:
        # exactly as test_inside: objects added while stopped, the sim played (env fixture), then placed. Placing the
        # non-fixed articulated cabinet while stopped left it without an articulation view on PhysX (Inside's cache
        # reads its joint positions -> AttributeError in entity_prim.get_joint_positions).
        bowl = S.add_object(env, "bowl", "bowl", "ajzltc", position=(5.0, 5.0, 1.0))
        towel = S.add_object(env, "dishtowel", "dishtowel", "dtfspn", position=(6.0, 6.0, 1.0))
        og.sim.play()
        place_cab()
        bowl.set_position_orientation(position=th.tensor([0.0, 0.0, 0.08]))
        towel.set_position_orientation(position=th.tensor([0.0, 0.0, 0.5]))
    else:
        place_cab()
        bowl = S.add_object(env, "bowl", "bowl", "ajzltc", position=(0.0, 0.0, 0.08))
        towel = S.add_object(env, "dishtowel", "dishtowel", "dtfspn", position=(0.0, 0.0, 0.5))
        og.sim.play()
    ctx.info["cabinet_bounds"] = S.box_bounds(cab)

    def evaluate():
        return {
            "Inside(bowl,cabinet)": bool(bowl.states[Inside].get_value(cab)),
            "Inside(dishtowel,cabinet)": bool(towel.states[Inside].get_value(cab)),
        }

    lo, hi = [t.float().cpu() for t in cab.aabb]
    target = (0.0, 0.0, 0.5 * (hi[2].item()))
    cam = (RGB.orbit_eye(target, distance=1.8, azimuth_deg=-60, elevation_deg=25), target)
    return [cab, bowl, towel], evaluate, cam, None, bowl, None


def _jitter_summary(ctx, jd, jitter_mm, ambiguous_mm=0.1):
    """Jitter control: apparatus (the teleports reached the simulator) and lag diagnostics (info metrics)."""
    gm_ = jd["gap_minus_thr_mm"]
    # apparatus: every evaluation of every phase is on the intended side of the threshold by >= jitter / 2
    margin = [(g if s == "outside" else -g) for g, s in zip(gm_, jd["side"])]
    wrong = [i for i, m_ in enumerate(margin) if m_ < 0.5 * jitter_mm]
    ctx.apparatus(
        "jitter_straddles_threshold",
        bool(gm_) and not wrong,
        {
            "n_evaluations": len(gm_),
            "n_wrong_side": len(wrong),
            "min_margin_mm": min(margin) if margin else None,
            "required_margin_mm": 0.5 * jitter_mm,
            "first_wrong_t_s": jd["t"][wrong[0]] if wrong else None,
        },
    )
    geo = [None if abs(g) <= ambiguous_mm else g <= 0.0 for g in gm_]  # gap <= threshold: NextTo's distance condition
    ctx.metrics["nextto_vs_geometry_mismatch_steps"] = sum(
        1 for a, b in zip(jd["nextto"], geo) if b is not None and a != b
    )
    ctx.metrics["nextto_tensor_vs_geometry_mismatch_steps"] = sum(
        1 for a, b in zip(jd["nextto_tensor"], geo) if b is not None and a != b
    )
    ctx.metrics["nextto_cache_stale_steps"] = sum(1 for a, b in zip(jd["nextto"], jd["nextto_tensor"]) if a != b)
    ctx.metrics["mover_asleep_steps"] = sum(jd["asleep"])
    ctx.metrics["jitter_evaluations"] = len(gm_)
    ctx.info["jitter_diag"] = jd


BUILDERS = {"pot_water": _build_pot, "objects_on_table": _build_table, "bowl_in_cabinet": _build_cabinet}


@case(
    id="s3_flicker",
    family="S",
    layer="L3",
    priority="P0",
    requirement="With nothing moving, every task predicate keeps its value: a single flicker can end an episode as "
    "success or failure by accident.",
    defaults={
        "scene": "pot_water",
        "fill": 0.3,
        "duration": 10.0,
        "dense_s": 1.0,
        "pred_every_s": 0.0,
        "rest_window_s": 0.25,
        "reversal_window_s": 1.0,
        "layout": "far",
        "nextto_margin_mm": 2.0,
        "edge_margin_mm": 30.0,
        "nudge_speed": 0.0,
        "nudge_t": 2.0,
        "jitter_mm": 0.0,
        "jitter_every": 5,
        "mover_sleep": True,
        "expect_static": True,
        "place_after_play": False,
        "rgb_every": 2,
        "rgb_tint": True,
    },
)
def run(ctx):
    import omnigibson as og

    prm = ctx.params
    if prm["scene"] not in SCENES:
        raise ValueError(f"scene must be one of {SCENES}")
    env = ctx.env = S.make_env()
    if (prm["jitter_mm"] or not prm["mover_sleep"]) and prm["scene"] != "objects_on_table":
        raise ValueError("jitter_mm / mover_sleep=False are defined for scene=objects_on_table only")
    objs, evaluate, (eye, target), settled_check, mover, probe = BUILDERS[prm["scene"]](env, prm, ctx)

    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    n_dense = int(round(prm["dense_s"] / dt))
    every = max(1, int(round(prm["pred_every_s"] / dt)))
    n_rest = max(1, int(round(prm["rest_window_s"] / dt)))
    n_nudge = int(round(prm["nudge_t"] / dt))
    jit = prm["jitter_mm"] / 1000.0
    if (prm["nudge_speed"] or jit) and mover is None:
        raise ValueError("nudge/jitter need a scene with a movable bowl")
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm["rgb_tint"],
    )
    rgb.aim(eye, target)
    # PhysX: the handle refresh after aiming the camera is inside RGBRecorder.aim() (_lib.rgb)

    ctx.metrics = {}
    series = {"t": []}
    rest, step_ms, pos_hist = None, [], {}
    n_jit = int(prm["jitter_every"])
    y_ref = toward = None  # jitter reference: bowl y at which gap == threshold; +1/-1 = direction toward the plate
    jdiag = {"t": [], "gap_minus_thr_mm": [], "side": [], "nextto": [], "nextto_tensor": [], "asleep": []}
    for k in range(1, n_steps + 1):
        if k > n_dense and jit and (k - n_dense) % n_jit == 0:
            # negative control: teleport the bowl to y_ref -+ jit along the plate axis (absolute targets), phase 0
            # outside the threshold (gap = thr + jit), phase 1 inside (gap = thr - jit), alternating
            phase = (k - n_dense) // n_jit - 1
            p = _pos(mover)
            p[1] = y_ref + (-jit if phase % 2 == 0 else jit) * toward
            mover.set_position_orientation(position=p)
            # wake it: OmniGibson's kinematic-state cache skips objects reported asleep (kinematics_mixin.py:43);
            # on PhysX wake() alone did not make NextTo follow (s3_physx_jitter_ctrl_b), hence mover_sleep=False
            mover.wake()
        if k == n_nudge and prm["nudge_speed"]:
            mover.set_linear_velocity(th.tensor([float(prm["nudge_speed"]), 0.0, 0.0]))
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        if k <= n_dense or k % every == 0 or k == n_steps:
            v = evaluate()
            series["t"].append(k * dt)
            for name, val in v.items():
                series.setdefault(name, []).append(val)
            if jit and k >= n_dense + n_jit:  # after the first jitter move: diagnostics + apparatus record
                d = probe()
                jdiag["t"].append(round(k * dt, 4))
                jdiag["gap_minus_thr_mm"].append(round(1000 * (d["gap_m"] - d["thr_m"]), 4))
                jdiag["side"].append("outside" if ((k - n_dense) // n_jit - 1) % 2 == 0 else "inside")
                jdiag["nextto"].append(bool(v["NextTo(bowl,plate)"]))
                jdiag["nextto_tensor"].append(d["nextto_tensor"])
                jdiag["asleep"].append(d["asleep"])
        if k == n_dense - n_rest:
            pos_hist = {o.name: _pos(o) for o in objs}
        if k == n_dense:
            # net displacement over the last rest window (not the engine-reported velocity)
            rest = {o.name: float((_pos(o) - pos_hist[o.name]).norm()) / (n_rest * dt) for o in objs}
            if settled_check is not None:
                settled_check()
            if jit:
                d = probe()
                y_now = float(_pos(mover)[1])
                toward = d["toward_plate"]
                y_ref = y_now + toward * (d["gap_m"] - d["thr_m"])  # moving toward the plate by x shrinks the gap by x
                ctx.info["jitter_reference"] = {
                    "bowl_y_at_settle_m": y_now,
                    "y_ref_m": y_ref,
                    "gap_minus_thr_mm_at_settle": 1000 * (d["gap_m"] - d["thr_m"]),
                    "toward_plate_sign": toward,
                    "jitter_mm": prm["jitter_mm"],
                    "every_steps": n_jit,
                    "asleep_at_settle": d["asleep"],
                }
            ctx.begin_scoring()  # the settling second is over; flips are counted from here
        rgb.maybe(k)
    ctx.info["rgb_video"] = rgb.close()
    ctx.info["rest_at_dense_end"] = {"net_speed_m_s": rest, "t_s": n_dense * dt, "window_s": n_rest * dt}
    if jit:
        _jitter_summary(ctx, jdiag, prm["jitter_mm"])
        ctx.info["asleep_end"] = RG.asleep_report(objs)

    t = series["t"]
    i0 = next(i for i, tt in enumerate(t) if tt >= prm["dense_s"] - 1e-9)  # evaluation at t = dense_s
    flips, first_flip, values, reversals = {}, {}, {}, {}
    for name, xs in series.items():
        if name == "t":
            continue
        tail = xs[i0:]
        ch = [i for i in range(1, len(tail)) if tail[i] != tail[i - 1]]
        flips[name] = len(ch)
        first_flip[name] = t[i0 + ch[0]] if ch else None
        # a flip undone by the next flip within the reversal window (A -> B -> A)
        reversals[name] = sum(1 for a, b in zip(ch, ch[1:]) if t[i0 + b] - t[i0 + a] <= prm["reversal_window_s"] + 1e-9)
        values[name] = {
            "at_dense_end": tail[0],
            "end": tail[-1],
            "true_fraction_after": sum(tail) / len(tail),
            "flips_during_settling": sum(1 for i in range(1, i0 + 1) if xs[i] != xs[i - 1]),
        }
    pred_names = [k for k in flips if not k.startswith("truth")]
    ctx.predicates = {
        "flips": flips,
        "first_flip_t_s": first_flip,
        "values": values,
        "flips_total": sum(flips[k] for k in pred_names),
        "reversals": reversals,
        "reversals_total": sum(reversals[k] for k in pred_names),
        "n_evaluations_after_settling": len(t) - i0,
    }
    ctx.metrics.update(
        {
            "rest_speed_max_m_s": max(rest.values()),
            "rest_net_speed_m_s": rest,
            "end_position": {o.name: _pos(o).tolist() for o in objs},
        }
    )
    if prm["scene"] == "objects_on_table":
        ctx.metrics["bowl_plate_gap_minus_threshold_mm_at_settle"] = ctx.info.get(
            "bowl_plate_gap_minus_threshold_mm_at_settle"
        )
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.info["series"] = series
    ctx.state_arrays = {o.name: o.get_position_orientation()[0].float().cpu().numpy() for o in objs}
