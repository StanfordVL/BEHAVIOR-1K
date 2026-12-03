# Generated from physics_suite/cases/f6_transfer.py by tools/sync_to_repo.py; edit the source.
# source sha256: 10aca3f9121e7224
"""F6: pour water from one container into another along a scripted kinematic trajectory (TEST_PLAN.md section 6, F6).

Scene: empty scene.
    target  bowl/byzaxy (interior radius 14.4 cm, 13.6 cm deep, 4.5 L), on the floor, fixed base (@target_fixed):
            the round-bottomed bowl is light, and on PhysX the stream hitting its side tipped it over mid-pour (smoke
            run, tilt_s=1.5), which spills the water for a reason that has nothing to do with the transfer.
    source  stockpot/dcleem (interior radius 13.6 cm, 20 cm tall, 8.2 L), a kinematic body moved by a per-physics-
            substep kinematic drive (cases/_fluid_backend: Newton BodyFlags.KINEMATIC body via
            _lib.liquid_motion.KinematicDriver; PhysX: a heavy, weightless body driven by a per-substep velocity
            servo, PhysxDrivenContainer).
Deviation from TEST_PLAN ('a cup'): real cups/mugs (radius 4-5 cm) are narrower than one 5 cm MPM voxel and do not
hold water at all on Newton (F1: bowl/ajzltc loses 100%); the smaller pot stockpot/fuzmdd lost 96% through its base
and wall within 2 s in a smoke run (source=pot_small), so the 'cup' is the F1 stockpot and the 'bowl' a large bowl.

Pose: the source's outer +x lip sits @lip_inset inside the target's interior edge and @clearance above the target's
rim + the source height (so the source body clears the target at every angle: it rotates about its lip, away from the
target). Water: @transfer_volume x V_target worth of particles, on a lattice in the source (so a full transfer fills
the target to that fraction; Filled needs 20%).
Trajectory: rest @rest_s; tilt about the y axis through the lip from 0 to @tilt_deg with a smooth (1 - cos) profile
over @tilt_s; hold @hold_s; (still held) settle @settle_s.

Metrics at the end, per particle. 'In target' = inside the target's interior region (Container.inside_mask: OmniGibson's
interior test widened horizontally by r, following the target's pose; water under the bowl is not in it). Each exit
from the source is classified by where its path crossed out (cases/_fluid_backend.ExitZ: at or above the interior top =
poured over the lip, else leaked through base / wall).
    transferred  in target AND left the source over its lip (review F6-1: leaks that happen to land in the target do
                 not count; reported separately as leaked_into_target)
    spilled      neither in the target nor in the source, split by whether it was ever inside the target:
                 splashed_out_of_target (reached the target, left again: rim splash / overflow) vs never_reached_target
                 (missed it: lip dribble, overshoot; review M5)
    target true fill  particles inside the target's interior test (what Filled uses) x (2r)^3 / V_target
Negative control (@target_offset_m > 0): the target is moved that far along +y after the source is placed, so the
pour misses it: transferred ~0, G1 must FAIL (the lip-over-target check is skipped for it).
"""

import math
import time

import torch as th

from cases import _fluid_backend as FB
from _lib import liquid_motion as LM
from _lib import particles as P
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import scene as S
from _lib.case import case

SOURCES = {"pot_small": ("stockpot", "fuzmdd"), "stockpot": ("stockpot", "dcleem")}
TARGETS = {"bowl_large": ("bowl", "byzaxy"), "mixing_bowl": ("mixing_bowl", "xifive")}


@case(
    id="f6_transfer",
    family="F",
    layer="L2",
    priority="P1",
    requirement="Pouring from one container into another moves the water (filled / contains as goal conditions): "
    ">= 90% transferred.",
    defaults={
        "source": "stockpot",
        "target": "bowl_large",
        "transfer_volume": 0.35,
        "lip_inset": 0.03,
        "clearance": 0.01,
        "target_offset_m": 0.0,
        "target_fixed": True,
        "tilt_deg": 120.0,
        "tilt_s": 4.0,
        "rest_s": 0.5,
        "hold_s": 3.0,
        "settle_s": 2.0,
        "frame_every": 2,
        "rgb_every": 2,
        "rgb_elev": 25,
        "rgb_az": -90,
        "rgb_tint": True,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import Contains, Filled

    prm = ctx.params
    env = ctx.env = S.make_env()
    tgt = S.add_object(
        env,
        "target",
        *TARGETS[prm["target"]],
        position=(0.0, 0.0, 0.2),
        fixed_base=bool(prm["target_fixed"]),
        abilities={"fillable": {}},
    )
    S.place_on(tgt, 0.0, (0.0, 0.0), gap=0.002)
    src = FB.add_driven_container(env, "source", *SOURCES[prm["source"]], (-0.5, 0.0, 0.6), abilities={"fillable": {}})
    # source placement from AABBs while stopped
    tlo, thi = [t.float().cpu() for t in tgt.aabb]
    slo, shi = [t.float().cpu() for t in src.aabb]
    t_cx = ((tlo[0] + thi[0]) / 2).item()
    t_R = min((thi[0] - tlo[0]).item(), (thi[1] - tlo[1]).item()) / 2
    s_R = min((shi[0] - slo[0]).item(), (shi[1] - slo[1]).item()) / 2
    s_H = (shi[2] - slo[2]).item()
    lip_x = t_cx - t_R + prm["lip_inset"]
    lip_z = thi[2].item() + prm["clearance"] + s_H
    s_cx, s_cy = ((slo[0] + shi[0]) / 2).item(), ((slo[1] + shi[1]) / 2).item()
    pos = src.get_position_orientation()[0].float().cpu()
    src.set_position_orientation(
        position=pos + th.tensor([lip_x - (s_cx + s_R), ((tlo[1] + thi[1]) / 2).item() - s_cy, lip_z - shi[2].item()])
    )
    if prm["target_offset_m"]:  # negative control: the target is not under the lip
        tpos = tgt.get_position_orientation()[0].float().cpu()
        tgt.set_position_orientation(position=tpos + th.tensor([0.0, float(prm["target_offset_m"]), 0.0]))
    og.sim.play()
    drv = FB.make_driver(src)
    pos0, quat0 = [t.double().cpu() for t in src.get_position_orientation()]
    drv.install(lambda t: (pos0, quat0))
    S.settle(tgt, ctx, max_steps=90, name="target_settled")
    cs, ct = S.Container(src), S.Container(tgt)
    tpos0, tquat0 = [t.double().cpu() for t in tgt.get_position_orientation()]
    ctx.info["source"] = {"model": "/".join(SOURCES[prm["source"]]), **cs.geometry()}
    ctx.info["target"] = {"model": "/".join(TARGETS[prm["target"]]), **ct.geometry()}
    ctx.check("source_clears_target", cs.z_bot > ct.z_rim, {"source_bottom_m": cs.z_bot, "target_rim_m": ct.z_rim})
    lip_off = math.hypot(cs.cx + cs.R - ct.cx, cs.cy - ct.cy)
    if not prm["target_offset_m"]:
        ctx.check(
            "lip_over_target_interior",
            lip_off < ct.inner_R,
            {"lip_to_target_axis_m": lip_off, "target_inner_R_m": ct.inner_R},
        )
    ctx.info["lip_to_target_axis_m"] = lip_off

    water = env.scene.get_system("water")
    rp = P.particle_radius(water)
    vp = P.particle_volume(water)
    n_want = int(round(prm["transfer_volume"] * ct.volume / vp))
    src_fill = n_want * vp / cs.volume
    pts, achieved = P.fill_container_lattice(cs, water, src_fill)
    water.generate_particles(positions=pts, velocities=th.zeros_like(pts))
    n0 = int(pts.shape[0])
    dt = og.sim.get_sim_step_dt()
    strk = LM.SpillTracker(cs, rp)
    exits = FB.ExitZ(strk)
    strk.update(cs.to_ref(pts, pose=(pos0, quat0)), tag=0.0)  # spawn positions, before the first step
    exits.update(cs.to_ref(pts, pose=(pos0, quat0)), t=0.0)
    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm["rgb_tint"],
    )
    lip = (cs.cx + cs.R, cs.cy, cs.z_rim)
    aim = (0.5 * (cs.cx + ct.cx), ct.cy, cs.z_rim - 0.1)
    rgb.aim(
        RGB.orbit_eye(
            aim, distance=2.4 * (ct.R + cs.R) + 0.6, azimuth_deg=prm["rgb_az"], elevation_deg=prm["rgb_elev"]
        ),
        aim,
    )
    th_max = math.radians(prm["tilt_deg"])
    sub = int(round(dt / og.sim.get_physics_dt()))

    def pose(t):
        if t <= prm["rest_s"]:
            a = 0.0
        elif t <= prm["rest_s"] + prm["tilt_s"]:
            u = (t - prm["rest_s"]) / prm["tilt_s"]
            a = th_max * 0.5 * (1 - math.cos(math.pi * u))
        else:
            a = th_max
        return LM.rotation_about(lip, (0.0, 1.0, 0.0), a, pos0, quat0)

    drv.install(pose)
    n_applied0 = drv.n_applied  # substeps driven while holding (settle); the motion adds n_steps * sub
    total = prm["rest_s"] + prm["tilt_s"] + prm["hold_s"] + prm["settle_s"]
    n_steps = int(math.ceil(total / dt))
    nonfinite, count_drift, step_ms = 0, 0, []
    series = {"t": [], "in_source": [], "in_target": []}
    ever_in_target = th.zeros(n0, dtype=th.bool)
    ctx.begin_scoring()
    for s in range(n_steps):
        t0 = time.perf_counter()
        og.sim.step()
        step_ms.append(1000 * (time.perf_counter() - t0))
        p = P.positions(water)
        nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum()))
        count_drift = max(count_drift, abs(p.shape[0] - n0))
        sp, sq = drv.current_pose()
        t = (s + 1) * dt
        p_s = cs.to_ref(p, pose=(sp, sq))
        strk.update(p_s, tag=t)
        exits.update(p_s, t=t)
        in_t = ct.inside_mask(p, band=rp)  # target interior (follows its pose); water under the bowl is not in it
        ever_in_target |= in_t
        if s % 3 == 0 or s == n_steps - 1:
            series["t"].append(t)
            series["in_source"].append(int(strk.inside.sum()))
            series["in_target"].append(int(in_t.sum()))
        col_extra = {"in_target": int(in_t.sum()), "in_source": int(strk.inside.sum())}
        rec.maybe(s, t, p, col_extra)
        rgb.maybe(s)
    drv.uninstall()
    ctx.info["rgb_video"] = rgb.close()
    trk = FB.tracking_check(
        ctx,
        drv,
        theta_end_deg=prm["tilt_deg"] if prm["tilt_deg"] <= 180 else None,
        expected_substeps=n_applied0 + n_steps * sub,
    )

    ctx.invariants = {"count_drift_max": count_drift, "nonfinite_max": nonfinite}
    n_t, n_s = int(in_t.sum()), int(strk.inside.sum())
    poured, leaked = exits.mask("spill"), exits.mask("bottom") | exits.mask("walls")
    n_tr = int((in_t & poured).sum())
    cnt = exits.counts()
    true_target_fill = int(ct.in_volume(p).sum()) * vp / ct.volume
    ctx.metrics = {
        "target_tilt_end_deg": float(S.tilt_deg(tgt)),
        "transferred_fraction": n_tr / n0,
        "in_target_any_route_fraction": n_t / n0,
        "leaked_into_target_fraction": int((in_t & leaked).sum()) / n0,
        "spilled_fraction": (n0 - n_t - n_s) / n0,
        "spilled_splashed_out_of_target_fraction": int((~in_t & ~strk.inside & ever_in_target).sum()) / n0,
        "spilled_never_reached_target_fraction": int((~in_t & ~strk.inside & ~ever_in_target).sum()) / n0,
        "left_in_source_fraction": n_s / n0,
        "source_base_wall_count": cnt["bottom"] + cnt["walls"],  # G2: through the source's base / wall, 0 particles
        "source_exits": {
            "poured_over_lip": cnt["spill"] / n0,
            "leaked_bottom": cnt["bottom"] / n0,
            "leaked_walls": cnt["walls"] / n0,
        },
        "source_exits_spilltracker_sticky": strk.counts(),
        "target_true_fill_fraction": true_target_fill,
        "target_displacement_m": float((tgt.get_position_orientation()[0].double().cpu() - tpos0).norm()),
        "pour_start_t_s": (float(exits.tags["t"][poured].min()) if poured.any() else None),
    }
    ctx.predicates = {
        "target_filled_end": bool(tgt.states[Filled].get_value(water)),
        "target_expected_filled": true_target_fill >= 0.2,
        "target_filled_correct": bool(tgt.states[Filled].get_value(water)) == (true_target_fill >= 0.2),
        "target_contains_end": bool(tgt.states[Contains].get_value(water)),
        "source_filled_end": bool(src.states[Filled].get_value(water)),
    }
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.info.update(
        {
            "series": series,
            "n_particles": n0,
            "source_fill_fraction": achieved,
            "particle_radius_m": rp,
            "kinematic_tracking": trk,
            "lip": list(lip),
        }
    )
    ctx.state_arrays = {"particles": p.numpy()}
    # video colour = final fate: 0 in target, 1 left in source, 3 spilled
    col = th.full((n0,), 3, dtype=th.long)
    col[strk.inside] = 1
    col[in_t] = 0
    boxes = [
        {"lo": [cs.cx - cs.R, cs.cy - cs.R, cs.z_bot], "hi": [cs.cx + cs.R, cs.cy + cs.R, cs.z_rim], "color": "#2ca02c"}
    ]  # source at its start pose
    REC.render(
        rec,
        col,
        ct,
        ctx.out,
        f"F6 transfer {prm['source']} -> {prm['target']}  (colour = final fate)",
        video=ctx.info.get("video", True),
        boxes=boxes,
        names=["in target", "left in source", "-", "spilled", "-"],
    )
