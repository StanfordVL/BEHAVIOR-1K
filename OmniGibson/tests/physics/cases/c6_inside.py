# Generated from physics_suite/cases/c6_inside.py by tools/sync_to_repo.py; edit the source.
# source sha256: 2c5e82e7c8dc101f
"""C6: a towel in a drawer, then the drawer is pushed shut (TEST_PLAN.md section 6, C6).

Requirement: cloth `inside` an articulated container (49 tasks). Closing a drawer on a towel must not blow up the
cloth, the towel must end up Inside, and the drawer should close fully.

Scene: empty scene, a fixed bottom_cabinet/immwzb (tests/conftest.py bottom_cabinet; its drawer is link_2 on
prismatic joint j_link_2) on the floor. The drawer is opened to @open_frac of its travel (joint set_pos, sim playing),
the dishtowel cloth is placed centred over the drawer's interior, @drop above the drawer bottom, and falls in for
@settle_s. The drawer is then pushed shut by setting its joint velocity toward the closed limit every step
(instantaneous velocity, contacts still act): @close_speed, slowing down over the last few cm (remaining gap /
@decel_s, at least @min_speed), so the drawer arrives at its limit gently, as a hand closes a drawer. Pushing stops
once the joint has stayed within @closed_tol of the closed limit for @hold_steps consecutive steps (at most
@close_s); its velocity is then set to 0 once and it is left alone for @rest_s. (A constant 0.2 m/s push into the
hard limit made the drawer bounce off it and drift 5 cm open again even without a towel: review smoke 1202_0321;
Newton drawer rebound is R5's subject.) The closed end comes from Open's
own joint metadata (_get_relevant_joints direction), as in R5.
@towel = false: the same push without the towel (control: Newton drawers rebound after an impact, R5; the towel's
effect on closing is judged relative to this run). @close_speed = 0 is the negative control (drawer never closes,
the run must FAIL).

Metrics:
    nonfinite / max_speed_m_s           explosion check (H: no NaN; I: fastest cloth particle, reported velocity)
    inside_end                          Inside(towel, cabinet) (gated; strict xfail tagged [OmniGibson]: the AABB
                                        object state skips cloth, so Inside is False for any cloth on any backend)
    inside_truth_end                    geometric truth, gated (G4): >= 90% of the towel's particles inside the
                                        drawer's interior box and the drawer closed
    in_drawer_fraction_end              towel particles inside the drawer's interior box: the drawer link's AABB
                                        (+5 mm on every side but the front) minus a @front_band slab on its front
                                        side. The link AABB includes the drawer front panel, which at the end is
                                        flush with the carcass front: a towel squeezed out into the closing gap
                                        would still be inside the plain AABB (in_drawer_aabb_fraction_end, I). The
                                        front side is the direction the drawer link moved when it closed (largest
                                        AABB-centre displacement axis when it was opened at setup).
    closed_fully                        joint position within @closed_tol of the closed limit at the end
    joint_gap_end_m / rebound_max_m     remaining opening at the end / largest opening during the rest
    cloth_aabb_state_vs_particles_m     diagnostic for Inside: distance between the centre of the cloth's AABB
                                        object state (what tensorized Inside tests against the container) and the
                                        centre of its Newton particles
PhysX: not run (cloth unsupported on PhysX, #2042).
"""

import time

import torch as th

from cases import _cloth as CL
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import case

NAMES = ["towel"]
PALETTE = ["#ff7f0e"]


@case(
    id="c6_inside",
    family="C",
    layer="L2",
    priority="P2",
    requirement="A towel in a drawer that is pushed shut: no explosion, Inside true, drawer closes fully.",
    defaults={
        "cloth": "dishtowel",
        "towel": True,
        "hold_steps": 10,
        "open_frac": 1.0,
        "drop": 0.05,
        "settle_s": 2.0,
        "close_speed": 0.2,
        "close_s": 4.0,
        "decel_s": 0.15,
        "min_speed": 0.01,
        "rest_s": 3.0,
        "closed_tol": 0.005,
        "front_band": 0.02,
        "joint": "j_link_2",
        "drawer_link": "link_2",
        "frame_dt": 0.05,
        "rgb_every": 4,
        "rgb_elev": 45,
        "rgb_az": -30,
        "kit_cloth_sync": True,
    },
    accepts=CL.OVERRIDE_PARAMS,
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import AABB, Inside
    from omnigibson.object_states.open_state import _get_relevant_joints

    CL.require_newton()
    prm = ctx.params
    env = ctx.env = S.make_env()
    CL.apply_cloth_overrides(prm, ctx.info)
    cab = S.add_object(env, "cabinet", "bottom_cabinet", "immwzb", position=(0.0, 0.0, 1.0), fixed_base=True)
    lo, hi = [t.float().cpu() for t in cab.aabb]
    pos = cab.get_position_orientation()[0].float().cpu()
    cab.set_position_orientation(position=pos - th.tensor([0.0, 0.0, lo[2].item()]))
    towel = bool(prm["towel"])
    cloth = CL.add_cloth(env, "cloth", prm["cloth"], position=(3.0, 3.0, 0.5)) if towel else None
    og.sim.play()
    joint = cab.joints[prm["joint"]]
    lo_lim, hi_lim = float(joint.lower_limit), float(joint.upper_limit)
    _, rel_joints, rel_dirs = _get_relevant_joints(cab)
    direction = next((d for jj, d in zip(rel_joints, rel_dirs) if jj is joint), 1)
    opened, closed = (hi_lim, lo_lim) if direction >= 0 else (lo_lim, hi_lim)
    target = closed + prm["open_frac"] * (opened - closed)
    ctx.info["drawer_aabb_before_open"] = [t.float().cpu().tolist() for t in cab.links[prm["drawer_link"]].aabb]
    joint.set_pos(target)
    for _ in range(5):
        og.sim.step()
    ctx.info["joint"] = {
        "name": prm["joint"],
        "lower": lo_lim,
        "upper": hi_lim,
        "closed": closed,
        "opened_target": target,
        "pos_after_open": float(joint.get_state()[0][0]),
        "open_direction": direction,
    }
    link = cab.links[prm["drawer_link"]]
    dlo, dhi = [t.float().cpu() for t in link.aabb]
    ctx.info["drawer_aabb_open"] = [dlo.tolist(), dhi.tolist()]
    if not towel:
        return _no_towel(ctx, og, joint, closed, prm, cab, link)
    # towel over the drawer's interior; bottom of the drawer approximated by its AABB bottom + 1 cm
    p = CL.particles(cloth)
    plo, phi = p.min(dim=0).values, p.max(dim=0).values
    cxy = ((dlo[0] + dhi[0]) / 2).item(), ((dlo[1] + dhi[1]) / 2).item()
    shift = th.tensor(
        [
            cxy[0] - (plo[0] + phi[0]).item() / 2,
            cxy[1] - (plo[1] + phi[1]).item() / 2,
            dlo[2].item() + 0.01 + prm["drop"] - plo[2].item(),
        ]
    )
    cloth.set_position_orientation(position=cloth.get_position_orientation()[0].float().cpu() + shift)
    og.sim.step()
    nc = CL.newton_cloth_info(cloth)
    ctx.info["cloth"] = {"object": "/".join(CL.CLOTHS[prm["cloth"]]), **nc}
    ctx.check("cloth_in_newton_model", nc.get("in_newton_model", False), nc)
    CL.check_pr_api(ctx)
    p = CL.particles(cloth)
    fits = bool(((p[:, :2] > dlo[:2]) & (p[:, :2] < dhi[:2])).all())
    ctx.check(
        "towel_fits_over_open_drawer",
        fits,
        {"towel_xy": [p[:, :2].min(0).values.tolist(), p[:, :2].max(0).values.tolist()]},
    )
    n = p.shape[0]
    e = CL.edges(cloth)
    L0 = CL.edge_lengths(p, e)

    dt = og.sim.get_sim_step_dt()
    frame_every = max(1, int(round(prm["frame_dt"] / dt)))
    rec = REC.FrameRecorder(frame_every)
    rgb = CL.ClothRGB(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        cloths=[cloth],
        sync=prm["kit_cloth_sync"],
    )
    ctx.info["camera"] = CL.aim_box(
        rgb,
        lo.tolist(),
        [max(hi[0].item(), dhi[0].item()), max(hi[1].item(), dhi[1].item()), hi[2].item()],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
        fill=0.8,
    )
    st = {"s": 0, "nonfin": 0, "vmax": 0.0, "step_ms": [], "jpos": []}
    sign = 1.0 if closed > opened else -1.0

    def step(push=False):
        if push:
            joint.set_vel(sign * _push_speed(prm, abs(float(joint.get_state()[0][0]) - closed)))
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        st["step_ms"].append(1000 * (time.perf_counter() - t0))
        st["s"] += 1
        q = CL.particles(cloth)
        st["nonfin"] = max(st["nonfin"], CL.nonfinite(q))
        st["vmax"] = max(st["vmax"], float(CL.velocities(cloth).norm(dim=1).max()))
        jp = float(joint.get_state()[0][0])
        st["jpos"].append((st["s"] * dt, jp))
        rec.maybe(st["s"], st["s"] * dt, q)
        rgb.maybe(st["s"])
        return q, jp

    rgb.maybe(0, force=True)
    for _ in range(int(round(prm["settle_s"] / dt))):
        q, jp = step()
    dlo, dhi = [t.float().cpu() for t in link.aabb]
    in_open = float((((q > dlo) & (q < dhi)).all(dim=1)).float().mean())
    ctx.check("towel_in_open_drawer", in_open > 0.9, {"in_drawer_fraction": in_open})
    ctx.begin_scoring()  # setup ends here: the towel lies in the open drawer
    inside_open = bool(cloth.states[Inside].get_value(cab))
    t_closed, held = None, 0
    for _ in range(int(round(prm["close_s"] / dt))):
        q, jp = step(push=True)
        held = held + 1 if abs(jp - closed) <= prm["closed_tol"] else 0
        if held == 1:
            t_closed = st["s"] * dt
        if held >= prm["hold_steps"]:
            break
    joint.set_vel(0.0)
    rebound = 0.0
    for _ in range(int(round(prm["rest_s"] / dt))):
        q, jp = step()
        rebound = max(rebound, abs(jp - closed))
    ctx.info["rgb_video"] = rgb.close()
    dlo, dhi = [t.float().cpu() for t in link.aabb]
    ctx.invariants = {"nonfinite_max": st["nonfin"]}
    in_aabb_end = float((((q > dlo - 0.005) & (q < dhi + 0.005)).all(dim=1)).float().mean())
    # interior box: drop the front panel side (the side the drawer moves out to when opened)
    olo, ohi = [th.tensor(x) for x in ctx.info["drawer_aabb_open"]]
    clo, chi = [th.tensor(x) for x in ctx.info["drawer_aabb_before_open"]]
    move = (olo + ohi) / 2 - (clo + chi) / 2  # closed -> open displacement of the drawer link (at setup)
    ax = int(move.abs().argmax())
    ilo, ihi = dlo - 0.005, dhi + 0.005
    if move[ax] > 0:
        ihi[ax] = dhi[ax] - prm["front_band"]
    else:
        ilo[ax] = dlo[ax] + prm["front_band"]
    in_end = float((((q > ilo) & (q < ihi)).all(dim=1)).float().mean())
    ctx.info["drawer_interior_box_end"] = {
        "lo": ilo.tolist(),
        "hi": ihi.tolist(),
        "front_axis": ax,
        "open_direction_sign": float(th.sign(move[ax])),
        "closing_travel_m": float(move.abs().max()),
    }
    closed_fully = abs(jp - closed) <= prm["closed_tol"]
    ss = CL.stretch_stats(q, e, L0)
    try:
        alo, ahi = [x.float().cpu() for x in cloth.states[AABB].get_value()]
    except Exception as ex:  # diagnostic only
        ctx.info["cloth_aabb_state_error"] = repr(ex)
        alo = ahi = th.full((3,), float("nan"))
    acen = (alo + ahi) / 2
    ctx.metrics = {
        "max_speed_m_s": st["vmax"],
        "in_drawer_fraction_end": in_end,
        "in_drawer_aabb_fraction_end": in_aabb_end,
        "inside_truth_end": bool(in_end >= 0.9 and closed_fully),
        "closed_fully": closed_fully,
        "joint_gap_end_m": abs(jp - closed),
        "rebound_max_m": rebound,
        "reached_closed_t_s": t_closed,
        "stretch_end": ss["max"],
        "stretch_regular_end": ss["max_regular_edges"],
        "cloth_aabb_state_vs_particles_m": float((acen - (q.min(0).values + q.max(0).values) / 2).norm()),
    }
    ctx.info["cloth_aabb_state_end"] = [alo.tolist(), ahi.tolist()]
    ctx.info["cloth_particle_aabb_end"] = [q.min(0).values.tolist(), q.max(0).values.tolist()]
    ctx.predicates = {"inside_open": inside_open, "inside_end": bool(cloth.states[Inside].get_value(cab))}
    ctx.info["joint_series"] = st["jpos"][:: max(1, frame_every)]
    stt = sorted(st["step_ms"])
    ctx.perf = {
        "ms_per_step_mean": sum(stt) / len(stt),
        "ms_per_step_p95": stt[int(0.95 * (len(stt) - 1))],
        "n_particles": n,
    }
    from omnigibson.macros import gm

    boxes = [{**S.box_bounds(cab), "color": "#8c564b"}, {"lo": dlo.tolist(), "hi": dhi.tolist(), "color": "#555555"}]
    title = f"C6 towel in drawer  {gm.PHYSICS_BACKEND}"
    CL.render_video(
        rec, th.zeros(n, dtype=th.long), ctx.out, title, boxes, NAMES, PALETTE, video=ctx.info.get("video", True)
    )


def _push_speed(prm, gap):
    """Closing speed for a remaining joint gap: @close_speed, slowing over the last cm (gap / @decel_s, at least
    @min_speed); 0 stays 0 (negative control)."""
    v = float(prm["close_speed"])
    return min(v, max(gap / prm["decel_s"], prm["min_speed"])) if v > 0 else 0.0


def _no_towel(ctx, og, joint, closed, prm, cab, link):
    """Control: the same push and rest without a towel (drawer rebound reference)."""
    dt = og.sim.get_sim_step_dt()
    ctx.info["camera"] = None
    for _ in range(int(round(prm["settle_s"] / dt))):
        og.sim.step()
    jpos, held, t_closed, rebound = [], 0, None, 0.0
    sign = 1.0 if closed > float(joint.get_state()[0][0]) else -1.0
    for k in range(int(round(prm["close_s"] / dt))):
        joint.set_vel(sign * _push_speed(prm, abs(float(joint.get_state()[0][0]) - closed)))
        og.sim.step()
        jp = float(joint.get_state()[0][0])
        jpos.append(((k + 1) * dt, jp))
        held = held + 1 if abs(jp - closed) <= prm["closed_tol"] else 0
        if held == 1:
            t_closed = (k + 1) * dt
        if held >= prm["hold_steps"]:
            break
    joint.set_vel(0.0)
    for _ in range(int(round(prm["rest_s"] / dt))):
        og.sim.step()
        jp = float(joint.get_state()[0][0])
        rebound = max(rebound, abs(jp - closed))
    ctx.invariants = {"nonfinite_max": 0}
    ctx.metrics = {
        "closed_fully": abs(jp - closed) <= prm["closed_tol"],
        "joint_gap_end_m": abs(jp - closed),
        "rebound_max_m": rebound,
        "reached_closed_t_s": t_closed,
    }
    ctx.info["joint_series"] = jpos
