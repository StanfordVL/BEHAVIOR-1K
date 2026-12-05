# Generated from physics_suite/cases/c5_grasp.py by tools/sync_to_repo.py; edit the source.
# source sha256: f9f4e217b9f874a7
"""C5: a kinematic two-finger gripper pinches a towel off a rack, lifts it and holds it (TEST_PLAN.md section 6, C5).

Requirement: robots must be able to manipulate cloth: a pinch grasp holds the cloth without it slipping out or the
fingers sinking through it.

Scene: empty scene. A fixed horizontal bar (towel rack: @bar_size box, top at @bar_height) and the towel (authored
configuration) centred above it with its long (y) axis across the bar, lowest particle 5 mm above the bar. The towel
falls onto the bar and hangs over it on both sides for @hang_s. Two kinematic finger boxes (PrimitiveObject cubes,
fixed_base + kinematic_only, moved with set_position_orientation during play, which PR #2400 spreads over the cloth
substeps - the PR's own way of moving kinematic bodies against cloth) then come in at mid-width, @finger_drop below
the bar top, @open_gap apart across the two hanging layers, close to the closing gap over @close_s, wait @squeeze_s,
lift by @lift_m over @lift_s (the towel comes off the bar) and hold still for @hold_s.
Closing gap: @close_gap [m] if given, else @close_gap_r x r (r = the cloth's Newton particle radius). Two cloth layers
between the faces need 4 r without overlap (2 layers x 2 r); the default 3.5 r squeezes each face 0.25 r into the
particles' contact spheres (commanded_overlap_r) and keeps every particle centre out of the fingers, so
finger_penetration_r (particle centres inside a finger, up to 2.8 r in c4_c5_cloth_1202_0525) is not imposed by the
test. The earlier fixed 4 mm was 3.54 r for the dishtowel (close_gap_over_2r = 1.77): the same squeeze, now tied to r
and recorded.
(An earlier version hung the towel from pinned corners. Mass-0 pins written into NewtonBackend._model do not reach
VBD once kinematic bodies make the backend use SolverCoupledProxy (VBD steps a view model): the towel fell. The
PR's set_particle_positions hold blew a hanging towel up in C2. So a rack replaces the pins.)

Validity (scene construction, before the fingers close): the towel hangs over the bar, and >= 10 particles lie
between the open fingers' inner faces (within their x/z extent): there is cloth to pinch.
Pinch contact (a physics outcome, gated): after closing, >= 3 particles touch EACH inner face (within r + 1 mm of the
face, inside the finger's x/z extent, not inside a finger box: particles the fingers passed through do not count).
Pinch kept (gated): the particles between the fingers after the squeeze ("pinched") must still be between them at
the end of the hold (pinched_kept_fraction >= 0.8): a towel carried by a snag (hooked over a finger) is not a pinch.
Negative control: @close_gap = @open_gap (the fingers never close): no particle touches the faces (G0) and the
particles between the open fingers do not stay there (G5), so the run must FAIL. review2 M2: with the earlier gates
(dropped / lifted_off_bar) this control passed: the open fingers snagged and carried the towel.
Not covered: TEST_PLAN's "pinch from above a towel lying on a table": a cloth lying on a rigid support with kinematic
fingers in the scene needs the same coupled solver path in which test-side pins did not work; not attempted.
PhysX: not run (cloth unsupported on PhysX, #2042).
Metrics:
    slip_mm                 displacement of the pinched particles' centroid relative to the fingers over the hold
    slip_during_lift_mm     the same during the lift; slip_total_mm from closing to the end
    dropped                 the towel ended > 10 cm further below the fingers than right after the lift, or fell
    lifted_off_bar          the towel's lowest particle ended above the bar top (it came off the rack)
    pinched_kept_fraction   pinched particles still between the fingers at the end (gated); _lib.NotMeasured
                            (fails) if no particle was between the fingers after the squeeze, as are the slip metrics
    commanded_overlap_r     how far the closing gap squeezes each face into the layers' contact spheres, in r
    finger_penetration_r    deepest particle inside a finger box (max over time), in Newton particle radii
    stretch_max_hold        max edge strain during the hold
"""

import time

import torch as th

from cases import _cloth as CL
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import case

NAMES = ["cloth", "pinched"]
PALETTE = ["#2b7bba", "#d62728"]


@case(
    id="c5_grasp",
    family="C",
    layer="L2",
    priority="P1",
    requirement="A two-finger pinch lifts and holds a towel: no slip, no fingers through the cloth.",
    defaults={
        "cloth": "dishtowel",
        "config": "default",
        "bar_height": 1.0,
        "bar_size": [0.4, 0.02, 0.02],
        "hang_s": 3.0,
        "finger_size": [0.04, 0.012, 0.03],
        "finger_drop": 0.035,
        "open_gap": 0.06,
        "close_gap": None,
        "close_gap_r": 3.5,
        "close_s": 0.5,
        "squeeze_s": 0.5,
        "lift_m": 0.2,
        "lift_s": 1.0,
        "hold_s": 10.0,
        "frame_dt": 0.05,
        "rgb_every": 4,
        "rgb_elev": 10,
        "rgb_az": -35,
        "kit_cloth_sync": True,
    },
    accepts=CL.OVERRIDE_PARAMS,
)
def run(ctx):
    import omnigibson as og
    from omnigibson.objects import PrimitiveObject

    CL.require_newton()
    prm = ctx.params
    env = ctx.env = S.make_env()
    CL.apply_cloth_overrides(prm, ctx.info)
    cloth = CL.add_cloth(env, "cloth", prm["cloth"], config=prm["config"])
    bs = [float(x) for x in prm["bar_size"]]
    bar = S.add_box(env, "rack_bar", bs, (0.0, 0.0, prm["bar_height"] - bs[2] / 2), fixed_base=True)
    fs = [float(x) for x in prm["finger_size"]]
    fingers = []
    for i in range(2):
        f = PrimitiveObject(
            name=f"finger_{i}",
            primitive_type="Cube",
            scale=fs,
            fixed_base=True,
            kinematic_only=True,
            rgba=[0.8, 0.2, 0.2, 1.0],
        )
        env.scene.add_object(f)
        f.set_position_orientation(position=th.tensor([1.0 + 0.2 * i, 1.0, 0.5]))
        fingers.append(f)
    og.sim.play()  # cloth poses only take effect while playing (PR #2400 moves the particles)
    bar_top = S.box_bounds(bar)["hi"][2]
    CL.place_cloth_on(cloth, bar_top, (0.0, 0.0), gap=0.005)
    og.sim.step()  # the placement is held through this step
    nc = CL.newton_cloth_info(cloth)
    ctx.info["cloth"] = {"object": "/".join(CL.CLOTHS[prm["cloth"]]), **nc}
    ctx.info["bar"] = {"bounds": S.box_bounds(bar), "top_z_m": bar_top}
    ctx.check("cloth_in_newton_model", nc.get("in_newton_model", False), nc)
    CL.check_pr_api(ctx)
    r = CL.cloth_radius(nc)
    close_gap = float(prm["close_gap"]) if prm["close_gap"] is not None else prm["close_gap_r"] * r
    ctx.info["close_gap_m"] = close_gap

    p0 = CL.particles(cloth)
    n = p0.shape[0]
    e = CL.edges(cloth)
    L0 = CL.edge_lengths(p0, e)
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
    span = max((p0.max(dim=0).values - p0.min(dim=0).values)[:2].tolist())
    ctx.info["camera"] = CL.aim_box(
        rgb,
        [-span / 2, -span / 2, bar_top - span / 2 - 0.02],
        [span / 2, span / 2, bar_top + prm["lift_m"]],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
        fill=0.8,
    )
    st = {"s": 0, "nonfin": 0, "step_ms": [], "pen": 0.0, "stretch_hold": -1.0, "phase": "hang"}
    fpos = [None, None]

    def set_fingers(cx, cy, cz, gap):
        for i, sgn in enumerate((-1, 1)):
            fpos[i] = th.tensor([cx, cy + sgn * (gap / 2 + fs[1] / 2), cz])
            fingers[i].set_position_orientation(position=fpos[i], orientation=th.tensor([0.0, 0.0, 0.0, 1.0]))

    def inside_depth(q):
        """Per particle: depth inside the nearest finger box (<= 0 outside)."""
        depth = th.full((q.shape[0],), -1.0)
        for i in range(2):
            d = th.tensor(fs) / 2 - (q - fpos[i]).abs()
            depth = th.maximum(depth, d.min(dim=1).values)
        return depth

    def between(q):
        c = (fpos[0] + fpos[1]) / 2
        gap = (fpos[1][1] - fpos[0][1]).item() - fs[1]
        return (
            ((q[:, 0] - c[0]).abs() <= fs[0] / 2)
            & ((q[:, 2] - c[2]).abs() <= fs[2] / 2)
            & ((q[:, 1] - c[1]).abs() <= gap / 2 + fs[1] / 2)
        )

    def touching_faces(q):
        """Per inner face: particles within r + 1 mm of it (either side), within the finger's x/z extent, not inside
        a finger box. Face 0 is finger 0's +y face, face 1 is finger 1's -y face."""
        c = (fpos[0] + fpos[1]) / 2
        ext = ((q[:, 0] - c[0]).abs() <= fs[0] / 2) & ((q[:, 2] - c[2]).abs() <= fs[2] / 2) & (inside_depth(q) <= 0)
        faces = (fpos[0][1].item() + fs[1] / 2, fpos[1][1].item() - fs[1] / 2)
        return [ext & ((q[:, 1] - fy).abs() <= r + 0.001) for fy in faces]

    def step():
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        st["step_ms"].append(1000 * (time.perf_counter() - t0))
        st["s"] += 1
        q = CL.particles(cloth)
        st["nonfin"] = max(st["nonfin"], CL.nonfinite(q))
        if st["phase"] != "hang":
            st["pen"] = max(st["pen"], float(inside_depth(q).max()))
        if st["phase"] == "hold":
            st["stretch_hold"] = max(st["stretch_hold"], CL.stretch_stats(q, e, L0)["max"])
        t = st["s"] * dt
        rec.maybe(st["s"], t, q)
        rgb.maybe(st["s"])
        return q

    rgb.maybe(0, force=True)
    for _ in range(int(round(prm["hang_s"] / dt))):
        q = step()
    hanging = float((q[:, 2] < bar_top - 0.03).float().mean())
    ctx.check(
        "towel_hangs_over_bar",
        hanging > 0.5 and float(q[:, 2].min()) > 0.05,
        {"fraction_below_bar_top_minus_3cm": hanging, "lowest_z_m": float(q[:, 2].min())},
    )
    cx, cy, cz = 0.0, 0.0, bar_top - prm["finger_drop"]
    ctx.info["grasp_point"] = [cx, cy, cz]
    set_fingers(cx, cy, cz, prm["open_gap"])
    st["phase"] = "approach"
    for _ in range(int(round(0.2 / dt))):
        q = step()
    n_between_open = int(between(q).sum())
    ctx.check("cloth_between_open_fingers", n_between_open >= 10, {"particles_between_open_fingers": n_between_open})
    ctx.begin_scoring()
    st["phase"] = "close"
    n_close = max(1, int(round(prm["close_s"] / dt)))
    for k in range(n_close):
        g = prm["open_gap"] + (close_gap - prm["open_gap"]) * (k + 1) / n_close
        set_fingers(cx, cy, cz, g)
        q = step()
    for _ in range(int(round(prm["squeeze_s"] / dt))):
        q = step()
    pinched = between(q)
    tf = touching_faces(q)
    n_touch = [int(m.sum()) for m in tf]
    pidx = th.nonzero(pinched).squeeze(1)
    fc = (fpos[0] + fpos[1]) / 2
    rel_close = q[pidx].mean(dim=0) - fc if pidx.numel() else None
    st["phase"] = "lift"
    n_lift = max(1, int(round(prm["lift_s"] / dt)))
    for k in range(n_lift):
        set_fingers(cx, cy, cz + prm["lift_m"] * (k + 1) / n_lift, close_gap)
        q = step()
    fc = (fpos[0] + fpos[1]) / 2
    rel_lift = q[pidx].mean(dim=0) - fc if pidx.numel() else None
    cen_lift_rel = q.mean(dim=0) - fc
    st["phase"] = "hold"
    for _ in range(int(round(prm["hold_s"] / dt))):
        q = step()
    ctx.info["rgb_video"] = rgb.close()
    fc = (fpos[0] + fpos[1]) / 2
    rel_end = q[pidx].mean(dim=0) - fc if pidx.numel() else None
    cen_end_rel = q.mean(dim=0) - fc
    finger_aabbs = [S.box_bounds(f) for f in fingers]

    ctx.invariants = {"nonfinite_max": st["nonfin"]}
    from _lib.case import NotMeasured

    ok = rel_end is not None
    nm = NotMeasured("no cloth particle between the fingers after the squeeze")
    ctx.metrics = {
        "pinch_contact_both_faces": min(n_touch) >= 3,
        "particles_touching_faces": n_touch,
        "pinched_particles": int(pidx.numel()),
        "slip_mm": 1000 * float((rel_end - rel_lift).norm()) if ok else nm,
        "slip_total_mm": 1000 * float((rel_end - rel_close).norm()) if ok else nm,
        "slip_during_lift_mm": 1000 * float((rel_lift - rel_close).norm()) if ok else nm,
        "pinched_kept_fraction": float(between(q)[pidx].float().mean()) if pidx.numel() else nm,
        "dropped": bool((cen_lift_rel[2] - cen_end_rel[2]) > 0.1 or float(q[:, 2].max()) < bar_top),
        "lifted_off_bar": bool(float(q[:, 2].min()) > bar_top),
        "centroid_sag_during_hold_mm": 1000 * float(cen_lift_rel[2] - cen_end_rel[2]),
        "finger_penetration_m": st["pen"],
        "finger_penetration_r": st["pen"] / r,
        "stretch_max_hold": st["stretch_hold"],
        "close_gap_over_2r": close_gap / (2 * r),
        "close_gap_m": close_gap,
        "commanded_overlap_r": max(0.0, (4 * r - close_gap) / 2) / r,
    }
    ctx.info["finger_aabbs_end"] = finger_aabbs
    ctx.info["finger_target_end"] = [x.tolist() for x in fpos]
    stt = sorted(st["step_ms"])
    ctx.perf = {
        "ms_per_step_mean": sum(stt) / len(stt),
        "ms_per_step_p95": stt[int(0.95 * (len(stt) - 1))],
        "n_particles": n,
    }
    ctx.state_arrays = {"cloth_particles": q.numpy()}
    from omnigibson.macros import gm

    boxes = [{**b, "color": "#d62728"} for b in finger_aabbs] + [{**S.box_bounds(bar), "color": "#8c564b"}]
    title = f"C5 {prm['cloth']} pinch off a rack, lift, hold  {gm.PHYSICS_BACKEND}"
    CL.render_video(rec, pinched.long(), ctx.out, title, boxes, NAMES, PALETTE, video=ctx.info.get("video", True))
