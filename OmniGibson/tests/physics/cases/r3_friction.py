# Generated from physics_suite/cases/r3_friction.py by tools/sync_to_repo.py; edit the source.
# source sha256: 6d892723fd3bd9af
"""R3: friction on an incline: the slope angle at which a box starts to slide (TEST_PLAN.md section 6, R3).

Requirement: every pick / place / push relies on Coulomb friction: an object resting on a tilted surface (a tray
being carried, a sloped shelf, a plate leaned on a rim) must stay put below atan(mu) and slide above it. A solver
whose sticking threshold is off (too slippery, creeping, or sticky) breaks placements and grasps.

Scene: empty scene, a row of fixed slabs (0.6 x 0.2 x 0.04 m, PrimitiveObject Cube), each tilted about +y by its own
static angle (TEST_PLAN allows "a series of static angles" instead of a moving plane: a kinematically rotated fixed
body would be teleported every step on Newton, which is not what we want to measure). On each slab a box
(0.1 x 0.1 x 0.03 m, tips over only above atan(0.1 / 0.03) = 73 deg) is placed @gap above the upper end, aligned
with the slab, at rest. Both start at the same time and run for @hold_s.

@mu: a number -> the same physics material (static = dynamic = mu) is bound to the box and to the slab, so the
     combined coefficient is mu whatever the engine's combine rule is (PhysX: average, MuJoCo: max).
     "native" -> no material bound: the engine's default friction (Newton: builder.default_shape_cfg.mu = 1.0).
The reference mu is what the engine actually holds for these shapes after the scene is built: on Newton the
shape_material_mu of the box and slab collision shapes, combined with max() like MuJoCo (equal geom priority); on
PhysX the bound USD materials' static friction combined with the material's frictionCombineMode (default average).

Angles: @center_deg + @offset_deg +- @span_deg in steps of @step_deg (center defaults to atan(mu); the quarter-step
offset keeps every slab off the exact reference angle, where sticking vs sliding is a tie); or an explicit
@angles_rel list (degrees relative to the centre) for short rendered runs.

Per box: displacement d(t) along the slope (downhill) from its initial pose, sampled every 0.05 s over @hold_s
(10 s: TEST_PLAN R3 review: on Newton the old 2 s / 2 cm classifier depended on the hold time because boxes below
atan(mu) creep at a constant rate).
- slid (kinematic, independent of @hold_s): a box that really slides accelerates (a = g (sin - mu cos), >= 0.04 m/s^2
  already 0.25 deg above atan(mu) for mu 0.3-1.0); a creeping box moves at a roughly constant rate (Newton: mm/s to
  cm/s). Fitted acceleration of d(t) (quadratic fit while 5 mm < d < 0.4 m, i.e. moving and still on the slab)
  >= @slide_accel (0.01 m/s^2) -> slid; a box that leaves the slab before 5 samples are on it -> slid. The old
  displacement classifier (> @slide_m = 15 cm in @hold_s) is kept as info (I7): with Newton's creep it moves the onset
  down as the hold gets longer.
- creep rate: net displacement over [@creep_from_s, @hold_s] / that window, for boxes that did not slide.
Onset = midpoint between the steepest stuck angle below the shallowest sliding angle and that angle (+-step/2).
Gated: |onset - atan(mu)| <= 2 deg (G1); creep rate <= 1 mm/s for every box at <= atan(mu) - 1 deg (G2: "stays put"
below the onset, same bound as R1's rest speed); stuck boxes do not tip (G3: the box normal stays within 5 deg of the
slab normal; turning about the slab normal while creeping is part of the creep and only recorded, I9); after the
first step every box centre is within 3 mm of its placed pose along the slab normal (H2: not pushed off, not sunk).
Info: the 2 cm-in-2 s onset of the first version, fitted / analytic sliding acceleration (dynamic friction check).
Negative control (review2 M-13: the physics must change, not only the reference): @ref_mu_stored = 0.6 with @mu = 0.3
bound. The engine really gets mu 0.3 (material_applied checks it), while the reference is the stored "asset says
0.6" value instead of the engine-read one, as when an engine applies a different friction than the asset specifies.
The onset moves to ~16.7 deg against a reference of 31.0 deg: G1 must FAIL. The plan centres the angle grid between the
two (center_deg) so the real onset is inside the grid.
"""

import math
import time

import torch as th

from cases import _rigid_extra as X
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib.case import case

SLAB = (0.6, 0.2, 0.04)
BOX = (0.1, 0.1, 0.03)
NATIVE_GUESS = 1.0  # Newton's default shape mu (sweep centre for mu=native)


def _angles(prm, mu_guess):
    c = prm.get("center_deg")
    c = math.degrees(math.atan(mu_guess)) if c is None else float(c)
    if prm.get("angles_rel"):
        rel = [float(a) for a in prm["angles_rel"]]
    else:
        n = int(round(prm["span_deg"] / prm["step_deg"]))
        rel = [k * prm["step_deg"] for k in range(-n, n + 1)]
    off = 0.0 if prm.get("angles_rel") else float(prm.get("offset_deg") or 0.0)
    return c, [round(c + off + r, 4) for r in rel]


def _combined_mu(box, slab, mu_param):
    """Reference friction coefficient for the box-slab pair, as the engine holds it."""
    be = X.backend_name()
    info = {"backend": be, "mu_param": mu_param}
    if be == "newton":
        mb, ms = X.newton_shape_mu(box), X.newton_shape_mu(slab)
        info.update({"newton_box": mb, "newton_slab": ms})
        try:
            vals_b, vals_s = mb["mu"], ms["mu"]
            info["rule"] = "MuJoCo: max(mu_box, mu_slab) at equal geom priority"
            info["mu_newton_shapes"] = max(max(vals_b), max(vals_s))
            info["mu"] = info["mu_newton_shapes"]
            if mb.get("mujoco_geom_mu") and ms.get("mujoco_geom_mu"):  # what MuJoCo actually uses: prefer it
                info["mu_mujoco"] = max(max(mb["mujoco_geom_mu"]), max(ms["mujoco_geom_mu"]))
                info["mu"] = info["mu_mujoco"]
            return info
        except Exception as e:  # noqa: BLE001
            info["error"] = repr(e)
    else:
        ub, us = X.usd_friction(box), X.usd_friction(slab)
        info.update({"usd_box": ub, "usd_slab": us})
        sb = [r["static"] for r in ub if r["static"] is not None]
        ss = [r["static"] for r in us if r["static"] is not None]
        if sb and ss:
            mode = next((r["combine"] for r in ub + us if r["combine"]), None) or "average"
            a, b = max(sb), max(ss)
            info["rule"] = f"PhysX frictionCombineMode={mode} of static friction"
            info["mu"] = {"average": (a + b) / 2, "min": min(a, b), "max": max(a, b), "multiply": a * b}.get(
                mode, (a + b) / 2
            )
            return info
    info["mu"] = None  # read failed: no reference (INVALID), never silently the requested value
    info["rule"] = info.get("rule", "read failed")
    return info


@case(
    id="r3_friction",
    family="R",
    layer="L1",
    priority="P1",
    requirement="A box on an incline stays put below atan(mu) and slides above it (sliding onset within +-2 deg, "
    "no creep > 1 mm/s below the onset).",
    defaults={
        "mu": 0.5,
        "span_deg": 6.0,
        "step_deg": 0.5,
        "offset_deg": 0.25,
        "center_deg": None,
        "angles_rel": None,
        "hold_s": 10.0,
        "slide_m": 0.15,
        "slide_accel": 0.01,
        "creep_from_s": 2.0,
        "ref_mu_stored": None,
        "gap": 0.0005,
        "slab_height": 0.8,
        "spacing": 0.35,
        "rgb_every": 4,
        "rgb_elev": 25,
        "rgb_az": -70,
        "rgb_fill": 0.85,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.objects import PrimitiveObject

    prm = ctx.params
    mu_param = prm["mu"]
    native = str(mu_param) == "native"
    center, angles = _angles(prm, NATIVE_GUESS if native else float(mu_param))
    ctx.info["angles_deg"] = angles
    env = ctx.env = X.make_env_fine(prm.get("step_hz", 120))  # og.sim.step() = one physics step
    mat = None
    if not native:
        # PrimitiveObject(link_physics_materials=...) trips OmniGibson's USD edit guard on this checkout (it creates the
        # material outside og.sim.editing_usd()), so bind the material ourselves.
        from omnigibson.utils.usd_utils import PhysicsMaterial

        with og.sim.editing_usd():
            mat = PhysicsMaterial(
                "/World/r3_friction_mat",
                static_friction=float(mu_param),
                dynamic_friction=float(mu_param),
                restitution=0.0,
            )
    slabs, boxes, frames = [], [], []
    y0 = -0.5 * prm["spacing"] * (len(angles) - 1)
    L, W, T = SLAB
    a, b, h = BOX
    for i, ang in enumerate(angles):
        th_ = math.radians(ang)
        q = X.quat_axis_angle((0.0, 1.0, 0.0), th_)
        n = th.tensor([math.sin(th_), 0.0, math.cos(th_)])
        s = th.tensor([math.cos(th_), 0.0, -math.sin(th_)])  # downhill
        c = th.tensor([0.0, y0 + i * prm["spacing"], prm["slab_height"]])
        slab = PrimitiveObject(
            name=f"slab{i}", primitive_type="Cube", fixed_base=True, scale=list(SLAB), rgba=[0.55, 0.55, 0.6, 1.0]
        )
        env.scene.add_object(slab)
        slab.set_position_orientation(position=c, orientation=th.tensor(q, dtype=th.float32))
        box = PrimitiveObject(name=f"box{i}", primitive_type="Cube", scale=list(BOX), rgba=[0.85, 0.2, 0.15, 1.0])
        env.scene.add_object(box)
        pb = c + n * (T / 2 + h / 2 + prm["gap"]) - s * (L / 2 - a / 2 - 0.05)
        box.set_position_orientation(position=pb, orientation=th.tensor(q, dtype=th.float32))
        if mat is not None:
            for o in (slab, box):
                for link in o.links.values():
                    for mesh in link.collision_meshes.values():
                        mesh.apply_physics_material(mat)
        slabs.append(slab)
        boxes.append(box)
        frames.append({"n": n, "s": s, "c": c, "q": th.tensor(q)})

    og.sim.play()
    for bx in boxes:  # start at rest
        bx.set_linear_velocity(th.zeros(3))
        bx.set_angular_velocity(th.zeros(3))
    mu_info = _combined_mu(boxes[0], slabs[0], mu_param)
    ctx.info["friction"] = mu_info
    ctx.info["box_mass_kg"] = float(boxes[0].mass)
    mu_ref = mu_info.get("mu")
    if prm.get("ref_mu_stored") is not None:  # negative control: the engine gets @mu, the reference is a stored value
        mu_info["mu_engine"] = mu_ref
        mu_ref = mu_info["mu"] = float(prm["ref_mu_stored"])
        ctx.info["negative_control"] = f"material mu {mu_param} bound, reference = stored {mu_ref}"
    ref_deg = math.degrees(math.atan(mu_ref)) if mu_ref is not None else None
    ctx.check("reference_mu_known", mu_ref is not None, {"rule": mu_info.get("rule")})
    if not native:
        mu_read = mu_info.get("mu_engine", mu_ref)
        ctx.check(
            "material_applied",
            mu_read is not None and abs(mu_read - float(mu_param)) < 1e-4,
            {"mu_param": mu_param, "mu_read": mu_read},
        )

    p0, q0 = RG.poses(boxes)
    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["hold_s"] / dt))
    n_check = 1  # placement offset after the first scored step (H2: the box placed @gap above stays on its slab)
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    ctx.info["camera"] = RG.aim_at_objects(
        rgb, slabs + boxes, prm["rgb_elev"], prm["rgb_az"], prm["rgb_fill"], aim_frac=0.5
    )
    S_dir = th.stack([f["s"] for f in frames])
    N_dir = th.stack([f["n"] for f in frames])
    nonfinite, step_ms = 0, []
    series = {"t": [], "disp_mm": []}
    max_tilt = th.zeros(len(boxes))  # box normal vs slab normal (tipping / rocking)
    max_rot = th.zeros(len(boxes))  # total rotation incl. yaw about the slab normal (info)
    first_step_offset_mm = None
    ctx.begin_scoring()  # setup ends here: the boxes rest on their slabs, every step from now on is scored
    for k in range(n_steps):
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        rgb.maybe(k)
        p, q = RG.poses(boxes)
        nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum() + (~th.isfinite(q).all(dim=1)).sum()))
        d = ((p - p0) * S_dir).sum(dim=1)
        max_rot = th.maximum(max_rot, th.tensor([RG.quat_angle_deg(q0[i], q[i]) for i in range(len(boxes))]))
        max_tilt = th.maximum(max_tilt, _tilt_deg(q, N_dir))
        if k + 1 == n_check:
            # normal offset of the box centre from its initial pose (it was placed @gap above the slab)
            dn = ((p - p0) * N_dir).sum(dim=1)
            ctx.info["normal_offset_first_step_mm"] = [round(1000 * v, 3) for v in dn.tolist()]
            # physics of the first scored step (was the validity check boxes_on_slabs): H2 in thresholds.yaml
            first_step_offset_mm = 1000 * dn.abs().max().item()
        if (k + 1) % max(1, int(round(0.05 / dt))) == 0 or k == n_steps - 1:
            series["t"].append(round((k + 1) * dt, 4))
            series["disp_mm"].append([round(1000 * v, 3) for v in d.tolist()])
    ctx.info["rgb_video"] = rgb.close()

    d_end = ((RG.poses(boxes)[0] - p0) * S_dir).sum(dim=1)
    per = [
        {
            "angle_deg": ang,
            "disp_mm": 1000 * d_end[i].item(),
            "max_tilt_deg": max_tilt[i].item(),
            "max_rotation_deg": max_rot[i].item(),
        }
        for i, ang in enumerate(angles)
    ]
    _kinematics(per, series, prm, angles)
    for x in per:  # kinematic classifier (see docstring)
        x["slid_kin"] = (
            (x["accel_fit_m_s2"] >= prm["slide_accel"])
            if x.get("accel_fit_m_s2") is not None
            else x["disp_mm"] >= 400.0
        )
    ctx.info["per_box"] = per
    # creep is judged below the engine's own onset: the negative control's wrong reference only targets G1 (with
    # ref 0.3 for a 0.6 slab no box would be "below the onset" and the creep metric would be missing)
    mu_eng = mu_info.get("mu_engine", mu_ref)
    creep_ref = math.degrees(math.atan(mu_eng)) if mu_eng is not None else None
    ctx.metrics = score(per, mu_ref, ref_deg, prm["slide_m"], angles, creep_ref_deg=creep_ref)
    ctx.invariants = {"nonfinite_max": nonfinite, "first_step_normal_offset_max_mm": first_step_offset_mm}
    onset = ctx.metrics["onset_angle_deg"]
    st = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(st) / len(st), "ms_per_step_p95": st[int(0.95 * (len(st) - 1))]}
    ctx.info["series"] = series
    p, q = RG.poses(boxes)
    ctx.state_arrays = {"pos": p.numpy(), "quat": q.numpy()}
    _plot(ctx, per, ref_deg, onset, prm)


def _tilt_deg(q, normals):
    """Angle between each box's local +z (its broad face normal) and its slab's normal, deg; q (n, 4) xyzw."""
    x, y, z, w = q[:, 0].double(), q[:, 1].double(), q[:, 2].double(), q[:, 3].double()
    bz = th.stack([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)], dim=1)
    c = (bz * normals.double()).sum(dim=1).clamp(-1.0, 1.0)
    return th.rad2deg(th.acos(c)).float()


def _kinematics(per, series, prm, angles):
    """Creep rate (net displacement over [creep_from_s, end] / window) and, for sliding boxes, the fitted constant
    acceleration while still on the slab (d < 0.4 m) vs the analytic g (sin - mu cos)."""
    import numpy as np

    t = np.asarray(series["t"])
    D = np.asarray(series["disp_mm"]) / 1000.0  # (n_samples, n_boxes)
    i0 = int(np.searchsorted(t, prm["creep_from_s"]))
    mu = None if str(prm["mu"]) == "native" else float(prm["mu"])
    for k, x in enumerate(per):
        x["creep_rate_mm_s"] = 1000 * (D[-1, k] - D[i0, k]) / (t[-1] - t[i0]) if len(t) > i0 + 1 else None
        x["disp_at_2s_mm"] = 1000 * float(D[min(len(t) - 1, int(np.searchsorted(t, 2.0))), k])
        m = (D[:, k] > 0.005) & (D[:, k] < 0.4)
        if m.sum() >= 5:
            a_fit = 2 * np.polyfit(t[m], D[m, k], 2)[0]
            x["accel_fit_m_s2"] = float(a_fit)
            if mu is not None:
                th_ = math.radians(x["angle_deg"])
                a_an = 9.81 * (math.sin(th_) - mu * math.cos(th_))
                x["accel_analytic_m_s2"] = a_an
                x["accel_ratio"] = float(a_fit / a_an) if a_an > 0.05 else None


def _onset(per, thr_mm=None):
    """(onset, steepest stuck, shallowest sliding, non-monotone count): 'slid' = x["slid_kin"] if @thr_mm is None,
    else displacement > @thr_mm."""
    is_slid = (lambda x: x["slid_kin"]) if thr_mm is None else (lambda x: x["disp_mm"] > thr_mm)  # noqa: E731
    slid = [x["angle_deg"] for x in per if is_slid(x)]
    stuck = [x["angle_deg"] for x in per if not is_slid(x)]
    th_slide = min(slid) if slid else None
    th_stuck = max([a for a in stuck if th_slide is None or a < th_slide], default=None)
    onset = 0.5 * (th_slide + th_stuck) if (th_slide is not None and th_stuck is not None) else None
    non_mono = sum(1 for a in stuck if th_slide is not None and a > th_slide)
    return onset, th_stuck, th_slide, non_mono


def score(per, mu_ref, ref_deg, slide_m, angles, creep_ref_deg=None):
    """Metrics from the per-box displacements (pure function: also used to re-score stored results).
    @creep_ref_deg: reference angle for the creep rules (default @ref_deg)."""
    cref = ref_deg if creep_ref_deg is None else creep_ref_deg
    thr = 1000 * slide_m
    kin = all("slid_kin" in x for x in per)  # stored results of older versions: displacement classifier
    onset, th_stuck, th_slide, non_mono = _onset(per, None if kin else thr)
    onset_disp = _onset(per, thr)[0]
    onset2 = _onset(per, 20.0)[0]  # replaced below by the 2 s value when the time series is available
    err = lambda o: (o - ref_deg) if (o is not None and ref_deg is not None) else None  # noqa: E731
    for x in per:
        x["slid"] = x["slid_kin"] if kin else x["disp_mm"] > thr
    creep = [x["disp_mm"] for x in per if not x["slid"]]
    below = [x["disp_mm"] for x in per if cref is not None and x["angle_deg"] < cref - 2.0]
    rates = [
        x["creep_rate_mm_s"]
        for x in per
        if cref is not None and x["angle_deg"] <= cref - 1.0 and x.get("creep_rate_mm_s") is not None
    ]
    ratios = [x["accel_ratio"] for x in per if x.get("slid") and x.get("accel_ratio") is not None]
    if "disp_at_2s_mm" in per[0]:  # the first version's classifier: > 2 cm after 2 s
        onset2 = _onset([{**x, "disp_mm": x["disp_at_2s_mm"]} for x in per], 20.0)[0]
    return {
        "mu_ref": mu_ref,
        "reference_angle_deg": ref_deg,
        "slide_threshold_mm": thr,
        "onset_angle_deg": onset,
        "onset_error_deg": err(onset),
        "abs_onset_error_deg": abs(err(onset)) if err(onset) is not None else None,
        "steepest_stuck_deg": th_stuck,
        "shallowest_sliding_deg": th_slide,
        "sweep_deg": [angles[0], angles[-1]],
        "bracketed": onset is not None,
        "non_monotone_count": non_mono,
        "onset_error_2cm_deg": err(onset2),
        "onset_error_disp_deg": err(onset_disp),
        "classifier": "kinematic" if kin else "displacement",
        "n_fast_creep": sum(1 for x in per if not x["slid"] and x["disp_mm"] > thr),
        "max_creep_stuck_mm": max(creep, default=None),
        "max_creep_2deg_below_mm": max(below, default=None),
        "max_creep_rate_below_onset_mm_s": max(rates, default=None),
        "n_boxes_below_onset": len(rates),
        "accel_ratio_median": sorted(ratios)[len(ratios) // 2] if ratios else None,
        # tipping = the box's normal leaves the slab normal; a creeping box also turns about the normal (yaw), which
        # is part of the creep (G2), not tipping (results before 2026-12-02 06:00 had only the total rotation)
        "max_tilt_stuck_deg": max(
            [x.get("max_tilt_deg", x["max_rotation_deg"]) for x in per if not x["slid"]], default=0.0
        ),
        "max_rotation_stuck_deg": max([x["max_rotation_deg"] for x in per if not x["slid"]], default=0.0),
    }


def _plot(ctx, per, ref_deg, onset, prm):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from omnigibson.macros import gm

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ang = [x["angle_deg"] for x in per]
        dsp = [max(x["disp_mm"], 1e-3) for x in per]
        ax.semilogy(ang, dsp, "-", color="#d62728", lw=0.8)
        sl = [bool(x.get("slid")) for x in per]
        ax.semilogy(
            [a for a, f in zip(ang, sl) if f],
            [d for d, f in zip(dsp, sl) if f],
            "o",
            color="#d62728",
            label="slid (accelerating)",
        )
        ax.semilogy(
            [a for a, f in zip(ang, sl) if not f],
            [d for d, f in zip(dsp, sl) if not f],
            "o",
            mfc="none",
            color="#d62728",
            label="stuck / creeping",
        )
        ax.axhline(
            1000 * prm["slide_m"],
            color="#7f7f7f",
            ls=":",
            label=f"{1000 * prm['slide_m']:.0f} mm (old displacement classifier, info)",
        )
        if ref_deg is not None:
            ax.axvline(ref_deg, color="k", ls="--", label=f"atan(mu) = {ref_deg:.2f} deg")
        if onset is not None:
            ax.axvline(onset, color="#2b7bba", label=f"measured onset = {onset:.2f} deg")
        ax.set_xlabel("slope angle [deg]")
        ax.set_ylabel(f"displacement down the slope after {prm['hold_s']} s [mm]")
        ax.set_title(f"R3 friction, mu={prm['mu']}, {gm.PHYSICS_BACKEND}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(ctx.out / "final.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        ctx.info["plot_error"] = repr(e)
