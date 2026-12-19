# Generated from physics_suite/cases/g1_repose.py by tools/sync_to_repo.py; edit the source.
# source sha256: 29ed18408fd5ab7e
"""G1 angle of repose (TEST_PLAN.md section 6, G1).

Requirement: granular systems (rice, salt, sugar: 16% of tasks) must pile up like dry grains, not spread like a
liquid or stand like a solid.

Reference (review G1r-1). TEST_PLAN says atan(0.68) = 34.2 deg; that is only right for a Mohr-Coulomb material.
Newton's SolverImplicitMPM yield surface (newton/_src/solvers/implicit_mpm/rheology_solver_kernels.py,
YieldParamVec / shear_yield_stress / project_stress) is |r_T| <= (mu / sqrt(3/2)) r_N in the orthonormal vec6 basis
(r_N = tr(sigma)/sqrt(3) = sqrt(3) p, |r_T| = |dev sigma| = sqrt(2 J2)), i.e. a Drucker-Prager cone
sqrt(J2) <= mu p = alpha I1 with alpha = mu / 3. A DP cone matches Mohr-Coulomb friction angles phi only in a
range, depending on the stress state:
    triaxial compression  alpha = 2 sin(phi) / (sqrt(3) (3 - sin(phi)))   -> phi_lo
    plane strain          alpha = tan(phi) / sqrt(9 + 12 tan(phi)^2)      -> phi_hi
(triaxial extension gives a value between the two for mu < ~1.) The flank of a conical pile is between these
states, so the reference is the RANGE [phi_lo, phi_hi]; for mu = NewtonBackend._GRANULAR_FRICTION = 0.68 that is
[29.5, 47.7] deg (atan(mu) = 34.2 lies inside it). Gate G1: the fitted angle is within @tol_deg (2 deg: the q95
surface estimate reads ~1 deg low and the flank spans only ~4-5 voxels) of that range. mu is read from the live
backend before any override; on a backend without an internal-friction parameter (PhysX: PBD grains, and
GranularSystem.self_collision is False there) there is no reference and the run is INVALID (reference_defined).

Scene: empty scene, a fixed flat box ("plate", @plate_size square, @plate_thickness thick, resting on the floor).
Deviation from TEST_PLAN ("pour onto a flat plate"): the plate is a primitive box, not a dataset plate: dataset plates
are ~24 cm wide, smaller than a pile that spans enough 5 cm MPM voxels to have a measurable flank. Validity: the
plate collider friction must be >= the grain friction (review G1r-2), else the pile base can slide and flatten.

Pouring: @n_batches batches, one every @batch_every_s, each a lattice cylinder (radius @batch_radius, spacing 2r) of
grains released at rest with its bottom @drop_height above the current pile apex, on the plate centre (lattice offset
jittered by up to r per batch, fixed seed). Total grain volume n (2r)^3 = @pile_volume_m3. Then wait @settle_s.

Angle: particles binned by distance from the pile axis (bin width max(2r, 1 cm)); the surface height of each bin is
the @surface_q quantile of the heights in it (the outer particles). Toe radius R_toe = outermost bin whose surface is
>= 2 particle diameters above the plate. Flank (fix round 2, review2 M1): the bins with r <= R_toe whose surface
height lies between @fit_h_lo and @fit_h_hi of the highest surface bin H_s, i.e. a HEIGHT band: the flat apex
(where the 5 cm batches land) and the toe are excluded wherever they are, so the window does not drift with the pile
size. Slope = Theil-Sen (median of all pairwise bin slopes; robust to a stray bin): angle_fit_deg = atan(-slope).
Window sensitivity: the same fit for the height bands in SENS_BANDS (angle_by_band_deg, angle_band_spread_deg, I).
Also: angle_hr_deg = atan(H / R_toe) (H = 99th percentile height), the old radial-window least-squares angle
(angle_radial_window_lsq_deg, R_toe x [0.25, 0.8], kept for comparison) and the band fit in 8 azimuth sectors.
Resolution: flank_width_voxels = radial extent of the fitted bins / MPM voxel (I); at 5 cm voxels the flank spans
only a few voxels, so the angle is resolution-limited (stated, not hidden).

PhysX: OmniGibson hard-codes GranularSystem.self_collision = False (omnigibson/systems/micro_particle_system.py,
"to improve physics stability"), so on PhysX grains do not collide with each other at all and there is no
internal-friction parameter: no angle of repose exists to compare with. The run is INVALID (reference_defined)
by design; the plan keeps it as `expect: info`.

Outcomes after pouring starts are rules, not validity checks (TEST_PLAN 4.6b): the pile is at rest (net displacement
over the last 0.5 s, p95), stays on the plate and inside it.

@negative_control:
    none          (default)
    frictionless  the grains are simulated with internal friction 0 (NewtonBackend._GRANULAR_FRICTION overridden
                  AFTER the reference is read), i.e. a granular material that behaves like a liquid. G1 must FAIL.
"""

import math
import time

import torch as th

from cases import _gm_common as GC
from _lib import particles as P
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import case
from _lib.variants import current_voxel


def surface_profile(p, z0, s, cx, cy, q=0.95, mask=None):
    r = th.sqrt((p[:, 0] - cx) ** 2 + (p[:, 1] - cy) ** 2)
    z = p[:, 2] - z0
    if mask is not None:
        r, z = r[mask], z[mask]
    dr = max(s, 0.01)
    nb = int(math.ceil(float(r.max()) / dr)) + 1 if r.numel() else 0
    rc, hs = [], []
    for k in range(nb):
        m = (r >= k * dr) & (r < (k + 1) * dr)
        if int(m.sum()) >= 5:
            rc.append((k + 0.5) * dr)
            hs.append(float(th.quantile(z[m], q)))
    return rc, hs


def dp_mc_range_deg(mu):
    """Mohr-Coulomb friction angles matching the Drucker-Prager cone sqrt(J2) <= mu p (alpha = mu/3):
    (triaxial compression, plane strain). See the module docstring."""
    a = mu / 3.0
    s_c = 3 * math.sqrt(3) * a / (2 + math.sqrt(3) * a)  # 2 s / (sqrt3 (3 - s)) = a
    phi_c = math.degrees(math.asin(min(1.0, s_c)))
    d = 1 - 12 * a * a
    phi_ps = math.degrees(math.atan(math.sqrt(9 * a * a / d))) if d > 0 else 90.0  # t / sqrt(9 + 12 t^2) = a
    return phi_c, phi_ps


SENS_BANDS = ((0.1, 0.9), (0.2, 0.8), (0.3, 0.7), (0.2, 0.6), (0.4, 0.9))


def fit_flank_band(rc, hs, s, h_lo=0.2, h_hi=0.8):
    """Theil-Sen flank fit over the bins r <= toe with h_lo * H_s <= h <= h_hi * H_s (H_s = highest surface bin)."""
    if len(rc) < 3:
        return None
    toe = max((rr for rr, hh in zip(rc, hs) if hh >= 2 * s), default=None)
    if toe is None:
        return None
    hmax = max(hs)
    sel = [(rr, hh) for rr, hh in zip(rc, hs) if rr <= toe and h_lo * hmax <= hh <= h_hi * hmax]
    if len(sel) < 3:
        return {"toe_r_m": toe, "n_bins": len(sel), "h_surface_max_m": hmax}
    slopes = [(b2 - b1) / (a2 - a1) for i, (a1, b1) in enumerate(sel) for (a2, b2) in sel[i + 1 :] if a2 != a1]
    slope = float(th.tensor(slopes, dtype=th.float64).median())
    icpt = float(th.tensor([b - slope * a for a, b in sel], dtype=th.float64).median())
    x = th.tensor([a for a, _ in sel], dtype=th.float64)
    y = th.tensor([b for _, b in sel], dtype=th.float64)
    resid = float(th.sqrt(((y - (icpt + slope * x)) ** 2).mean()))
    return {
        "toe_r_m": toe,
        "n_bins": len(sel),
        "h_surface_max_m": hmax,
        "r_lo_m": float(x.min()),
        "r_hi_m": float(x.max()),
        "slope": slope,
        "intercept_m": icpt,
        "rms_resid_m": resid,
        "angle_deg": math.degrees(math.atan(max(0.0, -slope))),
    }


def fit_flank(rc, hs, s, lo=0.25, hi=0.8):
    """Old radial-window least-squares fit (kept as an informational comparison)."""
    if len(rc) < 3:
        return None
    floor = 2 * s
    toe = max((rr for rr, hh in zip(rc, hs) if hh >= floor), default=None)
    if toe is None:
        return None
    sel = [(rr, hh) for rr, hh in zip(rc, hs) if lo * toe <= rr <= hi * toe]
    if len(sel) < 3:
        return {"toe_r_m": toe, "n_bins": len(sel)}
    x = th.tensor([a for a, _ in sel], dtype=th.float64)
    y = th.tensor([b for _, b in sel], dtype=th.float64)
    xm, ym = x.mean(), y.mean()
    slope = float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())
    icpt = float(ym - slope * xm)
    resid = float(th.sqrt(((y - (icpt + slope * x)) ** 2).mean()))
    return {
        "toe_r_m": toe,
        "n_bins": len(sel),
        "slope": slope,
        "intercept_m": icpt,
        "rms_resid_m": resid,
        "angle_deg": math.degrees(math.atan(max(0.0, -slope))),
    }


@case(
    id="g1_repose",
    family="G",
    layer="L1",
    priority="P1",
    requirement="Poured grains form a pile whose flank stands at the angle of repose atan(mu_granular) (+-5 deg).",
    defaults={
        "system": "white_rice",
        "plate_size": 1.0,
        "plate_thickness": 0.1,
        "pile_volume_m3": 0.012,
        "n_batches": 40,
        "batch_every_s": 0.25,
        "batch_radius": 0.05,
        "drop_height": 0.03,
        "settle_s": 5.0,
        "surface_q": 0.95,
        "fit_h_lo": 0.2,
        "fit_h_hi": 0.8,
        "seed": 0,
        "frame_every": 6,
        "tol_deg": 2.0,
        "negative_control": "none",
        "rgb_every": 2,
        "rgb_elev": 20,
        "rgb_az": -60,
        "rgb_tint": False,
    },
)
def run(ctx):
    import omnigibson as og

    prm = ctx.params
    env = ctx.env = S.make_env()
    L, T = prm["plate_size"], prm["plate_thickness"]
    plate = S.add_box(env, "plate", (L, L, T), (0.0, 0.0, T / 2), fixed_base=True, rgba=(0.55, 0.55, 0.6, 1.0))
    # One small dynamic box resting on the floor 2 m away: OmniGibson on PhysX cannot start (empty rigid body view)
    # when the scene has no dynamic rigid body. It touches nothing in the test.
    S.add_box(env, "anchor", (0.05, 0.05, 0.05), (2.0, 2.0, 0.025), fixed_base=False)
    og.sim.play()
    S.step(5)
    pb = S.box_bounds(plate)
    z0 = pb["hi"][2]
    plate_mu = GC.shape_friction(plate)
    ctx.info["plate"] = {**pb, "top_z_m": z0, "newton_collider_mu": plate_mu}
    ctx.check("plate_top_as_built", abs(z0 - T) < 0.005, {"top_z_m": z0, "expected": T})

    grains = env.scene.get_system(prm["system"])
    sysinfo = GC.system_info(grains)
    ctx.info["system"] = sysinfo
    r = P.particle_radius(grains)
    s = 2 * r
    mu = (sysinfo.get("newton_mpm_material") or {}).get("mpm:friction")
    if mu is not None and getattr(grains, "is_fluid", True):
        mu = None  # a liquid has no angle of repose
    ref = math.degrees(math.atan(mu)) if mu is not None else None
    ref_lo, ref_hi = dp_mc_range_deg(mu) if mu is not None else (None, None)
    ctx.check(
        "reference_defined",
        mu is not None,
        "the backend has no internal-friction parameter for this granular system (PhysX: PBD grains with "
        "self_collision False); no angle-of-repose reference"
        if mu is None
        else {"mu": mu},
    )
    if mu is not None:
        pm = min(plate_mu) if isinstance(plate_mu, list) and plate_mu else None
        ctx.check(
            "plate_friction_ge_grain_friction", pm is not None and pm >= mu, {"plate_mu": plate_mu, "grain_mu": mu}
        )
    if prm["negative_control"] == "frictionless":
        from omnigibson.physics_backends.newton_backend import NewtonBackend

        ctx.info["negative_control"] = {"simulated_grain_friction": 0.0, "reference_mu": mu}
        NewtonBackend._GRANULAR_FRICTION = 0.0
    elif prm["negative_control"] != "none":
        raise ValueError(f"unknown negative_control {prm['negative_control']!r}")
    n_target = int(round(prm["pile_volume_m3"] / s**3))
    nb = int(prm["n_batches"])
    per = int(math.ceil(n_target / nb))
    # one batch: lattice cylinder of radius batch_radius, filled layer by layer from the bottom
    rb = prm["batch_radius"]
    g = th.arange(-rb + s / 2, rb, s)
    gx, gy = th.meshgrid(g, g, indexing="ij")
    layer = th.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    layer = layer[(layer**2).sum(dim=1) <= rb**2]
    n_layers = int(math.ceil(per / layer.shape[0]))
    tmpl = th.cat([th.cat([layer, th.full((layer.shape[0], 1), s / 2 + k * s)], dim=1) for k in range(n_layers)])[:per]
    ctx.info.update(
        {
            "particle_radius_m": r,
            "n_target": n_target,
            "per_batch": per,
            "batch_layers": n_layers,
            "reference_mu": mu,
            "atan_mu_deg": ref,
            "reference_range_deg": [ref_lo, ref_hi],
            "voxel_m": current_voxel(),
        }
    )

    dt = og.sim.get_sim_step_dt()
    every = max(1, int(round(prm["batch_every_s"] / dt)))
    pour_steps = every * nb
    n_steps = pour_steps + int(round(prm["settle_s"] / dt))
    gen = th.Generator().manual_seed(int(prm["seed"]))
    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = GC.make_rgb(ctx, prm, dt, (0.0, 0.0, z0 + 0.08), 1.3)
    step_ms, add_ms, nonfinite, count_err = [], [], 0, 0
    n_expected = 0
    p = th.zeros((0, 3))
    p_half = None
    # velocity invariant at the batch pours (TEST_PLAN P1): grains in free flight above the plate, out of reach of the new
    # batch, already falling >= 0.5 m/s (grains creeping on the pile are not in free flight), keep falling freely. With batches 0.25 s apart and a 3 cm drop (~2.3 steps of fall) no earlier grain is
    # usually still falling at a pour: then it is not measured (info)
    vchk = P.EventVelocityCheck(grains, dt, lambda q: q[:, 2] > z0 + 2 * r, min_particles=3, min_fall_speed=0.5)
    vchk.sample(p)
    ctx.begin_scoring()
    for st in range(n_steps):
        if st < pour_steps and st % every == 0:
            near = p[((p[:, 0] ** 2 + p[:, 1] ** 2) < (2 * rb) ** 2)] if p.shape[0] else p
            apex = max(z0, float(th.quantile(near[:, 2], 0.99)) + r) if near.shape[0] > 10 else z0
            jit = (th.rand(2, generator=gen) - 0.5) * s
            pos = tmpl.clone()
            pos[:, :2] += jit
            pos[:, 2] += apex + prm["drop_height"]
            t0 = time.perf_counter()
            grains.generate_particles(positions=pos, velocities=th.zeros_like(pos))
            add_ms.append(1000 * (time.perf_counter() - t0))
            n_expected += pos.shape[0]
        GC.timed_step(step_ms)
        p = P.positions(grains)
        vchk.sample(p, t=(st + 1) * dt)
        count_err = max(count_err, abs(p.shape[0] - n_expected))
        nonfinite = max(nonfinite, GC.nonfinite(p))
        if st == n_steps - 1 - int(round(0.5 / dt)):
            p_half = p.clone()
        rec.maybe(st, (st + 1) * dt, p, {"n": p.shape[0]})
        rgb.maybe(st)
    ctx.info["rgb_video"] = rgb.close()
    vm = vchk.metrics()
    vchk.close()
    n = p.shape[0]
    ctx.apparatus("all_batches_added", n_expected == per * nb, {"n": n, "expected": per * nb, "target": n_target})

    on_plate = p[:, 2] > z0 - 0.02
    cx, cy = float(p[on_plate, 0].median()), float(p[on_plate, 1].median())
    rr = th.sqrt((p[:, 0] - cx) ** 2 + (p[:, 1] - cy) ** 2)
    off = int((~on_plate).sum())
    rc, hs = surface_profile(p, z0, s, cx, cy, q=prm["surface_q"], mask=on_plate)
    fit = fit_flank_band(rc, hs, s, prm["fit_h_lo"], prm["fit_h_hi"]) or {}
    old_fit = fit_flank(rc, hs, s) or {}
    by_band = {f"{a:.1f}-{b:.1f}": (fit_flank_band(rc, hs, s, a, b) or {}).get("angle_deg") for a, b in SENS_BANDS}
    band_vals = [v for v in by_band.values() if v is not None]
    toe = fit.get("toe_r_m")
    H = float(th.quantile(p[on_plate, 2] - z0, 0.99))
    sectors = []
    az = th.atan2(p[:, 1] - cy, p[:, 0] - cx)
    for k in range(8):
        a0 = -math.pi + k * math.pi / 4
        m = on_plate & (az >= a0) & (az < a0 + math.pi / 4)
        rck, hsk = surface_profile(p, z0, s, cx, cy, q=prm["surface_q"], mask=m)
        fk = fit_flank_band(rck, hsk, s, prm["fit_h_lo"], prm["fit_h_hi"]) or {}
        sectors.append(fk.get("angle_deg"))
    sec = [x for x in sectors if x is not None]
    disp = None
    if p_half is not None and p_half.shape[0] == n:
        disp = (p - p_half).norm(dim=1)  # displacement over the last 0.5 s
    angle = fit.get("angle_deg")
    ctx.invariants = {"count_drift_max": count_err, "nonfinite_max": nonfinite}
    ctx.metrics = {
        "event_velocity_error_over_g_dt": vm["error_over_g_dt_max"],
        "event_velocity_check": vm,
        "angle_fit_deg": angle,
        "angle_minus_atan_mu_deg": (angle - ref) if (angle is not None and ref is not None) else None,
        # distance outside the DP->MC reference range [ref_lo, ref_hi] (0 inside it); 90 if no flank could be fitted
        # NaN when there is no reference: the run is INVALID (reference_defined), and a NaN keeps the gating metric
        # present (a missing gating metric is an ERROR in the judge)
        "angle_outside_range_deg": (max(0.0, ref_lo - angle, angle - ref_hi) if angle is not None else 90.0)
        if ref_lo is not None
        else float("nan"),
        "flank_width_voxels": ((fit["r_hi_m"] - fit["r_lo_m"]) / current_voxel())
        if (fit.get("r_hi_m") is not None and current_voxel())
        else None,
        "angle_by_band_deg": by_band,
        "angle_band_spread_deg": (max(band_vals) - min(band_vals)) if band_vals else None,
        "angle_radial_window_lsq_deg": old_fit.get("angle_deg"),
        "toe_inside_plate": bool(toe is not None and toe < L / 2 - 0.05),
        "angle_hr_deg": math.degrees(math.atan(H / toe)) if toe else None,
        "sector_angles_deg": sectors,
        "sector_angle_spread_deg": (max(sec) - min(sec)) if sec else None,
        "pile_height_m": H,
        "toe_radius_m": toe,
        "fit": fit,
        "max_radius_m": float(rr[on_plate].max()),
        "off_plate_fraction": off / n,
        "rest_speed_p95_m_s": float(th.quantile(disp, 0.95)) / 0.5 if disp is not None else None,
        "rest_speed_max_m_s": float(disp.max()) / 0.5 if disp is not None else None,
    }
    ctx.info["profile"] = {"r_m": rc, "surface_h_m": hs}
    ctx.perf = {**GC.perf(step_ms), "add_particles_ms_mean": sum(add_ms) / max(1, len(add_ms))}
    ctx.state_arrays = {"particles": p.numpy()}

    # profile plot: all particles (r, h), surface bins, fitted flank and the reference slope
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(rr[on_plate].numpy(), (p[on_plate, 2] - z0).numpy(), s=1, c="#bbbbbb", label="particles")
    ax.plot(rc, hs, "o-", ms=3, c="#2b7bba", label=f"surface (q={prm['surface_q']})")
    if fit.get("slope") is not None:
        xs = [fit["r_lo_m"], fit["r_hi_m"]]
        ax.plot(xs, [fit["intercept_m"] + fit["slope"] * x for x in xs], "r-", lw=2, label=f"fit {angle:.1f} deg")
        if ref_lo is not None:
            xm = sum(xs) / 2
            ym = fit["intercept_m"] + fit["slope"] * xm
            for a_, ls_ in ((ref_lo, "--"), (ref_hi, ":")):
                tr = math.tan(math.radians(a_))
                ax.plot(xs, [ym - tr * (x - xm) for x in xs], "k" + ls_, lw=1, label=f"reference bound {a_:.1f} deg")
    ax.set_xlabel("distance from pile axis [m]")
    ax.set_ylabel("height above plate [m]")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.set_title(f"G1 repose {prm['system']}  voxel={current_voxel()}  n={n}")
    fig.tight_layout()
    fig.savefig(ctx.out / "profile.png", dpi=110)
    plt.close(fig)

    from omnigibson.macros import gm

    title = f"G1 repose {prm['system']} {gm.PHYSICS_BACKEND} voxel={current_voxel()}"
    REC.render(
        rec,
        th.zeros(n, dtype=th.long),
        None,
        ctx.out,
        title,
        video=ctx.info.get("video", True),
        boxes=[{**pb, "color": "#8c564b"}],
        names=["grains", "", "", "", ""],
    )
