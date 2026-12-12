# Generated from physics_suite/cases/f5_water_weight.py by tools/sync_to_repo.py; edit the source.
# source sha256: 9581b468bc8ae8d0
"""F5: is the weight of the water passed on to the container? (TEST_PLAN.md section 6, F5).

Scene: empty scene; stockpot/dcleem (non-fixed) resting on a fixed narrow pedestal (box @pedestal_width square, top at
@pedestal_height; anything leaking through the base falls clear of it, as in F1 support=pedestal). A handful of
'reference' water particles (@n_ref) rest on the floor 1 m away from the start, so the scene has a fluid (on Newton:
the MPM coupling and the raw collision meshes Newton uses for fluid scenes) during BOTH measurements.
PhysX: the pot is woken before every step (a sleeping body reports no contacts).

Force (cases/_fluid_backend.SupportForce): the signed vertical contact force ON the pot BY the pedestal, summed over
their contacts and sampled after EVERY physics substep; Newton: MuJoCo's rigid contact forces, PhysX: the contact
force matrix of OmniGibson's RigidContactAPI view. Averaged over:
    F_empty  @window_s before the water is added (apparatus rule A:empty_force_matches_pot_weight: positive and
             within 10% of m_pot g; it checks the force read-out, and is measured after scoring began)
    F_full   @window_s after @settle_s (5 s) with the water in
Water carried: particles inside the pot's interior region (Container.region: OmniGibson's interior test, what Filled
uses, widened horizontally by r) PLUS water whose centre is in the pot's base (below the interior floor, at or above
the pot's bottom, within the footprint: it sank into the base collider and still loads the pot, review M6), averaged
over the window; water that fell off is not carried. Times the
particle mass rho (2r)^3 with rho the backend's water density (1000 kg/m^3 on both; on Newton equal to
Model.particle_mass, reported as info).
    G1  weight_ratio = (F_full - F_empty) / (m_carried g) in [0.95, 1.05]  (PhysX: G1p, strict xfail: OmniGibson
        sets MassAPI density 1000 on the PhysX particle set, and PhysX turns it into a particle mass with its own
        particle volume, measured ~0.24 rho (2r)^3; the particle mass PhysX applies is not readable through
        OmniGibson, so G1p cannot be validated against it: implied_over_declared_particle_mass is I5)
    G3  weight_ratio >= 0.1: the water pushes on the pot at all (catches the negative control on every backend)
    G2  the water is at rest during the window: (max - min of n_carried over the window) / n_carried(start) <= 1% (a
        pot that is still draining carries a changing load, and seeping water adds momentum flux, review F5-1)

Negative control (@water_place = floor): the same water is generated on the floor beside the pedestal, so the pot
carries none of it, while the reference mass stays 'the water the experiment added' (m = n_added rho (2r)^3, the
bug being simulated is a coupling that drops the water's weight). The ratio is ~0: G1 must FAIL.
"""

import time

import torch as th

from cases import _fluid_backend as FB
from _lib import particles as P
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import NotMeasured, case

G = 9.81


@case(
    id="f5_water_weight",
    family="F",
    layer="L2",
    priority="P1",
    requirement="Two-way coupling: the water's weight shows up in the force the container's support carries "
    "(manipulation and stability depend on it).",
    defaults={
        "container": "stockpot",
        "fill": 0.5,
        "pedestal_height": 0.4,
        "pedestal_width": 0.12,
        "window_s": 2.0,
        "settle_s": 5.0,
        "pre_s": 1.0,
        "n_ref": 8,
        "water_place": "pot",
        "pedestal_fixed": True,
        "pedestal_mass_kg": 20.0,
        "frame_every": 3,
        "rgb_every": 2,
        "rgb_elev": 50,
        "rgb_az": -60,
        "rgb_tint": True,
    },
)
def run(ctx):
    import omnigibson as og

    prm = ctx.params
    if prm["water_place"] not in ("pot", "floor"):
        raise ValueError("water_place must be pot or floor")
    env = ctx.env = S.make_env()
    pot = S.add_object(env, "container", "stockpot", "dcleem", position=(0.0, 0.0, 0.3), abilities={"fillable": {}})
    w, h = prm["pedestal_width"], prm["pedestal_height"]
    ped = S.add_box(env, "pedestal", (w, w, h), (0.0, 0.0, h / 2), fixed_base=bool(prm["pedestal_fixed"]))
    S.place_on(pot, h, (0.0, 0.0))
    water = env.scene.get_system("water")
    og.sim.play()
    if not prm["pedestal_fixed"]:  # a heavy free box standing on the floor
        ped.root_link.mass = float(prm["pedestal_mass_kg"])
    if FB.backend_name() == "physx":
        # sleep threshold 0: a sleeping body reports no contacts. (The setter opens og.sim.editing_usd() itself;
        # _lib.rigid.set_physx_sleep wraps it in a second one, which asserts.)
        pot.sleep_threshold = 0.0
        ctx.info["physx_sleep_threshold"] = float(pot.sleep_threshold)
    rp = P.particle_radius(water)
    s = 2 * rp
    k = max(1, int(prm["n_ref"]))
    ref = th.tensor([[1.0 + (i % 4) * s, 1.0 + (i // 4) * s, rp] for i in range(k)], dtype=th.float32)
    water.generate_particles(positions=ref, velocities=th.zeros_like(ref))
    S.settle(pot, ctx, max_steps=150, name="pot_settled")
    c = S.Container(pot)
    ctx.info["container"] = c.geometry()
    bounds = S.box_bounds(ped)
    ctx.check("pot_on_pedestal", abs(c.z_bot - h) < 0.01, {"bottom_minus_pedestal_top_m": c.z_bot - h})
    sf = FB.SupportForce(pot, ped)
    m_pot = float(pot.mass)
    dt = og.sim.get_sim_step_dt()
    ctx.begin_scoring()

    rec = REC.FrameRecorder(prm["frame_every"])
    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4",
        fps=max(1, round(1 / (dt * prm["rgb_every"]))),
        every=prm["rgb_every"],
        tint=prm["rgb_tint"],
    )
    target = (c.cx + (0.3 if prm["water_place"] == "floor" else 0.0), c.cy, c.z_bot + 0.3 * (c.z_rim - c.z_bot))
    rgb.aim(
        RGB.orbit_eye(
            target,
            distance=3.4 * c.R + 0.35 + (0.4 if prm["water_place"] == "floor" else 0.0),
            azimuth_deg=prm["rgb_az"],
            elevation_deg=prm["rgb_elev"],
        ),
        target,
    )
    series = {"t": [], "force_n": [], "n_in": []}
    st = {"s": 0, "n_expect": k, "drift": 0, "nonfinite": 0}

    def run_window(seconds, label, n_w=0):
        fs, ns = [], []
        sf.take()
        for _ in range(int(round(seconds / dt))):
            sf.wake()
            og.sim.step()
            f = sf.take()
            fm = sum(f) / len(f) if f else None
            p = P.positions(water)
            st["drift"] = max(st["drift"], abs(int(p.shape[0]) - st["n_expect"]))
            st["nonfinite"] = max(st["nonfinite"], int((~th.isfinite(p).all(dim=1)).sum()))
            n_in = n_carried(p[k:]) if n_w else None
            if n_w and trk["t"] is not None:
                trk["t"].update(p[k:])
                trk["leak_max"] = max(trk["leak_max"], trk["t"].lost_count())
            series["t"].append(st["s"] * dt)
            series["force_n"].append(fm)
            series["n_in"].append(n_in)
            fs.extend(f)
            ns.append(n_in)
            if n_w:
                rec.maybe(st["s"], st["s"] * dt, p[k:], {"phase": label, "F": f"{fm:.2f} N" if fm is not None else "-"})
            rgb.maybe(st["s"])
            st["s"] += 1
        return fs, ns

    trk = {"t": None, "leak_max": 0}  # ExitTracker of the added water (leak COUNT, G4)

    def n_carried(pw):
        """(interior, base) counts: interior region (band r) + centres in the pot's base within the footprint."""
        pr = c.to_ref(pw)
        r, z, inside, _, _ = c.region(pr, rp)
        base = ~inside & (r < c.R) & (z < c.floor_at(pr)) & (z >= c.z_bot)
        return int(inside.sum()), int(base.sum())

    run_window(prm["pre_s"], "empty")
    f_empty, _ = run_window(prm["window_s"], "empty")
    fe = sum(f_empty) / len(f_empty) if f_empty else float("nan")
    ctx.apparatus(
        "empty_force_matches_pot_weight",
        fe > 0 and abs(fe / (m_pot * G) - 1) < 0.1,
        {"F_empty_n": fe, "m_pot_g_n": m_pot * G, "ratio": fe / (m_pot * G), "n_samples": len(f_empty)},
    )

    pts, achieved = P.fill_container_lattice(c, water, prm["fill"])
    if prm["water_place"] == "floor":  # same lattice, moved onto the floor beside the pedestal
        pts = pts - th.tensor([c.cx, c.cy, float(c.inner_lo[2])]) + th.tensor([c.cx + 0.45, c.cy, rp + 0.002])
    water.generate_particles(positions=pts, velocities=th.zeros_like(pts))
    n_w = int(pts.shape[0])
    st["n_expect"] = n_w + k
    trk["t"] = P.ExitTracker(c, particle_radius=rp)
    trk["t"].update(pts.float())  # spawn positions before the first step
    t0 = time.perf_counter()
    run_window(prm["settle_s"], "settling", n_w)
    f_full, n_in = run_window(prm["window_s"], "full", n_w)
    wall = time.perf_counter() - t0
    sf.close()
    ctx.info["rgb_video"] = rgb.close()

    rho = FB.water_density(water)
    m_p = rho * P.particle_volume(water)
    extra = {}
    if FB.backend_name() == "newton":
        try:
            backend = og.sim.physics_backend
            pm = backend._model.particle_mass.numpy()
            start, end = next(iter(backend._path_fluid_particle_map.values()))
            extra["newton_model_particle_mass_kg"] = float(pm[start + k : end].mean())
        except Exception as e:  # noqa: BLE001
            extra["newton_model_particle_mass_kg"] = repr(e)
    ff = sum(f_full) / len(f_full) if f_full else float("nan")
    n_int = [a for a, _ in n_in]
    n_car = [a + b for a, b in n_in]
    nin = sum(n_car) / len(n_car)
    nin_int = sum(n_int) / len(n_int)
    m_in = nin * m_p
    m_ref = m_in if prm["water_place"] == "pot" else n_w * m_p
    p = P.positions(water)
    ctx.invariants = {"count_drift_max": st["drift"], "nonfinite_max": st["nonfinite"]}
    q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))] if xs else None  # noqa: E731
    ctx.metrics = {
        # no water left in the pot: not measured (G1 / G3 fail as not measured)
        "weight_ratio": (ff - fe) / (m_ref * G) if m_ref > 0 else NotMeasured("no water carried by the pot"),
        "weight_ratio_unmeasured": not m_ref > 0,
        "weight_ratio_interior_only": (
            (ff - fe) / (nin_int * m_p * G) if nin_int > 0 and prm["water_place"] == "pot" else None
        ),
        "weight_ratio_all_particles": (ff - fe) / (n_w * m_p * G),
        "implied_particle_mass_kg": (ff - fe) / (G * nin) if nin > 0 else None,
        "implied_over_declared_particle_mass": ((ff - fe) / (G * nin)) / m_p if nin > 0 else None,
        "in_pot_change_window_fraction": (
            (max(n_car) - min(n_car)) / n_car[0]
            if n_car and n_car[0]
            else NotMeasured("no water carried at the window start")
        ),
        "in_base_fraction_window": (sum(b for _, b in n_in) / len(n_in)) / n_w,
        "F_empty_n": fe,
        "F_full_n": ff,
        "F_full_p05_p95_n": [q(f_full, 0.05), q(f_full, 0.95)],
        "F_empty_over_m_pot_g": fe / (m_pot * G),
        "m_pot_kg": m_pot,
        "m_water_inside_kg": m_in,
        "m_water_reference_kg": m_ref,
        "m_water_total_kg": n_w * m_p,
        "m_particle_kg": m_p,
        "water_density_kg_m3": rho,
        "in_pot_fraction_window": nin / n_w,
        "leak_fraction_end": 1 - n_car[-1] / n_w,
        "leak_count_max": trk["leak_max"],  # G4: water out of the pot's interior (any path), max over settle + window
        "leak_buckets_end": trk["t"].buckets(),
        "force_samples": {"empty": len(f_empty), "full": len(f_full)},
        **extra,
    }
    ctx.perf = {"ms_per_step_mean": 1000 * wall / max(1, int(round((prm["settle_s"] + prm["window_s"]) / dt)))}
    ctx.info.update(
        {
            "series": series,
            "n_particles": n_w,
            "true_fill_fraction": achieved,
            "particle_radius_m": rp,
            "support": {"type": "pedestal", "bounds": bounds},
            "physx_asleep_end": RG.asleep_report([pot]),
        }
    )
    ctx.state_arrays = {"particles": p.numpy()}
    inside = c.inside_mask(p[k:], band=rp)
    col = th.where(inside, th.tensor(0), th.tensor(1))
    REC.render(
        rec,
        col,
        c,
        ctx.out,
        f"F5 water weight fill={prm['fill']} place={prm['water_place']} "
        f"ratio={ctx.metrics['weight_ratio'] if ctx.metrics['weight_ratio_unmeasured'] else round(ctx.metrics['weight_ratio'], 3)}",
        video=ctx.info.get("video", True),
        boxes=[{**bounds, "color": "#8c564b"}],
        names=["in pot", "not in pot", "-", "-", "-"],
    )
