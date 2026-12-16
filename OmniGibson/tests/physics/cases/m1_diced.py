# Generated from physics_suite/cases/m1_diced.py by tools/sync_to_repo.py; edit the source.
# source sha256: eb9feb32dbbbc8d7
"""M1 macro particles at rest in a bowl (TEST_PLAN.md section 6, M1).

Requirement: diced food (diced__apple etc., macro physical particles, 8% of tasks) sits in a container without
particles appearing / vanishing, with positive masses (#2065 reported negative masses) and without creeping.

Backends: each macro physical particle is a separate rigid body prim under <system>/particles with
UsdPhysics.MassAPI density = particle_density. Newton imports them as extra bodies (_ParticleImportRoot) and clamps
every body mass <= 0 to MIN_MASS = 1e-4 kg after finalize (newton_backend.py), so a negative mass shows up there as
exactly 1e-4 (metrics.n_mass_clamped); PhysX computes the mass itself (read through the system's rigid body view).

Masses (review M1-1: reading only the simulated mass is tautological on Newton, the clamp hides the bug):
    derived   particle_density x SIGNED volume of the particle mesh x scale^3, per particle, from the authored USD
              (an inverted mesh or a negative density gives a negative mass here, before any engine clamp)
    simulated the live engine's body mass and inertia (Newton model.body_mass / body_inertia; PhysX view)
G1 needs both positive for every particle at the start and the end; G2 no Newton clamp; inertia eigenvalues > 0 is
G3.

Scene: empty scene, @container (default big_bowl = bowl/byzaxy, 30 cm, so every die starts inside; the conftest
bowl/ajzltc holds only 7 dice of r = 1.3 cm) non-fixed on the floor. @n_particles particles on a cubic lattice
(spacing @spacing_factor x diameter) inside the interior from the bottom up, dropping points whose die sphere would
overlap the container's collision mesh (geometric clearance, same set on both backends), identity orientation (random
orientations would make reruns differ), zero velocity. Settled = the first time after 0.5 s that the p95 particle
displacement over 0.25 s is below @settle_speed (net displacement / window, TEST_PLAN 4.6c), at most @settle_max_s.
Wait @duration.

Metrics: count (system.n_particles, pose rows) every step; drift of every particle from its settled position to the
end (max, p95); speed over the last 5 s as net displacement per 0.25 s window (p95 over particles, max over windows);
particles that left the container (ExitTracker buckets).

@negative_control:
    none              (default)
    negative_density  particle 0 gets MassAPI density = -particle_density before the engine builds it (what #2065
                      looks like). G1 and/or G2 must FAIL.
"""

import torch as th

from cases import _gm_common as GC
from _lib import particles as P
from _lib import recorder as REC
from _lib import scene as S
from _lib.case import NotMeasured, case

CONTAINERS = {"bowl": ("bowl", "ajzltc"), "big_bowl": ("bowl", "byzaxy"), "stockpot": ("stockpot", "dcleem")}


def _sim_masses(system):
    """{prim_path: (mass, min inertia eigenvalue)} from the live engine; values None if unavailable."""
    import omnigibson as og

    backend = og.sim.physics_backend
    paths = [prim.prim_path for prim in system.particles.values()]
    out = {p: (None, None) for p in paths}
    try:
        if hasattr(backend, "_path_body_map") and hasattr(backend, "_model"):  # Newton
            from omnigibson.physics_backends.newton_backend import _wp_to_torch

            backend.ensure_model_current()
            bm = _wp_to_torch(backend._model.body_mass).detach().cpu()
            bi = _wp_to_torch(backend._model.body_inertia).detach().cpu().reshape(-1, 3, 3)
            for p in paths:
                idx = backend._path_body_map.get(p)
                if idx is not None:
                    out[p] = (float(bm[idx]), float(th.linalg.eigvalsh(bi[idx].double()).min()))
        else:  # PhysX: tensor rigid body view over the particles, same order as system.particles
            view = system.particles_view
            m = view.get_masses().detach().cpu().reshape(-1)
            inert = view.get_inertias().detach().cpu().reshape(-1, 3, 3)
            for i, p in enumerate(view.prim_paths if hasattr(view, "prim_paths") else paths):
                out[p] = (float(m[i]), float(th.linalg.eigvalsh(inert[i].double()).min()))
    except Exception as e:  # noqa: BLE001
        out["_error"] = repr(e)
    return out


def _derived_masses(system):
    """{prim_path: density x signed mesh volume x scale^3} from the authored USD of each particle prim."""
    from pxr import UsdPhysics

    vol = GC.mesh_volume(system.particle_object)
    out = {}
    for prim in system.particles.values():
        try:
            dens = UsdPhysics.MassAPI(prim.prim).GetDensityAttr().Get()
            sc = prim.scale.cpu() if hasattr(prim.scale, "cpu") else th.as_tensor(prim.scale)
            out[prim.prim_path] = (
                float(dens) * vol * float(sc.prod()) if (vol is not None and dens is not None) else None
            )
        except Exception:  # noqa: BLE001
            out[prim.prim_path] = None
    return out


@case(
    id="m1_diced",
    family="M",
    layer="L0",
    priority="P2",
    requirement="Diced food (macro particles) in a bowl: count conserved, all masses positive (#2065), no creep.",
    defaults={
        "system": "diced__apple",
        "container": "big_bowl",
        "n_particles": 20,
        "spacing_factor": 1.15,
        "duration": 30.0,
        "settle_speed": 0.002,
        "settle_max_s": 5.0,
        "frame_every": 4,
        "pred_every_s": 0.5,
        "rgb_every": 2,
        "rgb_elev": 45,
        "rgb_az": -60,
        "rgb_tint": False,
        "negative_control": "none",
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.object_states import Contains

    prm = ctx.params
    cat, model = CONTAINERS[prm["container"]]
    env = ctx.env = S.make_env()
    from pxr import UsdPhysics  # only after Kit has started (importing pxr before the app loads the wrong USD libs)

    obj = S.add_object(env, "container", cat, model, position=(0.0, 0.0, 0.3), abilities={"fillable": {}})
    og.sim.play()
    S.settle(obj, ctx, max_steps=150, name="container_settled")
    c = S.Container(obj)
    ctx.info["container"] = {**c.geometry(), "model": f"{cat}/{model}"}

    system = env.scene.get_system(prm["system"])
    ctx.info["system"] = GC.system_info(system)
    rad = float(system.particle_radius)
    n = int(prm["n_particles"])
    spawn = {}
    # raises if the container is too small; a die whose sphere overlaps the wall's collision mesh is not used (M8)
    pts = GC.lattice_in_container(c, n, prm["spacing_factor"] * 2 * rad, clear_radius=rad, info=spawn)
    ctx.info["spawn"] = spawn
    quat = th.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)
    system.generate_particles(positions=pts.to(og.sim.device), orientations=quat.to(og.sim.device))
    tracker = P.ExitTracker(c, particle_radius=rad)
    tracker.update(pts.float())  # spawn positions, BEFORE the first step (framework API)
    if prm["negative_control"] == "negative_density":
        prim0 = next(iter(system.particles.values()))
        with og.sim.editing_usd():
            UsdPhysics.MassAPI(prim0.prim).GetDensityAttr().Set(-float(system.particle_density))
        ctx.info["negative_control"] = {"particle": prim0.prim_path, "density": -float(system.particle_density)}
        if hasattr(og.sim.physics_backend, "_macro_particles_dirty"):  # Newton: rebuild so the body reads it
            og.sim.physics_backend._macro_particles_dirty = True
    elif prm["negative_control"] != "none":
        raise ValueError(f"unknown negative_control {prm['negative_control']!r}")
    og.sim.step()
    p = P.positions(system)
    ctx.check(
        "all_particles_spawned",
        system.n_particles == n and p.shape[0] == n,
        {"n_particles": system.n_particles, "pose_rows": int(p.shape[0]), "requested": n},
    )
    ctx.check("generated_inside_interior", bool(c.in_volume(pts).all()), {"n_inside": int(c.in_volume(pts).sum())})

    derived = _derived_masses(system)
    sim0 = _sim_masses(system)
    ctx.info.update(
        {
            "particle_radius_m": rad,
            "n_particles": n,
            "template_mesh_signed_volume_m3": GC.mesh_volume(system.particle_object),
            "derived_masses": derived,
            "sim_masses_start": sim0,
        }
    )

    dt = og.sim.get_sim_step_dt()
    n_steps = int(round(prm["duration"] / dt))
    ctx.begin_scoring()
    win = max(1, int(round(0.25 / dt)))
    last_window = int(round(5.0 / dt))
    pred_every = max(1, int(round(prm["pred_every_s"] / dt)))
    rec = REC.FrameRecorder(prm["frame_every"])
    target = (c.cx, c.cy, c.z_bot + 0.4 * (c.z_rim - c.z_bot))
    rgb = GC.make_rgb(ctx, prm, dt, target, 3.2 * c.R + 0.25)
    count_drift, nonfinite, step_ms = 0, 0, []
    p_settled, t_settled = None, None
    hist = []  # positions every step (cpu) for windowed displacement; n x 3 floats, small
    max_drift = th.zeros(n)
    speed_last = []  # p95 over particles of |p(t) - p(t - 0.25 s)| / 0.25 s, last 5 s
    series = {"t": [], "contains": [], "n": [], "max_drift_mm": []}
    for st in range(n_steps):
        GC.timed_step(step_ms)
        p = P.positions(system)
        count_drift = max(count_drift, abs(p.shape[0] - n), abs(system.n_particles - n))
        if p.shape[0] != n:
            break
        nonfinite = max(nonfinite, GC.nonfinite(p))
        tracker.update(p)
        hist.append(p)
        t = (st + 1) * dt
        if len(hist) > win:
            disp = (p - hist[-1 - win]).norm(dim=1)
            v95 = float(th.quantile(disp, 0.95)) / (win * dt)
            if p_settled is None and ((t >= 0.5 and v95 < prm["settle_speed"]) or t >= prm["settle_max_s"]):
                p_settled, t_settled = p.clone(), t
            if st >= n_steps - last_window and p_settled is not None:  # only after settling (short runs)
                speed_last.append(v95)
            hist = hist[-win - 1 :]
        if p_settled is not None:
            max_drift = th.maximum(max_drift, (p - p_settled).norm(dim=1))
        if st % pred_every == 0 or st == n_steps - 1:
            series["t"].append(t)
            series["contains"].append(bool(obj.states[Contains].get_value(system)))
            series["n"].append(int(system.n_particles))
            series["max_drift_mm"].append(1000 * float(max_drift.max()))
        rec.maybe(st, t, p)
        rgb.maybe(st)
    ctx.info["rgb_video"] = rgb.close()

    sim1 = _sim_masses(system)
    sm = [v[0] for k, v in list(sim0.items()) + list(sim1.items()) if k != "_error"]
    ie = [v[1] for k, v in list(sim0.items()) + list(sim1.items()) if k != "_error"]
    dm = list(derived.values())
    b = tracker.buckets()
    ctx.invariants = {"count_drift_max": count_drift, "nonfinite_max": nonfinite}
    ctx.metrics = {
        "n_start": n,
        "n_end": int(system.n_particles),
        "derived_mass_min_kg": min(dm) if dm and None not in dm else None,
        "sim_mass_min_kg": min(sm) if sm and None not in sm else None,
        "sim_mass_max_kg": max(sm) if sm and None not in sm else None,
        "inertia_min_eig": min(ie) if ie and None not in ie else None,
        # G1: every particle has a positive derived AND simulated mass (start and end); a missing value counts as bad
        "masses_positive": bool(dm and sm and None not in dm and None not in sm and min(dm) > 0 and min(sm) > 0),
        "n_mass_nonpositive": sum(1 for m in dm + sm if m is None or m <= 0),
        "n_mass_clamped": sum(1 for m in sm if m is not None and abs(m - 1e-4) < 1e-9),
        "inertia_positive": bool(ie and None not in ie and min(ie) > 0),
        "settled_at_s": t_settled,
        "max_drift_mm": 1000 * float(max_drift.max()),
        "p95_drift_mm": 1000 * float(th.quantile(max_drift, 0.95)),
        "speed_last5s_p95_mm_s": 1000 * max(speed_last)
        if speed_last
        else NotMeasured("no settled window in the last 5 s"),
        "buckets": b,
        "out_of_container": n - b["in_pot"],
    }
    ctx.info["sim_masses_end"] = sim1
    ctx.predicates = {
        "contains_true_fraction": sum(series["contains"]) / len(series["contains"]),
        "contains_flips": GC.flips(series["contains"]),
    }
    ctx.info["series"] = series
    ctx.perf = GC.perf(step_ms)
    ctx.state_arrays = {"particles": p.numpy()}
    from omnigibson.macros import gm

    title = f"M1 {prm['system']} x{n} in {cat}/{model} {gm.PHYSICS_BACKEND}"
    REC.render(rec, tracker.colour_index(), c, ctx.out, title, video=ctx.info.get("video", True))
