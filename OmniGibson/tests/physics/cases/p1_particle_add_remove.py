# Generated from physics_suite/cases/p1_particle_add_remove.py by tools/sync_to_repo.py; edit the source.
# source sha256: 76145ddc1ccc8afc
"""P1: adding or removing particles must not change the velocity of the OTHER particles (TEST_PLAN.md section 6, P1).

Requirement: faucets (ParticleSource), pouring emitters, drains (ParticleSink) and removers (ParticleRemover) add or
remove water particles while the rest of the water is moving. The particles that are not added or removed must keep
moving as before: a stream must keep falling, sloshing water must keep sloshing.

Scene: empty scene. A @block_n^3 block of water particles (spacing 3r, so they do not press on each other) is created at
rest with its bottom @block_z above the floor and falls freely. Mid-fall, at step @add_step, ONE particle is generated
3 m away (system.generate_particles), and at step @remove_step ONE particle of the block is removed
(system.remove_particles). Nothing else touches the system. Modelled on scratchpad repro_velocity_reset.py.

Measurement (_lib.particles.EventVelocityCheck, the same check the emitting / draining cases use): velocities of
the UNTOUCHED particles from positions, v_before = (p[s-1] - p[s-2]) / dt, v_after = (p[s] - p[s-1]) / dt (never the
velocity attribute, which PhysX does not update). In free flight v_after_z - v_before_z = -g dt exactly, so
    error = |median(dv_z) + g dt| / (g dt)
is 0 when velocities are kept, >= 1 when they are reset (a reset to rest at ~2 m/s gives dv_z ~ +1.5 m/s, error ~5).
Gate: error <= 0.5 (half the free-fall gain of one step) for the generate event (G1) and the remove event (G2); the
same estimate on a step pair without any event must give free fall too (G3: the measurement itself is sound).

Known (2026-12-03, scratchpad render_dep_HANDOFF.md): on PhysX every generate_particles / remove_particles resets the
velocity of ALL particles of the system (micro_particle_system.py:116-131 add_particles / :143-148 remove_particles
rewrite every position AND velocity from the USD `velocities` attribute, which PhysX never writes back because
simulator.py:378-380 sets /physics/updateVelocitiesToUsd = gm.ENABLE_HQ_RENDERING, False by default). Newton appends /
removes only the affected particles. The case tests OmniGibson as shipped: it does NOT enable updateVelocitiesToUsd.

@control (negative control):
    none           normal run
    zero_velocity  right after each event, the case itself sets every particle's velocity to 0 (Newton: the
                   instancer's particle_velocities setter writes the simulation state): an artificial reset that G1 / G2
                   must catch.
"""

import torch as th

from cases import _gm_common as GC
from _lib import particles as P
from _lib import scene as S
from _lib.case import case


@case(
    id="p1_particle_add_remove",
    family="F",
    layer="L0",
    priority="P0",
    requirement="Adding or removing particles (faucets, emitters, drains, removers) does not change the velocity of the "
    "other particles of the system: untouched water keeps falling / moving as before.",
    defaults={
        "block_n": 4,
        "block_z": 3.0,
        "add_step": 6,
        "remove_step": 12,
        "n_steps": 18,
        "control": "none",
        "rgb_every": 1,
        "rgb_elev": 15,
        "rgb_az": -90,
        "rgb_tint": False,
    },
)
def run(ctx):
    import omnigibson as og
    from omnigibson.macros import gm

    prm = ctx.params
    if prm["control"] not in ("none", "zero_velocity"):
        raise ValueError(f"unknown control {prm['control']!r}")
    a_step, r_step, n_steps = int(prm["add_step"]), int(prm["remove_step"]), int(prm["n_steps"])
    if not (3 <= a_step < r_step - 2 and r_step + 2 <= n_steps):
        raise ValueError("need 3 <= add_step < remove_step - 2 and remove_step + 2 <= n_steps (three samples per pair)")
    env = ctx.env = S.make_env()
    if gm.PHYSICS_BACKEND != "newton":
        # same scene-construction workaround as F0: og.sim.play() on PhysX fails without any dynamic rigid body
        S.add_box(env, "physx_view_dummy", (0.05, 0.05, 0.05), (3.0, 3.0, 0.025), fixed_base=False)
    water = env.scene.get_system("water")
    og.sim.play()
    S.step(2)
    dt = og.sim.get_sim_step_dt()
    rp = P.particle_radius(water)
    k = int(prm["block_n"])
    g = th.arange(k, dtype=th.float32) * 3 * rp
    X, Y, Z = th.meshgrid(g, g, g, indexing="ij")
    block = th.stack([X.flatten(), Y.flatten(), Z.flatten() + float(prm["block_z"])], dim=1)
    n_block = block.shape[0]
    water.generate_particles(positions=block, velocities=th.zeros_like(block))
    ctx.check("block_spawned", int(water.n_particles) == n_block, {"n": int(water.n_particles), "requested": n_block})
    far = th.tensor([[3.0, -3.0, float(prm["block_z"])]])  # the generated particle: 3 m from the block
    remove_idx = n_block - 1  # a block particle (the appended one has index n_block)

    # free-flight zone: well above the floor and away from the dummy cube (only block particles; the added one is
    # excluded by the index bookkeeping anyway)
    def zone(p):
        return (
            (p[:, 2] > 0.5)
            & ((p[:, 0] - block[:, 0].mean()).abs() < 1.0)
            & ((p[:, 1] - block[:, 1].mean()).abs() < 1.0)
        )

    # exclude_r=0: the removed particle moves with the block and the added one is 3 m away, so no particle shares
    # momentum with an event particle (the emitting cases use the default interaction range)
    chk = P.EventVelocityCheck(water, dt, zone, min_particles=n_block // 2, exclude_r=0.0)
    zs, ns, nonfinite, drift = [], [], 0, 0
    expected = n_block
    p = P.positions(water)
    hist = [p]
    chk.sample(p, t=0.0)
    # rendered video only with the `render` param (display only, no effect on the physics or the metrics)
    rgb = GC.make_rgb(
        ctx, prm, dt, (float(block[:, 0].mean()), float(block[:, 1].mean()), float(prm["block_z"]) - 0.4), 1.6
    )
    rgb.maybe(0)
    ctx.begin_scoring()
    for s in range(1, n_steps + 1):
        if s == a_step:
            water.generate_particles(positions=far, velocities=th.zeros_like(far))
            expected += 1
        if s == r_step:
            water.remove_particles(idxs=th.tensor([remove_idx]))
            expected -= 1
        if prm["control"] == "zero_velocity" and s in (a_step, r_step):
            inst = water.default_particle_instancer
            inst.particle_velocities = th.zeros((int(water.n_particles), 3))
        og.sim.step()
        p = P.positions(water)
        drift = max(drift, abs(int(p.shape[0]) - expected))
        nonfinite = max(nonfinite, int((~th.isfinite(p).all(dim=1)).sum()))
        chk.sample(p, t=s * dt)
        hist.append(p)
        rgb.maybe(s)
        zs.append(float(p[: n_block - 1, 2].mean()))  # block particles that are never removed
        ns.append(int(p.shape[0]))
    m = chk.metrics()
    chk.close()
    ctx.info["rgb_video"] = rgb.close()

    def pairs_at(step):  # pairs whose last sample is @step or @step + 1 (the event's effect lands in one of them)
        return [x for x in chk.pairs if round(x["t_s"] / dt) in (step, step + 1)]

    def err(step):
        xs = pairs_at(step)
        return max(x["error_over_g_dt"] for x in xs) if xs else P.NotMeasured(f"no judged pair at step {step}")

    # free fall on a pair WITHOUT any event (samples a_step-3 .. a_step-1): the estimate itself
    q0, q1, q2 = (
        hist[a_step - 3][: n_block - 1, 2].double(),
        hist[a_step - 2][: n_block - 1, 2].double(),
        hist[a_step - 1][: n_block - 1, 2].double(),
    )
    dv0 = float((((q2 - q1) - (q1 - q0)) / dt).median())
    gdt = P.GRAVITY * dt
    gen_pairs, rem_pairs = pairs_at(a_step), pairs_at(r_step)
    ctx.invariants = {"count_drift_max": drift, "nonfinite_max": nonfinite}
    ctx.metrics = {
        "generate_error_over_g_dt": err(a_step),
        "remove_error_over_g_dt": err(r_step),
        "no_event_error_over_g_dt": abs(dv0 + gdt) / gdt,
        "no_event_dv_z_m_s": dv0,
        "g_dt_m_s": gdt,
        "generate_pairs": gen_pairs,
        "remove_pairs": rem_pairs,
        # what a reader wants to see: fall speed of the untouched block just before / just after each event
        "fall_speed_generate_m_s": _before_after(zs, a_step, dt),
        "fall_speed_remove_m_s": _before_after(zs, r_step, dt),
        "event_check": m,
    }
    ctx.apparatus(
        "spy_saw_the_case_events",
        m["n_calls"]["add"] >= 1 and m["n_calls"]["remove"] >= 1 and m["bookkeeping_lost"] == 0,
        {"n_calls": m["n_calls"], "bookkeeping_lost": m["bookkeeping_lost"]},
    )
    ctx.info.update(
        {
            "particle_radius_m": rp,
            "dt_s": dt,
            "n_block": n_block,
            "add_step": a_step,
            "remove_step": r_step,
            "control": prm["control"],
            "series": {"z_mean_block_m": zs, "n": ns},
            "physx_update_velocities_to_usd": _usd_velocities_setting(),
        }
    )
    ctx.state_arrays = {"particles": p.numpy()}


def _before_after(zs, step, dt):
    """Fall speed (-dz/dt of the block mean) over the step before the event and over the step after it. zs[i] is the
    mean after step i + 1."""
    i = step - 1  # zs index of the sample right after the event step
    if i - 2 < 0 or i >= len(zs):
        return None
    return {
        "before": (zs[i - 2] - zs[i - 1]) / dt,
        "after": (zs[i - 1] - zs[i]) / dt,
        "free_fall_after": (zs[i - 2] - zs[i - 1]) / dt + P.GRAVITY * dt,
    }


def _usd_velocities_setting():
    try:
        import carb

        return bool(carb.settings.get_settings().get("/physics/updateVelocitiesToUsd"))
    except Exception as e:  # noqa: BLE001  informational only
        return repr(e)
