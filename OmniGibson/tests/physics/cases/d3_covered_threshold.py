# Generated from physics_suite/cases/d3_covered_threshold.py by tools/sync_to_repo.py; edit the source.
# source sha256: 5daa5d1b25f972cb
"""D3: Covered(obj, dust) at the particle-count threshold (TEST_PLAN.md section 6, D3).

What Covered computes for a visual particle system (omnigibson/object_states/covered.py, commit d9933a807):

    m.VISUAL_PARTICLE_THRESHOLD = 1                                                    # covered.py:15
    value = system.num_group_particles(group=obj.name) >= m.VISUAL_PARTICLE_THRESHOLD   # covered.py:67
    (False when the system has no particles at all or the object has no attachment group)

  - what is counted: the particles in the object's own attachment group (particles attached to the object), NOT
    particles of the system that merely lie on the object's surface, and not a fraction of the surface;
  - comparison: count >= threshold (a count, inclusive).

Scene: fixed breakfast_table (skczfi), plate (plate/iawoof) resting on it. Surface positions on the plate come from
OmniGibson's own sampler once (plate.states[Covered].set_value(dust, True), raycasts), then the plate's dust is
cleared. Distractor dust: @n_distractor particles attached to the TABLE on a ring 16 cm around the plate centre (same
system, other group: must not make the plate covered).
For each count k in {0, 1, T-1, T, T+1} (T = the threshold in force, sorted, unique) the plate's group is cleared and k
particles are attached at the first k sampled surface positions; Covered is read after 1 step and after @hold_steps
more steps.
@threshold ("default" or an int): an int overrides covered.m.VISUAL_PARTICLE_THRESHOLD in-process (repo untouched), to
check that
the rule is a count >= T for T > 1 too.

Truth (independent of Covered's code path): n_on_plate = number of dust particles of the system (any group) whose
centre lies on the plate (inside its AABB in x/y, within its AABB z range + 1 cm); truth = n_on_plate >= T.
Metrics: mismatches (G: 0), checks, per-k table.
Negative control @expect_offset=1: the expectation is computed with T+1 (off by one), so k = T must mismatch: FAIL.
"""

import torch as th

from _lib import dust as D
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

PLATE = ("plate", "iawoof")
PALETTE = ["#ff7f0e", "#7f7f7f"]
NAMES = ["plate dust", "table dust (distractor)"]


@case(
    id="d3_covered_threshold",
    family="D",
    layer="L3",
    priority="P1",
    requirement="Covered(obj, dust) is True exactly when at least VISUAL_PARTICLE_THRESHOLD dust particles sit on obj.",
    defaults={
        "threshold": "default",
        "expect_offset": 0,
        "n_distractor": 8,
        "distractor_r": 0.16,
        "hold_steps": 10,
        "settle_s": 1.0,
        "system": "dust",
        "rgb_every": 1,
        "rgb_elev": 50,
        "rgb_az": -60,
    },
)
def run(ctx):
    import math

    import omnigibson as og
    import omnigibson.object_states.covered as covered_mod
    from omnigibson.object_states import Covered

    prm = ctx.params
    T_default = covered_mod.m.VISUAL_PARTICLE_THRESHOLD
    if str(prm["threshold"]) not in ("default", "None"):
        with covered_mod.m.unlocked():  # the macro dict is locked after its first read
            covered_mod.m.VISUAL_PARTICLE_THRESHOLD = int(prm["threshold"])
    T = int(covered_mod.m.VISUAL_PARTICLE_THRESHOLD)
    ctx.info["threshold"] = {"default": T_default, "in_force": T, "definition": "num_group_particles >= threshold"}
    env = ctx.env = S.make_env()
    sup = RG.add_support(env, "table")
    table = sup.pop("_obj")
    top = sup["top_z_m"]
    cx, cy = sup["center_xy"]
    plate = S.add_object(env, "plate", *PLATE, position=(3.0, 3.0, 0.5))
    S.place_on(plate, top, (cx, cy), gap=0.003)
    og.sim.play()
    dt = og.sim.get_sim_step_dt()
    for _ in range(int(round(prm["settle_s"] / dt))):
        og.sim.step()
    sysm = D.system(env, prm["system"])

    # surface positions from OmniGibson's sampler (raycasts against the plate), then clear
    covered_mod_max = covered_mod.m.MAX_VISUAL_PARTICLES
    ok = plate.states[Covered].set_value(sysm, True)
    og.sim.step()
    names_s = D.group_names(sysm, plate)
    wp = D.world_poses(sysm)
    surf_p = [wp[n][0] for n in names_s]
    surf_q = [wp[n][1] for n in names_s]
    need = max(T + 1, 0)
    ctx.check(
        "surface_positions_sampled",
        bool(ok) and len(surf_p) >= need,
        {"set_value": bool(ok), "sampled": len(surf_p), "needed": need, "max_samples": covered_mod_max},
    )
    group = sysm.get_group_name(obj=plate)
    sysm.remove_all_group_particles(group=group)
    og.sim.step()
    ctx.check(
        "plate_cleared", sysm.num_group_particles(group=group) == 0, {"left": sysm.num_group_particles(group=group)}
    )

    # distractor dust on the table around the plate
    pc = plate.get_position_orientation()[0].float().cpu()
    ring = [
        [
            float(pc[0]) + prm["distractor_r"] * math.cos(2 * math.pi * i / max(1, prm["n_distractor"])),
            float(pc[1]) + prm["distractor_r"] * math.sin(2 * math.pi * i / max(1, prm["n_distractor"])),
            top + 0.0005,
        ]
        for i in range(prm["n_distractor"])
    ]
    dist_names = D.add_particles(sysm, table, ring)
    og.sim.step()
    lo, hi = [t.float().cpu() for t in plate.aabb]
    ctx.info["plate_aabb"] = [lo.tolist(), hi.tolist()]

    def n_on_plate():
        w = D.world_positions(sysm)
        if not w:
            return 0
        P = th.stack(list(w.values()))
        m = (
            (P[:, 0] > lo[0])
            & (P[:, 0] < hi[0])
            & (P[:, 1] > lo[1])
            & (P[:, 1] < hi[1])
            & (P[:, 2] > lo[2] - 0.005)
            & (P[:, 2] < hi[2] + 0.01)
        )
        return int(m.sum())

    dist_on_plate = n_on_plate()
    ctx.check(
        "distractors_off_plate",
        dist_on_plate == 0 and len(dist_names) == prm["n_distractor"],
        {"distractors": len(dist_names), "on_plate": dist_on_plate},
    )

    rgb = RGB.RGBRecorder(ctx.out / "rgb.mp4", fps=2, every=prm["rgb_every"], tint=False)
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    r = prm["distractor_r"] + 0.05
    ctx.info["camera"] = D.aim_box(
        rgb,
        [float(pc[0]) - r, float(pc[1]) - r, top],
        [float(pc[0]) + r, float(pc[1]) + r, top + 0.05],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
    )
    rec = REC.FrameRecorder(1)
    counts = sorted({c for c in (0, 1, T - 1, T, T + 1) if c >= 0})
    T_expect = T + int(prm["expect_offset"])
    table_rows, mism, checks, s = [], 0, 0, 0
    nonfin = 0
    n_frame = prm["n_distractor"] + max(counts)
    for k in counts:
        sysm.remove_all_group_particles(group=group)
        D.add_particles(sysm, plate, th.stack(surf_p[:k]) if k else [], th.stack(surf_q[:k]) if k else None)
        row = {"k": k, "group_count": None, "n_on_plate": None, "truth": None, "covered": []}
        for j, n_steps in enumerate((1, prm["hold_steps"])):
            for _ in range(n_steps):
                og.sim.step()
                s += 1
            gc = sysm.num_group_particles(group=group)
            nop = n_on_plate()
            truth = nop >= T_expect
            cov = bool(plate.states[Covered].get_value(sysm))
            mism += int(cov != truth)
            checks += 1
            row.update({"group_count": gc, "n_on_plate": nop, "truth": truth})
            row["covered"].append(cov)
        rgb.maybe(0, force=True)
        w = D.world_positions(sysm)
        P = th.stack(list(w.values())).float() if w else th.zeros((0, 3))
        nonfin += int((~th.isfinite(P)).any(dim=1).sum()) if len(P) else 0
        is_plate = th.tensor([n not in set(dist_names) for n in w], dtype=th.bool)
        Pp = th.cat([P[is_plate], P[~is_plate]]) if len(P) else P
        pad = th.full((n_frame - Pp.shape[0], 3), float("nan"))
        rec.maybe(
            s, s * dt, th.cat([Pp[: int(is_plate.sum())], pad, Pp[int(is_plate.sum()) :]]), extra={"k": k}, force=True
        )
        table_rows.append(row)
    ctx.info["rgb_video"] = rgb.close()
    ctx.invariants = {"nonfinite_max": nonfin}
    ctx.metrics = {
        "threshold": T,
        "threshold_expected": T_expect,
        "counts": counts,
        "checks": checks,
        "distractors": len(dist_names),
    }
    ctx.predicates = {"mismatches": mism, "per_count": table_rows}
    from omnigibson.macros import gm

    col = th.cat([th.zeros(max(counts), dtype=th.long), th.ones(prm["n_distractor"], dtype=th.long)])
    tb = S.box_bounds(table)
    REC.render(
        rec,
        col,
        None,
        ctx.out,
        f"D3 Covered threshold T={T}  {gm.PHYSICS_BACKEND}",
        video=ctx.info.get("video", True),
        boxes=[{"lo": [*tb["lo"][:2], top - 0.02], "hi": tb["hi"], "color": "#8c564b"}],
        palette=PALETTE,
        names=NAMES,
    )
