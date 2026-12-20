# Generated from physics_suite/cases/d2_dust_wipe.py by tools/sync_to_repo.py; edit the source.
# source sha256: d11957f25d4d5a21
"""D2: wipe dust off a table with a rigid wiper that has a ParticleRemover (TEST_PLAN.md section 6, D2).

Requirement: covered(table, dust) goals are reached by wiping. The wiper must remove the dust it passes over, and only
that dust; Covered must end False. OmniGibson's remover for visual particles (particle_modifier.py, commit d9933a807,
ParticleRemover._modify_particles + _check_in_mesh with ParticleModifyMethod.ADJACENCY) deletes every particle of the
system whose centre lies inside the wiper link's visual AABB grown by PARTICLE_MODIFIER_ADJACENCY_AREA_MARGIN = 2 cm,
every step (N_STEPS_PER_REMOVAL = 1), up to VISUAL_PARTICLES_REMOVAL_LIMIT = 200 particles per wiper. It does not test
contact. The physics backend enters through the wiper's pose (link.visual_aabb reads the live pose: Newton body_q,
PhysX Fabric) and through the contact that keeps the wiper on the table.

Scene: fixed breakfast_table (skczfi). Wiper: a rigid box PrimitiveObject @wiper_size (sponge-like, 8 x 5 x 2.5 cm)
with abilities {particleRemover: {method: ADJACENCY, conditions: {dust: []}}} (as tests/conftest.py
remover_dishtowel, for dust). One contact material (friction @mu) on wiper and table. The wiper rests on the table at
(centre x, centre y - @stroke/2) and is pushed along +y (the table's long axis) by setting its horizontal velocity
every step so that it follows the line x = centre x at @speed (vertical motion left to physics: gravity + contact; yaw
held at 0 by the angular velocity), for @stroke, then stops; the run continues for @rest_s.
Dust (system @system, a deterministic lattice, @spacing):
    lane    attached to the TABLE: 4 columns x rows inside the wiper's path (|x - centre| <= 3 cm, from 2.5 cm beyond
            the remover's reach at the start pose to 1 cm before the end of the path). Covered(table, dust) counts
            these.
    guards  attached to a hidden visual-only anchor box (another attachment group, so they do not count for the
            table's Covered): rows beside the path and beyond its ends at distances @guard_d from the edge of the
            wiper's footprint (centre-to-edge).
Truth (independent of OmniGibson's remover): the swept region is the union over all steps of the wiper's horizontal
footprint (its box bottom rectangle at its actual pose). For each particle: d = horizontal distance from its centre to
the swept region; reach = half the horizontal diagonal of the particle's own decal (template AABB x scale).
    inside    d == 0                 (the wiper passed over the centre)
    touching  0 < d <= reach         (the decal reaches under the wiper's path: not judged)
    outside   d > reach              (the decal never touched the path)
Metrics:
    removed_inside_fraction     removed inside / inside (G1 >= 0.95)
    removed_outside             removed outside particles (G2 == 0; strict xfail on both backends, "[OmniGibson]": the
                                remover's 2 cm margin removes decals that never touched the path, by design)
    removed_beyond_margin       removed particles whose centre stayed > sqrt(2) x 2 cm + 1 mm from the swept footprint,
                                i.e. outside OmniGibson's own reach at every pose (G2b == 0, gated on both backends:
                                guards at @guard_d 3 / 5 cm; a lagging / stale wiper pose would remove them)
    removal_dist_aabb_max_mm    for each removed particle, per-axis (L-inf) distance from its centre to the wiper's
    box AABB
                                (computed from the box corners at the actual pose, before and after the removing
                                step, the smaller); max (G3 <= 20.5 mm: OmniGibson's own adjacency area, AABB + 2 cm.
                                A wiper pose that lags or leads the physics pose would remove outside it)
    covered_end                 Covered(table, dust) at the end (G4 == False); covered_false_time_s when it flipped
    wiper_gap_max_abs_mm        |wiper box bottom - table top|, max over the stroke (G5 <= 5 mm: the wiper really
                                slides on the table; TEST_PLAN lists this as validity, but it happens after scoring
                                starts, so it is a G rule, TEST_PLAN 4.6b)
    wiper_travel_error_mm       |wiper y displacement - @stroke| (G6 <= 20 mm: the wipe happened)
Variants / negative control:
    hover=0.03   the wiper is held 3 cm above the table (vertical velocity servo) along the same path: it touches no
                 dust; must remove ~0 and FAIL G1 (and G5).
    hover=0.015  information: held 1.5 cm above the table, no contact; shows how much the 2 cm adjacency margin removes
                 without contact (fails G5 by design).
"""

import math
import time

import torch as th

from _lib import dust as D
from _lib import recorder as REC
from _lib import rgb as RGB
from _lib import rigid as RG
from _lib import scene as S
from _lib.case import case

PALETTE = ["#2ca02c", "#d62728", "#1f77b4", "#ff7f0e", "#9467bd", "#7f7f7f"]
NAMES = ["inside, removed", "inside, left", "outside, kept", "outside, removed", "touching", "wiper"]


def _footprint_dist(p_xy, pos, yaw, hx, hy):
    """Horizontal distance from points (n, 2) to the rectangle of half sizes (hx, hy) at (pos, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = p_xy - pos[:2]
    lx = d[:, 0] * c + d[:, 1] * s
    ly = -d[:, 0] * s + d[:, 1] * c
    ex = (lx.abs() - hx).clamp(min=0)
    ey = (ly.abs() - hy).clamp(min=0)
    return (ex * ex + ey * ey).sqrt()


def _box_aabb(pos, quat, half):
    import omnigibson.utils.transform_utils as T

    R = T.quat2mat(quat.float()).double()
    corners = th.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=th.float64) * half
    w = corners @ R.T + pos.double()
    return w.min(dim=0).values, w.max(dim=0).values


def _aabb_dist(p, lo, hi):
    """Per-axis (L-infinity) distance from points to the box [lo, hi]: OmniGibson's adjacency test grows the AABB by
    the margin along each axis (particle_modifier._check_in_mesh), so this is the distance it compares with 2 cm."""
    e = th.maximum(lo - p, th.zeros_like(p))
    e = th.maximum(e, p - hi)
    return e.max(dim=1).values


@case(
    id="d2_dust_wipe",
    family="D",
    layer="L3",
    priority="P0",
    requirement="Wiping a dusty table with a ParticleRemover tool removes the dust it passes over, only that dust, "
    "and Covered(table, dust) ends False.",
    defaults={
        "wiper_size": [0.08, 0.05, 0.025],
        "stroke": 0.3,
        "speed": 0.1,
        "hover": 0.0,
        "mu": 0.1,
        "spacing": 0.02,
        "guard_d": [0.01, 0.0175, 0.03, 0.05],
        "settle_s": 0.5,
        "rest_s": 0.5,
        "system": "dust",
        "frame_dt": 0.1,
        "rgb_every": 2,
        "rgb_elev": 45,
        "rgb_az": -30,
    },
)
def run(ctx):
    import omnigibson as og
    import omnigibson.object_states.particle_modifier as pm
    from omnigibson.object_states import Covered
    from omnigibson.objects import PrimitiveObject
    from omnigibson.utils.constants import ParticleModifyMethod

    prm = ctx.params
    env = ctx.env = S.make_env()
    sup = RG.add_support(env, "table")
    table = sup.pop("_obj")
    top = sup["top_z_m"]
    cx, cy = sup["center_xy"]
    wx, wy, wz = [float(v) for v in prm["wiper_size"]]
    hx, hy, hz = wx / 2, wy / 2, wz / 2
    y_s = cy - prm["stroke"] / 2
    y_e = y_s + prm["stroke"]
    wiper = PrimitiveObject(
        name="wiper",
        primitive_type="Cube",
        scale=[wx, wy, wz],
        rgba=[0.95, 0.85, 0.2, 1.0],
        abilities={"particleRemover": {"method": ParticleModifyMethod.ADJACENCY, "conditions": {prm["system"]: []}}},
    )
    env.scene.add_object(wiper)
    z0 = top + prm["hover"] + hz + 0.001
    wiper.set_position_orientation(
        position=th.tensor([cx, y_s, z0], dtype=th.float32), orientation=th.tensor([0, 0, 0, 1.0])
    )
    anchor = S.add_box(env, "anchor", (0.02, 0.02, 0.02), (cx, cy, top - 0.05), visual_only=True)
    n_mat = RG.bind_material([wiper, table], prm["mu"])
    og.sim.play()
    dt = og.sim.get_sim_step_dt()
    g = 9.81
    ctx.info.update(
        {
            "support": sup,
            "dt_s": dt,
            "material_meshes": n_mat,
            "remover": {
                "margin_m": pm.m.PARTICLE_MODIFIER_ADJACENCY_AREA_MARGIN,
                "steps_per_removal": pm.m.N_STEPS_PER_REMOVAL,
                "visual_removal_limit": pm.m.VISUAL_PARTICLES_REMOVAL_LIMIT,
            },
        }
    )

    def drive(y_target, vy):
        p, q = [t.double().cpu() for t in wiper.get_position_orientation()]
        v = th.zeros(3, dtype=th.float64)
        v[0] = (cx - p[0]) / dt * 0.5
        v[1] = vy + (y_target - p[1]) / dt * 0.5 if vy is not None else 0.0
        if prm["hover"] > 0:
            v[2] = (top + prm["hover"] + hz - p[2]) / dt * 0.5 + 0.5 * g * dt
        else:
            v[2] = float(wiper.get_linear_velocity().double().cpu()[2])
        w = th.tensor([0.0, 0.0, -math.radians(D.yaw_deg(q)) / dt * 0.5], dtype=th.float64)
        wiper.set_linear_velocity(v.float())
        wiper.set_angular_velocity(w.float())

    # settle the wiper at the start (before the dust exists: nothing to remove yet)
    for _ in range(int(round(prm["settle_s"] / dt))):
        drive(y_s, 0.0)
        og.sim.step()
    p_w, q_w = [t.double().cpu() for t in wiper.get_position_orientation()]
    gap0 = float(_box_aabb(p_w, q_w, th.tensor([hx, hy, hz], dtype=th.float64))[0][2]) - top
    ctx.check("wiper_placed", abs(gap0 - prm["hover"]) <= 0.005, {"gap_m": gap0, "intended_m": prm["hover"]})

    # ---- dust ----
    sysm = D.system(env, prm["system"])
    sp = prm["spacing"]
    margin = pm.m.PARTICLE_MODIFIER_ADJACENCY_AREA_MARGIN
    zd = top + 0.0005
    xs = [cx + v for v in (-0.03, -0.01, 0.01, 0.03)]
    ys, y = [], y_s + hy + margin + 0.025
    while y <= y_e + hy - 0.01 + 1e-9:
        ys.append(y)
        y += sp
    lane = [[x, y, zd] for y in ys for x in xs]
    guards = []
    y_g0 = y_s + hy + margin + 0.01  # side guards start beyond the remover's reach at the start pose (construction)
    for d in prm["guard_d"]:
        for y in [y_g0 + i * 0.04 for i in range(int((y_e - y_g0) / 0.04) + 1)]:
            guards += [[cx - hx - d, y, zd], [cx + hx + d, y, zd]]
        guards.append([cx, y_e + hy + d, zd])
        if d > margin + 0.005:  # behind the start pose only beyond the remover's reach (else removed at spawn)
            guards.append([cx, y_s - hy - d, zd])
    lane_names = D.add_particles(sysm, table, lane)
    guard_names = D.add_particles(sysm, anchor, guards)
    og.sim.step()
    names0 = D.names(sysm)
    W0 = D.world_positions(sysm)
    P0 = th.stack([W0[n] for n in names0])
    reach_d = D.particle_half_extent_xy(sysm)
    reach = th.tensor([reach_d[n] for n in names0], dtype=th.float64)
    n0 = len(names0)
    removed_pre = len(lane) + len(guards) - n0
    ctx.check(
        "dust_spawned",
        len(lane_names) == len(lane) and len(guard_names) == len(guards) and removed_pre == 0,
        {"lane": len(lane_names), "guards": len(guard_names), "removed_at_spawn": removed_pre},
    )
    ctx.check("covered_true_at_start", bool(table.states[Covered].get_value(sysm)), None)
    ctx.info["dust"] = {
        "lane": len(lane),
        "guards": len(guards),
        "reach_m": float(reach.max()),
        "template_extent_m": sysm.particle_object.aabb_extent.float().cpu().tolist(),
    }
    is_lane = th.tensor([n in set(lane_names) for n in names0])

    rgb = RGB.RGBRecorder(
        ctx.out / "rgb.mp4", fps=max(1, round(1 / (dt * prm["rgb_every"]))), every=prm["rgb_every"], tint=False
    )
    rgb.enabled = rgb.enabled and bool(prm.get("render"))
    ctx.info["camera"] = D.aim_box(
        rgb,
        [cx - 0.15, y_s - 0.1, top],
        [cx + 0.15, y_e + 0.1, top + 0.05],
        elevation_deg=prm["rgb_elev"],
        azimuth_deg=prm["rgb_az"],
    )
    rec = REC.FrameRecorder(max(1, int(round(prm["frame_dt"] / dt))))

    # ---- scored: stroke + rest ----
    n_stroke = max(1, int(round(prm["stroke"] / prm["speed"] / dt)))
    n_rest = int(round(prm["rest_s"] / dt))
    half = th.tensor([hx, hy, hz], dtype=th.float64)
    min_d = _footprint_dist(P0[:, :2], p_w, math.radians(D.yaw_deg(q_w)), hx, hy)
    removed_step = {}
    removal_dist = {}
    removal_dist_og, far, og_aabb_dev = {}, [], 0.0
    alive = set(names0)
    gaps, nonfin, cov_false_t, step_ms = [], 0, None, []
    y_start = float(p_w[1])
    prev = (p_w, q_w)
    rgb.maybe(0, force=True)
    ctx.begin_scoring()
    for k in range(1, n_stroke + n_rest + 1):
        if k <= n_stroke:
            drive(y_s + prm["stroke"] * k / n_stroke, prm["speed"])
        else:
            drive(y_e, None)
        og_lo, og_hi = [t.double().cpu() for t in wiper.root_link.visual_aabb]
        blo, bhi = _box_aabb(*prev, half)
        og_aabb_dev = max(og_aabb_dev, float(th.cat([(og_lo - blo).abs(), (og_hi - bhi).abs()]).max()))
        t0 = time.perf_counter()
        og.sim.step()
        if th.cuda.is_available():
            th.cuda.synchronize()
        step_ms.append(1000 * (time.perf_counter() - t0))
        p, q = [t.double().cpu() for t in wiper.get_position_orientation()]
        nonfin += int(not (th.isfinite(p).all() and th.isfinite(q).all()))
        min_d = th.minimum(min_d, _footprint_dist(P0[:, :2], p, math.radians(D.yaw_deg(q)), hx, hy))
        lo, hi = _box_aabb(p, q, half)
        if k <= n_stroke:
            gaps.append(float(lo[2]) - top)
        now = set(D.names(sysm))
        gone = [n for n in alive if n not in now]
        if gone:
            plo, phi = _box_aabb(prev[0], prev[1], half)
            idx = th.tensor([names0.index(n) for n in gone])
            dd = th.minimum(_aabb_dist(P0[idx], lo, hi), _aabb_dist(P0[idx], plo, phi))
            dog = _aabb_dist(P0[idx], og_lo, og_hi)
            for n, v, vo, i in zip(gone, dd.tolist(), dog.tolist(), idx.tolist()):
                removed_step[n] = k
                removal_dist[n] = v
                removal_dist_og[n] = vo
                if v > 0.0205:
                    far.append(
                        {
                            "k": k,
                            "p": [round(float(x), 4) for x in P0[i]],
                            "dist_mm": round(1000 * v, 2),
                            "dist_og_aabb_mm": round(1000 * vo, 2),
                            "wiper_prev": [round(float(x), 4) for x in prev[0]],
                            "wiper_now": [round(float(x), 4) for x in p],
                        }
                    )
            alive -= set(gone)
        prev = (p, q)
        cov = bool(table.states[Covered].get_value(sysm))
        if not cov and cov_false_t is None:
            cov_false_t = k * dt
        if k % rec.every == 0:
            alive_mask = th.tensor([n in alive for n in names0])
            Pf = P0.clone().float()
            Pf[~alive_mask] = float("nan")
            rec.maybe(k, k * dt, th.cat([Pf, p.float().reshape(1, 3)]), extra={"removed": n0 - len(alive)}, force=True)
        rgb.maybe(k)
    ctx.info["rgb_video"] = rgb.close()

    removed = th.tensor([n not in alive for n in names0])
    inside = min_d <= 0.0
    outside = min_d > reach
    touching = ~inside & ~outside
    # beyond OmniGibson's own reach: the remover tests the centre against the wiper AABB + margin per axis (L-inf), so
    # no particle whose centre stays farther than sqrt(2) margin (the grown box's corner) + 1 mm from the swept
    # footprint may ever be removed, whatever the remover's design (review2 M4: gated, never xfailed)
    beyond = min_d > math.sqrt(2) * margin + 0.001
    rd = th.tensor(list(removal_dist.values()), dtype=th.float64)
    p_end = wiper.get_position_orientation()[0].double().cpu()
    lane_left = int((is_lane & ~removed).sum())
    ctx.invariants = {"nonfinite_max": nonfin}
    ctx.metrics = {
        "n_dust": n0,
        "n_inside": int(inside.sum()),
        "n_touching": int(touching.sum()),
        "n_outside": int(outside.sum()),
        "removed_total": int(removed.sum()),
        "removed_inside": int((removed & inside).sum()),
        "removed_inside_fraction": float((removed & inside).sum()) / max(1, int(inside.sum()))
        if int(inside.sum())
        else None,
        "removed_touching": int((removed & touching).sum()),
        "removed_outside": int((removed & outside).sum()),
        "n_beyond_margin": int(beyond.sum()),
        "removed_beyond_margin": int((removed & beyond).sum()),
        "removed_outside_dist_mm": sorted(round(1000 * float(v), 1) for v in min_d[removed & outside].tolist()),
        "removed_outside_max_dist_mm": 1000 * float(min_d[removed & outside].max())
        if bool((removed & outside).any())
        else 0.0,
        "kept_outside_min_dist_mm": 1000 * float(min_d[~removed & outside].min())
        if bool((~removed & outside).any())
        else None,
        "removal_dist_aabb_max_mm": 1000 * float(rd.max()) if rd.numel() else 0.0,
        "removal_dist_aabb_median_mm": 1000 * float(rd.median()) if rd.numel() else None,
        "removal_dist_og_aabb_max_mm": 1000 * max(removal_dist_og.values()) if removal_dist_og else 0.0,
        "og_visual_aabb_vs_box_max_mm": 1000 * og_aabb_dev,
        "lane_left": lane_left,
        "reach_mm": 1000 * float(reach.max()),
        "wiper_gap_max_abs_mm": 1000 * max(abs(v) for v in gaps),
        "wiper_gap_mean_mm": 1000 * sum(gaps) / len(gaps),
        "wiper_travel_m": float(p_end[1]) - y_start,
        "wiper_travel_error_mm": 1000 * abs(float(p_end[1]) - y_start - prm["stroke"]),
        "covered_false_time_s": cov_false_t,
        "remover_limit_reached": int(removed.sum()) >= pm.m.VISUAL_PARTICLES_REMOVAL_LIMIT,
    }
    ctx.info["removed_beyond_20mm"] = far[:20]
    ctx.predicates = {"covered_end": bool(table.states[Covered].get_value(sysm)), "covered_false_time_s": cov_false_t}
    stt = sorted(step_ms)
    ctx.perf = {"ms_per_step_mean": sum(stt) / len(stt), "ms_per_step_p95": stt[int(0.95 * (len(stt) - 1))]}
    from omnigibson.macros import gm

    col = th.full((n0 + 1,), 4, dtype=th.long)
    col[:n0][inside & removed] = 0
    col[:n0][inside & ~removed] = 1
    col[:n0][outside & ~removed] = 2
    col[:n0][outside & removed] = 3
    col[n0] = 5
    tb = S.box_bounds(table)
    REC.render(
        rec,
        col,
        None,
        ctx.out,
        f"D2 dust wipe (hover {prm['hover']})  {gm.PHYSICS_BACKEND}",
        video=ctx.info.get("video", True),
        boxes=[{"lo": [*tb["lo"][:2], top - 0.02], "hi": tb["hi"], "color": "#8c564b"}],
        palette=PALETTE,
        names=NAMES,
    )
