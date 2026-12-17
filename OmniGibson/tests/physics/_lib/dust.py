# Generated from physics_suite/framework/dust.py by tools/sync_to_repo.py; edit the source.
# source sha256: c721fe08d070f205
"""Visual-particle (dust / stain) helpers for the D cases.

OmniGibson facts these helpers rely on (main, commit d9933a807):
  - A MacroVisualParticleSystem particle is a visual-only USD prim parented under the link it is attached to. Its world
    pose is computed as link.scaled_transform @ local_mat (macro_particle_system.py _compute_batch_particles_...):
    on Newton link.scaled_transform reads the live body_q, on PhysX the Fabric world transform.
  - Particles belong to one attachment group per object (group name = object name). Covered(obj, visual system) is
    num_group_particles(group) >= covered.m.VISUAL_PARTICLE_THRESHOLD (a COUNT, default 1).
"""

import torch as th


def system(env, name="dust"):
    return env.scene.get_system(name)


def ensure_group(sysm, obj):
    group = sysm.get_group_name(obj=obj)
    if group not in sysm.groups:
        sysm.create_attachment_group(obj=obj)
    return group


def add_particles(sysm, obj, positions, orientations=None, link=None):
    """Attach len(@positions) particles of @sysm to @obj (its root link unless @link) at world @positions (n, 3).
    Returns the names of the new particles."""
    import omnigibson as og

    group = ensure_group(sysm, obj)
    n = len(positions)
    if n == 0:
        return []
    before = set(sysm._group_particles[group].keys())
    pos = th.as_tensor(positions, dtype=th.float32).reshape(-1, 3).to(og.sim.device)
    ori = (
        None if orientations is None else th.as_tensor(orientations, dtype=th.float32).reshape(-1, 4).to(og.sim.device)
    )
    lk = link or obj.root_link
    sysm.generate_group_particles(group=group, positions=pos, orientations=ori, link_prim_paths=[lk.prim_path] * n)
    return [k for k in sysm._group_particles[group].keys() if k not in before]


def names(sysm):
    return list(sysm.particles.keys())


def group_names(sysm, obj):
    group = sysm.get_group_name(obj=obj)
    return list(sysm._group_particles[group].keys()) if group in sysm.groups else []


def world_positions(sysm):
    """{name: (3,) cpu float64} world position of every particle of the system (OmniGibson's own pose API)."""
    if sysm.n_particles == 0:
        return {}
    p, _ = sysm.get_particles_position_orientation()
    return dict(zip(names(sysm), p.double().cpu()))


def world_poses(sysm):
    if sysm.n_particles == 0:
        return {}
    p, q = sysm.get_particles_position_orientation()
    return {n: (p[i].double().cpu(), q[i].double().cpu()) for i, n in enumerate(names(sysm))}


def particle_half_extent_xy(sysm):
    """{name: horizontal half-diagonal (m)} of each particle's template AABB times its WORLD scale (column norms of its
    scaled world transform; the local prim scale is relative to the parent link, whose own scale varies), an upper
    bound on how far the decal reaches from its centre in the horizontal plane, whatever its yaw."""
    ext = sysm.particle_object.aabb_extent.double().cpu()
    out = {}
    for n, prim in sysm.particles.items():
        M = prim.scaled_transform.double().cpu()
        s = M[:3, :3].norm(dim=0)
        e = ext * s
        out[n] = 0.5 * float(th.sqrt(e[0] ** 2 + e[1] ** 2))
    return out


def pose_inv_apply(pos, quat, p):
    """World points @p (n, 3) -> frame of the pose (@pos, @quat xyzw), float64 on cpu."""
    import omnigibson.utils.transform_utils as T

    R = T.quat2mat(quat.double().cpu().float()).double()
    return (p.double() - pos.double().cpu()) @ R


def yaw_deg(q):
    x, y, z, w = [float(v) for v in q]
    import math

    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def aim_box(rgb, lo, hi, elevation_deg=35.0, azimuth_deg=-60.0, fill=0.8):
    """Point the viewer camera at the axis-aligned box [@lo, @hi] so it spans about @fill of the frame (as
    cases/_cloth.aim_box; copied so the D cases do not import the cloth helpers)."""
    import math

    from _lib import rgb as RGB

    if not rgb.enabled:
        return None
    target = [(a + b) / 2 for a, b in zip(lo, hi)]
    size = max(math.dist(lo, hi), 0.15)
    dist = size / fill / (2 * math.tan(math.radians(30))) + 0.1
    eye = RGB.orbit_eye(target, dist, azimuth_deg, elevation_deg)
    rgb.aim(eye, target)
    return {"eye": list(eye), "target": target, "distance_m": dist}


def p99(x):
    x = th.as_tensor(x, dtype=th.float64).flatten()
    if x.numel() == 0:
        return 0.0
    return float(th.quantile(x, 0.99))
