"""Append resolved assets to a single Newton builder in the requested scene order."""

from collections.abc import Callable
from dataclasses import dataclass

from .assets import RigidAsset, SceneAssets


@dataclass(frozen=True, slots=True)
class SceneAssembly:
    """Inputs and ordered rigid-body registration for one builder, discarded after finalization."""

    assets: SceneAssets
    register: Callable[[RigidAsset], dict]


def import_rigid_asset(stage, builder, asset, *, schema_resolvers, has_fluid, add_visuals=None):
    """Append one asset and return the native path maps for this builder generation."""
    first_joint = len(builder.joint_articulation)
    options = dict(
        root_path=asset.path,
        floating=not asset.fixed_base,
        enable_self_collisions=False,
        collapse_fixed_joints=False,
        skip_mesh_approximation=has_fluid,
        load_visual_shapes=False,
        schema_resolvers=schema_resolvers,
        hide_collision_shapes=True,
        ignore_paths=list(asset.ignore_paths) or None,
    )
    info = builder.add_usd(stage, **options)
    if has_fluid:
        methods = {"boundingsphere": "bounding_sphere", "boundingcube": "bounding_box"}
        approximations = (
            (path, methods.get(str(stage.GetPrimAtPath(path).GetAttribute("physics:approximation").Get()).lower()))
            for path in info["path_shape_map"]
        )
        _approximate_fluid_colliders(builder, info, approximations)

    if add_visuals is not None:
        add_visuals(asset.path, info["path_body_map"])

    _complete_joints(builder, asset, info["path_body_map"].values(), range(first_joint, len(builder.joint_child)))
    return info


def _approximate_fluid_colliders(builder, info, approximations):
    """MPM needs raw geometry except for supported wheel and box approximations."""
    groups = {"bounding_sphere": [], "bounding_box": []}
    for path, method in approximations:
        if method in groups:
            groups[method].append(info["path_shape_map"][path])
    for method, indices in groups.items():
        if indices:
            builder.approximate_meshes(method, shape_indices=indices)


def _complete_joints(builder, asset, bodies, joints):
    """Group links without an authored articulation, including massless helper links."""
    connected = {builder.joint_child[j] for j in joints}
    free = [j for j in joints if builder.joint_articulation[j] < 0]
    for body in sorted(set(bodies) - connected):
        if asset.fixed_base:
            free.append(builder.add_joint_fixed(parent=-1, child=body))
        else:
            free.append(builder.add_joint_free(parent=-1, child=body))

    if asset.particle_root:
        for idx in free:
            builder.add_articulation([idx], label=f"{asset.path}_{idx}")
        return

    # A Newton articulation must cover a contiguous range of joint indices.
    start = 0
    for end, idx in enumerate(free, start=1):
        if end == len(free) or free[end] != idx + 1:
            builder.add_articulation(free[start:end], label=f"{asset.path}_meta_links")
            start = end
