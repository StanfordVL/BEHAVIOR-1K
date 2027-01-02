"""Append resolved assets to a single Newton builder in the requested scene order."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from .assets import RigidAsset, SceneAssets


@dataclass(frozen=True, slots=True)
class SceneAssembly:
    """Inputs and ordered rigid-body registration for one builder, discarded after finalization."""

    assets: SceneAssets
    register: Callable[[RigidAsset], dict]
    drives: dict | None = None
    body_group_order: list[int] | None = None


def import_rigid_asset(stage, builder, asset, *, schema_resolvers, has_fluid, add_visuals=None, omit_inspection=False):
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
    if omit_inspection:
        options["collect_schema_attrs"] = False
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


def assemble_inputs(builder, assets: SceneAssets, inputs, *, fluid: bool) -> SceneAssembly:
    """Commit one prepared generation. The builder never consults a live USD stage."""
    # Completion order is independent of the order of bodies, drives and particles.
    ordered = tuple(
        inputs[path]
        for root in assets.ordered
        if isinstance(root, RigidAsset)
        for path in (root.particle_paths if root.particle_root else (root.path,))
    )
    drives = {path: drive for data in ordered for path, drive in data.drives.items()}
    batchable = (
        not fluid
        and bool(assets.ordered)
        and not assets.external_joints
        and all(
            isinstance(root, RigidAsset) and not root.particle_root and not root.ignore_paths for root in assets.ordered
        )
    )
    if not batchable:
        # The caller interleaves these registrations with cloth and external constraints.
        return SceneAssembly(assets, lambda root: append_input(builder, root, inputs, fluid), drives)

    # Group the solver trees by their originating object after the combined import.
    maps = _build_scene(builder, assets.ordered, ordered)
    ranks = [-1] * len(builder.body_label)
    for rank, root in enumerate(assets.ordered):
        for body in maps[root.path]["path_body_map"].values():
            ranks[body] = rank
    if -1 in ranks:
        raise RuntimeError("Missing rigid asset owner for a Newton body")
    return SceneAssembly(assets, lambda root: maps[root.path], drives, ranks)


def append_input(builder, root, inputs, fluid):
    """Import one rigid object or the live particles of one macro system."""
    import newton

    first = len(builder.joint_child)
    scene = (
        newton.usd.combine_assets([inputs[path] for path in root.particle_paths])
        if root.particle_root
        else inputs[root.path].scene
    )
    colliders = scene.colliders
    if fluid:
        scene = replace(scene, colliders=tuple(replace(shape, approximation=None) for shape in colliders))
    info = builder.add_rigid_scene(scene)
    if fluid:
        approximations = ((shape.label, shape.approximation[0]) for shape in colliders if shape.approximation)
        _approximate_fluid_colliders(builder, info, approximations)
    _complete_joints(builder, root, info["path_body_map"].values(), range(first, len(builder.joint_child)))
    return info


def _build_scene(builder, roots, inputs):
    """Bind a disjoint scene by path, retaining each object's link and joint order."""
    import newton

    first = len(builder.joint_child)
    scene = newton.usd.combine_assets(inputs)
    info = builder.add_rigid_scene(scene)
    maps = {root.path: {"path_body_map": {}, "path_joint_map": {}} for root in roots}

    def owner(path):
        while path:
            if path in maps:
                return path
            path = path.rpartition("/")[0]
        raise ValueError("Imported entity does not belong to a requested root")

    for key in ("path_body_map", "path_joint_map"):
        for label, index in info[key].items():
            maps[owner(label)][key][label] = index
    joints = {root.path: [] for root in roots}
    for i in range(first, len(builder.joint_child)):
        joints[owner(builder.body_label[builder.joint_child[i]])].append(i)
    for root in roots:
        _complete_joints(builder, root, maps[root.path]["path_body_map"].values(), joints[root.path])
    return maps
