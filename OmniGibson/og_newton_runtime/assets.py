"""USD input to Newton. The builder owns all geometry, mass and inertia math.

Collect scene metadata before appending each asset to the builder.
"""

from dataclasses import dataclass, replace
import math


@dataclass(frozen=True, slots=True)
class JointEdge:
    name: str
    type_name: str
    parent: str | None
    child: str | None


@dataclass(frozen=True, slots=True)
class Topology:
    links: tuple[str, ...]
    root: str
    joints: tuple[JointEdge, ...]
    fixed: int
    has_attachment: bool

    @property
    def movable(self):
        return len(self.joints) - self.fixed


def read_topology(root, *, source=False, link_type="Xform"):
    """Preserve authored link order and the reverse DFS order of OG's articulation graph."""
    pending = list(root.GetChildren())
    links = tuple(p.GetName() for p in pending if p.GetTypeName() == link_type)
    children = set()
    joints = []
    fixed = 0
    attachment = False
    while pending:
        prim = pending.pop()
        pending.extend(prim.GetChildren())
        name = prim.GetName()
        attachment = attachment or "attachment" in name.lower()
        kind = prim.GetPrimTypeInfo().GetTypeName()
        if "joint" not in kind.lower():
            continue
        fixed += int("fixed" in kind.lower())
        rel0 = prim.GetRelationship("physics:body0")
        rel1 = prim.GetRelationship("physics:body1")
        parents = rel0.GetTargets() if rel0 else ()
        targets = rel1.GetTargets() if rel1 else ()
        if not source and (not rel0 or not rel1 or (parents and not targets)):
            raise ValueError(f"Invalid joint endpoints at {prim.GetPath()}")
        parent = str(parents[0]) if parents else None
        child = str(targets[0]) if targets else None
        if parent and child:
            children.add(child.rsplit("/", 1)[-1])
        joints.append(JointEdge(name, kind, parent, child))

    roots = [name for name in links if name not in children]
    if len(roots) != 1:
        raise ValueError(f"Expected a single root link at {root.GetPath()}, found {roots}")
    return Topology(links, roots[0], tuple(joints), fixed, attachment)


@dataclass(frozen=True, slots=True)
class RigidAsset:
    path: str
    fixed_base: bool
    ignore_paths: tuple[str, ...] = ()
    particle_root: bool = False
    visual_paths: tuple[str, ...] | None = None
    particle_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClothAsset:
    """A scene root whose particles are imported at its position in the object list."""

    path: str


@dataclass(frozen=True, slots=True)
class ExternalJoint:
    path: str
    parent: str
    child: str
    spherical: bool = False
    parent_frame: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    child_frame: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    break_force: float | None = None
    break_torque: float | None = None

    @classmethod
    def from_values(cls, path, parent, child, spherical, values):
        """The public stage and the constraint use the same single-precision values."""
        import numpy as np

        def frame(i):
            pos = values.get(f"physics:localPos{i}")
            rot = values.get(f"physics:localRot{i}")
            xyz = (0.0, 0.0, 0.0) if pos is None else tuple(pos)
            xyzw = (0.0, 0.0, 0.0, 1.0) if rot is None else (*rot.GetImaginary(), rot.GetReal())
            return xyz, xyzw

        def limit(name):
            value = values.get(name)
            return None if value is None or math.isinf(value) else float(np.float32(value))

        return cls(
            path,
            parent,
            child,
            spherical,
            frame(0),
            frame(1),
            limit("physics:breakForce"),
            limit("physics:breakTorque"),
        )

    @classmethod
    def read(cls, prim, parent, child):
        from pxr import UsdPhysics

        fields = ("localPos0", "localPos1", "localRot0", "localRot1", "breakForce", "breakTorque")
        values = {key: prim.GetAttribute(key).Get() for key in ("physics:" + name for name in fields)}
        return cls.from_values(str(prim.GetPath()), parent, child, prim.IsA(UsdPhysics.SphericalJoint), values)


@dataclass(frozen=True, slots=True)
class SceneAssets:
    """Ordered input to a single build, after all scene edits. Never holds a USD object."""

    ordered: tuple[RigidAsset | ClothAsset, ...]
    rigid: dict[str, RigidAsset]
    external_joints: tuple[ExternalJoint, ...]


def _particle_asset(root):
    """Import live macro particles and their materials, excluding templates and helpers."""
    from pxr import UsdShade

    excluded = tuple(
        str(child.GetPath())
        for child in root.GetChildren()
        if child.GetName() != "particles" and not child.IsA(UsdShade.Material)
    )
    return RigidAsset(str(root.GetPath()), fixed_base=False, ignore_paths=excluded, particle_root=True)


def read_scene_assets(stage, assets, *, particle_systems=(), is_visual_mesh=None):
    """Discover joint exclusions and visual geometry together in authored order.

    All objects, including cloth, may own an endpoint. Preserve the first
    matching owner if one object's path is an ancestor of another's.
    Newton still interprets physics schemas, geometry, masses and inertias.
    """
    from pxr import Sdf, Usd, UsdPhysics

    assets = tuple(assets)
    owners = (a.path for a in assets if isinstance(a, ClothAsset) or not a.particle_root)
    order = {Sdf.Path(path): i for i, path in enumerate(owners)}

    def owner(path):
        return min((order[p] for p in path.GetPrefixes() if p in order), default=None)

    ordered = []
    external = []
    for asset in assets:
        if isinstance(asset, ClothAsset) or asset.particle_root:
            ordered.append(asset)
            continue
        root = stage.GetPrimAtPath(asset.path)
        meshes = []
        excluded = []
        for prim in Usd.PrimRange(root) if root else ():
            if is_visual_mesh is not None and prim.GetTypeName() == "Mesh" and is_visual_mesh(prim):
                meshes.append(str(prim.GetPath()))
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            first_rel, second_rel = joint.GetBody0Rel(), joint.GetBody1Rel()
            if not first_rel or not second_rel:
                continue
            parents = first_rel.GetTargets()
            children = second_rel.GetTargets()
            if not parents or not children:
                continue
            parent, child = parents[0], children[0]
            first, second = owner(parent), owner(child)
            if first is not None and second is not None and first != second:
                path = str(prim.GetPath())
                excluded.append(path)
                external.append(ExternalJoint.read(prim, str(parent), str(child)))
        ordered.append(
            replace(
                asset,
                ignore_paths=asset.ignore_paths or tuple(excluded),
                visual_paths=tuple(meshes) if is_visual_mesh is not None else None,
            )
        )

    # Import each particle system once, after ordinary bodies, so particle
    # additions and removals cannot renumber the scene's rigid bodies.
    ordered.extend(_particle_asset(stage.GetPrimAtPath(path)) for path in sorted(set(particle_systems)))
    rigid = {entry.path: entry for entry in ordered if isinstance(entry, RigidAsset)}
    return SceneAssets(tuple(ordered), rigid, tuple(external))
