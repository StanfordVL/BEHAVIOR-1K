"""USD input to Newton. The builder owns all geometry, mass and inertia math.

Shared scene metadata and the compatibility reader for render backends.
The headless native path is implemented in importer.py.
"""

from dataclasses import dataclass, replace
import math


def contains_physics(prim, *, subtree=True):
    """A single USD resync can introduce a whole subtree under an ordinary transform."""
    from pxr import Usd, UsdPhysics

    return bool(prim) and any(
        node.HasAPI(UsdPhysics.RigidBodyAPI)
        or node.HasAPI(UsdPhysics.CollisionAPI)
        or node.IsA(UsdPhysics.Joint)
        or node.IsA(UsdPhysics.CollisionGroup)
        for node in (Usd.PrimRange(prim) if subtree else (prim,))
    )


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


@dataclass(frozen=True, slots=True)
class AssetLayout:
    """Source names, independent of the instance path and physics relationships."""

    links: tuple[str, ...]
    joints: tuple[tuple[str, str], ...]
    fixed: int
    has_attachment: bool

    @property
    def movable(self):
        return len(self.joints) - self.fixed

    def bind(self, path, endpoints, *, source=False) -> Topology:
        """Only a source asset can still acquire its child endpoint during composition."""
        children = set()
        edges = []
        for suffix, kind in self.joints:
            joint = path + suffix
            parent, child = endpoints[joint]
            if not source and parent and not child:
                raise ValueError(f"Invalid joint endpoints at {joint}")
            if parent and child:
                children.add(child.rsplit("/", 1)[-1])
            edges.append(JointEdge(joint.rsplit("/", 1)[-1], kind, parent or None, child or None))
        roots = [name for name in self.links if name not in children]
        if len(roots) != 1:
            raise ValueError(f"Expected a single root link at {path}, found {roots}")
        return Topology(self.links, roots[0], tuple(edges), self.fixed, self.has_attachment)


def read_layout(root, *, link_type="Xform") -> AssetLayout:
    """Preserve link order and reverse DFS joint order without reading physics targets."""
    path = str(root.GetPath())
    pending = list(root.GetChildren())
    links = tuple(p.GetName() for p in pending if p.GetTypeName() == link_type)
    joints = []
    fixed = 0
    attachment = False
    while pending:
        prim = pending.pop()
        pending.extend(prim.GetChildren())
        attachment = attachment or "attachment" in prim.GetName().lower()
        kind = prim.GetPrimTypeInfo().GetTypeName()
        if "joint" in kind.lower():
            fixed += int("fixed" in kind.lower())
            joints.append((str(prim.GetPath())[len(path) :], kind))
    return AssetLayout(links, tuple(joints), fixed, attachment)


def read_topology(root, *, source=False, link_type="Xform"):
    """Read an editable stage for compatibility callers without a native importer."""
    layout = read_layout(root, link_type=link_type)
    path = str(root.GetPath())
    endpoints = {}
    for suffix, _ in layout.joints:
        prim = root.GetStage().GetPrimAtPath(path + suffix)
        first = prim.GetRelationship("physics:body0")
        second = prim.GetRelationship("physics:body1")
        if not source and (not first or not second):
            raise ValueError(f"Invalid joint endpoints at {prim.GetPath()}")
        parents = first.GetTargets() if first else ()
        children = second.GetTargets() if second else ()
        endpoints[path + suffix] = (str(parents[0]) if parents else "", str(children[0]) if children else "")
    return layout.bind(path, endpoints, source=source)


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
