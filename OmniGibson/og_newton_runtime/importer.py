"""Import one generation of rigid assets and apply object edits to their in-memory input."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from weakref import WeakValueDictionary

import newton
import numpy as np
from pxr import Usd, UsdPhysics

from .assets import (
    ClothAsset,
    ExternalJoint,
    JointEdge,
    RigidAsset,
    SceneAssets,
    Topology,
    contains_physics,
    read_layout,
)
from .frames import Frame, Frames
from .initialization import pose_from_matrix


# These settings are public PhysX metadata. No Newton schema resolver consumes them.
_PHYSX_ONLY = {
    f"{api}:{field}"
    for api in ("physxRigidBody", "physxArticulation")
    for field in (
        "solverPositionIterationCount",
        "solverVelocityIterationCount",
        "sleepThreshold",
        "stabilizationThreshold",
    )
}
_DIRECT = {
    "physics:kinematicEnabled",
    "physics:rigidBodyEnabled",
    "physics:collisionEnabled",
    "physics:approximation",
    "physics:mass",
    "physics:density",
    "physxJoint:jointFriction",
    "mjc:gravcomp",
    "physics:localPos0",
    "physics:localPos1",
    "physics:localRot0",
    "physics:localRot1",
    "physics:axis",
}
_DRIVE_FIELDS = {
    "type": "acceleration",
    "damping": "damping",
    "stiffness": "stiffness",
    "targetPosition": "position",
    "targetVelocity": "velocity",
    "maxForce": "effort",
}
_PHYSICS_PROPERTIES = ("xformOp", "physics:", "mjc:", "drive:", "newton:", "physx", "material:", "collection:")
_SHAPE_PROPERTIES = frozenset(
    ("points", "faceVertexIndices", "faceVertexCounts", "size", "radius", "height", "axis", "orientation")
)
_STRUCTURAL_FIELDS = frozenset(
    ("active", "typeName", "references", "payload", "variantSelection", "inheritPaths", "specializes", "primOrder")
)


@dataclass(slots=True)
class Asset:
    source: newton.usd.RigidAsset
    frames: Frames
    filters: set[tuple[str, str]]
    topology: Topology | None = None
    edits: dict = field(default_factory=lambda: defaultdict(dict))
    drives: dict = field(default_factory=dict)
    external: dict[str, ExternalJoint] = field(default_factory=dict)
    schemas: dict[str, frozenset[str]] = field(default_factory=dict)

    @property
    def root(self):
        return self.source.root

    def paths(self):
        groups = {group.path for group in self.source.entities.collision_groups}
        return self.frames.local.keys() | self.source.endpoints.keys() | self.external.keys() | groups

    def resolve(self, floating):
        return newton.usd.place_asset(
            self.source,
            self.frames.worlds(),
            self.edits,
            self.filters,
            self.drives,
            floating=floating,
        )


@dataclass(slots=True)
class Cloth:
    root: str
    mesh: str
    frames: Frames
    topology: newton.usd.MeshTopology
    mass: float | None

    def paths(self):
        return self.frames.local.keys()

    def set(self, key, value):
        if key == "physics:mass":
            self.mass = float(np.float32(value)) if value is not None else None
            return
        field = {"points": "points", "faceVertexIndices": "indices", "faceVertexCounts": "counts"}.get(key)
        if field:
            data = np.array(value, dtype=np.float32 if field == "points" else np.int32)
            data.setflags(write=False)
            self.topology = self.topology._replace(**{field: data})

    def geometry(self):
        return (
            self.frames.worlds()[self.mesh],
            self.topology.points,
            self.topology.counts,
            self.topology.indices,
            self.mass,
        )


def _schemas(prim):
    if not prim:
        # Application-supplied world attachments have no authored prim yet.
        return frozenset()
    # Material, filter and drive APIs can be applied during ordinary value edits.
    # Changes to body, mass or collider ownership require a new structural input.
    return frozenset(
        api
        for api in prim.GetAppliedSchemas()
        if api
        in (
            "PhysicsRigidBodyAPI",
            "PhysicsMassAPI",
            "PhysicsCollisionAPI",
            "PhysicsMeshCollisionAPI",
            "PhysicsArticulationRootAPI",
        )
    )


def _discard(index, key, value):
    """Drop the last reverse lookup or pending change without creating an empty set."""
    members = index.get(key)
    if members is not None:
        members.discard(value)
        if not members:
            del index[key]


class AssetImporter:
    """Only authored input and direct edits survive a build. All indices are generation-local."""

    def __init__(self, defaults, resolvers):
        self.reader = newton.usd.RigidReader(defaults, resolvers)
        self.assets = {}
        self.paths = {}
        self.pending: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.particles = set()
        self.particle_scopes = {}
        self.particle_changes = defaultdict(set)
        self.owners = WeakValueDictionary()
        self.ancestors = defaultdict(set)
        self.materials = {}
        self.material_users = defaultdict(set)
        self._batch = None
        self._issue_hulls = None

    @contextmanager
    def capture(self, stage, scene_path, paths, workers=None):
        """Read unmodified scene siblings together, consuming them in object load order."""
        from .batch import SceneInputs

        if self._batch is not None:
            raise RuntimeError("Cannot start a second scene batch during an active import")
        self._batch = SceneInputs(self.reader, stage, scene_path, paths)
        try:
            cache = self.reader.defaults.import_cache
            hulls = nullcontext()
            if workers is not None and cache is not None and hasattr(cache, "prepare_hulls"):
                hulls = cache.prepare_hulls(workers.submit_hulls)
            with hulls as self._issue_hulls:
                yield self._batch
        finally:
            self._issue_hulls = None
            self._batch = None

    @staticmethod
    def prepare_links(root):
        # Procedurally constructed links may not have schemas until their first load.
        for link in root.GetChildren():
            if link.GetTypeName() == "Xform":
                if not link.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI.Apply(link)
                if not link.HasAPI(UsdPhysics.MassAPI):
                    UsdPhysics.MassAPI.Apply(link)

    def load(self, obj):
        root = obj.prim
        path = str(root.GetPath())
        planned = getattr(obj, "_native_articulation", None)
        # A stronger layer may reorder or retype joints without changing any paths.
        # Only the composed instance defines the public link and joint order.
        layout = read_layout(root)
        topology: Topology | None = None

        def select(endpoints):
            nonlocal topology
            topology = layout.bind(path, endpoints)
            return topology.root if planned else ""

        asset = self._read(
            root, not obj.fixed_base, getattr(obj, "ignore_paths", None) or (), select if planned is not None else None
        )
        if self._issue_hulls is not None:
            self._issue_hulls(
                shape.mesh
                for shape in asset.source.entities.colliders
                if shape.mesh is not None
                and shape.approximation == ("convex_hull", ())
                and shape.cfg.has_shape_collision
            )
        if planned is None:
            select(asset.source.endpoints)
        if topology is None:
            raise RuntimeError(f"Missing resolved topology for {path}")
        if planned:
            obj._publish_articulation(topology.root)
            if obj.fixed_base and not any(name == "/rootJoint" for name, _ in layout.joints):
                # Publishing a world attachment appends a child, visited first in reverse DFS.
                world = JointEdge("rootJoint", "PhysicsFixedJoint", None, f"{path}/{topology.root}")
                topology = replace(topology, joints=(world, *topology.joints), fixed=topology.fixed + 1)
            for name in (path, f"{path}/{topology.root}"):
                asset.schemas[name] = _schemas(root.GetStage().GetPrimAtPath(name))
        asset.topology = topology
        self._register(asset, obj)
        return topology

    def topology(self, obj):
        """Public link refreshes and the next build see the same composed revision."""
        path = obj.prim_path
        if self.owners.get(path) is not obj:
            raise RuntimeError(f"Detached asset owner at {path}")
        asset = self.assets[path]
        changes = self.pending.get(path, ())
        if any(key in ("", "physics:body0", "physics:body1") for _, key in changes):
            root = RigidAsset(path, obj.fixed_base, tuple(getattr(obj, "ignore_paths", None) or ()))
            asset = self._current(obj.prim.GetStage(), root)
        if asset.topology is None:
            asset.topology = read_layout(obj.prim).bind(path, asset.source.endpoints)
        return asset.topology

    def _read(self, root, floating, ignore_paths, link=None):
        path = str(root.GetPath())
        prepared = self._batch.take(root, path) if self._batch is not None else None
        data = self.reader.read(
            root,
            floating=floating,
            ignore_paths=ignore_paths,
            articulation_link=link,
            shared_materials=self.materials,
            prepared=None if ignore_paths else prepared,
        )
        paths = [body.label for body in data.entities.bodies]
        paths.extend(shape.label for shape in data.entities.colliders)
        frames = Frames(root.GetStage(), [path, *paths])
        asset = Asset(data, frames, set(data.entities.filtered_pairs))
        foreign = {
            joint: (parent, child)
            for joint, (parent, child) in data.endpoints.items()
            if parent and child and not (parent.startswith(path + "/") and child.startswith(path + "/"))
        }
        if foreign:
            # USD groups descriptors by joint type. Constraints follow authored traversal order.
            for prim in Usd.PrimRange(root):
                joint = str(prim.GetPath())
                if joint in foreign:
                    asset.external[joint] = ExternalJoint.read(prim, *foreign[joint])
        stage = root.GetStage()
        asset.schemas = {name: _schemas(stage.GetPrimAtPath(name)) for name in asset.paths() if name.startswith(path)}
        return asset

    def material(self, prim, **authored):
        """Resolve supplied coefficients directly, preserving unspecified authored values."""
        path = str(prim.GetPath())
        self.materials[path] = self.reader.material_input(prim, authored=authored)

    def bind_material(self, prim, material):
        path = str(prim.GetPath())
        asset = self.paths.get(path)
        if not isinstance(asset, Asset):
            return
        name = material.prim_path
        if name not in self.materials:
            self.material(material.prim)
        old = asset.source.bindings.get(path)
        asset.source = self.reader.bind_material(asset.source, prim, name, self.materials[name])
        if path in asset.source.bindings:
            self.material_users[name].add(asset.root)
            if old and old not in asset.source.bindings.values():
                _discard(self.material_users, old, asset.root)
        _discard(self.pending, asset.root, (path, "material:binding:physics"))

    def _refresh_material(self, stage, asset, name):
        prim = stage.GetPrimAtPath(name)
        if not prim or not prim.HasAPI(UsdPhysics.MaterialAPI):
            return False
        if name not in self.materials:
            self.material(prim)
        for shape, binding in asset.source.bindings.items():
            if binding == name:
                asset.source = self.reader.bind_material(
                    asset.source, stage.GetPrimAtPath(shape), name, self.materials[name]
                )
        return True

    def load_particle(self, prim):
        """A macro particle is a complete rigid body on its own mesh."""
        self._register(self._read(prim, True, ()))
        path = str(prim.GetPath())
        self.particles.add(path)
        scope = path.rpartition("/")[0]
        if scope in self.particle_scopes:
            self.particle_scopes[scope][path] = None
            _discard(self.particle_changes, scope, path)

    def particle_paths(self, stage, scope):
        """Discover an existing or externally edited scope once. OG inserts are already registered."""
        if scope not in self.particle_scopes or self.particle_changes.get(scope):
            root = stage.GetPrimAtPath(scope)
            members = {
                str(child.GetPath()): child
                for child in (root.GetChildren() if root else ())
                if child.IsActive() and child.HasAPI(UsdPhysics.RigidBodyAPI)
            }
            for path in self.particle_scopes.get(scope, {}).keys() - members.keys():
                self.remove(path)
            for path, prim in members.items():
                if path not in self.particles:
                    self.load_particle(prim)
            self.particle_scopes[scope] = dict.fromkeys(members)
            self.particle_changes.pop(scope, None)
        return tuple(self.particle_scopes[scope])

    def load_cloth(self, prim, owner=None):
        path = str(prim.GetPath())
        root = path.rpartition("/")[0]
        frames = Frames(prim.GetStage(), [path])
        mass = prim.GetAttribute("physics:mass").Get()
        self._register(Cloth(root, path, frames, newton.usd.MeshTopology.read(prim), mass), owner)

    def _register(self, asset, owner=None):
        """Publish an input and its reverse indices only after all preparation has succeeded."""
        path = asset.root
        if owner is not None:
            self.owners[path] = owner
        else:
            self.owners.pop(path, None)
        self._unindex(path)
        self.assets[path] = asset
        if isinstance(asset, Asset):
            for name in set(asset.source.bindings.values()):
                self.material_users[name].add(path)
        for name in asset.paths():
            if name == path or name.startswith(path + "/"):
                self.paths[name] = asset
            elif name in asset.frames.local:
                self.ancestors[name].add(path)

    def _parent_asset(self, path):
        parent = path.rpartition("/")[0]
        while parent and parent not in self.paths:
            parent = parent.rpartition("/")[0]
        return self.paths.get(parent)

    def attach(self, path, parent, child, spherical, values):
        """Record a cross-object joint created by OG without re-reading its owning asset."""
        first, second = self.paths.get(parent), self.paths.get(child)
        if first is None or second is None or first is second:
            return
        owner = self._parent_asset(path)
        if not isinstance(owner, Asset):
            return
        owner.external[path] = ExternalJoint.from_values(path, parent, child, spherical, values)
        self.paths[path] = owner
        _discard(self.pending, owner.root, (path, ""))

    def remove(self, path, owner=None):
        if owner is not None and self.owners.get(path) is not owner:
            return
        if path in self.particles:
            self.particles.remove(path)
            scope = path.rpartition("/")[0]
            self.particle_scopes.get(scope, {}).pop(path, None)
        self.owners.pop(path, None)
        self._unindex(path)

    def _unindex(self, path):
        self.pending.pop(path, None)
        asset = self.assets.pop(path, None)
        if isinstance(asset, Asset):
            for name in set(asset.source.bindings.values()):
                _discard(self.material_users, name, path)
        if asset is not None:
            for name in asset.paths():
                if self.paths.get(name) is asset:
                    del self.paths[name]
                _discard(self.ancestors, name, path)

    def mesh(self, path):
        asset = self.paths.get(path)
        if asset is None:
            return None
        changes = self.pending.get(asset.root, ())
        if changes and any((path, k) in changes for k in ("", "points", "faceVertexIndices", "faceVertexCounts")):
            return None
        if isinstance(asset, Cloth):
            return asset.topology if path == asset.mesh else None
        return asset.source.meshes.get(path)

    def _frame_owners(self, path):
        asset = self.paths.get(path)
        if asset is not None and path in asset.frames.local:
            yield asset
        for root in self.ancestors.get(path, ()):
            yield self.assets[root]

    def normalized(self, path):
        for asset in self._frame_owners(path):
            asset.frames.local[path].normalize()
            _discard(self.pending, asset.root, (path, "xformOpOrder"))

    def set_points(self, prim, value):
        """Keep a procedural resize in memory before any volume or model query."""
        path = str(prim.GetPath())
        asset = self.paths.get(path)
        if isinstance(asset, Asset) and path in asset.source.meshes:
            points = np.array(value, dtype=np.float32)
            points.setflags(write=False)
            topology = asset.source.meshes[path]._replace(points=points)
            asset.source = self.reader.replace_mesh(asset.source, prim, topology)
            _discard(self.pending, asset.root, (path, "points"))
        elif isinstance(asset, Cloth):
            self.set(path, "points", value)

    def set(self, path, key, value):
        """Cancel only notifications for properties whose value has been consumed."""
        if key.startswith("xformOp"):
            for asset in self._frame_owners(path):
                frame = asset.frames.local[path]
                if key == "xformOpOrder":
                    if tuple(value) != tuple(frame.operations):
                        continue
                elif key in ("xformOp:translate", "xformOp:orient", "xformOp:scale"):
                    frame.set(key, value)
                else:
                    continue
                _discard(self.pending, asset.root, (path, key))
            return
        asset = self.paths.get(path)
        if isinstance(asset, Cloth):
            asset.set(key, value)
        elif asset is None or path in asset.external:
            return
        elif key.startswith("drive:"):
            name = _DRIVE_FIELDS.get(key.rsplit(":", 1)[-1])
            if name is None:
                return
            drive = asset.drives.get(path, asset.source.drives.get(path, newton.usd.Drive(0.0, 0.0, False)))
            asset.drives[path] = replace(
                drive, **{name: value == "acceleration" if name == "acceleration" else float(np.float32(value))}
            )
        elif key in _DIRECT:
            if key in ("physxJoint:jointFriction", "mjc:gravcomp"):
                value = float(np.float32(value))
            asset.edits[path][key] = value
        else:
            return
        _discard(self.pending, asset.root, (path, key))

    def filter_pair(self, first, second, enabled):
        pair = tuple(sorted((first, second)))
        for path in pair:
            asset = self.paths.get(path)
            if isinstance(asset, Asset):
                _discard(self.pending, asset.root, (path, "physics:filteredPairs"))
                if enabled:
                    asset.filters.add(pair)
                else:
                    asset.filters.discard(pair)

    def raw_transform(self, path):
        return self.paths[path].frames.raw_world(path)

    def root_pose(self, path):
        return pose_from_matrix(self.raw_transform(path))

    def _invalidate_material(self, path):
        self.materials.pop(path, None)
        for user in self.material_users.get(path, ()):
            self.pending[user].add((path, "material"))

    def changed(self, notice, stage):
        """Record external edits. API writes supply their value and cancel the pending read."""
        for prop in (*notice.GetResyncedPaths(), *notice.GetChangedInfoOnlyPaths()):
            # Both property and prim notices can invalidate shared materials.
            path = prop.GetPrimPath().pathString
            if self._batch is not None:
                self._batch.invalidate(path)
            if path in self.materials or path in self.material_users:
                self._invalidate_material(path)
            if prop.IsPropertyPath():
                key = prop.name
                if key in _PHYSX_ONLY or not (key.startswith(_PHYSICS_PROPERTIES) or key in _SHAPE_PROPERTIES):
                    continue
                if key.startswith("xformOp"):
                    for root in self.ancestors.get(path, ()):
                        self.pending[root].add((path, key))
                asset = self.paths.get(path)
                if asset is not None:
                    self.pending[asset.root].add((path, key))
            elif prop.IsPrimPath():
                self._prim_changed(path, stage.GetPrimAtPath(prop), notice.GetChangedFields(prop))

    def _prim_changed(self, path, prim, fields):
        """Refresh membership on structural edits and ignore unrelated visual subtrees."""
        structural = not prim or not _STRUCTURAL_FIELDS.isdisjoint(fields)
        if structural:
            # Recomposition can replace descendants without a notice at each child.
            for root in self.ancestors.get(path, ()):
                self.pending[root].add((path, ""))
            prefix = path + "/"
            for name in tuple(self.materials):
                if name.startswith(prefix):
                    self._invalidate_material(name)
            for group in self.particle_scopes:
                if group.startswith(prefix):
                    self.particle_changes[group].add(path)

        asset = self.paths.get(path)
        scope = path.rpartition("/")[0]
        if path in self.particle_scopes:
            self.particle_changes[path].add(path)
        if scope in self.particle_scopes:
            if not prim or not prim.IsActive() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                if path in self.particles:
                    self.remove(path)
                    return
            elif path not in self.particles:
                self.particle_changes[scope].add(path)
        if asset is None:
            parent = self._parent_asset(path)
            # A metadata edit on a container does not introduce the joints or
            # colliders already below it. Only structural edits need a subtree scan.
            if parent is not None and contains_physics(prim, subtree=structural):
                self.pending[parent.root].add((path, ""))
        elif not prim and isinstance(asset, Asset) and path in asset.external:
            del asset.external[path]
            self.paths.pop(path, None)
        elif structural or (
            "apiSchemas" in fields
            and isinstance(asset, Asset)
            and asset.schemas.get(path, frozenset()) != _schemas(prim)
        ):
            self.pending[asset.root].add((path, ""))

    def cloth(self, stage, path):
        asset = self.paths[path]
        for name, key in sorted(self.pending.get(asset.root, ())):
            prim = stage.GetPrimAtPath(name)
            if key.startswith("xformOp"):
                asset.frames.local[name] = Frame.read(prim)
            elif not key:
                self.load_cloth(stage.GetPrimAtPath(asset.mesh), self.owners.get(asset.root))
                return self.paths[path]
            elif name == asset.mesh:
                asset.set(key, prim.GetAttribute(key).Get())
        self.pending.pop(asset.root, None)
        return asset

    def _current(self, stage, root):
        asset = self.assets.get(root.path)
        if asset is None:
            raise RuntimeError(f"No rigid input was registered for {root.path}")
        changes = self.pending.get(root.path)
        if not changes:
            return asset
        updated = set()
        for path, key in sorted(changes):
            if key in ("points", "faceVertexIndices", "faceVertexCounts") and path in asset.source.meshes:
                if path not in updated:
                    prim = stage.GetPrimAtPath(path)
                    asset.source = self.reader.replace_mesh(asset.source, prim, newton.usd.MeshTopology.read(prim))
                    updated.add(path)
            elif key.startswith("xformOp") and path in asset.frames.local:
                asset.frames.local[path] = Frame.read(stage.GetPrimAtPath(path))
            elif key == "material":
                if not self._refresh_material(stage, asset, path):
                    break
            elif path not in asset.external and (
                key in _DIRECT or (key.startswith("drive:") and key.rsplit(":", 1)[-1] in _DRIVE_FIELDS)
            ):
                value = stage.GetPrimAtPath(path).GetAttribute(key).Get()
                if value is None:
                    break
                self.set(path, key, value)
            else:
                break
        else:
            self.pending.pop(root.path, None)
            return asset
        # New or removed geometry, changed relationships and replaced references
        # form a new input revision. Keep the notice until a successful import.
        replacement = self._read(stage.GetPrimAtPath(root.path), not root.fixed_base, root.ignore_paths)
        self._register(replacement, self.owners.get(root.path))
        return replacement

    def prepare(self, stage, roots, macro_particles):
        for path in self.particles.difference(macro_particles):
            self.remove(path)
        systems = defaultdict(list)
        for path, system in macro_particles.items():
            systems[system.prim_path].append(path)
        ordered = roots + tuple(
            RigidAsset(name, False, particle_root=True, particle_paths=tuple(paths))
            for name, paths in sorted(systems.items())
        )
        for entry in roots:
            if isinstance(entry, ClothAsset):
                self.cloth(stage, entry.path)
        rigid = {entry.path: entry for entry in ordered if isinstance(entry, RigidAsset)}
        inputs = {}
        external = []
        owners = {root.path for root in roots}
        for path, root in rigid.items():
            if root.particle_root:
                for particle in root.particle_paths:
                    if particle not in self.particles:
                        raise RuntimeError(f"Unregistered particle {particle}")
                    source = self._current(stage, RigidAsset(particle, False))
                    inputs[particle] = source.resolve(True)
                continue
            asset = self._current(stage, root)
            inputs[path] = asset.resolve(not root.fixed_base)
            for joint in asset.external.values():
                parent = self.paths.get(joint.parent)
                child = self.paths.get(joint.child)
                if (
                    parent is not None
                    and child is not None
                    and parent is not child
                    and parent.root in owners
                    and child.root in owners
                ):
                    external.append(joint)
        return SceneAssets(ordered, rigid, tuple(external)), inputs
