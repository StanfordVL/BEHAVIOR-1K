"""Import one composed rigid link. Physics objects consume the result without walking the stage."""

from itertools import chain
from typing import TYPE_CHECKING
from dataclasses import dataclass, field

import numpy as np
import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.usd import NATIVE_ASSETS
from omnigibson.usd.authoring import get_prim_scale, import_rotation_matrix
from omnigibson.usd.geometry import ImportedMesh, editable_mesh, import_mesh, remove_prim_or_mesh
from omnigibson.usd.stage import stage_reference, set_prim_attribute
from omnigibson.utils.constants import GEOM_TYPES
import omnigibson.utils.transform_utils as T
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import (
    _pose_values,
    absolute_prim_path_to_scene_relative,
    apply_collision_approximation,
    check_extent_radius_ratio,
    get_mesh_volume_and_com,
    imported_topology,
)

if TYPE_CHECKING:
    from omnigibson.usd.handles import GeomPrim

log = create_module_logger(module_name=__name__)


class CollisionEdits:
    """Native links retain paths, including APIs on non-mesh scopes. Resolve schemas only for edits."""

    def __init__(self, root):
        self.stage = stage_reference(root) if NATIVE_ASSETS else None
        self.retired = False
        self.scopes = []
        self.meshes = []
        self.engine = []

    def check_active(self):
        if self.retired:
            raise ValueError("This geometry import is no longer active")
        if self.stage is not None:
            self.stage.get()

    def add_scope(self, prim):
        self.scopes.append(stage_reference(prim) if self.stage else lazy.pxr.UsdPhysics.CollisionAPI(prim))

    def add_mesh(self, prim):
        self.meshes.append(stage_reference(prim) if self.stage else (prim, lazy.pxr.UsdPhysics.MeshCollisionAPI(prim)))

    def colliders(self):
        self.check_active()
        if self.stage is None:
            return self.scopes
        return [lazy.pxr.UsdPhysics.CollisionAPI.Get(ref.get(), ref.path) for ref in self.scopes]

    def set_approximation(self, value):
        self.check_active()
        meshes = self.meshes
        if self.stage is not None:
            prims = [ref.get().GetPrimAtPath(ref.path) for ref in meshes]
            meshes = [(prim, lazy.pxr.UsdPhysics.MeshCollisionAPI(prim)) for prim in prims]
        for prim, schema in meshes:
            apply_collision_approximation(prim, schema, value)


@dataclass(slots=True)
class LinkGeometry:
    """One generation of imported shapes, replaced as a unit on a mesh refresh."""

    edits: CollisionEdits
    visual: dict[str, "ImportedMesh | GeomPrim"] = field(default_factory=dict)
    collision: dict[str, "ImportedMesh | GeomPrim"] = field(default_factory=dict)
    initialized: bool = False

    def _meshes(self):
        # Public edits may delete one mesh before its parent link.
        for mesh in chain(self.collision.values(), self.visual.values()):
            if isinstance(mesh, ImportedMesh):
                if mesh._stage_ref is not None:
                    yield mesh
            elif mesh._prim is not None:
                yield mesh

    def initialize(self):
        """Only published meshes participate in the handle lifecycle."""
        if not self.initialized:
            for mesh in self._meshes():
                if not isinstance(mesh, ImportedMesh) and not mesh.initialized:
                    mesh.initialize()
            self.initialized = True

    def publish(self, scene, *, collision):
        """Each group is imported and published as a unit. Keep the same public dictionary."""
        self.edits.check_active()
        shapes = self.collision if collision else self.visual
        if isinstance(next(iter(shapes.values()), None), ImportedMesh):
            handles = {}
            for key, mesh in shapes.items():
                assert isinstance(mesh, ImportedMesh)
                handles[key] = editable_mesh(mesh, scene, initialized=self.initialized)
            shapes.update(handles)
        return shapes

    def check_removal(self):
        """Reject stale children before deleting any of their siblings."""
        self.edits.check_active()
        if self.edits.stage is not None:
            for mesh in self._meshes():
                if isinstance(mesh, ImportedMesh):
                    mesh._current_stage()
                else:
                    mesh._check_target()

    def remove(self):
        self.check_removal()
        for mesh in self._meshes():
            remove_prim_or_mesh(mesh)
        self.detach()

    def detach(self):
        if self.edits.stage is None or self.edits.retired:
            return
        for mesh in self._meshes():
            mesh._detach()
        self.edits.retired = True


def _shapes(root, edits, backend):
    """Traverse once in authoring order. Descendants inherit collision classification from their scope."""
    geom_prims = []

    def _find_geom_prims(prim, is_collision=False):
        # If this prim has collision APIs, add them to the link-level lists
        if prim.HasAPI(lazy.pxr.UsdPhysics.CollisionAPI):
            edits.add_scope(prim)
            is_collision = True
        engine_collision_api = backend.get_collision_api(prim)
        if engine_collision_api is not None:
            edits.engine.append(engine_collision_api)
            is_collision = True

        if prim.GetPrimTypeInfo().GetTypeName() in GEOM_TYPES:
            # MeshCollisionAPI is inherently per-geom-prim; store alongside prim reference
            check_dimensions = prim.HasAPI(lazy.pxr.UsdPhysics.MeshCollisionAPI)
            if check_dimensions:
                edits.add_mesh(prim)
            geom_prims.append((prim, is_collision, check_dimensions))

        for child in prim.GetChildren():
            _find_geom_prims(child, is_collision)

    _find_geom_prims(root)
    return geom_prims


def _capture_moment(prim, volume, com):
    """Snapshot the current child frame before any later USD edits."""
    if com.device.type != "cpu" or com.dtype != th.float32 or com.shape != (3,) or com.requires_grad:
        return None
    scale = prim.GetAttribute("xformOp:scale").Get()
    if not isinstance(scale, (lazy.pxr.Gf.Vec3d, lazy.pxr.Gf.Vec3f, lazy.pxr.Gf.Vec3h)):
        return None
    matrix = lazy.pxr.UsdGeom.Xformable(prim).GetLocalTransformation(lazy.pxr.Usd.TimeCode.Default())
    position, orientation = _pose_values(matrix)
    return volume, (*position, *scale, *com.tolist()), orientation


def _append_moments(rows, coms, vols, device):
    """Upload positions, scales and centers once. Retain each original matrix-vector product."""
    if not rows:
        return
    packed = np.asarray([(*data, volume) for volume, data, _ in rows], dtype=np.float32)
    values = th.from_numpy(packed).to(device, non_blocking=True)
    positions, scales, centers, volumes = values.split((3, 3, 3, 1), dim=1)
    # Keep the left-to-right scalar products from T.prod3. Its compiled scalar
    # path would specialize a new graph for each group size.
    vols.extend(volumes[:, 0] * (scales[:, 0] * scales[:, 1] * scales[:, 2]))
    for (_, _, quaternion), pos, point in zip(rows, positions, centers * scales, strict=True):
        rotation = import_rotation_matrix(th.tensor(quaternion, device="cpu", dtype=th.float32), device=device)
        coms.append(rotation @ point + pos)
    rows.clear()


def import_link_geometry(root, scene, name, prepared, *, defer_meshes, contact_offset, rest_offset):
    """Finish all required USD writes and validations before publishing the link."""
    sim = og.require_simulator()
    edits = CollisionEdits(root)
    result = LinkGeometry(edits)
    shapes = _shapes(root, edits, sim.physics_backend)
    with sim.editing_usd():
        for api in edits.engine:
            api.GetContactOffsetAttr().Set(contact_offset)
            api.GetRestOffsetAttr().Set(rest_offset)
    # Templates can be added while playing. Use the same live pose and volume
    # reads as an editable mesh, without publishing a handle for those reads.
    reuse_geometry = defer_meshes and sim.is_stopped()
    verified_poses = {} if reuse_geometry else None
    geometry = getattr(sim.physics_backend, "collision_geometry", None) if reuse_geometry else None
    pack = (
        reuse_geometry
        and getattr(sim.physics_backend, "physics_equivalent", False)
        and th.device(sim.device).type == "cuda"
        and th.get_default_dtype() == th.float32
    )
    pending = []
    coms, vols = [], []
    for prim, is_collision, check_dimensions in shapes:
        mesh_name, mesh_path = prim.GetName(), prim.GetPath().pathString
        mesh_kwargs = {
            "relative_prim_path": absolute_prim_path_to_scene_relative(scene, mesh_path),
            "name": f"{name}:{'collision' if is_collision else 'visual'}_{mesh_name}",
            "load_config": {"xform_props_pre_loaded": prepared},
        }
        ordinary_mesh = prim.GetTypeName() == "Mesh" and "meta" not in mesh_kwargs["name"]
        if defer_meshes:
            mesh = import_mesh(
                scene,
                prim=prim,
                verified_poses=verified_poses if ordinary_mesh else None,
                **mesh_kwargs,
            )
        else:
            from omnigibson.usd.handles import GeomPrim

            mesh = GeomPrim(**mesh_kwargs)
            mesh.load(scene)
        if is_collision:
            # Collision meshes should not show up in rendering by default
            set_prim_attribute(prim, "purpose", "guide")
            result.collision[mesh_name] = mesh

            # Reuse the composed child during import. No shape needs to resolve
            # its own stage address just to read the same geometry again.
            imported = None
            if check_dimensions and ordinary_mesh and geometry is not None and isinstance(mesh, ImportedMesh):
                imported = mesh.import_collision_geometry(geometry.read(prim, imported_topology(prim)))
            volume, com = get_mesh_volume_and_com(prim) if imported is None else imported
            # We need to transform the volume and CoM from the mesh's local frame to the link's local frame
            row = _capture_moment(prim, volume, com) if pack and ordinary_mesh and type(mesh) is ImportedMesh else None
            if row is not None:
                pending.append(row)
            else:
                _append_moments(pending, coms, vols, sim.device)
                local_pos, local_orn = mesh.get_position_orientation(frame="parent")
                scale = get_prim_scale(prim) if defer_meshes else mesh.scale
                vols.append(volume * T.prod3(scale))
                # Trimesh computes the center on the CPU. The local pose and scale use the simulation device.
                device_com = com.to(local_orn.device, non_blocking=NATIVE_ASSETS)
                coms.append(import_rotation_matrix(local_orn) @ (device_com * scale) + local_pos)
            # If the ratio between the max extent and min radius is too large (i.e. shape too oblong), use
            # boundingCube approximation for the underlying collision approximation for GPU compatibility
            if check_dimensions and not check_extent_radius_ratio(mesh, com, prim=prim):
                log.warning(f"Got overly oblong collision mesh: {mesh.name}; use boundingCube approximation")
                apply_collision_approximation(prim, lazy.pxr.UsdPhysics.MeshCollisionAPI(prim), "boundingCube")
        else:
            result.visual[mesh_name] = mesh
            # TODO: tmp fix for visible metalinks
            if "meta" in mesh.name:
                if "togglebutton" in mesh.name:
                    # Make sure togglebutton mesh is visible
                    set_prim_attribute(prim, "purpose", "default")
                elif any(
                    metalink in mesh.name
                    for metalink in [
                        "particlesource",
                        "particlesink",
                        "fillable",
                        "particleremover",
                        "particleapplier",
                        "slicer",
                    ]
                ):
                    # Make sure particlesource, particlesink and fillable meshes are not visible
                    set_prim_attribute(prim, "purpose", "guide")

    # If we have any collision meshes, compute the center of mass from collision geometry
    _append_moments(pending, coms, vols, sim.device)
    center = None
    if coms:
        coms_tensor = th.stack(coms)
        # vols' elements are 0-d tensors now (volume * T.prod3(mesh.scale) tracks og.sim.device) --
        # th.stack (not th.tensor, which mishandles/CPU-defaults a list of tensors) to match.
        vols_tensor = th.stack(vols).unsqueeze(1)
        center = th.sum(coms_tensor * vols_tensor, dim=0) / th.sum(vols_tensor)
    return result, center
