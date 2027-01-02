from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import Delaunay
import torch as th

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.macros import gm
from omnigibson.usd import NATIVE_ASSETS, get_asset_importer
from omnigibson.utils.geometry_utils import (
    check_points_in_cone,
    check_points_in_cube,
    check_points_in_cylinder,
    check_points_in_sphere,
)
import omnigibson.utils.transform_utils as T
from omnigibson.usd.stage import (
    StageReference,
    stage_reference,
    is_active_child,
    require_prim,
    resolve_for_load,
    set_prim_attribute,
    validate_relative_prim_path,
)
from omnigibson.usd.authoring import TransformEditor, get_prim_scale
from omnigibson.usd.transform import TransformAPI, has_bound_material, set_prim_scale
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import (
    PhysicsMaterial,
    delete_or_deactivate_prim,
    ensure_usd_api,
    fan_triangulate_faces,
    imported_topology,
    mesh_arrays,
    get_local_pose,
    get_world_pose,
    get_world_pose_with_scale,
    mesh_prim_shape_to_trimesh_mesh,
    scene_relative_prim_path_to_absolute,
)

if TYPE_CHECKING:
    from typing import Literal, Protocol

    from pxr import Usd
    from omnigibson.usd.handles import GeomPrim

    class _LocalMesh(Protocol):
        @property
        def points(self) -> th.Tensor: ...
        @property
        def scale(self) -> th.Tensor: ...
        def get_position_orientation(self, frame: Literal["parent"]) -> tuple[th.Tensor, th.Tensor]: ...


# Create module logger
log = create_module_logger(module_name=__name__)


def get_mesh_world_scale(mesh):
    """Read the composed USD scale for planners that consume CPU mesh coordinates."""
    matrix = lazy.pxr.UsdGeom.Xformable(mesh.prim).ComputeLocalToWorldTransform(lazy.pxr.Usd.TimeCode.Default())
    transform = lazy.pxr.Gf.Transform()
    transform.SetMatrix(matrix)
    return th.tensor(transform.GetScale(), device="cpu")


def set_mesh_scale(mesh, scale):
    if isinstance(mesh, ImportedMesh):
        set_prim_scale(mesh.prim, mesh.name, scale)
    else:
        mesh.scale = scale


def set_mesh_local_pose(mesh, position, orientation):
    """Write a complete parent-relative pose, preserving the editable path's dtype and device."""
    if isinstance(mesh, ImportedMesh):
        sim = og.require_simulator()
        TransformEditor(mesh.prim, mesh.prim_path).set_pose(
            th.as_tensor(position, dtype=th.float32, device=sim.device),
            th.as_tensor(orientation, dtype=th.float32, device=sim.device),
            parent_frame=True,
        )
    else:
        mesh.set_position_orientation(position=position, orientation=orientation, frame="parent")


def set_mesh_physics_material(mesh, physics_material, *, weaker_than_descendants=False):
    """Bind immediately and preserve the material object for later public access."""
    prim = mesh.prim
    binding_api = ensure_usd_api(prim, lazy.pxr.UsdShade.MaterialBindingAPI)
    tokens = lazy.pxr.UsdShade.Tokens
    strength = tokens.weakerThanDescendants if weaker_than_descendants else tokens.strongerThanDescendants
    with og.require_simulator().editing_usd():
        binding_api.Bind(physics_material.material, bindingStrength=strength, materialPurpose="physics")
    importer = get_asset_importer(prim.GetStage())
    if importer is not None:
        importer.bind_material(prim, physics_material)
    mesh._applied_physics_material = physics_material


def set_mesh_color(mesh, rgb):
    """Preserve the material lookup and display-color edit for a headless marker."""
    rgb = th.as_tensor(rgb)
    prim = mesh.prim
    if has_bound_material(prim):
        mesh.material.diffuse_color_constant = rgb
    else:
        set_prim_attribute(prim, "primvars:displayColor", rgb.cpu().numpy())


def set_mesh_opacity(mesh, opacity):
    """Author opacity on a bound material or on the mesh itself."""
    prim = mesh.prim
    if has_bound_material(prim):
        mesh.material.opacity_constant = opacity
    else:
        set_prim_attribute(prim, "primvars:displayOpacity", [opacity])


class _MeshGeometry:
    """The geometry calculations used by both rigid-body import and public mesh handles."""

    if TYPE_CHECKING:
        # Queries read the same shape data from an ImportedMesh or an editable handle.
        _mesh_type: str | None

        @property
        def prim(self) -> Usd.Prim: ...
        @property
        def scaled_transform(self) -> th.Tensor: ...
        @property
        def points_in_world_frame(self) -> th.Tensor: ...

        def get_attribute(self, attr: str) -> object: ...

    @property
    def purpose(self):
        """USD imageable purpose (default, render, proxy or guide)."""
        return self.get_attribute("purpose")

    @purpose.setter
    def purpose(self, value):
        set_prim_attribute(require_prim(self.prim), "purpose", value)

    def _copy_cached_geometry_to(self, target):
        """Keep existing cached_property values without evaluating any missing geometry."""
        cache = vars(self)
        for key in _CACHED_GEOMETRY:
            if key in cache:
                setattr(target, key, cache[key])

    @property
    def geom_type(self):
        """USD geometry type, such as Mesh or Sphere."""
        return require_prim(self.prim).GetPrimTypeInfo().GetTypeName()

    @cached_property
    def points_and_faces(self):
        mesh = require_prim(self.prim)
        mesh_type = mesh.GetPrimTypeInfo().GetTypeName()
        if mesh_type == "Mesh":
            points, face_indices, face_vertex_counts = mesh_arrays(mesh)

            faces = fan_triangulate_faces(face_vertex_counts, face_indices)
        else:
            tm = mesh_prim_shape_to_trimesh_mesh(mesh)
            points = th.tensor(tm.vertices, dtype=th.float32)
            faces = th.tensor(tm.faces, dtype=th.int)
        return points, faces

    @property
    def points(self):
        return self.points_and_faces[0]

    @property
    def faces(self):
        return self.points_and_faces[1]

    @cached_property
    def extent(self):
        """
        Returns:
            th.tensor: The unscaled 3d extent of the mesh in its local frame.
        """
        points = self.points
        # Small CPU meshes need only the extrema. Indexed reductions can wake a thread
        # team for every mesh. Keep the original tie gradients and non-finite handling.
        if (
            gm.PHYSICS_BACKEND == "newton"
            and og.sim is not None
            and og.sim.is_stopped()
            and points.device.type == "cpu"
            and not points.requires_grad
            and points.numel()
        ):
            extent = points.amax(dim=0) - points.amin(dim=0)
            if th.isfinite(extent).all():
                return extent
        return th.max(points, dim=0).values - th.min(points, dim=0).values

    @property
    def points_in_parent_frame(self: "_LocalMesh"):
        points = self.points
        if points is None:
            return None
        position, orientation = self.get_position_orientation(frame="parent")
        # points/scale are always CPU (raw USD-authored geometry), but position/orientation now track
        # og.sim.device (see usd_utils.get_local_pose()) -- match points' device here since this is a
        # purely local-frame geometric computation, not something that needs to combine with live
        # physics-state tensors elsewhere (callers needing that go through transform_local_points_to_world,
        # which does its own device matching against the target world transform).
        scale = self.scale.to(points.device)
        points_scaled = points * scale
        points_rotated = (T.quat2mat(orientation.to(points.device)) @ points_scaled.T).T
        points_transformed = points_rotated + position.to(points.device)
        return points_transformed

    @cached_property
    def delaunay_triangulation(self):
        return Delaunay(self.points.numpy())

    def check_local_points_in_volume(self, particle_positions_in_mesh_frame):
        if self._mesh_type == "Mesh":
            return (
                th.as_tensor(
                    self.delaunay_triangulation.find_simplex(particle_positions_in_mesh_frame.cpu().numpy()),
                    device=particle_positions_in_mesh_frame.device,
                )
                >= 0
            )
        elif self._mesh_type == "Sphere":
            return check_points_in_sphere(
                size=self.get_attribute("radius"),
                particle_positions=particle_positions_in_mesh_frame,
            )
        elif self._mesh_type == "Cylinder":
            return check_points_in_cylinder(
                size=[self.get_attribute("radius"), self.get_attribute("height")],
                particle_positions=particle_positions_in_mesh_frame,
            )
        elif self._mesh_type == "Cone":
            return check_points_in_cone(
                size=[self.get_attribute("radius"), self.get_attribute("height")],
                particle_positions=particle_positions_in_mesh_frame,
            )
        elif self._mesh_type == "Cube":
            return check_points_in_cube(
                size=self.get_attribute("size"),
                particle_positions=particle_positions_in_mesh_frame,
            )
        else:
            raise ValueError(f"Cannot check in volume for mesh of type: {self._mesh_type}")

    def check_points_in_volume(self, particle_positions_world):
        # Move particles into local frame
        world_pose_w_scale = self.scaled_transform
        particle_positions_world_homogeneous = th.cat(
            (
                particle_positions_world,
                th.ones((particle_positions_world.shape[0], 1), device=particle_positions_world.device),
            ),
            dim=1,
        )
        inv_transform = th.linalg.inv(world_pose_w_scale)
        # NOTE: deliberately NOT `homogeneous @ inv_transform.T` -- that matmul form is a confirmed-broken
        # CUDA kernel on this GPU/torch combination (RTX 5090, sm_120, torch 2.11.0+cu130) specifically for
        # a batch size >1 against a non-contiguous 4x4 matrix (scaled_transform has stride (1,4), a
        # transposed view): it silently returns wrong results for every row once N>1, while N=1 and CPU are
        # both correct (see det3x3/prod3/quat_multiply in transform_utils.py for the same class of bug on
        # this hardware). This broadcast-multiply-sum form computes the identical math via elementwise ops
        # instead of a batched GEMM, sidestepping the broken kernel -- verified correct against N=1 and CPU
        # for the same inputs.
        homogeneous = particle_positions_world_homogeneous.to(world_pose_w_scale.device)
        particle_positions_local = (homogeneous.unsqueeze(1) * inv_transform).sum(dim=-1)[:, :3]
        return self.check_local_points_in_volume(particle_positions_local)

    @property
    def aabb(self):
        points_transformed = self.points_in_world_frame

        aabb_lo = th.min(points_transformed, dim=0).values
        aabb_hi = th.max(points_transformed, dim=0).values
        return aabb_lo, aabb_hi

    @property
    def aabb_extent(self):
        """
        Bounding box extent of this geom prim

        Returns:
            3-array: (x,y,z) bounding box
        """
        min_corner, max_corner = self.aabb
        return max_corner - min_corner

    @property
    def aabb_center(self):
        """
        Bounding box center of this geom prim

        Returns:
            3-array: (x,y,z) bounding box center
        """
        min_corner, max_corner = self.aabb
        return (max_corner + min_corner) / 2.0


# Only values shared by both representations survive publication. Ownership,
# stage references and editing state belong to their respective representations.
_CACHED_GEOMETRY = tuple(name for name, attr in vars(_MeshGeometry).items() if isinstance(attr, cached_property))


class GeometryAPI(_MeshGeometry, TransformAPI):
    """Read and edit an existing USD geometry node.

    The owning link classifies shapes as visual or collision geometry and applies
    collision settings to the appropriate group.

    Args:
        relative_prim_path (str): USD path relative to the scene.
        name (str): Unique name within the scene.
        load_config (dict or None): Optional mesh loading settings.
    """

    def __init__(
        self,
        relative_prim_path,
        name,
        load_config=None,
    ):
        self._mesh_type: str | None = None
        self._applied_physics_material = None

        # Run super method
        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            load_config=load_config,
        )

    def _load(self):
        return _missing_geometry()

    def _post_load(self):
        super()._post_load()
        self._mesh_type = self.prim.GetTypeName()

    def _display_value(self, material_input, attribute):
        if self.has_material():
            return getattr(self.material, material_input)
        values = self.get_attribute(attribute)
        return None if values is None else th.tensor(values)[0]

    @property
    def color(self):
        """
        Returns:
            None or 3-array: If set, the default RGB color used for this visual geom
        """
        return self._display_value("diffuse_color_constant", "primvars:displayColor")

    @color.setter
    def color(self, rgb):
        """
        Sets the RGB color of this visual mesh

        Args:
            3-array: The default RGB color used for this visual geom
        """
        set_mesh_color(self, rgb)

    @property
    def opacity(self):
        """
        Returns:
            None or float: If set, the default opacity used for this visual geom
        """
        return self._display_value("opacity_constant", "primvars:displayOpacity")

    @opacity.setter
    def opacity(self, opacity):
        """
        Sets the opacity of this visual mesh

        Args:
            opacity: The default opacity used for this visual geom
        """
        set_mesh_opacity(self, opacity)

    @cached_property
    def mesh_face_centroids(self):
        return self.points[self.faces].mean(dim=1)

    @cached_property
    def mesh_face_normals(self):
        # Get the vertices for each triangle
        vertices = self.points[self.faces]  # Shape: (N_triangles, 3, 3)

        # Compute two edges of each triangle
        edge1 = vertices[:, 1] - vertices[:, 0]  # Shape: (N_triangles, 3)
        edge2 = vertices[:, 2] - vertices[:, 0]  # Shape: (N_triangles, 3)

        # Compute the cross product of the two edges to get the normal vector
        face_normals = th.cross(edge1, edge2, dim=1)  # Shape: (N_triangles, 3)

        # Normalize the normal vectors
        face_normals_norm = th.norm(face_normals, dim=1, keepdim=True)

        # Handle potential division by zero for degenerate faces
        epsilon = 1e-8
        face_normals_norm = th.clamp(face_normals_norm, min=epsilon)

        face_normals = face_normals / face_normals_norm

        return face_normals

    @property
    def points_in_world_frame(self):
        return self.transform_local_points_to_world(self.points)

    def apply_physics_material(self, physics_material, weaker_than_descendants=False):
        """
        Used to apply physics material to the held prim and optionally its descendants.

        Args:
            physics_material (PhysicsMaterial): physics material to be applied to the held prim. This where you want to
                                                define friction, restitution..etc. Note: if a physics material is not
                                                defined, the defaults will be used from PhysX.
            weaker_than_descendants (bool, optional): True if the material shouldn't override the descendants
                                                      materials, otherwise False. Defaults to False.
        """
        set_mesh_physics_material(self, physics_material, weaker_than_descendants=weaker_than_descendants)

    def get_applied_physics_material(self):
        """
        Returns the current applied physics material in case it was applied using apply_physics_material or not.

        Returns:
            PhysicsMaterial: the current applied physics material.
        """
        if self._applied_physics_material is not None:
            return self._applied_physics_material
        else:
            physics_binding = self._binding_api.GetDirectBinding(materialPurpose="physics")
            path = physics_binding.GetMaterialPath()
            if path == "":
                return None
            else:
                with og.require_simulator().editing_usd():
                    self._applied_physics_material = PhysicsMaterial(prim_path=path)
                return self._applied_physics_material


def _missing_geometry():
    raise NotImplementedError("By default, a geom prim cannot be created from scratch.")


def import_mesh(scene, relative_prim_path, name, load_config=None, *, prim=None, verified_poses=None):
    """Resolve and author a link shape or visual marker before storing its data."""
    validate_relative_prim_path(relative_prim_path)
    path = scene_relative_prim_path_to_absolute(scene, relative_prim_path)
    if og.sim is None:
        raise RuntimeError("Mesh import requires an active simulator.")
    stage = og.sim.stage
    # A new marker or reactivated subtree needs the same lookup as an editable
    # mesh. Only the link importer can provide an already traversed child.
    if not is_active_child(prim, stage, path):
        prim = resolve_for_load(path, _missing_geometry)
        verified_poses = None
    prepared = load_config is not None and load_config.get("xform_props_pre_loaded", False)
    scale = TransformEditor(prim, path).import_scale(
        lambda: get_world_pose(path), prepared=prepared, verified_poses=verified_poses
    )
    return ImportedMesh(
        name=name,
        relative_prim_path=relative_prim_path,
        prim_path=path,
        original_scale=scale,
        _mesh_type=prim.GetTypeName(),
        _load_config=load_config,
        _stage_ref=stage_reference(prim),
    )


def collision_points_in_link_frame(meshes, world_to_link):
    """Transform each mesh through world space into the scaled link frame."""
    sim = og.require_simulator()
    read = getattr(sim.physics_backend, "get_world_transforms_with_scale", None)
    if (
        not NATIVE_ASSETS
        or len(meshes) < 2
        or read is None
        or world_to_link.dtype != th.float32
        or not all(type(mesh) is ImportedMesh for mesh in meshes)
    ):
        for mesh in meshes:
            points = mesh.points_in_world_frame
            if points is not None and len(points):
                yield mesh, T.transform_points(points, world_to_link)
        return

    matrices = read([mesh.prim for mesh in meshes])
    transforms = th.as_tensor(np.asarray(matrices, dtype=np.float32), device=sim.device).mT
    # Read the predicate results once per link. Keep both matrix products at their
    # original shapes and in the original order to preserve rounding and signed zeros.
    checks = th.cat((transforms, world_to_link.unsqueeze(0)))
    skip = T.is_identity_transform(checks).tolist()
    link_is_identity = skip.pop()
    for mesh, transform, mesh_is_identity in zip(meshes, transforms, skip, strict=True):
        points = mesh.points.to(transform.device)
        if not len(points):
            continue
        world = points.clone().contiguous() if mesh_is_identity else T.apply_point_transform(points, transform)
        yield mesh, world.clone().contiguous() if link_is_identity else T.apply_point_transform(world, world_to_link)


# Bound the homogeneous float32 buffer to 4 MiB. Also cap the number
# of inverse poses and transform queries for runs of tiny links.
_MAX_BATCH_VERTICES = (4 * 1024**2) // (4 * np.dtype(np.float32).itemsize)
_MAX_BATCH_LINKS = 64


def prepare_link_meshes(links):
    """Populate cold collision data in bounded runs of native links with private triangle arrays."""
    from omnigibson.objects.newton_entity import NewtonDynamicLink, NewtonKinematicLink

    def publish(batch):
        groups = [(meshes, T.pose_inv(T.pose2mat(link.get_position_orientation()))) for link, meshes in batch]
        for (link, _), points in zip(batch, collision_points_for_links(groups), strict=True):
            link.collision_mesh_cpu_data = link._join_collision_meshes(points)

    pending = []
    count = 0
    for link in links:
        if "collision_mesh_cpu_data" in vars(link):
            continue
        if type(link) not in (NewtonKinematicLink, NewtonDynamicLink):
            break
        meshes = link._require_geometry().collision.values()
        if len(meshes) < 2 or not all(
            type(m) is ImportedMesh
            and "points_and_faces" in vars(m)
            and m.points.device.type == "cpu"
            and m.points.dtype == th.float32
            and not m.points.requires_grad
            and len(m.points)
            for m in meshes
        ):
            continue
        size = sum(len(m.points) for m in meshes)
        if size > _MAX_BATCH_VERTICES:
            continue
        if pending and (len(pending) >= _MAX_BATCH_LINKS or count + size > _MAX_BATCH_VERTICES):
            publish(pending)
            pending.clear()
            count = 0
        pending.append((link, meshes))
        count += size
    if pending:
        publish(pending)


def collision_points_for_links(groups):
    """Transform prevalidated CPU meshes, sharing uploads and identity checks across links."""
    sim = og.require_simulator()
    meshes = [mesh for group, _ in groups for mesh in group]
    read = getattr(sim.physics_backend, "get_world_transforms_with_scale", None)
    if read is None:
        raise RuntimeError("Batching collision meshes requires a Newton transform reader")
    matrices = read([mesh.prim for mesh in meshes])
    transforms = th.as_tensor(np.asarray(matrices, dtype=np.float32), device=sim.device).mT
    inverses = th.stack([inverse for _, inverse in groups])
    identity = T.is_identity_transform(th.cat((transforms, inverses))).tolist()
    vertices = [mesh.points for mesh in meshes]
    xyz = th.cat(vertices).to(transforms.device, non_blocking=True)
    xyzw = th.cat((xyz, xyz.new_ones((len(xyz), 1))), dim=1)
    blocks = xyzw.split([len(points) for points in vertices])
    row = 0
    for (group, inverse), link_is_identity in zip(groups, identity[len(meshes) :], strict=True):
        transformed = []
        for mesh in group:
            # Preserve each matrix product and its shape. The second transform
            # starts with a fresh homogeneous coordinate, just like the first.
            points = blocks[row]
            if not identity[row]:
                points = th.mm(transforms[row], points.t()).t().contiguous()
                points[:, 3] = 1.0
            if not link_is_identity:
                points = th.mm(inverse, points.t()).t()
            transformed.append((mesh, points[:, :3]))
            row += 1
        yield transformed


@dataclass(eq=False)
class ImportedMesh(_MeshGeometry):
    """Link-owned shape data and per-instance query caches, without a USD node."""

    name: str
    relative_prim_path: str
    prim_path: str
    original_scale: th.Tensor
    _mesh_type: str | None
    _load_config: dict | None
    _stage_ref: StageReference | None

    # Populated only if the backend supplies precomputed collision geometry.
    _collision_data = None
    _applied_physics_material = None
    material = None

    def _detach(self):
        self._stage_ref = None

    def _current_stage(self):
        if self._stage_ref is None:
            raise ValueError(f"Removed geometry at {self.prim_path}")
        return self._stage_ref.get()

    @property
    def prim(self):
        return self._current_stage().GetPrimAtPath(self.prim_path)

    def get_attribute(self, attr):
        return self.prim.GetAttribute(attr).Get()

    def get_position_orientation(self, frame="world"):
        self._current_stage()
        if frame == "parent":
            return get_local_pose(self.prim_path)
        assert frame == "world"
        return get_world_pose(self.prim_path)

    @property
    def scale(self):
        return get_prim_scale(self.prim)

    @property
    def scaled_transform(self):
        self._current_stage()
        return get_world_pose_with_scale(self.prim_path)

    @property
    def points_in_world_frame(self):
        transform = self.scaled_transform
        return T.transform_points(self.points.to(transform.device), transform)

    def import_collision_geometry(self, data):
        """Prepare private tensors for the extent check without aliasing other asset instances."""
        if data is None:
            return None
        self._collision_data = data
        # Seed the same cached_property used by ordinary shape reads.
        vars(self)["points_and_faces"] = tuple(th.from_numpy(x.copy()) for x in data.source.arrays())
        return data.volume, th.from_numpy(data.center_mass()).to(dtype=th.float32)

    def imported_world_volume(self):
        data = self._collision_data
        if data is None:
            return None
        prim = self.prim
        if not data.matches(prim, imported_topology(prim)):
            return None
        return data.world_volume(get_world_pose_with_scale(self.prim_path, device="cpu"))


def editable_mesh(data: ImportedMesh, scene, *, initialized: bool) -> "GeomPrim":
    """Adopt the authored transform and any existing caches without repeating USD writes."""
    # The recreation API distinguishes an omitted argument from an explicit None.
    config = {} if data._load_config is None else {"load_config": data._load_config}
    from omnigibson.usd.handles import GeomPrim

    mesh = GeomPrim(relative_prim_path=data.relative_prim_path, name=data.name, **config)
    mesh._adopt_transform(scene, data)
    mesh._mesh_type = data._mesh_type
    mesh._applied_physics_material = data._applied_physics_material
    data._copy_cached_geometry_to(mesh)
    if initialized:
        mesh.initialize()
    return mesh


def detach_mesh_import(item: "ImportedMesh | GeomPrim | None") -> None:
    """Revoke a shape and outstanding reads without modifying its siblings or the stage."""
    if isinstance(item, ImportedMesh) or (NATIVE_ASSETS and isinstance(item, GeometryAPI)):
        item._detach()


def remove_prim_or_mesh(item):
    """Delete private geometry directly. Public objects also own cleanup callbacks."""
    if not isinstance(item, ImportedMesh):
        item.remove()
        return
    if item._stage_ref is None:
        return
    item._stage_ref.get()
    if not delete_or_deactivate_prim(item.prim_path):
        log.warning(f"Could not delete or deactivate {item.prim_path}")
    else:
        item._detach()


def import_visual_mesh(scene, relative_prim_path, name):
    """Import a marker or particle authored during play, without reusing a stopped-scene pose."""
    if NATIVE_ASSETS and not og.require_simulator().render_backend.supports_materials:
        return import_mesh(scene, relative_prim_path, name)
    from omnigibson.usd.handles import GeomPrim

    mesh = GeomPrim(relative_prim_path=relative_prim_path, name=name)
    mesh.load(scene)
    return mesh
