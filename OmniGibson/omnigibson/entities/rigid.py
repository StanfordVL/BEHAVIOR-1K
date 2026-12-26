from pathlib import Path
from functools import cached_property
import re
import math
from typing import TYPE_CHECKING

import torch as th
from scipy.spatial import ConvexHull

import omnigibson as og
from omnigibson.macros import gm
import omnigibson.lazy as lazy
import omnigibson.utils.transform_utils as T
from omnigibson.macros import create_module_macros
from omnigibson.usd.geometry import ImportedMesh, collision_points_in_link_frame
from omnigibson.usd.rigid import LinkGeometry, import_link_geometry
from omnigibson.usd.stage import write_attribute
from omnigibson.usd.transform import TransformAPI
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import (
    ensure_usd_api,
    get_mesh_volume_and_com,
)

# Create module logger
log = create_module_logger(module_name=__name__)

# Create settings for this module
# Retain the existing macro namespace for user overrides.
m = create_module_macros(module_path=Path(__file__).parents[1] / "prims" / "rigid_prim.py")

m.DEFAULT_CONTACT_OFFSET = 0.001
m.DEFAULT_REST_OFFSET = 0.0
m.LEGACY_META_LINK_PATTERN = re.compile(r".*:(\w+)_([A-Za-z0-9]+)_(\d+)_link")


class RigidBodyAPI(TransformAPI):
    """Share geometry, mass and collision operations across dynamic and kinematic links.

    Each link owns its collision and visual meshes. The binding determines when editable
    mesh handles are created.

    Args:
        relative_prim_path (str): USD path relative to the scene.
        name (str): Unique name within the scene.
        load_config (dict or None): Optional link settings. A scalar scale applies to all axes. A three-element
            scale applies per axis. Mass is in kg and density is in kg/m^3. The visual_only flag
            disables collisions on the link.
    """

    # Dynamic and kinematic bodies implement gravity differently.
    if TYPE_CHECKING:

        def enable_gravity(self) -> None: ...
        def disable_gravity(self) -> None: ...

    _defer_meshes = False

    def __init__(
        self,
        relative_prim_path,
        name,
        load_config=None,
    ):
        # Common values that will be used by both kinematic and dynamic rigid prims
        self._body_name = None
        self._visual_only = None
        self._geometry: LinkGeometry | None = None
        self._belongs_to_articulation = None

        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            load_config=load_config,
        )

    def _set_body_mode(self, *, kinematic: bool):
        """Declare missing attributes before setting the dynamic or kinematic mode."""
        if not self.is_attribute_valid("physics:kinematicEnabled"):
            self.create_attribute("physics:kinematicEnabled", kinematic)
        if not self.is_attribute_valid("physics:rigidBodyEnabled"):
            self.create_attribute("physics:rigidBodyEnabled", not kinematic)
        self.set_attribute("physics:kinematicEnabled", kinematic)
        self.set_attribute("physics:rigidBodyEnabled", not kinematic)

    def _post_load(self):
        super()._post_load()

        # Apply rigid body and mass APIs, plus whatever the engine needs on top of them
        ensure_usd_api(self.prim, lazy.pxr.UsdPhysics.RigidBodyAPI)
        sim = og.require_simulator()
        sim.physics_backend.apply_rigid_body_schemas(self.prim)
        ensure_usd_api(self.prim, lazy.pxr.UsdPhysics.MassAPI)

        # Check if it's part of an articulation view
        self._belongs_to_articulation = (
            "belongs_to_articulation" in self._load_config and self._load_config["belongs_to_articulation"]
        )

        # Only create contact report api if we're not visual only
        self._visual_only = (
            self._load_config["visual_only"]
            if "visual_only" in self._load_config and self._load_config["visual_only"] is not None
            else False
        )

        if not self._visual_only:
            sim.physics_backend.enable_contact_reporting(self.prim)

        # Store references to owned visual / collision meshes
        # We iterate over all children of this object's prim,
        # and grab any that are presumed to be meshes
        self.update_meshes()

        # Possibly set the mass / density
        if not self.has_collision_meshes:
            # A meta (virtual) link has no collision meshes; set a negligible mass and a zero density (ignored)
            self.mass = 1e-6
            self.density = 0.0
        elif "mass" in self._load_config and self._load_config["mass"] is not None:
            self.mass = self._load_config["mass"]
        if "density" in self._load_config and self._load_config["density"] is not None:
            self.density = self._load_config["density"]

        # Set the visual-only attribute
        # This automatically handles setting collisions / gravity appropriately
        self.visual_only = self._visual_only or gm.VISUAL_ONLY

    def _initialize(self):
        # Run super method first
        super()._initialize()

        self._require_geometry().initialize()

        # Grab handle to this rigid body and get name
        self.update_handles()
        self._body_name = self.prim_path.split("/")[-1]

    def remove(self):
        if self._geometry is not None:
            self._geometry.remove()
        super().remove()

    def _detach(self):
        if self._geometry is not None:
            self._geometry.detach()
        super()._detach()

    def _require_geometry(self) -> LinkGeometry:
        if self._geometry is None:
            raise RuntimeError(f"Geometry for {self.name} has not been imported")
        return self._geometry

    def update_meshes(self):
        """
        Helper function to refresh owned visual and collision meshes. Useful for synchronizing internal data if
        additional bodies are added manually.

        Collision vs. visual meshes are distinguished at the link level based on whether the geom prim
        appears as or under a prim that already has a UsdPhysics.CollisionAPI or PhysxSchema.PhysxCollisionAPI.
        The existing API references are collected into flat lists during traversal -- a single CollisionAPI
        on a scope prim may cover multiple geom prims underneath it, so the API lists are not 1:1 with meshes.
        """
        defer_meshes = (
            self._defer_meshes
            and gm.PHYSICS_BACKEND == "newton"
            and gm.RENDER_BACKEND == "none"
            and not og.require_simulator().render_backend.supports_materials
        )
        geometry, center = import_link_geometry(
            self.prim,
            self.scene,
            self.name,
            self._load_config["xform_props_pre_loaded"],
            defer_meshes=defer_meshes,
            contact_offset=m.DEFAULT_CONTACT_OFFSET,
            rest_offset=m.DEFAULT_REST_OFFSET,
        )
        # Finish fallible work before retiring the previous generation.
        if self.initialized:
            geometry.initialize()
        if center is not None:
            self.center_of_mass = center
        if self._geometry is not None:
            self._geometry.detach()
            cache = vars(self)
            for name in (
                "volume",
                "world_volume",
                "visual_boundary_points_local",
                "collision_boundary_points_local",
                "collision_mesh_cpu_data",
            ):
                cache.pop(name, None)
        self._geometry = geometry

    def enable_collisions(self):
        """
        Enable collisions for all collision meshes owned by this link
        """
        with og.require_simulator().editing_usd():
            for collision_api in self._require_geometry().edits.colliders():
                write_attribute(collision_api.GetCollisionEnabledAttr(), True)

    def disable_collisions(self):
        """
        Disable collisions for all collision meshes owned by this link
        """
        with og.require_simulator().editing_usd():
            for collision_api in self._require_geometry().edits.colliders():
                write_attribute(collision_api.GetCollisionEnabledAttr(), False)

    def set_contact_offset(self, offset):
        """
        Set contact offset for all collision APIs in this link.

        Args:
            offset (float): Contact offset of a collision shape. Allowed range [maximum(0, rest_offset), 0].
                            Default value is -inf, means default is picked by simulation based on the shape extent.
        """
        with og.require_simulator().editing_usd():
            for api in self._require_geometry().edits.engine:
                api.GetContactOffsetAttr().Set(offset)

    def set_rest_offset(self, offset):
        """
        Set rest offset for all collision APIs in this link.

        Args:
            offset (float): Rest offset of a collision shape. Allowed range [-max_float, contact_offset.
                            Default value is -inf, means default is picked by simulation. For rigid bodies its zero.
        """
        with og.require_simulator().editing_usd():
            for api in self._require_geometry().edits.engine:
                api.GetRestOffsetAttr().Set(offset)

    def set_torsional_patch_radius(self, radius):
        """
        Set torsional patch radius for all collision APIs in this link.

        Args:
            radius (float): radius of the contact patch used to apply torsional friction. Allowed range [0, max_float].
        """
        with og.require_simulator().editing_usd():
            for api in self._require_geometry().edits.engine:
                api.GetTorsionalPatchRadiusAttr().Set(radius)

    def set_min_torsional_patch_radius(self, radius):
        """
        Set minimum torsional patch radius for all collision APIs in this link.

        Args:
            radius (float): minimum radius of the contact patch used to apply torsional friction.
                            Allowed range [0, max_float].
        """
        with og.require_simulator().editing_usd():
            for api in self._require_geometry().edits.engine:
                api.GetMinTorsionalPatchRadiusAttr().Set(radius)

    def set_collision_approximation(self, approximation_type):
        """
        Set collision approximation for all mesh collision APIs in this link.

        Args:
            approximation_type (str): approximation used for collision.
                Can be one of: {"none", "convexHull", "convexDecomposition", "meshSimplification", "sdf",
                    "boundingSphere", "boundingCube"}
        """
        self._require_geometry().edits.set_approximation(approximation_type)

    def update_handles(self):
        """
        Updates all internal handles for this prim, in case they change since initialization.
        To be implemented by subclasses as needed.
        """
        pass

    @property
    def body_name(self):
        """
        Returns:
            str: Name of this body
        """
        return self._body_name

    def _cached_collision_triangles(self):
        """Yield existing host buffers without reading USD or materializing public GeomPrims.

        Geometry can change after the extent check. These buffers are only hints.
        The importer must check the current mesh before using any derived quantity.
        """
        if self._geometry is None:
            return
        for mesh in self._geometry.collision.values():
            # Prefer the immutable USD triangles used for volume and center of mass.
            # The processed Trimesh topology and editable extent tensors can differ.
            data = vars(mesh).get("_collision_data")
            if data is not None:
                yield data.source.arrays()
                continue
            cached = vars(mesh).get("points_and_faces")
            if cached is None:
                continue
            points, faces = cached
            if points.device.type == faces.device.type == "cpu":
                yield points.detach().numpy(), faces.detach().numpy()

    def geometry(self, *, visual):
        """Read link geometry in authored order without creating editable USD handles."""
        geometry = self._require_geometry()
        return (geometry.visual if visual else geometry.collision).values()

    @property
    def collision_meshes(self):
        """
        Returns:
            dict: Dictionary mapping collision mesh names (str) to mesh prims (GeomPrim) owned by
                this rigid body
        """
        return self._geometry.publish(self.scene, collision=True) if self._geometry is not None else None

    @property
    def visual_meshes(self):
        """
        Returns:
            dict: Dictionary mapping visual mesh names (str) to mesh prims (GeomPrim) owned by
                this rigid body
        """
        return self._geometry.publish(self.scene, collision=False) if self._geometry is not None else None

    @property
    def visual_only(self):
        """
        Returns:
            bool: Whether this link is a visual-only link (i.e.: no gravity or collisions applied)
        """
        return self._visual_only

    @property
    def has_collision_meshes(self):
        """
        Returns:
            bool: Whether this link has any collision mesh
        """
        return bool(self._require_geometry().collision)

    @visual_only.setter
    def visual_only(self, val):
        """
        Sets the visual only state of this link

        Args:
            val (bool): Whether this link should be a visual-only link (i.e.: no gravity or collisions applied)
        """
        # Set gravity and collisions based on value
        if val:
            self.disable_collisions()
            self.disable_gravity()
        else:
            self.enable_collisions()
            self.enable_gravity()

        # Also set the internal value
        self._visual_only = val

    @cached_property
    def volume(self):
        """
        Note: Currently it doesn't support Capsule type yet

        Returns:
            float: total volume of all the collision meshes of the rigid body in m^3.
        """
        # TODO (eric): revise this once omni exposes API to query volume of GeomPrims
        return sum(self._world_volume(mesh) for mesh in self.geometry(visual=self.is_meta_link))

    @staticmethod
    def _world_volume(mesh):
        if isinstance(mesh, ImportedMesh):
            volume = mesh.imported_world_volume()
            if volume is not None:
                return volume
        return get_mesh_volume_and_com(mesh.prim, world_frame=True)[0]

    @property
    def ccd_enabled(self):
        """
        Returns:
            bool: whether CCD is enabled or not for this link
        """
        return self.get_attribute("physxRigidBody:enableCCD")

    @ccd_enabled.setter
    def ccd_enabled(self, enabled):
        """
        Args:
            enabled (bool): whether CCD should be enabled or not for this link
        """
        self.set_attribute("physxRigidBody:enableCCD", enabled)

    @property
    def contact_reporting_enabled(self):
        """
        Returns:
            bool: Whether contact reporting is enabled for this rigid prim or not
        """
        return og.require_simulator().physics_backend.contact_reporting_enabled(self.prim, self._visual_only)

    def _compute_points_on_convex_hull(self, visual):
        """
        Returns:
            th.tensor or None: points on the convex hull of all points from child geom prims
        """
        points = []
        for mesh in self.geometry(visual=visual):
            mesh_points = mesh.points_in_parent_frame
            if mesh_points is not None and len(mesh_points) > 0:
                points.append(mesh_points)

        if not points:
            return None

        points = th.cat(points, dim=0)

        try:
            hull = ConvexHull(points)
            return points[hull.vertices, :]
        except:
            # Handle the case where a convex hull cannot be formed (e.g., collinear points)
            # return all the points in this case
            return points

    @cached_property
    def visual_boundary_points_local(self):
        """
        Returns:
            th.tensor: local coords of points on the convex hull of all points from child geom prims
        """
        return self._compute_points_on_convex_hull(visual=True)

    @property
    def visual_boundary_points_world(self):
        """
        Returns:
            th.tensor: world coords of points on the convex hull of all points from child geom prims
        """
        local_points = self.visual_boundary_points_local
        if local_points is None:
            return None
        return self.transform_local_points_to_world(local_points)

    @cached_property
    def collision_boundary_points_local(self):
        """
        Returns:
            th.tensor: local coords of points on the convex hull of all points from child geom prims
        """
        return self._compute_points_on_convex_hull(visual=False)

    @property
    def collision_boundary_points_world(self):
        """
        Returns:
            th.tensor: world coords of points on the convex hull of all points from child geom prims
        """
        local_points = self.collision_boundary_points_local
        if local_points is None:
            return None
        return self.transform_local_points_to_world(local_points)

    @cached_property
    def collision_mesh_cpu_data(self):
        """
        Returns:
            (pts_cpu, faces_cpu) tuple of CPU torch tensors, or None if the link has no collision
            geometry. Used by RigidBodyViewAPI.initialize_view() to batch H2D copies and
            wp.Mesh construction across all links.

            - pts_cpu: (N, 3) float32 — vertices of all collision geoms of this link, expressed
              in the link's local frame, with the link's world scale baked in.
            - faces_cpu: (M*3,) int32 — flat triangle vertex indices into pts_cpu (link-local;
              offsets across geoms within the link are already applied).

        The world scale is baked into the stored points so that downstream kernels can
        transform back to world frame using just the link's pose-matrix (rotation + translation,
        no scale) — matching what RigidBodyViewAPI.POSE_MATRICES provides.
        """
        world_to_scaled_link = T.pose_inv(T.pose2mat(self.get_position_orientation()))
        meshes = self._require_geometry().collision.values()
        return self._join_collision_meshes(collision_points_in_link_frame(meshes, world_to_scaled_link))

    @staticmethod
    def _join_collision_meshes(transformed):
        pts_concat, idx_concat, point_offset = [], [], 0
        for geom, points_wrt_link in transformed:
            faces = geom.faces
            pts_concat.append(points_wrt_link)
            idx_concat.append((faces + point_offset).flatten())
            point_offset += points_wrt_link.shape[0]

        if not pts_concat:
            return None

        pts_cpu = th.cat(pts_concat, dim=0).to(th.float32)
        faces_cpu = th.cat(idx_concat, dim=0).to(th.int32)
        return pts_cpu, faces_cpu

    @property
    def aabb(self):
        position, _ = self.get_position_orientation()
        hull_points = self.collision_boundary_points_world

        if hull_points is None:
            # When there's no points on the collision meshes
            return position, position

        aabb_lo = th.min(hull_points, dim=0).values
        aabb_hi = th.max(hull_points, dim=0).values
        return aabb_lo, aabb_hi

    @property
    def aabb_extent(self):
        """
        Get this xform's actual bounding box extent

        Returns:
            3-array: (x,y,z) bounding box
        """
        min_corner, max_corner = self.aabb
        return max_corner - min_corner

    @property
    def aabb_center(self):
        """
        Get this xform's actual bounding box center

        Returns:
            3-array: (x,y,z) bounding box center
        """
        min_corner, max_corner = self.aabb
        return (max_corner + min_corner) / 2.0

    @property
    def visual_aabb(self):
        hull_points = self.visual_boundary_points_world
        assert hull_points is not None, "No visual boundary points found for this rigid prim"

        # Calculate and return the AABB
        aabb_lo = th.min(hull_points, dim=0).values
        aabb_hi = th.max(hull_points, dim=0).values

        return aabb_lo, aabb_hi

    @property
    def visual_aabb_extent(self):
        """
        Get this xform's actual bounding box extent

        Returns:
            3-array: (x,y,z) bounding box
        """
        min_corner, max_corner = self.visual_aabb
        return max_corner - min_corner

    @property
    def visual_aabb_center(self):
        """
        Get this xform's actual bounding box center

        Returns:
            3-array: (x,y,z) bounding box center
        """
        min_corner, max_corner = self.visual_aabb
        return (max_corner + min_corner) / 2.0

    @cached_property
    def is_meta_link(self):
        return bool(self.get_attribute("ig:isMetaLink")) or m.LEGACY_META_LINK_PATTERN.fullmatch(self.name) is not None

    @cached_property
    def meta_link_type(self):
        assert self.is_meta_link, f"{self.name} is not a meta link"
        if self.is_attribute_valid("ig:metaLinkType"):
            return self.get_attribute("ig:metaLinkType")

        # Check using the old format.
        # TODO: Remove this after the next dataset release
        return m.LEGACY_META_LINK_PATTERN.fullmatch(self.name).group(1)

    @cached_property
    def meta_link_id(self):
        """The meta link id of this link, if the link is a meta link.

        The meta link ID is a semantic identifier for the meta link within the meta link type. It is
        used when an object has multiple meta links of the same type. It can be just a numerical index,
        or for some objects, it will be a string that can be matched to other meta links. For example,
        a stove might have toggle buttons named "left" and "right", and heat sources named "left" and
        "right". The meta link ID can be used to match the toggle button to the heat source.
        """
        assert self.is_meta_link, f"{self.name} is not a meta link"
        if self.is_attribute_valid("ig:metaLinkId"):
            return self.get_attribute("ig:metaLinkId")

        # Check using the old format.
        # TODO: Remove this after the next dataset release
        return m.LEGACY_META_LINK_PATTERN.fullmatch(self.name).group(2)

    @cached_property
    def meta_link_sub_id(self):
        """The integer meta link sub id of this link, if the link is a meta link.

        The meta link sub ID identifies this link as one of the parts of a meta link. For example, an
        attachment meta link's ID will be the attachment pair name, and each attachment point that
        works with that pair will show up as a separate link with a unique sub ID.
        """
        assert self.is_meta_link, f"{self.name} is not a meta link"
        if self.is_attribute_valid("ig:metaLinkSubId"):
            sub_id = self.get_attribute("ig:metaLinkSubId")
            if sub_id is None:
                raise ValueError(f"Missing meta link ID for {self.name}")
            return int(sub_id)

        # Check using the old format.
        # TODO: Remove this after the next dataset release
        return int(m.LEGACY_META_LINK_PATTERN.fullmatch(self.name).group(3))

    def check_points_in_volume(
        self,
        particle_positions_world,
        use_visual_meshes=True,
    ):
        """
        Args:
            particle_positions_world (th.tensor): (N, 3) array of particle positions to check
            use_visual_meshes (bool): Whether to use @volume_link's visual or collision meshes to generate points fcn.
                In either case, this assumes the given meshes are convex hulls. For visual meshes, we enforce this
                constraint by explicitly converting them into convex hulls
        """
        in_volume = th.zeros(particle_positions_world.shape[0], dtype=th.bool, device=particle_positions_world.device)
        for mesh in self.geometry(visual=use_visual_meshes):
            in_volume |= mesh.check_points_in_volume(particle_positions_world).to(particle_positions_world.device)
        return in_volume

    @cached_property
    def world_volume(self, precision=1e-5):
        # We use monte-carlo sampling to approximate the voluem up to @precision
        # NOTE: precision defines the RELATIVE precision of the volume computation -- i.e.: the relative error with
        # respect to the volume link's global AABB

        # Convert precision to minimum number of particles to sample
        min_n_particles = int(math.ceil(1.0 / precision))

        # Determine equally-spaced sampling distance to achieve this minimum particle count
        aabb_volume = T.prod3(self.visual_aabb_extent)
        sampling_distance = th.pow(aabb_volume / min_n_particles, 1 / 3.0)
        low, high = self.aabb
        n_particles_per_axis = ((high - low) / sampling_distance).int() + 1
        assert th.all(n_particles_per_axis), "Must increase precision for calculate_volume -- too coarse for sampling!"
        step = sampling_distance.item()
        arrs = [th.arange(start, end, step) for start, end in zip(low.tolist(), high.tolist())]
        # Generate 3D-rectangular grid of points, and only keep the ones inside the mesh
        points = th.stack([arr.flatten() for arr in th.meshgrid(*arrs)]).T

        # Return the fraction of the link AABB's volume based on fraction of points enclosed within it
        return aabb_volume * th.mean(self.check_points_in_volume(points).float())
