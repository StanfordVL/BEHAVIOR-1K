"""Bindings for the opt-in Newton object path.

USD edits and the public object methods share code with the legacy backend.
Only the short-lived import reads USD topology. During play the physics
handles bind to the current Newton model, including after a rebuild.
"""

import torch as th

import omnigibson as og
from og_newton_runtime.assets import read_topology
from og_newton_runtime.entities import stage_views

from omnigibson.macros import gm
from omnigibson.entities.articulation import ArticulationAPI
from omnigibson.entities.joint import JointAPI
from omnigibson.entities.dynamic import DynamicBodyAPI
from omnigibson.entities.kinematic import KinematicBodyAPI
from omnigibson.entities.rigid import RigidBodyAPI
from omnigibson.usd import get_asset_importer
from omnigibson.usd.cloth import ClothAPI
from omnigibson.usd.entity import bind_address, import_entity
from omnigibson.usd.transform import TransformAPI
from omnigibson.utils.constants import PrimType


class SpatialEntity(TransformAPI):
    """A standalone transform for sensors and other spatial clients."""


class NewtonDynamicLink(DynamicBodyAPI):
    _defer_meshes = True

    def _require_body_view(self):
        # A new body can reuse the row without changing the previous view.
        self._current_stage()
        return super()._require_body_view()

    def _serialized_size(self) -> int:
        # Keep the quaternion check, without reading velocities just to count elements.
        self.get_position_orientation()
        return 7 + 6

    def _detach(self):
        self._rigid_prim_view = None
        super()._detach()


class NewtonKinematicLink(KinematicBodyAPI):
    """A native link whose motion is prescribed by the caller."""

    _defer_meshes = True

    def _serialized_size(self) -> int:
        self._current_stage()
        return 7  # xyz and xyzw


class NewtonClothLink(ClothAPI):
    """Read live cloth state through the backend's particle range for this link."""


class NewtonJoint(JointAPI):
    def _detach(self):
        self._articulation_view = None
        super()._detach()

    def _bind_layout(self, scene, layout):
        # Drive schemas can change on an explicit refresh. The layout itself
        # comes from Newton and needs no USD load or post-load callback.
        with bind_address(self, scene) as prim:
            self._read_joint_properties(prim)
            self._layout = layout
            self.initialize()

    def _serialized_size(self) -> int:
        # Position, velocity and their targets use the same DOF range.
        return 4 * self._require_layout().dof_count


class NewtonEntity(ArticulationAPI):
    _dynamic_link_type = NewtonDynamicLink
    _kinematic_link_type = NewtonKinematicLink
    _cloth_link_type = NewtonClothLink
    _joint_type = NewtonJoint

    def load(self, scene):
        if gm.PHYSICS_BACKEND != "newton" or gm.RENDER_BACKEND != "none":
            raise RuntimeError("Native asset bindings require Newton and the 'none' render backend")
        return super().load(scene)

    def _post_load(self):
        # A composed scene may have additional fixed joints or overrides.
        # Discard the index before object-state callbacks can edit the stage.
        importer = get_asset_importer()
        if self._prim_type == PrimType.RIGID:
            if importer is None:
                self._import_topology = read_topology(self.prim)
            else:
                with og.require_simulator().editing_usd():
                    importer.prepare_links(self.prim)
                self._import_topology = importer.load(self)
        try:
            super()._post_load()
        finally:
            self._import_topology = None

    def _check_removal(self):
        """Check the entire binding before simulation or registry state changes."""
        self._current_stage()
        if self._joints:
            for joint in self._joints.values():
                joint._current_stage()
        if self._links:
            for link in self._links.values():
                link._current_stage()
                if isinstance(link, RigidBodyAPI) and link._geometry is not None:
                    link._geometry.check_removal()

    @staticmethod
    def _retire_bindings(bindings):
        for child in bindings.values():
            child._detach()

    def _detach(self):
        self._articulation_view = None
        # Normal removal already visits each child. An interrupted import has
        # to release the children without deleting pre-existing scene nodes.
        if self._authoring is not None:
            if self._joints:
                self._retire_bindings(self._joints)
            if self._links:
                self._retire_bindings(self._links)
        importer = get_asset_importer()
        if importer is not None:
            importer.remove(self.prim_path, self)
        super()._detach()

    def _topology(self):
        if self._import_topology is not None:
            return self._import_topology
        if self._prim_type == PrimType.RIGID:
            importer = get_asset_importer()
            if importer is not None:
                return importer.topology(self)
        return None

    def _bind_link(self, link, prim):
        if self._prim_type == PrimType.CLOTH:
            importer = get_asset_importer()
            if importer is not None:
                # Cloth setup can edit the mesh or fail. The parent owns the input in either case.
                importer.load_cloth(prim, self)
        import_entity(link, self.scene, child=prim)

    def update_links(self):
        with stage_views():
            super().update_links()

    def update_joints(self):
        self._current_stage()
        super().update_joints()

    def _keep_joints_still(self, joints):
        # Each velocity write runs forward kinematics on the entire Newton model.
        # Validate all joint ranges before writing to the shared view once.
        view = self._require_articulation_view()
        if og.sim is None:
            raise RuntimeError("Cannot reset joints without a live articulation view")
        indices = []
        driven = []
        for joint in joints:
            bound_view, rows = joint._view_and_indices()
            if bound_view is not view:
                raise RuntimeError(f"Joint {joint.name} belongs to a different articulation view")
            indices.extend(rows)
            if joint.driven:
                driven.extend(rows)

        zeros = th.zeros(len(indices), device=og.sim.device)
        view.set_joint_velocities(velocities=zeros, joint_indices=indices)
        if driven:
            view.set_joint_velocity_targets(velocities=zeros[: len(driven)], joint_indices=driven)
        view.set_joint_efforts(efforts=zeros, joint_indices=indices)
