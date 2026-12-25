"""Concrete USD handles for explicit saved records and the original object hierarchy."""

from omnigibson.entities.articulation import ArticulationAPI
from omnigibson.entities.dynamic import DynamicBodyAPI
from omnigibson.entities.joint import JointAPI
from omnigibson.entities.kinematic import KinematicBodyAPI
from omnigibson.entities.rigid import RigidBodyAPI
from omnigibson.usd.handles import ClothPrim, XFormPrim
from omnigibson.usd.legacy_base import BasePrim


class RigidPrim(RigidBodyAPI, XFormPrim):
    """USD prim implementing the RigidBodyAPI interface."""


class RigidDynamicPrim(DynamicBodyAPI, RigidPrim):
    """USD prim implementing the DynamicBodyAPI interface."""


class RigidKinematicPrim(KinematicBodyAPI, RigidPrim):
    """USD prim implementing the KinematicBodyAPI interface."""


class JointPrim(JointAPI, BasePrim):
    """USD prim implementing the JointAPI interface."""

    def _bind_layout(self, scene, layout):
        self.load(scene)
        self._layout = layout
        self.initialize()


class EntityPrim(ArticulationAPI, XFormPrim):
    """USD prim implementing the ArticulationAPI interface."""

    _dynamic_link_type = RigidDynamicPrim
    _kinematic_link_type = RigidKinematicPrim
    _cloth_link_type = ClothPrim
    _joint_type = JointPrim
