"""Compatibility exports for existing scene files and Python clients."""

from omnigibson.entities.articulation import m as m
from .cloth_prim import ClothPrim as ClothPrim
from .joint_prim import JointPrim as JointPrim
from .rigid_dynamic_prim import RigidDynamicPrim as RigidDynamicPrim
from .rigid_kinematic_prim import RigidKinematicPrim as RigidKinematicPrim
from omnigibson.usd.handles import XFormPrim as XFormPrim
from omnigibson.usd.legacy import EntityPrim as EntityPrim
