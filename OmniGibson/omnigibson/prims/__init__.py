"""Legacy API. Importing one compatibility class must not construct the entire class hierarchy."""

from importlib import import_module
from typing import TYPE_CHECKING

from omnigibson.usd.records import PRIM_CLASSES

if TYPE_CHECKING:
    from omnigibson.usd.handles import ClothPrim, GeomPrim, XFormPrim
    from omnigibson.usd.legacy import EntityPrim, JointPrim, RigidDynamicPrim, RigidKinematicPrim, RigidPrim
    from omnigibson.usd.legacy_base import BasePrim

__all__ = [
    "BasePrim",
    "ClothPrim",
    "EntityPrim",
    "GeomPrim",
    "JointPrim",
    "RigidPrim",
    "RigidDynamicPrim",
    "RigidKinematicPrim",
    "XFormPrim",
]


def __getattr__(name):
    if name in PRIM_CLASSES:
        module, _ = PRIM_CLASSES[name]
        cls = getattr(import_module(f"{__name__}.{module}"), name)
        globals()[name] = cls
        return cls
    # Some callers access the submodules that used to be imported by USDObject.
    if any(name == module for module, _ in PRIM_CLASSES.values()):
        return import_module(f"{__name__}.{name}")
    raise AttributeError(name)
