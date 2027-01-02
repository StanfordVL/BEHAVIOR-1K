import string
import weakref
from typing import TYPE_CHECKING, Any

import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.usd import get_asset_importer
from omnigibson.utils.usd_utils import (
    get_sdf_value_type_name,
    activate_prim_and_children,
    get_prim_at_path,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Protocol, TypeGuard

    from pxr import Sdf, Usd

    # The USD extension ships builds whose generated stubs declare these
    # queries as returning None. Limit the contract to the operations used here.
    class _Relationship(Protocol):
        def GetTargets(self) -> list[Sdf.Path]: ...
        def SetTargets(self, paths: list[Sdf.Path]) -> bool: ...

    class _PrimTypeInfo(Protocol):
        def GetTypeName(self) -> str: ...

    class _LoadedPrim(Protocol):
        def GetChild(self, name: str) -> "_LoadedPrim": ...
        def GetName(self) -> str: ...
        def GetPath(self) -> Sdf.Path: ...
        def GetPrimTypeInfo(self) -> _PrimTypeInfo: ...
        def GetChildren(self) -> Iterable["_LoadedPrim"]: ...
        def GetRelationship(self, name: str) -> _Relationship: ...
        def GetPropertyNames(self) -> list[str]: ...
        def GetProperty(self, name: str) -> Usd.Attribute: ...
        def GetCustomData(self) -> dict: ...
        def HasAttribute(self, name: str) -> bool: ...
        def GetAttribute(self, name: str) -> Usd.Attribute: ...
        def CreateAttribute(self, name: str, value_type: Sdf.ValueTypeName) -> Usd.Attribute: ...
        def RemoveProperty(self, name: str) -> bool: ...


def validate_relative_prim_path(relative_prim_path):
    assert relative_prim_path.startswith("/"), f"Relative prim path {relative_prim_path} must start with a '/'!"
    assert all(component and component[0] in string.ascii_letters for component in relative_prim_path[1:].split("/")), (
        f"Each component of relative prim path {relative_prim_path} must start with a letter!"
    )


def require_prim(prim) -> "_LoadedPrim":
    """Reject edits before loading or after the binding has been retired."""
    if prim is None:
        raise RuntimeError("This operation requires a loaded USD prim")
    return prim


def get_prim_attribute(prim, attr) -> Any:
    """USD determines the Python value type from the authored schema at runtime."""
    attribute = prim.GetAttribute(attr)
    return attribute.Get() if attribute.IsValid() else None


def write_attribute(attribute, value):
    """Publish the authored value to both the public stage and the physics input."""
    if attribute.Set(value):
        importer = get_asset_importer(attribute.GetStage())
        if importer is not None:
            name = attribute.GetName()
            if name == "points":
                importer.set_points(attribute.GetPrim(), value)
            elif name != "purpose":
                importer.set(attribute.GetPrimPath().pathString, name, value)


def set_prim_attribute(prim, attr, val):
    with og.require_simulator().editing_usd():
        attribute = prim.GetAttribute(attr)
        if not attribute.IsValid():
            attribute = prim.CreateAttribute(attr, get_sdf_value_type_name(val))
        write_attribute(attribute, val)


def set_prim_visibility(prim, visible):
    with og.require_simulator().editing_usd():
        imageable = lazy.pxr.UsdGeom.Imageable(prim)
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()


def is_active_child(prim, stage, path) -> "TypeGuard[Usd.Prim]":
    """Reuse a traversed child only while its path and owning stage still match."""
    return bool(prim) and prim.IsActive() and prim.GetPath().pathString == path and prim.GetStage() == stage


def resolve_for_load(path, create):
    """Resolve the composed path exactly once. Restore inactive subtrees before use."""
    prim = get_prim_at_path(path)
    if not prim or not prim.IsValid():
        return create()
    if not prim.IsActive():
        activate_prim_and_children(path)
    return prim


class StageReference:
    """A stage address shared by readers of the same composed node.

    An owner drops its local reference on refresh. Only a USD removal or
    deactivation invalidates the address for every owner, including aliases.
    """

    __slots__ = ("_ref", "path", "parent", "children", "__weakref__")

    def __init__(self, stage, path=None, parent=None):
        self._ref = weakref.ref(stage)
        self.path = path
        self.parent = parent
        self.children = None
        if parent is not None:
            if parent.children is None:
                parent.children = weakref.WeakSet()
            parent.children.add(self)

    def current(self):
        stage = self._ref() if self._ref is not None else None
        return stage if stage is getattr(og.sim, "stage", None) else None

    def get(self):
        stage = self.current()
        if stage is None:
            raise ValueError(f"Removed geometry or different stage at {self.path}")
        return stage


class _StageAddresses:
    """Watch structural edits once per stage, without retaining prim or entity handles."""

    def __init__(self, stage):
        self._live = weakref.WeakValueDictionary()
        self._listener = lazy.pxr.Tf.Notice.Register(lazy.pxr.Usd.Notice.ObjectsChanged, self._resync, stage)

    def bind(self, stage, path):
        address = self._live.get(path)
        if address is None:
            parent = None if path.IsAbsoluteRootPath() else self.bind(stage, path.GetParentPath())
            address = self._live[path] = StageReference(stage, path, parent)
        return address

    def _resync(self, notice, stage):
        for path in notice.GetResyncedPaths():
            if path.IsPropertyPath():
                continue
            address = self._live.get(path)
            if address is not None:
                self._refresh(stage, address)

    def _refresh(self, stage, address):
        # A composition change can remove a descendant while keeping its parent.
        prim = stage.GetPrimAtPath(address.path)
        if not prim or not prim.IsActive():
            del self._live[address.path]
            address._ref = None
        if address.children:
            for child in address.children:
                if child._ref is not None:
                    self._refresh(stage, child)


_addresses = weakref.WeakKeyDictionary()


def stage_reference(prim) -> StageReference:
    stage = prim.GetStage()
    addresses = _addresses.get(stage)
    if addresses is None:
        addresses = _addresses[stage] = _StageAddresses(stage)
    return addresses.bind(stage, prim.GetPath())
