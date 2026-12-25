"""Temporary inputs for a single ordered import of composed scene objects."""

from typing import cast

from pxr import Sdf, Usd, UsdPhysics


def _shared_binding(prim, root_path=None):
    # Material bindings can depend on external membership or a target which
    # appears, disappears or is rebound before this object is consumed.
    for rel in prim.GetAuthoredRelationships():
        name = rel.GetName()
        if name.startswith("material:binding:collection:"):
            return True
        if name in ("material:binding", "material:binding:physics") and (
            root_path is None or any(p.IsPropertyPath() or not p.HasPrefix(root_path) for p in rel.GetTargets())
        ):
            return True
    return False


def _independent(root):
    # A missing link schema will be authored by prepare_links immediately
    # before the ordered read. Keep those roots on the live path.
    if not root or not root.IsActive() or not root.IsLoaded():
        return False
    for child in root.GetChildren():
        if child.GetTypeName() == "Xform" and not (
            child.HasAPI(UsdPhysics.RigidBodyAPI) and child.HasAPI(UsdPhysics.MassAPI)
        ):
            return False
    # A range scan can merge collision groups or connect joint endpoints
    # that would be outside the original single-root range.
    path = root.GetPath()
    for prim in Usd.PrimRange(root):
        if prim.IsInstance() or prim.IsA(UsdPhysics.CollisionGroup) or _shared_binding(prim, path):
            return False
        if prim.IsA(UsdPhysics.Joint):
            for name in ("physics:body0", "physics:body1"):
                rel = prim.GetRelationship(name)
                if rel and any(p.IsPropertyPath() or not p.HasPrefix(path) for p in rel.GetTargets()):
                    return False
    return True


class SceneInputs:
    """Keep only unread sources. A notice invalidates an entire affected root."""

    def __init__(self, reader, stage, scene_path, paths):
        self._prefix = scene_path + "/"
        parents = cast(list[Sdf.Path], Sdf.Path(scene_path).GetPrefixes())
        if not parents:
            raise ValueError(f"Expected a scene prim path, got {scene_path!r}")
        self._ancestors = {"/", *(str(p) for p in parents)}
        self.inputs = {}
        for path in parents:
            ancestor = stage.GetPrimAtPath(path)
            if not ancestor or _shared_binding(ancestor):
                return
        roots = []
        for path in dict.fromkeys(paths):
            if not path.startswith(self._prefix) or "/" in path[len(self._prefix) :]:
                continue
            root = stage.GetPrimAtPath(path)
            if _independent(root):
                roots.append(root)
        self.inputs = reader.capture(roots) if len(roots) > 1 else {}

    def take(self, root, path):
        item = self.inputs.pop(path, None)
        return item if item is not None and item.root == root else None

    def invalidate(self, path):
        if not self.inputs:
            return
        # A stage metadata notice has an empty prim path.
        if not path or path in self._ancestors:
            self.inputs.clear()
        elif path.startswith(self._prefix):
            end = path.find("/", len(self._prefix))
            self.inputs.pop(path if end < 0 else path[:end], None)
