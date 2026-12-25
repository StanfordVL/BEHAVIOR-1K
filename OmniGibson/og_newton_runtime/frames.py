"""Editable transform values for a rigid asset, detached from the source stage."""

from dataclasses import dataclass
from typing import cast

from pxr import Gf, Usd, UsdGeom

_TRANSLATE = "xformOp:translate"
_ORIENT = "xformOp:orient"
_SCALE = "xformOp:scale"
_STANDARD = (_TRANSLATE, _ORIENT, _SCALE)


@dataclass(slots=True)
class Frame:
    """Preserve arbitrary authored operations until OG explicitly replaces the stack."""

    operations: dict[str, Gf.Matrix4d]
    resets: bool

    @classmethod
    def read(cls, prim):
        xform = UsdGeom.Xformable(prim)
        if not xform:
            return cls({}, False)
        time = Usd.TimeCode.Default()
        ops = cast(list[UsdGeom.XformOp], xform.GetOrderedXformOps())
        return cls(
            {str(op.GetOpName()): cast(Gf.Matrix4d, op.GetOpTransform(time)) for op in ops},
            bool(xform.GetResetXformStack()),
        )

    def normalize(self):
        self.operations = {name: self.operations.get(name, Gf.Matrix4d(1.0)) for name in _STANDARD}
        self.resets = False

    def set(self, op, value):
        if op not in self.operations:
            return
        matrix = Gf.Matrix4d()
        if op == _TRANSLATE:
            matrix.SetTranslate(Gf.Vec3d(value))
        elif op == _ORIENT:
            # XformOp converts via Rotation. A direct quaternion cast changes low bits.
            matrix.SetRotate(Gf.Rotation(Gf.Quatd(value)))
        elif op == _SCALE:
            matrix.SetScale(Gf.Vec3d(value))
        else:
            raise ValueError(f"Unsupported transform edit {op}")
        self.operations[op] = matrix

    def matrix(self):
        result = Gf.Matrix4d(1.0)
        for operation in reversed(self.operations.values()):
            result *= operation
        return result


class Frames:
    """Keep both multiplication orders used by the physics parser and OG root initialization."""

    def __init__(self, stage, paths):
        self.local = {}
        for path in paths:
            while path and path not in self.local:
                self.local[path] = Frame.read(stage.GetPrimAtPath(path))
                path = path.rpartition("/")[0]

    def worlds(self):
        result = {}

        def visit(path):
            if path not in result:
                frame = self.local[path]
                parent = path.rpartition("/")[0]
                matrix = frame.matrix()
                if parent and not frame.resets:
                    matrix *= visit(parent)
                result[path] = matrix
            return result[path]

        for path in self.local:
            visit(path)
        return result

    def raw_world(self, path):
        result = Gf.Matrix4d(1.0)
        while path:
            result *= self.local[path].matrix()
            path = path.rpartition("/")[0]
        return result
