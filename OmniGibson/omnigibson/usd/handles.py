"""Concrete Prim classes for rendering, standalone archives and explicit USD edits."""

import weakref

from omnigibson.usd.cloth import ClothAPI
from omnigibson.usd.geometry import GeometryAPI, ImportedMesh
from omnigibson.usd.legacy_base import BasePrim
from omnigibson.usd.stage import StageReference
from omnigibson.usd.transform import AuthoredFrame, TransformAPI


class XFormPrim(TransformAPI, BasePrim):
    """USD prim implementing the TransformAPI interface."""

    _stage_ref: StageReference | None = None
    _import_ref: "weakref.ReferenceType[ImportedMesh | AuthoredFrame] | None" = None

    def _adopt_transform(self, scene, data):
        """Publish previously imported data without reauthoring the transform."""
        assert not self._loaded
        self._scene = scene
        self._prim = data.prim
        self._stage_ref = data._stage_ref
        self._loaded = True
        self.original_scale = data.original_scale
        # Invalidate outstanding reads on removal without keeping mesh caches alive.
        self._import_ref = weakref.ref(data)

    def is_valid(self):
        # An adopted prim can survive deactivation even after its import has expired.
        return (self._stage_ref is None or self._stage_ref.current() is not None) and super().is_valid()

    def _detach(self):
        self._stage_ref = None
        if self._import_ref is not None:
            data = self._import_ref()
            if data is not None:
                data._detach()
            self._import_ref = None
        super()._detach()


class GeomPrim(GeometryAPI, XFormPrim):
    """Editable USD geometry for explicit access and rendering backends."""


class ClothPrim(ClothAPI, GeomPrim):
    """Editable USD cloth with the original public type and archive format."""
