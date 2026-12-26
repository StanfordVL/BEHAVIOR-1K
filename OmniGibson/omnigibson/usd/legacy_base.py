"""Legacy USD lifecycle. Native simulation does not import this module."""

from abc import ABC
from typing import TYPE_CHECKING

import omnigibson as og
from omnigibson.usd import NATIVE_ASSETS
from omnigibson.entities.state import EntityState
from omnigibson.usd.entity import UsdProperties
from omnigibson.usd.stage import resolve_for_load
from omnigibson.utils.python_utils import Recreatable
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import delete_or_deactivate_prim, is_prim_path_valid

if TYPE_CHECKING:
    from pxr import Usd

log = create_module_logger(module_name=__name__)


class BasePrim(UsdProperties, EntityState, Recreatable, ABC):
    """Persistent USD handle for legacy clients, explicit editing and rendering."""

    def __init__(self, relative_prim_path, name, load_config=None):
        self._prim: "Usd.Prim | None" = None
        super().__init__(relative_prim_path=relative_prim_path, name=name, load_config=load_config)

    def load(self, scene):
        """Keep the resolved prim alive for clients that edit it directly."""
        assert not self._loaded, f"Already loaded {self.name}"
        self._scene = scene
        self._prim = resolve_for_load(self.prim_path, self._load)
        self._loaded = True
        self._post_load()
        return self._prim

    def _load(self):
        """Create the prim when the scene does not already contain it."""
        raise NotImplementedError()

    def is_valid(self):
        if not NATIVE_ASSETS or not self._loaded:
            return is_prim_path_valid(self.prim_path)
        # A replacement can have the same path on this stage or on a new one.
        stage = getattr(og.sim, "stage", None)
        return bool(self._prim) and stage is not None and self._prim == stage.GetPrimAtPath(self.prim_path)

    def _check_target(self):
        if NATIVE_ASSETS and self._loaded and not self.is_valid():
            raise ValueError(f"Detached USD handle at {self.prim_path}")

    def remove(self):
        if not self._loaded:
            raise ValueError("Cannot remove a prim that was never loaded.")

        if NATIVE_ASSETS and self._prim is None:
            return  # An explicit edit may have removed this node before its owner.
        if not delete_or_deactivate_prim(self._stage_path):
            log.warning(f"Prim {self.name} at prim_path {self.prim_path} could not be deleted or deactivated.")
        elif NATIVE_ASSETS:
            # Deactivation can leave the same Usd.Prim valid after reactivation.
            self._detach()

    def _detach(self):
        """Retire a native edit handle without modifying the stage."""
        self._prim = None

    @property
    def prim(self):
        self._check_target()
        return self._prim
