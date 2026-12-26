"""USD import and on-demand edits for public Newton entities."""

from contextlib import contextmanager
from typing import TYPE_CHECKING

from og_newton_runtime.entities import stage_views
import omnigibson as og
import omnigibson.lazy as lazy
from omnigibson.usd.stage import (
    StageReference,
    get_prim_attribute,
    is_active_child,
    require_prim,
    resolve_for_load,
    set_prim_attribute,
    set_prim_visibility,
    stage_reference,
    validate_relative_prim_path,
)
from omnigibson.utils.ui_utils import create_module_logger
from omnigibson.utils.usd_utils import (
    delete_or_deactivate_prim,
    get_sdf_value_type_name,
    is_prim_path_valid,
    scene_relative_prim_path_to_absolute,
)

if TYPE_CHECKING:
    from pxr import Usd


log = create_module_logger(module_name=__name__)


@contextmanager
def bind_address(entity, scene, *, child=None):
    """Borrow the USD node until all load callbacks have succeeded.

    Authoring may target an existing subtree. On failure release only the
    bindings created by this import, leaving the caller's stage intact.
    """
    assert not entity.loaded, f"Already loaded {entity.name}"
    entity._scene = scene
    try:
        path = entity._path = scene_relative_prim_path_to_absolute(scene, entity.relative_prim_path)
        stage = og.require_simulator().stage
        if not is_active_child(child, stage, path):
            child = resolve_for_load(path, entity._load)
        entity._stage_ref = stage_reference(child)
        entity._loaded = True
        entity._authoring = child
        yield child
        entity._current_stage()
    except BaseException:
        if entity.loaded:
            entity._detach()
        entity._loaded = entity._initialized = False
        entity._path = None
        del entity._scene
        raise
    finally:
        vars(entity).pop("_authoring", None)


def import_entity(entity, scene, *, child=None):
    with bind_address(entity, scene, child=child) as prim:
        entity._post_load()
        return prim


class UsdProperties:
    """Public stage operations for objects, links and joints.

    The default path keeps an address on the stage. Explicit editing handles
    override the address operations to retain an actual USD prim.
    """

    if TYPE_CHECKING:
        from omnigibson.scenes.scene_base import Scene

        _loaded: bool

        @property
        def name(self) -> str: ...

        @property
        def scene(self) -> Scene | None: ...

    _path: str | None = None
    _stage_ref: StageReference | None = None
    _authoring: "Usd.Prim | None" = None

    def __init__(self, relative_prim_path, **kwargs):
        validate_relative_prim_path(relative_prim_path)
        self._relative_prim_path = relative_prim_path
        super().__init__(**kwargs)

    @property
    def relative_prim_path(self):
        return self._relative_prim_path

    @property
    def prim_path(self):
        if self._path is not None:
            return self._path
        return scene_relative_prim_path_to_absolute(self.scene, self.relative_prim_path)

    def load(self, scene):
        with stage_views():
            return import_entity(self, scene)

    def _post_load(self):
        """End the cooperative authoring chain after the binding has been established."""

    def _current_stage(self) -> "Usd.Stage":
        stage = self._stage_ref.current() if self._stage_ref is not None else None
        if stage is None:
            raise ValueError(f"Detached Newton entity: {self.prim_path}")
        return stage

    def _check_target(self):
        if self._loaded:
            self._current_stage()

    @property
    def _stage_path(self):
        self._check_target()
        return self.prim_path

    @property
    def prim(self):
        if self._authoring is not None or not self._loaded:
            return self._authoring
        return self._current_stage().GetPrimAtPath(self.prim_path)

    def remove(self) -> None:
        if not self._loaded:
            raise ValueError("Cannot remove an entity that was never loaded.")
        if delete_or_deactivate_prim(self._stage_path):
            self._detach()
        else:
            log.warning(f"Entity {self.name} at {self.prim_path} could not be deleted or deactivated.")

    def _detach(self):
        """Release this binding without deleting a node that may have a new owner."""
        self._stage_ref = None

    @property
    def property_names(self):
        return set(require_prim(self.prim).GetPropertyNames())

    @property
    def visible(self):
        imageable = lazy.pxr.UsdGeom.Imageable(require_prim(self.prim))
        return imageable.ComputeVisibility(lazy.pxr.Usd.TimeCode.Default()) != lazy.pxr.UsdGeom.Tokens.invisible

    @visible.setter
    def visible(self, visible):
        set_prim_visibility(require_prim(self.prim), visible)

    def is_valid(self):
        ref = self._stage_ref
        return ref is not None and ref.current() is not None and is_prim_path_valid(self.prim_path)

    def is_attribute_valid(self, attr):
        return require_prim(self.prim).GetAttribute(attr).IsValid()

    def get_attribute(self, attr):
        """Return the authored value or None for an absent attribute."""
        return get_prim_attribute(require_prim(self.prim), attr)

    def set_attribute(self, attr, val):
        """Create a missing attribute using the value's USD type before writing it."""
        set_prim_attribute(require_prim(self.prim), attr, val)

    def create_attribute(self, attr, val):
        """Declare an attribute using the type of val without authoring its value."""
        with og.require_simulator().editing_usd():
            require_prim(self.prim).CreateAttribute(attr, get_sdf_value_type_name(val))

    def get_property(self, prop):
        return require_prim(self.prim).GetProperty(prop).Get()

    def set_property(self, prop, val):
        require_prim(self.prim).GetProperty(prop).Set(val)

    def get_custom_data(self):
        return require_prim(self.prim).GetCustomData()
