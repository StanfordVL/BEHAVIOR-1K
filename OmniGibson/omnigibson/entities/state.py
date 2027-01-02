"""State shared by simulated objects, links, joints and sensors."""

from contextlib import contextmanager
from typing import TYPE_CHECKING

from og_newton_runtime.entities import stage_views

from omnigibson.utils.python_utils import Serializable

if TYPE_CHECKING:
    from omnigibson.scenes.scene_base import Scene


@contextmanager
def bind_scene(entity, scene, *, child=None):
    """Publish the scene during setup and undo only this import on failure."""
    assert not entity.loaded, f"Already loaded {entity.name}"
    entity._scene = scene
    try:
        node = entity._bind_address(scene, child)
        entity._loaded = True
        entity._authoring = node
        yield node
        entity._current_stage()
    except BaseException:
        try:
            if entity.loaded:
                entity._detach()
        finally:
            entity._loaded = entity._initialized = False
            del entity._scene
        raise
    finally:
        vars(entity).pop("_authoring", None)


def import_entity(entity, scene, *, child=None):
    with bind_scene(entity, scene, child=child) as node:
        entity._post_load()
        return node


class EntityState(Serializable):
    """Initialize the runtime before measuring its serialized state.

    Global objects can be assigned to the scene None. A missing scene means the
    entity has never been inserted. The concrete binding resolves the address.
    """

    _scene: "Scene | None"

    if TYPE_CHECKING:

        def _delete_node(self) -> bool: ...
        def _detach(self) -> None: ...

    def __init__(self, name, load_config=None):
        self._name = name
        self._load_config = {} if load_config is None else load_config
        self._loaded = self._initialized = False
        super().__init__()

    @property
    def name(self):
        return self._name

    @property
    def scene(self):
        assert hasattr(self, "_scene"), "Scene has not been assigned to this entity yet!"
        return self._scene

    @property
    def loaded(self):
        return self._loaded

    @property
    def initialized(self):
        return self._initialized

    @property
    def state_size(self):
        return self._state_size

    def load(self, scene):
        """Publish physics views only after all setup callbacks succeed."""
        with stage_views():
            return import_entity(self, scene)

    def _post_load(self):
        """Finish setup while the imported node is available."""

    def remove(self) -> None:
        if not self._loaded:
            raise ValueError("Cannot remove an entity that was never loaded.")
        if self._delete_node():
            self._detach()

    def _initialize(self):
        pass

    def initialize(self):
        assert not self._initialized, f"Already initialized {self.name}"
        self._initialize()
        # State serialization can itself require an initialized object.
        self._initialized = True
        try:
            self._state_size = self._serialized_size()
        except BaseException:
            self._initialized = False
            raise

    def _serialized_size(self) -> int:
        """Measure variable layouts after initialization. Fixed layouts can supply the size directly."""
        return len(self.dump_state(serialized=True))
