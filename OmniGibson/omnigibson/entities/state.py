"""State shared by simulated objects, links, joints and sensors."""

from typing import TYPE_CHECKING

from omnigibson.utils.python_utils import Serializable

if TYPE_CHECKING:
    from omnigibson.scenes.scene_base import Scene


class EntityState(Serializable):
    """Initialize the runtime before measuring its serialized state.

    Global objects can be assigned to the scene None. A missing scene means the
    entity has never been inserted. Import and deletion belong to the caller.
    """

    _scene: "Scene | None"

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
