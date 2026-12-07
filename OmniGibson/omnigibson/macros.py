"""
Set of macros to use globally for OmniGibson. These are generally magic numbers that were tuned heuristically.

NOTE: This is generally decentralized -- the monolithic @settings variable is created here with some global values,
but submodules within OmniGibson may import this dictionary and add to it dynamically
"""

import os
import pathlib
import contextlib

from addict import Dict


class MacroDict(Dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self["_read"] = set()
        object.__setattr__(self, "__locked", True)  # disallow value updates after key is read

    def __setattr__(self, name, value):
        if name in self.get("_read", set()) and self.is_locked:
            raise AttributeError(
                f"Cannot set attribute {name} in MacroDict, it has already been used. "
                f"If knowingly overwriting value, set value within context `with unlocked()`"
            )
        # Use the super's setattr for setting attributes, but handle _read directly to avoid recursion.
        if name == "_read":
            self[name] = value
        else:
            super().__setattr__(name, value)

    def __getattr__(self, item):
        # Directly check and modify '_read' to avoid going through __getattr__ or __setattr__.
        if item != "_read":
            self["_read"].add(item)
        # Use direct dictionary access to avoid infinite recursion.
        try:
            return self[item]
        except KeyError:
            raise AttributeError(f"'MacroDict' object has no attribute '{item}'")

    @property
    def is_locked(self):
        """
        Returns True if the config is locked (no value updates allowed after initial read).
        """
        return object.__getattribute__(self, "__locked")

    def lock(self):
        """
        Lock the config. Afterward, key values cannot be updated after initial read
        """
        object.__setattr__(self, "__locked", True)

        for k in self:
            if isinstance(self[k], MacroDict):
                self[k].lock()

    def unlock(self):
        """
        Unlock the config. Afterward, key values can be updated even after initial read
        """
        object.__setattr__(self, "__locked", False)

        for k in self:
            if isinstance(self[k], MacroDict):
                self[k].unlock()

    def _get_lock_state(self):
        """
        Retrieves the lock state of this config.

        Returns:
            lock_state (dict): a dictionary with a "locked" key that is True
                if value updates are locked after the value has been read during runtime
        """
        return {
            "locked": self.is_locked,
        }

    def _set_lock_state(self, lock_state):
        """
        Sets the lock state for this config.

        Args:
            lock_state (dict): a dictionary with an "locked" key that is True
                if value updates are locked after the value has been read during runtime
        """
        if lock_state["locked"]:
            self.lock()

    @contextlib.contextmanager
    def unlocked(self):
        """
        A context scope for modifying a Config object. Within the scope, values can be updated, even after an initial
        read. Upon leaving the scope, the initial level of locking is restored.
        """
        lock_state = self._get_lock_state()
        self.unlock()
        yield
        self._set_lock_state(lock_state)


# Initialize settings
macros = MacroDict()
gm = macros.globals


def determine_data_path():
    # Start with the default path. Check that it exists.
    path = pathlib.Path(__file__).parents[2] / "datasets"
    # Override with the environment variable, if set
    if "OMNIGIBSON_DATA_PATH" in os.environ:
        path = os.environ["OMNIGIBSON_DATA_PATH"]
    # Expand the user directory (~)
    path = os.path.expanduser(path)
    # Make the path absolute if it's not already
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.realpath(__file__)), path)
    assert os.path.exists(path), f"Data path {path} does not exist!"
    return path


# Path (either relative to OmniGibson/omnigibson directory or global absolute path) for data
# Assets correspond to non-objects / scenes (e.g.: robots), and dataset includes objects + scene
# can override assets_path and dataset_path from environment variable
gm.DATA_PATH = determine_data_path()

# Where the appdata should be stored. Omniverse uses this for a variety of purposes: logging, caching,
# pointers for extensions, etc. - we default this to be in the OmniGibson directory for easy access
# but on HPC clusters like SLURM you ideally want to put this in a local path rather than a networked
# filesystem where read/writes are slow and race conditions can occur.
gm.APPDATA_PATH = os.getenv("OMNIGIBSON_APPDATA_PATH", str(pathlib.Path(__file__).parents[1] / "appdata"))

# Which GPU to use -- None will result in omni automatically using an appropriate GPU. Otherwise, set with either
# integer or string-form integer
gm.GPU_ID = os.getenv("OMNIGIBSON_GPU_ID", None)

# Whether to generate a headless or non-headless application upon OmniGibson startup
gm.HEADLESS = os.getenv("OMNIGIBSON_HEADLESS", "False").lower() in ("true", "1", "t")

# Whether to enable remote streaming. None disables it, other valid options are "native", "webrtc".
gm.REMOTE_STREAMING = os.getenv("OMNIGIBSON_REMOTE_STREAMING", None)

# What port the webrtc and http servers should run on. This is only used if REMOTE_STREAMING is set to "webrtc"
gm.HTTP_PORT = os.getenv("OMNIGIBSON_HTTP_PORT", 8211)
gm.WEBRTC_PORT = os.getenv("OMNIGIBSON_WEBRTC_PORT", 49100)

# Whether to use numpy or torch controller backend. Numpy is significantly faster and should be used
# for single-threaded (i.e.: non-large scale parallelized env) purposes
gm.USE_NUMPY_CONTROLLER_BACKEND = True

# Whether only the viewport should be shown in the GUI or not (if not, other peripherals are additionally shown)
# CANNOT be set at runtime
gm.GUI_VIEWPORT_ONLY = False

# Whether to use the viewer camera or not
gm.RENDER_VIEWER_CAMERA = True

# Whether to batch all per-env robot cameras into a single tiled render product when num_envs > 1.
# Tiled rendering issues one render pass for every env instead of one per camera, which is much faster
# at high env counts, but it fixes camera resolution at creation time and returns raw (unremapped)
# segmentation IDs without the per-modality info dicts. When False, every env renders through its own
# per-camera render product, regardless of num_envs.
gm.ENABLE_TILED_RENDERING = os.getenv("OMNIGIBSON_ENABLE_TILED_RENDERING", "False").lower() in ("true", "1", "t")

# Do not suppress known omni warnings / errors, and also put omnigibson in a debug state
# This includes extra information for things such as object sampling, and also any debug
# logging messages
gm.DEBUG = os.getenv("OMNIGIBSON_DEBUG", "False").lower() in ("true", "1", "t")

# Whether to enable profiling or not in simulator.py - this causes a slowdown!
gm.ENABLE_DEEP_PROFILING = False

# Whether to suppress any omni logs upon startup, and prune the following omni logs to error level
gm.NO_OMNI_LOGS = os.getenv("OMNIGIBSON_NO_OMNI_LOGS", "False").lower() in ("true", "1", "t")

# Whether to print out disclaimers (i.e.: known failure cases resulting from Omniverse's current bugs / limitations)
gm.SHOW_DISCLAIMERS = False

# Which physics backend to use. Must be a key in omnigibson.physics_backends.PHYSICS_BACKENDS
gm.PHYSICS_BACKEND = os.getenv("OMNIGIBSON_PHYSICS_BACKEND") or "physx"

# Which render backend to use. Must be a key in omnigibson.render_backends.RENDER_BACKENDS:
# "kit" (Omniverse Kit / RTX, all modalities), "gl" (Newton's rasterized ViewerGL, rgb only), "ovrtx" (Newton's
# ray-traced ViewerRTX, rgb only), "warp" (CUDA path tracing, rgb only), or "none".
# See omnigibson.render_backends.SUPPORTED_BACKEND_COMBINATIONS for compatible physics backends.
gm.RENDER_BACKEND = os.getenv("OMNIGIBSON_RENDER_BACKEND") or "kit"

# TEMPORARY, until Newton fixes it (physics_backends/newton_convex_manifold_fix.py): Newton >= 1.8 gives an object
# resting on a beveled convex collision piece (e.g. a table top) one contact point instead of a face manifold
_convex_fix = os.getenv("OMNIGIBSON_NEWTON_CONVEX_MANIFOLD_WORKAROUND", "True")
gm.NEWTON_CONVEX_MANIFOLD_WORKAROUND = _convex_fix.lower() in ("true", "1", "t")
del _convex_fix

# Whether the Newton backend replays its physics substep from a captured CUDA graph (GPU only)
gm.USE_NEWTON_STEP_GRAPH = os.getenv("OMNIGIBSON_NEWTON_STEP_GRAPH", "True").lower() in ("true", "1", "t")

# Whether the Newton backend runs run-to-run deterministic (same inputs -> bitwise same trajectory): MuJoCo Warp's and
# Newton's deterministic modes, with their hot float atomics replaced by exact sums (physics_backends/newton_det).
# Rigid bodies and articulations only (particle systems are not covered); costs ~10-15% per env.step.
gm.NEWTON_DETERMINISTIC = os.getenv("OMNIGIBSON_NEWTON_DETERMINISTIC", "False").lower() in ("true", "1", "t")

# Whether to use omni's GPU dynamics
# This is necessary for certain features; e.g. particles (fluids / cloth)
gm.USE_GPU_DYNAMICS = False

# Whether to use high-fidelity rendering (this includes, e.g., isosurfaces)
gm.ENABLE_HQ_RENDERING = False

# Whether to use continuous collision detection or not (slower simulation, but can prevent
# objects from tunneling through each other)
gm.ENABLE_CCD = False

# Pairs setting -- USD default is 256 * 1024, physx default apparently is 32 * 1024.
gm.GPU_PAIRS_CAPACITY = 256 * 1024
# Aggregate pairs setting -- default is 1024, but is often insufficient for large scenes
gm.GPU_AGGR_PAIRS_CAPACITY = (2**14) * 1024

# Maximum particle contacts allowed
gm.GPU_MAX_PARTICLE_CONTACTS = 1024 * 1024

# Maximum rigid contacts -- 524288 is default value from omni, but increasing too much can sometimes lead to crashes
gm.GPU_MAX_RIGID_CONTACT_COUNT = 524288 * 4

# Maximum rigid patches -- 81920 is default value from omni, but increasing too much can sometimes lead to crashes
gm.GPU_MAX_RIGID_PATCH_COUNT = 81920 * 4

# Whether to enable object state logic or not
gm.ENABLE_OBJECT_STATES = True

# Whether to enable transition rules or not
gm.ENABLE_TRANSITION_RULES = True

# Default settings for the omni UI viewer
gm.DEFAULT_VIEWER_WIDTH = 1280
gm.DEFAULT_VIEWER_HEIGHT = 720

# Default physics / rendering / sim step frequencies (Hz)
# rendering must be a multiple of physics frequency, and sim_step must be a multiple of rendering frequency
gm.DEFAULT_SIM_STEP_FREQ = 30
gm.DEFAULT_RENDERING_FREQ = 30
gm.DEFAULT_PHYSICS_FREQ = 120

# Forced light intensity for all DatasetObjects. None if the USD-provided intensities should be respected.
gm.FORCE_LIGHT_INTENSITY = 10000

# Forced roughness for all DatasetObjects. None if the USD-provided roughness maps should be respected.
gm.FORCE_ROUGHNESS = 0.7

# Whether to force the category-level mass on DatasetObjects instead of computing a per-model scaled
# mass from the category-level density and the volume of the object.
gm.FORCE_CATEGORY_MASS = True

# Disable collision and gravity for the simulator, should default to False
gm.VISUAL_ONLY = False

# Whether to enable VR extension support
gm.ENABLE_VR = os.getenv("OMNIGIBSON_VR", "False").lower() in ("true", "1", "t")


# Create helper function for generating sub-dictionaries
def create_module_macros(module_path):
    """
    Creates a dictionary that can be populated with module macros based on the module's @module_path

    Args:
        module_path (str): Relative path from the package root directory pointing to the module. This will be parsed
            to generate the appropriate sub-macros dictionary, e.g., for module "dirty" in
            omnigibson/object_states_dirty.py, this would generate a dictionary existing at macros.object_states.dirty

    Returns:
        MacroDict: addict/macro dictionary which can be populated with values
    """
    # Sanity check module path, make sure omnigibson/ is in the path
    module_path = pathlib.Path(module_path)
    omnigibson_path = pathlib.Path(__file__).parent

    # Trim the .py, and anything before and including omnigibson/, and split into its appropriate parts
    try:
        subsections = module_path.with_suffix("").relative_to(omnigibson_path).parts
    except ValueError:
        raise ValueError(
            "module_path is expected to be a filepath including the omnigibson root directory, got: {module_path}!"
        )

    # Create and return the generated sub-dictionary
    def _recursively_get_or_create_dict(dic, keys):
        # If no entry is in @keys, it returns @dic
        # Otherwise, checks whether the dictionary contains the first entry in @keys, if so, it grabs the
        # corresponding nested dictionary, otherwise, generates a new MacroDict() as the value
        # It then recurisvely calls this function with the new dic and the remaining keys
        if len(keys) == 0:
            return dic
        else:
            key = keys[0]
            if key not in dic:
                dic[key] = MacroDict()
            return _recursively_get_or_create_dict(dic=dic[key], keys=keys[1:])

    return _recursively_get_or_create_dict(dic=macros, keys=subsections)
