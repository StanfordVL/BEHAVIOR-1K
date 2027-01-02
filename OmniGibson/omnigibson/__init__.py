import builtins
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from typing import TYPE_CHECKING

from omnigibson.controllers import REGISTERED_CONTROLLERS
from omnigibson.envs import Environment
from omnigibson.macros import gm
from omnigibson.objects import REGISTERED_OBJECTS
from omnigibson.robots import REGISTERED_ROBOTS
from omnigibson.scenes import REGISTERED_SCENES
from omnigibson.sensors import ALL_SENSOR_MODALITIES
from omnigibson.simulator import _launch_simulator as launch
from omnigibson.tasks import REGISTERED_TASKS
from omnigibson.usd import NATIVE_ASSETS as _NATIVE_ASSETS


if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from typing import Protocol

    from pxr import Usd

    from omnigibson.physics_backends.newton_backend import NewtonBackend
    from omnigibson.physics_backends.physx_backend import PhysXBackend
    from omnigibson.render_backends.base import RenderBackend

    class FabricHierarchy(Protocol):
        def update_world_xforms(self) -> None: ...

    class AssetSimulator(Protocol):
        """Services available to an imported asset while the simulator is active."""

        physics_backend: NewtonBackend | PhysXBackend
        render_backend: RenderBackend
        device: str
        stage: Usd.Stage
        scenes: list
        currently_stepping: bool
        floor_plane_path: str | None
        fabric_hierarchy: FabricHierarchy | None

        @property
        def usd_revision(self) -> int | None: ...

        def editing_usd(self, stage=None) -> AbstractContextManager: ...
        def adding_objects(self, objs) -> AbstractContextManager: ...
        def import_scene(self, scenes, *, before_initialize=None) -> None: ...
        def add_ground_plane(self, floor_plane_visible=True, floor_plane_color=None) -> None: ...
        def add_skybox(self) -> None: ...
        def play(self) -> None: ...
        def render(self) -> None: ...
        def is_playing(self) -> bool: ...
        def is_stopped(self) -> bool: ...
        def sync_physx_to_fabric(self) -> None: ...
        def update_handles(self) -> None: ...
        def remove_prim(self, prim) -> None: ...
        def step(self) -> None: ...


# Create logger
RESET = "\033[0m"


class LogFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[32m",  # green
        logging.INFO: RESET,
        logging.WARNING: "\033[33m",  # yellow
        logging.ERROR: "\033[31m",  # red
        logging.CRITICAL: "\033[31m" + "\033[1m",  # bold red
    }

    def format(self, record):
        color = self.COLORS.get(record.levelno, RESET)
        total_seconds = record.relativeCreated / 1000.0
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = total_seconds % 60
        # Format as HH:MM:SS.sss, with leading zeros
        record.relativeCreated_hms = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
        return f"{color}{super().format(record)}{RESET}"


formatter = LogFormatter("[%(relativeCreated_hms)s] [%(levelname)s] [%(name)s] %(message)s")
_og_handler = logging.StreamHandler()
_og_handler.setFormatter(formatter)
_og_logger = logging.getLogger("omnigibson")
_og_logger.addHandler(_og_handler)
_og_logger.propagate = False  # prevent Isaac Sim's Carbonite handler from double-printing
log = logging.getLogger(__name__)

builtins.ISAAC_LAUNCHED_FROM_JUPYTER = (
    os.getenv("ISAAC_JUPYTER_KERNEL") is not None
)  # We set this in the kernel.json file

__version__ = "3.9.3"

root_path = os.path.dirname(os.path.realpath(__file__))

# Store paths to example configs
# TODO: Move this elsewhere.
example_config_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "configs")

# Initialize global variables
app = None  # (this is a singleton so it's okay that it's global)
sim = None  # (this is a singleton so it's okay that it's global)


def require_simulator() -> "AssetSimulator":
    """Get the current simulator without retaining it across clear and relaunch."""
    current = sim
    if current is None:
        raise RuntimeError("This operation requires a running simulator. Call og.launch() first.")
    return current


# Create and expose a temporary directory for any use cases. It will get destroyed upon omni
# shutdown by the shutdown function.
tempdir = tempfile.mkdtemp()


def beep():
    """Play the ready chime on an interactive terminal, or ring its bell as a fallback."""
    terminal = sys.stderr
    if terminal is None or not terminal.isatty():
        return

    player = shutil.which("paplay") or shutil.which("pw-play") or shutil.which("aplay") or shutil.which("afplay")
    if player is None:
        print("\a", end="", file=terminal, flush=True)
        return

    def play():
        try:
            result = subprocess.run(
                [player, os.path.join(root_path, "beep.wav")],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            if result.returncode == 0:
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
        print("\a", end="", file=terminal, flush=True)

    threading.Thread(target=play, daemon=True).start()


def __getattr__(name):
    # Older scripts access og.prims directly after importing omnigibson.
    if name == "prims" and not _NATIVE_ASSETS:
        from importlib import import_module

        return import_module(".prims", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def clear(
    gravity=None,
    physics_dt=None,
    rendering_dt=None,
    sim_step_dt=None,
    viewer_width=None,
    viewer_height=None,
    device=None,
):
    """
    Clear the stage and then call launch again to make og.sim point to a new simulator instance

    Args:
        gravity (None or float): gravity on z direction.
        physics_dt (None or float): dt between physics steps.
            If None, will use the current simulator value
        rendering_dt (None or float): dt between rendering steps. Note: rendering means rendering a frame of the
            current application and not only rendering a frame to the viewports/ cameras. So UI elements of
            Isaac Sim will be refreshed with this dt as well if running non-headless.
            If None, will use the current simulator value
        sim_step_dt (None or float): dt between self.step() calls. This is the amount of simulation time that
            passes every time step() is called. Note: This must be a multiple of @rendering_dt. If None, will
            use the current simulator value
        viewer_width (None or int): width of the camera image, in pixels
            If None, will use the current simulator value
        viewer_height (None or int): height of the camera image, in pixels
            If None, will use the current simulator value
        device (None or str): specifies the device to be used if running on the gpu with torch backend
            If None, will use the current simulator value

    """
    global sim

    # First save important simulator settings
    init_kwargs = dict(
        gravity=sim.gravity if gravity is None else gravity,
        physics_dt=sim.get_physics_dt() if physics_dt is None else physics_dt,
        rendering_dt=sim.get_rendering_dt() if rendering_dt is None else rendering_dt,
        sim_step_dt=sim.get_sim_step_dt() if sim_step_dt is None else sim_step_dt,
        viewer_width=sim.viewer_width if viewer_width is None else viewer_width,
        viewer_height=sim.viewer_height if viewer_height is None else viewer_height,
        device=sim.device if device is None else device,
    )

    # Held across the teardown below, since it outlives the Simulator here
    physics_backend = sim.physics_backend

    physics_backend.before_clear()

    # First let the simulator clear everything it owns.
    sim._partial_clear()

    # Load-time caches (prepared asset files, mesh volume / COM, parent-frame poses) only skip repeated work, but must
    # not outlive the scenes they were built for
    _clear_load_caches()

    physics_backend.after_clear()
    sim = None

    # Must come after og.sim is dropped -- this tears down engine-global state
    physics_backend.finalize()

    # Then relaunch the simulator.
    launch(**init_kwargs)

    # Check that the device remains the same
    assert sim.device == init_kwargs["device"], (
        f"Device changed from {init_kwargs['device']} to {sim.device} after clear."
    )


def _clear_load_caches():
    """Empties the module-level caches that loading fills (see og.clear())"""
    from omnigibson.objects import usd_object
    from omnigibson.usd.authoring import clear_pose_cache
    from omnigibson.utils import usd_utils

    usd_object._PREPARED_USDS.clear()
    usd_utils._MESH_VOLUME_AND_COM.clear()
    clear_pose_cache()


def cleanup(*args, **kwargs):
    if sim is not None:
        sim.render_backend.close()
    # TODO: Currently tempfile removal will fail due to CopyPrim command (for example, GranularSystem in dicing_apple example.)
    try:
        shutil.rmtree(tempdir)
    except PermissionError:
        log.info("Permission error when removing temp files. Ignoring")
    from omnigibson.simulator import logo_small

    log.info(f"{'-' * 10} Shutting Down {logo_small()} {'-' * 10}")


def shutdown(due_to_signal=False):
    if app is not None:
        # If Isaac is running, we do the cleanup in its shutdown callback to avoid open handles.
        # TODO: Automated cleanup in callback doesn't work for some reason. Need to investigate.
        # Manually call cleanup for now.
        cleanup()
        if sim is not None:
            sim._disable_usd_guard()
        app.close()
    else:
        # Otherwise, we do the cleanup here.
        cleanup()

        # If we're not shutting down due to a signal, we need to manually exit
        if not due_to_signal:
            exit(0)


def shutdown_handler(*args, **kwargs):
    shutdown(due_to_signal=True)
    return signal.default_int_handler(*args, **kwargs)


# Something somewhere disables the default SIGINT handler, so we need to re-enable it
signal.signal(signal.SIGINT, shutdown_handler)

__all__ = [
    "ALL_SENSOR_MODALITIES",
    "app",
    "beep",
    "cleanup",
    "clear",
    "Environment",
    "example_config_path",
    "gm",
    "launch",
    "log",
    "REGISTERED_CONTROLLERS",
    "REGISTERED_OBJECTS",
    "REGISTERED_ROBOTS",
    "REGISTERED_SCENES",
    "REGISTERED_TASKS",
    "shutdown",
    "sim",
    "tempdir",
]
