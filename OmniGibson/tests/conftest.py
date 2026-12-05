import os

import pytest
import torch as th

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.objects import DatasetObject
from omnigibson.robots import Robot
from omnigibson.utils.constants import ParticleModifyCondition, ParticleModifyMethod, PrimType

if os.environ.get("OMNIGIBSON_PHYSICS_BACKEND"):
    gm.PHYSICS_BACKEND = os.environ["OMNIGIBSON_PHYSICS_BACKEND"]
if os.environ.get("OMNIGIBSON_RENDER_BACKEND"):
    gm.RENDER_BACKEND = os.environ["OMNIGIBSON_RENDER_BACKEND"]
_DEVICE_OVERRIDE = os.environ.get("OMNIGIBSON_DEVICE")
if _DEVICE_OVERRIDE:
    # Apply the device to every env a test builds, not just the conftest fixtures
    _env_init = og.Environment.__init__

    def _env_init_with_device(self, configs, *args, **kwargs):
        configs = list(configs) if isinstance(configs, (list, tuple)) else [configs]
        _env_init(self, configs + [{"env": {"device": _DEVICE_OVERRIDE}}], *args, **kwargs)

    og.Environment.__init__ = _env_init_with_device

from utils import MULTI_ENV_ROBOTS  # noqa: E402  (after the backend override, which utils reads)


@pytest.fixture
def stopped_env():
    if og.sim is None:
        gm.ENABLE_OBJECT_STATES = True
        gm.USE_GPU_DYNAMICS = True
        gm.ENABLE_TRANSITION_RULES = True

    env = og.Environment(configs={"scene": {"type": "Scene"}})
    og.sim.stop()
    yield env


def _add_obj(env, obj):
    """Add object to scene and position it away from other objects."""
    env.scene.add_object(obj)
    obj.set_position_orientation(
        position=th.tensor([150, 150, 150 + len(env.scene.objects) * 5], dtype=th.float32), frame="scene"
    )


@pytest.fixture
def env(request, stopped_env):
    for name in request.fixturenames:
        if name not in ("env", "stopped_env", "request"):
            request.getfixturevalue(name)

    og.sim.play()
    yield stopped_env

    og.clear()


# --- Robot fixture ---


@pytest.fixture
def robot(stopped_env):
    obj = Robot(
        name="fetch",
        model="fetch",
        obs_modalities=[],
        position=[150, 150, 100],
        orientation=[0, 0, 0, 1],
    )
    stopped_env.scene.add_object(obj)
    return obj


@pytest.fixture
def assisted_robot(stopped_env):
    obj = Robot(
        name="r1pro",
        model="r1pro",
        grasping_mode="assisted",
        obs_modalities=[],
        position=[150, 150, 100],
        orientation=[0, 0, 0, 1],
    )
    stopped_env.scene.add_object(obj)
    return obj


# --- Object fixtures ---


@pytest.fixture
def breakfast_table(stopped_env):
    obj = DatasetObject(name="breakfast_table", category="breakfast_table", model="skczfi")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def bottom_cabinet(stopped_env):
    obj = DatasetObject(name="bottom_cabinet", category="bottom_cabinet", model="immwzb")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def dishtowel(stopped_env):
    # TODO(#2042): Re-enable cloth behaviors for this object
    obj = DatasetObject(
        name="dishtowel",
        category="dishtowel",
        model="dtfspn",
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def carpet(stopped_env):
    # TODO(#2042): Re-enable cloth behaviors for this object on PhysX
    cloth = gm.PHYSICS_BACKEND != "physx"
    obj = DatasetObject(
        name="carpet",
        category="carpet",
        model="ctclvd",
        prim_type=PrimType.CLOTH if cloth else PrimType.RIGID,
        abilities={"cloth": {}} if cloth else None,
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def bowl(stopped_env):
    obj = DatasetObject(name="bowl", category="bowl", model="ajzltc")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def bagel(stopped_env):
    obj = DatasetObject(
        name="bagel",
        category="bagel",
        model="zlxkry",
        abilities={"cookable": {}, "freezable": {}, "burnable": {}, "heatable": {}},
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def cookable_dishtowel(stopped_env):
    # TODO(#2042): Re-enable cloth behaviors for this object
    obj = DatasetObject(
        name="cookable_dishtowel",
        category="dishtowel",
        model="dtfspn",
        abilities={"cookable": {}, "freezable": {}, "burnable": {}, "heatable": {}},
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def microwave(stopped_env):
    obj = DatasetObject(name="microwave", category="microwave", model="hjjxmi")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def stove(stopped_env):
    obj = DatasetObject(name="stove", category="stove", model="yhjzwg")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def fridge(stopped_env):
    obj = DatasetObject(name="fridge", category="fridge", model="xyejdx")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def plywood(stopped_env):
    obj = DatasetObject(name="plywood", category="plywood", model="fkmkqa", abilities={"flammable": {}})
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def bookcase_back(stopped_env):
    obj = DatasetObject(name="bookcase_back", category="bookcase_back", model="gjsnrt", abilities={"attachable": {}})
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def bookcase_shelf(stopped_env):
    obj = DatasetObject(name="bookcase_shelf", category="bookcase_shelf", model="ymtnqa", abilities={"attachable": {}})
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def bookcase_baseboard(stopped_env):
    obj = DatasetObject(
        name="bookcase_baseboard", category="bookcase_baseboard", model="hlhneo", abilities={"attachable": {}}
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def bracelet(stopped_env):
    obj = DatasetObject(name="bracelet", category="bracelet", model="thqqmo")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def furniture_sink(stopped_env):
    obj = DatasetObject(name="furniture_sink", category="furniture_sink", model="bnpjjy", scale=th.ones(3))
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def stockpot(stopped_env):
    obj = DatasetObject(
        name="stockpot", category="stockpot", model="dcleem", abilities={"fillable": {}, "heatable": {}}
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def applier_dishtowel(stopped_env):
    obj = DatasetObject(
        name="applier_dishtowel",
        category="dishtowel",
        model="dtfspn",
        abilities={"particleApplier": {"method": ParticleModifyMethod.ADJACENCY, "conditions": {"water": []}}},
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def remover_dishtowel(stopped_env):
    obj = DatasetObject(
        name="remover_dishtowel",
        category="dishtowel",
        model="dtfspn",
        abilities={"particleRemover": {"method": ParticleModifyMethod.ADJACENCY, "conditions": {"water": []}}},
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def acetone_atomizer(stopped_env):
    obj = DatasetObject(
        name="acetone_atomizer",
        category="acetone_atomizer",
        model="krtwsl",
        visual_only=True,
        abilities={
            "toggleable": {},
            "particleApplier": {
                "method": ParticleModifyMethod.PROJECTION,
                "conditions": {"water": [(ParticleModifyCondition.TOGGLEDON, True)]},
            },
        },
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def vacuum(stopped_env):
    obj = DatasetObject(
        name="vacuum",
        category="vacuum",
        model="bdmsbr",
        visual_only=True,
        abilities={
            "toggleable": {},
            "particleRemover": {
                "method": ParticleModifyMethod.PROJECTION,
                "conditions": {"water": [(ParticleModifyCondition.TOGGLEDON, True)]},
            },
        },
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def blender(stopped_env):
    obj = DatasetObject(
        name="blender",
        category="blender",
        model="cwkvib",
        bounding_box=[0.316, 0.318, 0.649],
        abilities={"fillable": {}, "toggleable": {}, "heatable": {}},
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def oven(stopped_env):
    obj = DatasetObject(name="oven", category="oven", model="cgtaer", bounding_box=[0.943, 0.837, 1.297])
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def baking_sheet(stopped_env):
    obj = DatasetObject(name="baking_sheet", category="baking_sheet", model="yhurut")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def bagel_dough(stopped_env):
    obj = DatasetObject(name="bagel_dough", category="bagel_dough", model="iuembm", bounding_box=[0.20, 0.20, 0.02])
    _add_obj(stopped_env, obj)
    obj.root_link.set_collision_approximation("boundingCube")
    return obj


@pytest.fixture
def raw_egg(stopped_env):
    obj = DatasetObject(name="raw_egg", category="raw_egg", model="ydgivr")
    _add_obj(stopped_env, obj)
    obj.root_link.set_collision_approximation("boundingCube")
    return obj


@pytest.fixture
def another_raw_egg(stopped_env):
    obj = DatasetObject(name="another_raw_egg", category="raw_egg", model="ydgivr")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def scoop_of_ice_cream(stopped_env):
    obj = DatasetObject(
        name="scoop_of_ice_cream", category="scoop_of_ice_cream", model="dodndj", bounding_box=[0.076, 0.077, 0.065]
    )
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def food_processor(stopped_env):
    obj = DatasetObject(name="food_processor", category="food_processor", model="gamkbo")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def electric_mixer(stopped_env):
    obj = DatasetObject(name="electric_mixer", category="electric_mixer", model="qornxa")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def swiss_cheese(stopped_env):
    obj = DatasetObject(name="swiss_cheese", category="swiss_cheese", model="hwxeto")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def apple(stopped_env):
    obj = DatasetObject(name="apple", category="apple", model="agveuv")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def table_knife(stopped_env):
    obj = DatasetObject(name="table_knife", category="table_knife", model="jxdfyy")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def half_apple(stopped_env):
    obj = DatasetObject(name="half_apple", category="half_apple", model="sguztn")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def tablespoon(stopped_env):
    obj = DatasetObject(name="tablespoon", category="tablespoon", model="huudhe")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def chicken(stopped_env):
    obj = DatasetObject(name="chicken", category="chicken", model="nppsmz", scale=th.ones(3) * 0.7)
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def washer(stopped_env):
    obj = DatasetObject(name="washer", category="washer", model="dobgmu")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def clothes_dryer(stopped_env):
    obj = DatasetObject(name="clothes_dryer", category="clothes_dryer", model="smcyys")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture
def oyster(stopped_env):
    obj = DatasetObject(name="oyster", category="oyster", model="enzocs")
    _add_obj(stopped_env, obj)
    return obj


@pytest.fixture(
    scope="module",
    params=MULTI_ENV_ROBOTS,
)
def robot_model(request):
    """Robot model name under test (a string like "fetch").

    Module-scoped and parametrized so pytest groups all tests for one robot together, which lets
    `make_multi_env` build a single env per robot instead of one per test.

    NOTE: named `robot_model`, not `robot` -- the `robot` fixture above returns a Robot *object*.
    """
    return request.param


@pytest.fixture(scope="module")
def make_multi_env():
    """Module-scoped *factory* for multi-env Environments, reusing one env across tests.

    NOTE: named `make_multi_env`, not `multi_env` -- test_multiple_envs_{heat_states,
    heat_narrow_phase,transition_rules}.py already define a module fixture called `multi_env`
    that is an Environment, not a factory. Keeping the names distinct avoids two things with the
    same name meaning different types.

    Building an Environment is by far the dominant cost of the multi-env suites, so this keeps a
    single env alive for the whole module and only rebuilds when a test asks for a different
    (num_envs, robot, task_type, additional_objects_cfg) combination. Order the tests in a module
    so that same-configuration tests are adjacent, and parametrize robots via a module-scoped fixture
    (not @pytest.mark.parametrize) so pytest groups by robot instead of by test function.

    Every call returns a freshly `reset()` env, and the fixture owns teardown -- tests must NOT call
    og.clear() themselves, or the cached env would be destroyed out from under the next test.
    """
    from utils import setup_multi_environment

    state = {"key": None, "env": None}

    def _get(num_envs, robot="fetch", task_type="DummyTask", additional_objects_cfg=None):
        key = (num_envs, robot, task_type, repr(additional_objects_cfg))
        if state["key"] != key:
            if state["env"] is not None:
                og.clear()
                state["env"], state["key"] = None, None
            state["env"] = setup_multi_environment(
                num_envs=num_envs,
                robot=robot,
                task_type=task_type,
                additional_objects_cfg=additional_objects_cfg,
            )
            state["key"] = key
        elif og.sim.is_stopped():
            # A prior test may have left the sim stopped (e.g. the stopped-sim setter tests)
            og.sim.play()
        state["env"].reset()
        return state["env"]

    try:
        yield _get
    finally:
        if state["env"] is not None:
            og.clear()


# ---------------------------------------------------------------------------
# Shared BehaviorTask env, reused across the test_multiple_envs_behavior_* files
# ---------------------------------------------------------------------------
#
# Loading `house_double_floor_lower` x2 with a BehaviorTask takes ~40s and dominates those suites.
# The three files use an identical config, so when they run in one pytest invocation (see the
# combined entry in .github/workflows/tests.yml) they share a single env instead of loading one
# each. The env is cached by config here rather than held in a session-scoped fixture, so a test
# that needs a *different* config (e.g. use_presampled_robot_pose=False) simply rebuilds, and the
# ordering between files never matters.
#
# NOTE: because the env outlives individual tests, the per-test `reset()` below is load-bearing,
# not just tidiness. Tests must NOT call og.clear() themselves.
_BEHAVIOR_ENV_CACHE = {"key": None, "env": None}


def _get_behavior_env(num_envs, use_presampled_robot_pose):
    from utils import setup_behavior_environment

    key = (num_envs, use_presampled_robot_pose)
    if _BEHAVIOR_ENV_CACHE["key"] != key:
        if _BEHAVIOR_ENV_CACHE["env"] is not None:
            # An env built with a different config is still loaded -- tear it down first. Without an
            # explicit clear, the new env's object-state machinery references prims from the previous
            # scenes and crashes during play() with `'NoneType' object has no attribute 'state_updated'`.
            og.clear()
            _BEHAVIOR_ENV_CACHE["env"], _BEHAVIOR_ENV_CACHE["key"] = None, None
        _BEHAVIOR_ENV_CACHE["env"] = setup_behavior_environment(
            num_envs=num_envs, use_presampled_robot_pose=use_presampled_robot_pose
        )
        _BEHAVIOR_ENV_CACHE["key"] = key
    elif og.sim.is_stopped():
        og.sim.play()
    _BEHAVIOR_ENV_CACHE["env"].reset()
    return _BEHAVIOR_ENV_CACHE["env"]


@pytest.fixture(scope="session")
def _behavior_env_owner():
    """Owns teardown of whatever BehaviorTask env is cached at the end of the session."""
    yield
    if _BEHAVIOR_ENV_CACHE["env"] is not None:
        og.clear()
        _BEHAVIOR_ENV_CACHE["env"], _BEHAVIOR_ENV_CACHE["key"] = None, None


@pytest.fixture
def behavior_env(_behavior_env_owner):
    """The standard shared BehaviorTask env (num_envs=2, presampled robot pose), freshly reset."""
    from utils import BEHAVIOR_NUM_ENVS

    return _get_behavior_env(num_envs=BEHAVIOR_NUM_ENVS, use_presampled_robot_pose=True)


@pytest.fixture
def behavior_env_no_presample(_behavior_env_owner):
    """BehaviorTask env built with use_presampled_robot_pose=False, freshly reset."""
    from utils import BEHAVIOR_NUM_ENVS

    return _get_behavior_env(num_envs=BEHAVIOR_NUM_ENVS, use_presampled_robot_pose=False)


def pytest_addoption(parser):
    parser.addoption("--test-args", action="store", default="", help="Extra args passed to the example under test")


def pytest_unconfigure(config):
    # og.shutdown() without a launched app calls exit(0), which would replace pytest's exit code (tests/physics runs
    # every case in a subprocess, so its pytest process never launches the app).
    if og.app is not None:
        og.shutdown()
    else:
        og.cleanup()
