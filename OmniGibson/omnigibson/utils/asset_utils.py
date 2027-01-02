import argparse
import contextlib
from importlib.metadata import version
import inspect
import json
import os
from packaging.version import Version
import pathlib
import shutil
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Callable
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from urllib.request import urlretrieve
import zipfile

from cryptography.fernet import Fernet

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.utils.ui_utils import create_module_logger

if os.getenv("OMNIGIBSON_NO_OMNIVERSE", default=0) != "1":
    import omnigibson.lazy as lazy

# Create module logger
log = create_module_logger(module_name=__name__)

# The latest version of the dataset that should be downloaded
BEHAVIOR_1K_ASSET_VERSION = "3.9.0"
OMNIGIBSON_ROBOT_ASSETS_VERSION = "3.8.2"
# The minimum compatible version of the dataset that should be used.
MINIMUM_ROBOT_ASSETS_VERSION = "3.8.2"
# Marks a partial behavior-1k-assets install from download_behavior_1k_task_assets()
PARTIAL_DOWNLOAD_MARKER = ".partial_download"


def is_dot_file(p):
    """
    Check if a filename starts with a dot.
    Note that while this does not actually correspond to checking for hidden files on Windows, the
    files we want to ignore will still start with a dot and thus this works.

    Returns:
        bool: true if a folder is hidden in the OS
    """
    return p.startswith(".")


def get_dataset_path(dataset_name):
    return os.path.join(gm.DATA_PATH, dataset_name)


def get_default_robot_usd_path(model):
    """Default asset location before robot or end-effector overrides."""
    model = model.lower()
    return os.path.join(get_dataset_path("omnigibson-robot-assets"), "models", model, "usd", f"{model}.usda")


def get_usd_source_path(usd_path, *, encrypted):
    """Only the asset's final extension identifies its encoded counterpart."""
    if not encrypted:
        return usd_path
    stem, extension = os.path.splitext(usd_path)
    return f"{stem}.encrypted{extension}"


def get_key_path():
    return os.path.join(gm.DATA_PATH, "omnigibson.key")


def get_avg_category_specs():
    """
    Load average object specs (dimension and mass) for objects

    Returns:
        dict: Average category specifications for all object categories
    """
    return json.loads(_category_text())


def _category_text():
    filename = os.path.join(og.example_config_path, "avg_category_specs.json")
    if os.path.exists(filename):
        with open(filename) as stream:
            return stream.read()
    log.warning(
        "Requested average specs of the object categories in the BEHAVIOR-1K Dataset of objects, but the "
        "file cannot be found. Did you download the dataset? Returning an empty dictionary"
    )
    return "{}"


_category_decoder: ContextVar[Callable[[str], dict] | None] = ContextVar("category_decoder", default=None)


@contextlib.contextmanager
def batch_category_specs():
    """Decode one table per distinct, consecutive file revision in this object batch."""
    token = _category_decoder.set(lru_cache(maxsize=1)(json.loads))
    try:
        yield
    finally:
        _category_decoder.reset(token)


def category_mass_density(category):
    """Return only the two physics values. Public callers still get independent dictionaries."""
    decode = _category_decoder.get()
    specs = get_avg_category_specs() if decode is None else decode(_category_text())
    if category in specs:
        return specs[category]["mass"], specs[category]["density"]
    return None


def get_behavior_1k_category_ids():
    """
    Get OmniGibson object categories

    Returns:
        str: file path to the scene name
    """
    behavior_1k_assets_path = get_dataset_path("behavior-1k-assets")
    categories_files = os.path.join(behavior_1k_assets_path, "metadata", "categories.txt")
    name_to_id = {}
    with open(categories_files, "r") as fp:
        for i, l in enumerate(fp.readlines()):
            name_to_id[l.rstrip()] = i
    return defaultdict(lambda: 255, name_to_id)


def get_available_behavior_1k_scenes():
    """
    OmniGibson interactive scenes

    Returns:
        list: Available OmniGibson interactive scenes
    """
    behavior_1k_assets_path = get_dataset_path("behavior-1k-assets")
    behavior_1k_scenes_path = os.path.join(behavior_1k_assets_path, "scenes")
    available_behavior_1k_scenes = sorted(
        [f for f in os.listdir(behavior_1k_scenes_path) if (not is_dot_file(f) and f != "background")]
    )
    return available_behavior_1k_scenes


def get_scene_path(scene_name, dataset_name="behavior-1k-assets"):
    """
    Get OmniGibson scene path

    Args:
        scene_name (str): scene name, e.g., "Rs_int"

    Returns:
        str: file path to the scene name
    """
    dataset_path = get_dataset_path(dataset_name)
    scenes_path = os.path.join(dataset_path, "scenes")
    log.info("Scene name: {}".format(scene_name))
    assert scene_name in os.listdir(scenes_path), "Scene {} does not exist".format(scene_name)
    return os.path.join(scenes_path, scene_name)


def get_task_instance_path(scene_name, instance_name, mode="train"):
    """
    Get task instance path

    Args:
        scene_name (str): scene name, e.g., "Rs_int"
        instance_name (str): instance name, e.g., "house_double_floor_lower_task_turning_on_radio_0_0_template"
        mode (str): Instance split to load. One of "train", "public_test", or "hidden_test".

    Returns:
        str: file path to the scene name
    """
    mode_to_dir = {
        "train": "scenes",
        "public_test": os.path.join("scene_test", "public"),
        "hidden_test": os.path.join("scene_test", "private"),
    }
    assert mode in mode_to_dir, f"Invalid task instance mode: {mode}"
    task_instances_path_2026 = os.path.join(
        gm.DATA_PATH, "2026-challenge-task-instances", mode_to_dir[mode], scene_name, "json", f"{instance_name}.json"
    )
    return task_instances_path_2026 if os.path.exists(task_instances_path_2026) else None


def get_category_path(category_name, dataset_name="behavior-1k-assets"):
    """
    Get OmniGibson object category path

    Args:
        category_name (str): object category

    Returns:
        str: file path to the object category
    """
    dataset_path = get_dataset_path(dataset_name)
    categories_path = os.path.join(dataset_path, "objects")
    assert category_name in os.listdir(categories_path), "Category {} does not exist".format(category_name)
    return os.path.join(categories_path, category_name)


def get_model_path(category_name, model_name, dataset_name="behavior-1k-assets"):
    """
    Get OmniGibson object model path

    Args:
        category_name (str): object category
        model_name (str): object model

    Returns:
        str: file path to the object model
    """
    category_path = get_category_path(category_name, dataset_name=dataset_name)
    assert model_name in os.listdir(category_path), "Model {} from category {} in dataset {} does not exist".format(
        model_name, category_name, dataset_name
    )
    return os.path.join(category_path, model_name)


@lru_cache(maxsize=8)
def _list_system_categories(categories_path, mtime_ns, include_cloth):
    categories = [f for f in os.listdir(categories_path) if not is_dot_file(f)]
    if include_cloth:
        categories.append("cloth")
    return tuple(sorted(categories))


def get_all_system_categories(include_cloth=False):
    """
    Get OmniGibson all system categories

    Args:
        include_cloth (bool): whether to include cloth category; default to only include non-cloth particle systems

    Returns:
        list: all system categories
    """
    behavior_1k_assets_path = get_dataset_path("behavior-1k-assets")
    categories_path = os.path.join(behavior_1k_assets_path, "systems")

    # Called once per system at scene load (thousands of times with many envs); list the directory only when it changed
    return list(_list_system_categories(categories_path, os.stat(categories_path).st_mtime_ns, include_cloth))


def get_all_object_categories():
    """
    Get OmniGibson all object categories

    Returns:
        list: all object categories
    """
    categories = {x.name for x in Path(gm.DATA_PATH).glob("*/objects/*") if x.is_dir() and not is_dot_file(x.name)}
    return sorted(categories)


def get_all_object_models():
    """
    Get OmniGibson all object models

    Returns:
        list: all object model paths
    """
    return sorted({str(x) for x in Path(gm.DATA_PATH).glob("*/objects/*/*") if x.is_dir() and not is_dot_file(x.name)})


def get_all_object_category_models(category):
    """
    Get all object models from @category

    Args:
        category (str): Object category name

    Returns:
        list of str: all object models belonging to @category
    """
    behavior_1k_assets_path = get_dataset_path("behavior-1k-assets")
    categories_path = os.path.join(behavior_1k_assets_path, "objects", category)
    return sorted(os.listdir(categories_path)) if os.path.exists(categories_path) else []


def get_all_object_category_models_with_abilities(category, abilities):
    """
    Get all object models from @category whose assets are properly annotated with necessary requirements to support
    abilities @abilities

    Args:
        category (str): Object category name
        abilities (dict): Dictionary mapping requested abilities to keyword arguments to pass to the corresponding
            object state constructors. The abilities' required annotations will be guaranteed for the returned
            models

    Returns:
        list of str: all object models belonging to @category which are properly annotated with necessary requirements
            to support the requested list of @abilities
    """
    # Avoid circular imports
    from omnigibson.object_states.factory import get_requirements_for_ability, get_states_and_params_for_ability
    from omnigibson.objects.dataset_object import DatasetObject

    # Get all valid models
    all_models = get_all_object_category_models(category=category)

    # Generate all object states required per object given the requested set of abilities. We must
    # apply the same per-(ability, state) param transform that object hydration uses (via the shared
    # get_states_and_params_for_ability helper), otherwise a state's asset compatibility is checked
    # with the wrong kwargs -- e.g. flammable's HeatSourceOrSink would be validated with
    # requires_on_fire=False and wrongly demand a heatsource meta link.
    abilities_info = {
        ability: get_states_and_params_for_ability(ability, params) for ability, params in abilities.items()
    }

    # Get mapping for class init kwargs
    state_init_default_kwargs = dict()

    for ability, state_types_and_params in abilities_info.items():
        for state_type, _ in state_types_and_params:
            # Add each state's dependencies, too. Note that only required dependencies are added.
            for dependency in state_type.get_dependencies():
                if all(other_state != dependency for other_state, _ in state_types_and_params):
                    state_types_and_params.append((dependency, dict()))

        for state_type, _ in state_types_and_params:
            default_kwargs = inspect.signature(state_type.__init__).parameters
            state_init_default_kwargs[state_type] = {
                kwarg: val.default
                for kwarg, val in default_kwargs.items()
                if kwarg != "self" and val.default != inspect._empty
            }

    # Iterate over all models and sanity check each one, making sure they satisfy all the requested @abilities
    valid_models = []

    def supports_abilities(info, obj_prim):
        for ability, states_and_params in info.items():
            # Check ability requirements
            for requirement in get_requirements_for_ability(ability):
                if not requirement.is_compatible_asset(prim=obj_prim)[0]:
                    return False

            # Check all link states
            for state_type, params in states_and_params:
                kwargs = deepcopy(state_init_default_kwargs[state_type])
                kwargs.update(params)
                if not state_type.is_compatible_asset(prim=obj_prim, **kwargs)[0]:
                    return False
        return True

    for model in all_models:
        usd_path = DatasetObject.get_usd_path(category=category, model=model)
        usd_path = get_usd_source_path(usd_path, encrypted=True)
        with decrypted(usd_path) as fpath:
            stage = lazy.pxr.Usd.Stage.Open(fpath)
            prim = stage.GetDefaultPrim()
            if supports_abilities(abilities_info, prim):
                valid_models.append(model)

    return valid_models


def get_attachment_meta_links(category, model):
    """
    Get attachment meta links for an object model

    Args:
        category (str): Object category name
        model (str): Object model name

    Returns:
        list of str: all attachment meta links for the object model
    """
    # Avoid circular imports
    from omnigibson.object_states import AttachedTo
    from omnigibson.objects.dataset_object import DatasetObject

    usd_path = DatasetObject.get_usd_path(category=category, model=model)
    usd_path = get_usd_source_path(usd_path, encrypted=True)
    with decrypted(usd_path) as fpath:
        stage = lazy.pxr.Usd.Stage.Open(fpath)
        prim = stage.GetDefaultPrim()
        attachment_meta_links = []
        for child in prim.GetChildren():
            if child.GetTypeName() == "Xform":
                if any(meta_link_type in child.GetName() for meta_link_type in AttachedTo.meta_link_types):
                    attachment_meta_links.append(child.GetName())
        return attachment_meta_links


def get_omnigibson_robot_asset_version():
    """
    Returns:
        str: OmniGibson assets version
    """
    try:
        return (Path(get_dataset_path("omnigibson-robot-assets")) / "VERSION").read_text().strip()
    except FileNotFoundError:
        return None


def get_omnigibson_git_hash():
    """
    Returns:
        str: OmniGibson commit hash
    """
    try:
        git_hash = subprocess.check_output(
            ["git", "-C", Path(og.__file__).parent, "rev-parse", "HEAD"], shell=False, stderr=subprocess.DEVNULL
        )
        return git_hash.decode("utf-8").strip()
    except subprocess.CalledProcessError:
        return None


def get_omnigibson_version():
    return og.__version__


def get_bddl_version():
    return version("bddl")


def get_behavior_1k_assets_version():
    """
    Returns:
        str: BEHAVIOR-1K dataset version
    """
    try:
        return (Path(get_dataset_path("behavior-1k-assets")) / "VERSION").read_text().strip()
    except FileNotFoundError:
        return None


def check_minimum_behavior_1k_assets_version(min_version_str):
    current_version = get_behavior_1k_assets_version()
    if current_version is None:
        return False

    return Version(current_version) >= Version(min_version_str)


def get_texture_file(mesh_file):
    """
    Get texture file

    Args:
        mesh_file (str): path to mesh obj file

    Returns:
        str: texture file path
    """
    model_dir = os.path.dirname(mesh_file)
    with open(mesh_file, "r") as f:
        lines = [line.strip() for line in f.readlines() if "mtllib" in line]
        if len(lines) == 0:
            return
        mtl_file = lines[0].split()[1]
        mtl_file = os.path.join(model_dir, mtl_file)

    with open(mtl_file, "r") as f:
        lines = [line.strip() for line in f.readlines() if "map_Kd" in line]
        if len(lines) == 0:
            return
        texture_file = lines[0].split()[1]
        texture_file = os.path.join(model_dir, texture_file)

    return texture_file


def download_and_unpack_zipped_dataset(dataset_name):
    from huggingface_hub import hf_hub_download

    tempdir = tempfile.mkdtemp()
    real_target = get_dataset_path(dataset_name)
    if dataset_name == "behavior-1k-assets":
        online_filename = f"behavior-1k-assets-{BEHAVIOR_1K_ASSET_VERSION}.zip"
    elif dataset_name == "omnigibson-robot-assets":
        online_filename = f"omnigibson-robot-assets-{OMNIGIBSON_ROBOT_ASSETS_VERSION}.zip"
    else:
        online_filename = f"{dataset_name}.zip"
    local_path = hf_hub_download(
        repo_id="behavior-1k/zipped-datasets",
        filename=online_filename,
        repo_type="dataset",
        local_dir=tempdir,
    )
    with zipfile.ZipFile(local_path, "r") as zip_ref:
        zip_ref.extractall(real_target)
    shutil.rmtree(tempdir)


def ensure_omnigibson_robot_assets_version():
    current_version = get_omnigibson_robot_asset_version()
    if current_version is None or Version(current_version) < Version(MINIMUM_ROBOT_ASSETS_VERSION):
        raise RuntimeError(
            f"OmniGibson robot assets version {current_version} is older than the minimum compatible version "
            f"{MINIMUM_ROBOT_ASSETS_VERSION}. Please run `python -m omnigibson.utils.asset_utils --update_omnigibson_robot_assets` to remove the existing installation and redownload."
        )


def download_omnigibson_robot_assets(upgrade: bool = False):
    """
    Download OmniGibson robot assets

    Args:
        upgrade (bool): If True, remove existing installation and redownload if no version or older version
    """
    dataset_path = get_dataset_path("omnigibson-robot-assets")
    current_version = get_omnigibson_robot_asset_version()
    needs_upgrade = current_version is None or Version(current_version) < Version(MINIMUM_ROBOT_ASSETS_VERSION)
    upgraded = False
    if os.path.exists(dataset_path):
        if upgrade and needs_upgrade:
            print(f"Removing existing omnigibson-robot-assets (version: {current_version}) to upgrade...")
            shutil.rmtree(dataset_path)
            download_and_unpack_zipped_dataset("omnigibson-robot-assets")
            upgraded = True
        else:
            print(f"OmniGibson robot assets already downloaded (version: {current_version}).")
    else:
        download_and_unpack_zipped_dataset("omnigibson-robot-assets")
        upgraded = True
    if upgraded:
        new_version = get_omnigibson_robot_asset_version()
        print(f"Successfully downloaded OmniGibson robot assets version {new_version}.")


def print_user_agreement():
    print(
        "\n\nBEHAVIOR DATA BUNDLE END USER LICENSE AGREEMENT\n"
        "Last revision: December 8, 2022\n"
        "This License Agreement is for the BEHAVIOR Data Bundle (“Data”). It works with OmniGibson (“Software”) which is a software stack licensed under the MIT License, provided in this repository: https://github.com/StanfordVL/OmniGibson. The license agreements for OmniGibson and the Data are independent. This BEHAVIOR Data Bundle contains artwork and images (“Third Party Content”) from third parties with restrictions on redistribution. It requires measures to protect the Third Party Content which we have taken such as encryption and the inclusion of restrictions on any reverse engineering and use. Recipient is granted the right to use the Data under the following terms and conditions of this License Agreement (“Agreement”):\n\n"
        '1. Use of the Data is permitted after responding "Yes" to this agreement. A decryption key will be installed automatically.\n'
        "2. Data may only be used for non-commercial academic research. You may not use a Data for any other purpose.\n"
        "3. The Data has been encrypted. You are strictly prohibited from extracting any Data from OmniGibson or reverse engineering.\n"
        "4. You may only use the Data within OmniGibson.\n"
        "5. You may not redistribute the key or any other Data or elements in whole or part.\n"
        '6. THE DATA AND SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE DATA OR SOFTWARE OR THE USE OR OTHER DEALINGS IN THE DATA OR SOFTWARE.\n\n'
    )


def download_key():
    if not os.path.exists(get_key_path()):
        _ = (() == ()) + (() == ())
        __ = ((_ << _) << _) * _
        ___ = (
            ("c%"[:: (([] != []) - (() == ()))])
            * (((_ << _) << _) + (((_ << _) * _) + ((_ << _) + (_ + (() == ())))))
            % (
                (__ + (((_ << _) << _) + (_ << _))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ * _)))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ * _)))),
                (__ + (((_ << _) << _) + ((_ << _) * _))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ + (() == ()))))),
                (((_ << _) << _) + (((_ << _) * _) + ((_ << _) + _))),
                (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ()))))),
                (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ * _)))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ())))))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + _))),
                (__ + (((_ << _) << _) + (() == ()))),
                (__ + (((_ << _) << _) + ((_ * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ * _) + (() == ())))),
                (((_ << _) << _) + ((_ << _) + ((_ * _) + _))),
                (__ + (((_ << _) << _) + ((_ * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ())))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ())))))),
                (__ + (((_ << _) << _) + ((_ * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ << _) + (_ * _)))),
                (__ + (((_ << _) << _) + ((_ * _) + (() == ())))),
                (__ + (((_ << _) << _) + (() == ()))),
                (__ + (((_ << _) << _) + ((_ << _) * _))),
                (__ + (((_ << _) << _) + ((_ << _) + (() == ())))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ + (() == ()))))),
                (((_ << _) << _) + ((_ << _) + ((_ * _) + _))),
                (__ + (((_ << _) << _) + (_ + (() == ())))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ())))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + (() == ()))))),
                (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ << _) + (() == ())))),
                (__ + (((_ << _) << _) + _)),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ())))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + _)))),
                (__ + (((_ << _) * _) + ((_ << _) + ((_ * _) + (_ + (() == ())))))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + (_ + (() == ())))),
                (__ + (((_ << _) << _) + ((_ * _) + (() == ())))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + _)))),
                (__ + (((_ << _) << _) + ((_ * _) + (() == ())))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ + (() == ()))))),
                (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ())))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + _)))),
                (__ + (((_ << _) << _) + ((_ << _) + (() == ())))),
                (__ + (((_ << _) << _) + ((_ * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ << _) + (() == ())))),
                (__ + (((_ << _) << _) + _)),
                (__ + (((_ << _) << _) + (((_ << _) * _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + (_ + (() == ())))))),
                (__ + (((_ << _) << _) + ((_ << _) + ((_ * _) + _)))),
                (((_ << _) << _) + ((_ << _) + ((_ * _) + _))),
                (__ + (((_ << _) << _) + ((_ << _) + (_ + (() == ()))))),
                (__ + (((_ << _) << _) + ((_ * _) + (() == ())))),
                (__ + (((_ << _) << _) + (((_ << _) * _) + ((_ << _) + (() == ()))))),
            )
        )
        path = ___
        assert urlretrieve(path, get_key_path()), "Key download failed."


def download_behavior_1k_assets(accept_license=False):
    """
    Download BEHAVIOR-1K dataset
    """
    # Print user agreement
    if os.path.exists(get_key_path()):
        print("BEHAVIOR-1K dataset encryption key already installed.")
    else:
        if not accept_license:
            print("\n")
            print_user_agreement()
            while input("Do you agree to the above terms for using BEHAVIOR-1K dataset? [y/n]") != "y":
                print("You need to agree to the terms for using BEHAVIOR-1K dataset.")

        download_key()

    dataset_path = get_dataset_path("behavior-1k-assets")
    partial_marker = os.path.join(dataset_path, PARTIAL_DOWNLOAD_MARKER)
    if os.path.exists(dataset_path) and not os.path.exists(partial_marker):
        print("BEHAVIOR-1K dataset already installed.")
    else:
        download_and_unpack_zipped_dataset("behavior-1k-assets")
        if os.path.exists(partial_marker):
            os.remove(partial_marker)


def _get_scene_json_model_dirs(json_path):
    """Returns the "objects/<category>/<model>/" archive prefixes used by a scene or task instance json"""
    with open(json_path, "r") as f:
        init_info = json.load(f)["objects_info"]["init_info"]
    # Robots have no category and live in omnigibson-robot-assets
    return {
        f"objects/{info['args']['category']}/{info['args']['model']}/"
        for info in init_info.values()
        if "category" in info["args"] and "model" in info["args"]
    }


def download_behavior_1k_task_assets(scenes_or_jsons, accept_license=False, num_workers=8):
    """
    Download only the BEHAVIOR-1K assets needed by the given scenes / task instances, reading individual files out
    of the remote dataset zip. Can be called repeatedly to add more; existing files are skipped.

    Only the object models listed in each json are fetched, so online task sampling or transition rules that spawn
    other objects may still need the full dataset from download_behavior_1k_assets().

    Args:
        scenes_or_jsons (list of str): Scene names (resolved to their _best.json) and / or scene or task instance
            json paths
        accept_license (bool): Whether to pre-accept the BEHAVIOR-1K dataset license
        num_workers (int): Number of parallel download threads
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfFileSystem

    if not os.path.exists(get_key_path()):
        if not accept_license:
            print("\n")
            print_user_agreement()
            while input("Do you agree to the above terms for using BEHAVIOR-1K dataset? [y/n]") != "y":
                print("You need to agree to the terms for using BEHAVIOR-1K dataset.")
        download_key()

    dataset_path = get_dataset_path("behavior-1k-assets")
    if os.path.exists(dataset_path) and not os.path.exists(os.path.join(dataset_path, PARTIAL_DOWNLOAD_MARKER)):
        print("Full BEHAVIOR-1K dataset already installed, nothing to download.")
        return
    os.makedirs(dataset_path, exist_ok=True)
    pathlib.Path(dataset_path, PARTIAL_DOWNLOAD_MARKER).touch()

    fs = HfFileSystem()
    remote_path = f"datasets/behavior-1k/zipped-datasets/behavior-1k-assets-{BEHAVIOR_1K_ASSET_VERSION}.zip"
    # One file handle per thread; the readahead block lets a model's files share range requests
    local = threading.local()

    def get_zip():
        if not hasattr(local, "zip"):
            local.zip = zipfile.ZipFile(fs.open(remote_path, "rb", block_size=16 * 2**20))
        return local.zip

    def extract(infos):
        z = get_zip()
        n_bytes = 0
        for info in sorted(infos, key=lambda i: i.header_offset):
            target = os.path.join(dataset_path, info.filename)
            if info.is_dir() or (os.path.exists(target) and os.path.getsize(target) == info.file_size):
                continue
            z.extract(info, dataset_path)
            n_bytes += info.file_size
        return n_bytes

    print(f"Reading index of {remote_path}...")
    infos = get_zip().infolist()

    model_dirs = set()
    for scene_or_json in scenes_or_jsons:
        json_path = scene_or_json
        if not scene_or_json.endswith(".json"):
            json_path = os.path.join(dataset_path, "scenes", scene_or_json, "json", f"{scene_or_json}_best.json")
        assert os.path.exists(json_path), f"Could not find scene or task instance json {json_path}"
        model_dirs |= _get_scene_json_model_dirs(json_path)

    # Metadata, scenes (~35MB) and systems (~850MB) are always fetched in full; objects only if used
    groups = defaultdict(list)
    for info in infos:
        parts = info.filename.split("/")
        if parts[0] != "objects":
            groups["/".join(parts[:2])].append(info)
        elif len(parts) > 3 and "/".join(parts[:3]) + "/" in model_dirs:
            groups["/".join(parts[:3])].append(info)
    missing = model_dirs - {g + "/" for g in groups}
    assert not missing, f"Models not found in the dataset archive: {sorted(missing)}"

    print(f"Downloading {len(model_dirs)} object models and all systems...")
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        n_bytes = sum(executor.map(extract, groups.values()))
    print(f"Downloaded {n_bytes / 1e9:.2f}GB of BEHAVIOR-1K assets to {dataset_path}.")


def download_2026_challenge_task_instances():
    if not os.path.exists(get_dataset_path("2026-challenge-task-instances")):
        download_and_unpack_zipped_dataset("2026-challenge-task-instances")
    print("2026 BEHAVIOR Challenge Task Instances updated.")


def download_2025_challenge_task_instances():
    if not os.path.exists(get_dataset_path("2025-challenge-task-instances")):
        download_and_unpack_zipped_dataset("2025-challenge-task-instances")
    print("2025 BEHAVIOR Challenge Tasks Instances updated.")


def decrypt_file(encrypted_filename, decrypted_filename):
    with open(get_key_path(), "rb") as filekey:
        key = filekey.read()
    fernet = Fernet(key)

    with open(encrypted_filename, "rb") as enc_f:
        encrypted = enc_f.read()

    decrypted = fernet.decrypt(encrypted)

    with open(decrypted_filename, "wb") as decrypted_file:
        decrypted_file.write(decrypted)


def encrypt_file(original_filename, encrypted_filename=None, encrypted_file=None):
    with open(get_key_path(), "rb") as filekey:
        key = filekey.read()
    fernet = Fernet(key)

    with open(original_filename, "rb") as org_f:
        original = org_f.read()

    encrypted = fernet.encrypt(original)

    if encrypted_file is not None:
        encrypted_file.write(encrypted)
    else:
        with open(encrypted_filename, "wb") as encrypted_file:
            encrypted_file.write(encrypted)


@contextlib.contextmanager
def decrypted(encrypted_filename):
    decrypted_filename_template = pathlib.Path(encrypted_filename.replace(".encrypted", ""))
    decrypted_fd, decrypted_filename = tempfile.mkstemp(
        suffix=decrypted_filename_template.suffix, prefix=decrypted_filename_template.stem, dir=og.tempdir
    )
    os.close(decrypted_fd)
    decrypt_file(encrypted_filename=encrypted_filename, decrypted_filename=decrypted_filename)
    yield decrypted_filename
    os.remove(decrypted_filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download_omnigibson_robot_assets", action="store_true", help="download assets file")
    parser.add_argument("--update_omnigibson_robot_assets", action="store_true", help="update assets file")
    parser.add_argument("--download_behavior_1k_assets", action="store_true", help="download BEHAVIOR-1K Dataset")
    parser.add_argument(
        "--download_2025_challenge_task_instances",
        action="store_true",
        help="download 2025 BEHAVIOR Challenge Tasks dataset",
    )
    parser.add_argument(
        "--download_2026_challenge_task_instances",
        action="store_true",
        help="download 2026 BEHAVIOR Challenge Tasks dataset",
    )
    parser.add_argument(
        "--download_task_assets",
        nargs="+",
        metavar="SCENE_OR_JSON",
        help="download only the BEHAVIOR-1K assets needed by these scene names or scene / task instance json files",
    )
    parser.add_argument("--accept_license", action="store_true", help="pre-accept the BEHAVIOR-1K dataset license")
    args = parser.parse_args()

    if args.download_omnigibson_robot_assets:
        download_omnigibson_robot_assets()
    if args.update_omnigibson_robot_assets:
        download_omnigibson_robot_assets(upgrade=True)
    if args.download_behavior_1k_assets:
        download_behavior_1k_assets(accept_license=args.accept_license)
    if args.download_task_assets:
        download_behavior_1k_task_assets(args.download_task_assets, accept_license=args.accept_license)
    if args.download_2025_challenge_task_instances:
        download_2025_challenge_task_instances()
    if args.download_2026_challenge_task_instances:
        download_2026_challenge_task_instances()

    og.shutdown()
