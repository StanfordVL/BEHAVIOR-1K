"""Read OmniSurface color presets without constructing a material or loading a renderer."""

import functools
import importlib.util
import os
import re

import torch as th

from omnigibson.utils.ui_utils import create_module_logger

log = create_module_logger(module_name=__name__)

# Where OmniSurfacePresets.mdl ships, relative to each package that bundles it
_PRESETS_MDL_LOCATIONS = (
    ("omni", "mdl/core/Base"),
    ("isaacsim", "kit/mdl/core/Base"),
    ("ovrtx", "bin/library/mdl/Base"),
)


def preset_color_inputs(preset_name):
    """
    Reads a preset's COLOR_INPUT_NAMES values from OmniSurfacePresets.mdl, so the color can be computed without
    Kit, e.g. on the Newton backend

    Args:
        preset_name (str): Preset name, minus the "OmniSurface_" prefix

    Returns:
        None or dict: Input name to value, or None if the preset or the MDL file can't be found
    """
    mdl_text = _presets_mdl_text()
    pattern = rf"export material OmniSurface_{preset_name}\(\*\) = .*?\((.*?)\n\);"
    body = mdl_text and re.search(pattern, mdl_text, re.S)
    if not body:
        return None
    args = dict(re.findall(r"^\s*(\w+):\s*(.+?),?$", body[1], re.M))

    def parse(value):
        if value in ("true", "false"):
            return value == "true"
        match = re.fullmatch(r"(float|color)\((.*)\)", value)
        if match is None:
            raise ValueError(f"Unsupported value {value!r} in material preset {preset_name!r}")
        kind, numbers = match.groups()
        numbers = [float(x) for x in numbers.split(",")]
        return numbers[0] if kind == "float" else tuple(numbers * 3 if len(numbers) == 1 else numbers)

    return {name: parse(args[name]) for name in COLOR_INPUT_NAMES}


@functools.cache
def _presets_mdl_text():
    for package, subdir in _PRESETS_MDL_LOCATIONS:
        spec = importlib.util.find_spec(package)
        for root in (spec.submodule_search_locations or []) if spec is not None else []:
            path = os.path.join(root, subdir, "OmniSurfacePresets.mdl")
            if os.path.exists(path):
                with open(path) as f:
                    return f.read()
    log.warning("OmniSurfacePresets.mdl not found; fluid colors fall back to the default")
    return None


COLOR_INPUT_NAMES = (
    "diffuse_reflection_weight",
    "diffuse_reflection_color",
    "enable_specular_transmission",
    "specular_transmission_weight",
    "specular_transmission_color",
    "specular_transmission_scattering_color",
)


def average_color_and_transmission(
    diffuse_reflection_weight,
    diffuse_reflection_color,
    enable_specular_transmission,
    specular_transmission_weight,
    specular_transmission_color,
    specular_transmission_scattering_color,
):
    """
    Returns:
        2-tuple:
            - 3-array: weighted sum of the base (diffuse) color and the transmission colors
            - float: fraction of that weight that is transmission, i.e. how see-through the material is
    """
    base_color_weight = diffuse_reflection_weight
    transmission_weight = enable_specular_transmission * specular_transmission_weight
    total_weight = base_color_weight + transmission_weight

    # If the fluid doesn't have any color, we add a "blue" tint by default
    if total_weight == 0.0:
        return th.tensor([0.0, 0.0, 1.0]), 0.0

    base_color_weight /= total_weight
    transmission_weight /= total_weight
    # Weighted sum of base color and transmission color
    color = base_color_weight * th.as_tensor(diffuse_reflection_color) + transmission_weight * (
        0.5 * th.as_tensor(specular_transmission_color) + 0.5 * th.as_tensor(specular_transmission_scattering_color)
    )
    return color, float(transmission_weight)
