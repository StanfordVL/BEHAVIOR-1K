"""Convert raw camera observations to RGB images for the desktop viewport."""

import hashlib
from functools import lru_cache

import numpy as np

from omnigibson.render_backends.warp_renderer.camera_geometry import (
    DEPTH,
    DEPTH_LINEAR,
    INSTANCE,
    MESH,
    NORMALS,
    SEMANTIC,
)
from omnigibson.render_backends.warp_renderer.ray_tracer import look_at_rotation

MODALITY_NAMES = {
    "rgb": "RGB",
    DEPTH: "Depth",
    DEPTH_LINEAR: "Linear depth",
    NORMALS: "Normals",
    SEMANTIC: "Semantic",
    INSTANCE: "Instance",
    MESH: "Mesh ID",
}


@lru_cache(maxsize=8)
def _segmentation_palette(labels):
    colors = np.zeros((max(int(key) for key, _ in labels) + 1, 3), dtype=np.uint8)
    for key, label in labels:
        if label.upper() == "UNLABELLED":
            colors[int(key)] = (104, 110, 119)
        elif label.upper() != "BACKGROUND":
            colors[int(key)] = [64 + byte % 192 for byte in hashlib.blake2s(label.encode(), digest_size=3).digest()]
    return colors


def modality_preview(modality, data, camera):
    if modality in (DEPTH, DEPTH_LINEAR):
        # Scale the visible depth range logarithmically so nearby detail remains readable.
        valid = np.isfinite(data) & (data >= 0)
        gray = np.zeros(data.shape, dtype=np.uint8)
        if valid.any():
            depth = np.log(np.maximum(data[valid], 1e-5))
            near, far = depth.min(), depth.max()
            gray[valid] = np.rint(255 * np.clip((far - depth) / (far - near), 0, 1)) if far > near else 255
        return np.repeat(gray[..., None], 3, axis=-1)
    if modality == NORMALS:
        rotation = look_at_rotation(camera["pos"], camera["look_at"], camera["up"]).astype(np.float32)
        normals = data[..., :3]
        rgb = np.rint(np.clip((normals @ rotation + 1) * 127.5, 0, 255)).astype(np.uint8)
        rgb[~np.any(normals, axis=-1)] = 0
        return rgb
    labels = data["info"]["idToLabels"]
    names = tuple((key, label["class"] if isinstance(label, dict) else label) for key, label in labels.items())
    return _segmentation_palette(names)[data["data"]]
