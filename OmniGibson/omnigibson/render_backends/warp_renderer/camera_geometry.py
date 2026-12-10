"""Capture deterministic depth, normals, and segmentation from the first visible surface."""

from functools import lru_cache
import math

import numpy as np
import warp as wp

from omnigibson import lazy
from omnigibson.render_backends.warp_renderer.ray_tracer import Geometry, Hit, corner_pts, look_at_rotation, trace
from omnigibson.utils.constants import semantic_class_name_to_id

DEPTH = "distance_to_camera"
DEPTH_LINEAR = "distance_to_image_plane"
NORMALS = "normals"
SEMANTIC = "semantic_segmentation"
INSTANCE = "instance_segmentation"
MESH = "instance_id_segmentation"
SEGMENTATION = (SEMANTIC, INSTANCE, MESH)
MODALITIES = {DEPTH, DEPTH_LINEAR, NORMALS, *SEGMENTATION}


@wp.struct
class SegmentationFaces:
    static_ids: wp.array(dtype=wp.int32)
    dynamic_ids: wp.array(dtype=wp.int32)
    water_ids: wp.array(dtype=wp.int32)
    mesh_labels: wp.array(dtype=wp.vec3ui)


@wp.func
def _normal(geo: Geometry, hit: Hit):
    c = 3 * hit.face
    u, v = hit.u, hit.v
    w = 1.0 - u - v
    if hit.geom == 0:
        normal = geo.s_nrm[c] * u + geo.s_nrm[c + 1] * v + geo.s_nrm[c + 2] * w
    elif hit.geom == 1:
        normal = geo.d_nrm[c] * u + geo.d_nrm[c + 1] * v + geo.d_nrm[c + 2] * w
    else:
        normal = geo.w_nrm[geo.w_idx[c]] * u + geo.w_nrm[geo.w_idx[c + 1]] * v + geo.w_nrm[geo.w_idx[c + 2]] * w
    if wp.dot(normal, normal) < 1.0e-12:
        p0 = corner_pts(geo, hit.geom, hit.face, 0)
        normal = wp.cross(corner_pts(geo, hit.geom, hit.face, 1) - p0, corner_pts(geo, hit.geom, hit.face, 2) - p0)
    return wp.normalize(normal)


@wp.kernel(enable_backward=False)
def _capture_geometry(
    geo: Geometry,
    labels: SegmentationFaces,
    origin: wp.vec3,
    rotation: wp.mat33,
    tan_half_fov: wp.float32,
    width: int,
    height: int,
    near: wp.float32,
    far: wp.float32,
    meters_per_unit: wp.float32,
    depth: wp.array2d(dtype=wp.float32),
    depth_linear: wp.array2d(dtype=wp.float32),
    normals: wp.array2d(dtype=wp.vec4),
    semantic: wp.array2d(dtype=wp.uint32),
    instance: wp.array2d(dtype=wp.uint32),
    mesh: wp.array2d(dtype=wp.uint32),
):
    y, x = wp.tid()
    # Both clipping planes are perpendicular to the optical axis.
    sx = (2.0 * (float(x) + 0.5) - float(width)) * tan_half_fov / float(height)
    sy = (1.0 - 2.0 * (float(y) + 0.5) / float(height)) * tan_half_fov
    camera_dir = wp.normalize(wp.vec3(sx, sy, -1.0))
    direction = rotation * camera_dir
    cos_theta = -camera_dir[2]
    start = near / cos_theta
    hit = trace(geo, origin + start * direction, direction, (far - near) / cos_theta)
    distance = wp.float32(wp.inf)
    if hit.geom >= 0:
        distance = (start + hit.t) * meters_per_unit
    if depth.shape[0] > 0:
        depth[y, x] = distance
    if depth_linear.shape[0] > 0:
        depth_linear[y, x] = distance * cos_theta
    if normals.shape[0] > 0:
        n = wp.vec3(0.0)
        if hit.geom >= 0:
            n = _normal(geo, hit)
        normals[y, x] = wp.vec4(n[0], n[1], n[2], 1.0)
    if semantic.shape[0] > 0 or instance.shape[0] > 0 or mesh.shape[0] > 0:
        ids = wp.vec3ui(wp.uint32(0))
        if hit.geom >= 0:
            mesh_index = int(0)
            if hit.geom == 0 and labels.static_ids.shape[0] > 0:
                mesh_index = labels.static_ids[hit.face]
            elif hit.geom == 1 and labels.dynamic_ids.shape[0] > 0:
                mesh_index = labels.dynamic_ids[hit.face]
            elif hit.geom == 2 and labels.water_ids.shape[0] > 0:
                mesh_index = labels.water_ids[hit.face]
            ids = wp.vec3ui(wp.uint32(1))
            if labels.mesh_labels.shape[0] > 0:
                ids = labels.mesh_labels[mesh_index]
        if semantic.shape[0] > 0:
            semantic[y, x] = ids[0]
        if instance.shape[0] > 0:
            instance[y, x] = ids[1]
        if mesh.shape[0] > 0:
            mesh[y, x] = ids[2]


class CameraLabels:
    """Keep compact raw IDs and the label dictionaries consumed by VisionSensor."""

    def __init__(self, sim, renderer, water_paths):
        stage = sim.stage
        known_classes = semantic_class_name_to_id()
        objects = {obj.prim_path: obj.category for scene in sim.scenes for obj in scene.objects}
        if sim.floor_plane is not None:
            objects[sim.floor_plane.prim_path] = "floors"

        @lru_cache(maxsize=None)
        def resolve(path):
            if not path:
                return "unlabelled", "UNLABELLED"
            parent_category, parent_owner = resolve(path.rpartition("/")[0])
            prim = stage.GetPrimAtPath(path)
            schema = lazy.pxr.UsdSemantics.LabelsAPI(prim, "class") if prim else None
            labels = schema.GetLabelsAttr().Get() if schema else ()
            category = next((x.lower() for x in labels or () if x.lower() in known_classes), None)
            if path in objects:
                return category or objects[path], path
            if category is not None:
                return category, path if parent_owner == "UNLABELLED" else parent_owner
            return parent_category, parent_owner

        self._device = renderer.device
        mappings = [
            {"background": 0, "unlabelled": 1},
            {"BACKGROUND": 0, "UNLABELLED": 1},
            {"BACKGROUND": 0, "UNLABELLED": 1},
        ]

        mesh_labels = [[1, 1, 1]]

        def add_mesh(category, owner, path):
            values = (category if category in known_classes else "unlabelled", owner, path or "UNLABELLED")
            mesh_labels.append(
                [mapping.setdefault(value, len(mapping)) for mapping, value in zip(mappings, values, strict=True)]
            )
            return len(mesh_labels) - 1

        scene = renderer.scene
        tables = [np.zeros(len(scene.s_pos), np.int32), np.zeros(len(scene.d_pos), np.int32)]
        offsets = [0, 0]
        for path, body, count in scene.mesh_paths:
            group = int(body >= 0)
            start = offsets[group]
            offsets[group] += count
            tables[group][start : offsets[group]] = add_mesh(*resolve(path), path)

        self._water_ids = {path: add_mesh("water", path or "UNLABELLED", path) for path in water_paths}
        self._water_spans = None
        self.faces = SegmentationFaces()
        self.faces.static_ids, self.faces.dynamic_ids = (
            wp.array(table, dtype=wp.int32, device=self._device) for table in tables
        )
        self.faces.mesh_labels = wp.array(
            np.asarray(mesh_labels, dtype=np.uint32), dtype=wp.vec3ui, device=self._device
        )
        self.info = {
            SEMANTIC: {str(key): {"class": value} for value, key in mappings[0].items()},
            INSTANCE: {str(key): value for value, key in mappings[1].items()},
            MESH: {str(key): value for value, key in mappings[2].items()},
        }

    def update_water(self, spans):
        if spans != self._water_spans:
            table = np.empty(sum(count for _, count in spans), dtype=np.int32)
            start = 0
            for path, count in spans:
                table[start : start + count] = self._water_ids[path]
                start += count
            self.faces.water_ids = wp.array(table, dtype=wp.int32, device=self._device)
            self._water_spans = spans


def capture_geometry(renderer, camera, resolution, modalities, clipping, meters_per_unit, faces=None):
    """Allocate only requested outputs. Each observation owns its own buffers."""
    width, height = resolution
    device = renderer.device if renderer is not None else "cpu"
    background = (
        (DEPTH, wp.float32, math.inf),
        (DEPTH_LINEAR, wp.float32, math.inf),
        (NORMALS, wp.vec4, wp.vec4(0.0, 0.0, 0.0, 1.0)),
        *((name, wp.uint32, 0) for name in SEGMENTATION),
    )
    outputs = {}
    for name, dtype, value in background:
        shape = (height, width) if name in modalities else (0, 0)
        if renderer is None:
            outputs[name] = wp.full(shape, value, dtype=dtype, device=device)
        else:
            outputs[name] = wp.empty(shape, dtype=dtype, device=device)
    if renderer is not None:
        rotation = look_at_rotation(camera["pos"], camera["look_at"], camera.get("up", (0, 0, 1)))
        wp.launch(
            _capture_geometry,
            dim=(height, width),
            inputs=[
                renderer.geo,
                faces if faces is not None else SegmentationFaces(),
                wp.vec3(*camera["pos"]),
                wp.mat33(*rotation.ravel()),
                math.tan(math.radians(camera["fov"]) / 2),
                width,
                height,
                *clipping,
                meters_per_unit,
            ],
            outputs=[outputs[name] for name in (DEPTH, DEPTH_LINEAR, NORMALS, *SEGMENTATION)],
            device=device,
        )
    return outputs
