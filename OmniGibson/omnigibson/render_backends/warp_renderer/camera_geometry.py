"""Capture deterministic depth, normals, and segmentation from the first visible surface."""

from functools import lru_cache
import math

import numpy as np
import torch as th
import warp as wp

from omnigibson import lazy
from omnigibson.render_backends.warp_renderer.ray_tracer import Geometry, Hit, camera_rotation, corner_pts, trace_camera
from omnigibson.utils.constants import semantic_class_id_to_name, semantic_class_name_to_id

DEPTH = "distance_to_camera"
DEPTH_LINEAR = "distance_to_image_plane"
NORMALS = "normals"
SEMANTIC = "semantic_segmentation"
INSTANCE = "instance_segmentation"
MESH = "instance_id_segmentation"
SEGMENTATION = (SEMANTIC, INSTANCE, MESH)
MODALITIES = {DEPTH, DEPTH_LINEAR, NORMALS, *SEGMENTATION}
_OUTPUTS = (
    (DEPTH, wp.float32, math.inf),
    (DEPTH_LINEAR, wp.float32, math.inf),
    (NORMALS, wp.vec4, wp.vec4(0.0, 0.0, 0.0, 1.0)),
    *((name, wp.uint32, 0) for name in SEGMENTATION),
)


@wp.struct
class SegmentationFaces:
    static_ids: wp.array(dtype=wp.int32)
    dynamic_ids: wp.array(dtype=wp.int32)
    water_ids: wp.array(dtype=wp.int32)
    mesh_labels: wp.array(dtype=wp.vec3ui)


@wp.struct
class GeometryCamera:
    scene_index: wp.int32
    origin: wp.vec3
    rotation: wp.mat33
    tan_half_fov: wp.float32
    near: wp.float32
    far: wp.float32


_GEOMETRY_CAMERA_DTYPE = np.dtype(GeometryCamera.numpy_dtype())
_BATCH_TILE_WIDTH = wp.constant(4)
_BATCH_TILE_HEIGHT = wp.constant(8)
_BATCH_TILE_PIXELS = wp.constant(_BATCH_TILE_WIDTH * _BATCH_TILE_HEIGHT)
_TILE_WIDTH = wp.constant(8)
_TILE_HEIGHT = wp.constant(4)
MIXED_CAMERA_TILE_PIXELS = wp.constant(_TILE_WIDTH * _TILE_HEIGHT)


@wp.func
def mixed_camera_pixel(tile: wp.vec3i, lane: int) -> wp.vec2i:
    return wp.vec2i(tile[1] * _TILE_WIDTH + lane % _TILE_WIDTH, tile[2] * _TILE_HEIGHT + lane // _TILE_WIDTH)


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
    camera: GeometryCamera,
    cameras: wp.array(dtype=GeometryCamera),
    layout: wp.array(dtype=wp.vec3i),
    tiles: wp.array(dtype=wp.vec3i),
    width: int,
    height: int,
    meters_per_unit: wp.float32,
    depth: wp.array(dtype=wp.float32),
    depth_linear: wp.array(dtype=wp.float32),
    normals: wp.array(dtype=wp.vec4),
    semantic: wp.array(dtype=wp.uint32),
    instance: wp.array(dtype=wp.uint32),
    mesh: wp.array(dtype=wp.uint32),
):
    view, y, x = wp.tid()
    if tiles.shape[0] > 0:
        tile = tiles[view]
        view = tile[0]
        size = layout[view]
        width, height = size[0], size[1]
        pixel_xy = mixed_camera_pixel(tile, x)
        x, y = pixel_xy[0], pixel_xy[1]
        if x >= width or y >= height:
            return
        pixel = size[2] + y * width + x
    else:
        # Keep neighboring rays in the same CUDA warp to improve BVH traversal locality.
        lane = x % _BATCH_TILE_PIXELS
        x = (x // _BATCH_TILE_PIXELS) * _BATCH_TILE_WIDTH + lane % _BATCH_TILE_WIDTH
        y = y * _BATCH_TILE_HEIGHT + lane // _BATCH_TILE_WIDTH
        if x >= width or y >= height:
            return
        pixel = (view * height + y) * width + x
    if cameras.shape[0] > 0:
        camera = cameras[view]
    # Both clipping planes are perpendicular to the optical axis.
    sx = (2.0 * (float(x) + 0.5) - float(width)) * camera.tan_half_fov / float(height)
    sy = (1.0 - 2.0 * (float(y) + 0.5) / float(height)) * camera.tan_half_fov
    camera_dir = wp.normalize(wp.vec3(sx, sy, -1.0))
    direction = camera.rotation * camera_dir
    cos_theta = -camera_dir[2]
    start = camera.near / cos_theta
    hit = trace_camera(
        geo, camera.scene_index, camera.origin + start * direction, direction, (camera.far - camera.near) / cos_theta
    )
    distance = wp.float32(wp.inf)
    if hit.geom >= 0:
        distance = (start + hit.t) * meters_per_unit
    if depth.shape[0] > 0:
        depth[pixel] = distance
    if depth_linear.shape[0] > 0:
        depth_linear[pixel] = distance * cos_theta
    if normals.shape[0] > 0:
        n = wp.vec3(0.0)
        if hit.geom >= 0:
            n = _normal(geo, hit)
        normals[pixel] = wp.vec4(n[0], n[1], n[2], 1.0)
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
            semantic[pixel] = ids[0]
        if instance.shape[0] > 0:
            instance[pixel] = ids[1]
        if mesh.shape[0] > 0:
            mesh[pixel] = ids[2]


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
        # The lookup tables are valid for the lifetime of these raw scene labels.
        self.sensor_label_tables = {}
        self._instance_ids = mappings[1]
        if sim.floor_plane is not None:
            self._instance_ids.pop(sim.floor_plane.prim_path, None)
        self._instance_labels = None

    def _labels_for_scene(self, sensor):
        # Normalize shared paths once. Only objects in this camera's scene get their local names.
        if self._instance_labels is None:
            self._instance_labels = dict(sensor._iter_instance_labels(self.info[INSTANCE].copy(), scenes=()))
        labels = self._instance_labels.copy()
        for obj in sensor.scene.objects:
            raw_id = self._instance_ids.get(obj.prim_path)
            if raw_id is not None:
                labels[raw_id] = obj.name
        return labels

    def remap(self, sensor, modality, observation):
        """Convert compact renderer IDs to observation IDs and report labels visible in this view."""
        image = observation.geometry[modality]
        tables = self.sensor_label_tables
        instance = modality == INSTANCE
        mesh_id = modality == MESH
        if instance:
            registry = sensor.INSTANCE_REGISTRY
        elif mesh_id:
            registry = sensor.INSTANCE_ID_REGISTRY
        else:
            registry = semantic_class_id_to_name()
        key = (modality, sensor.scene if instance else None, image.device)
        cached = tables.get(key)
        if cached is None or cached[0] is not registry:
            ids_by_label = {label: label_id for label_id, label in reversed(registry.items())}
            if instance or mesh_id:
                if instance and sensor.scene is not None:
                    labels = self._labels_for_scene(sensor)
                else:
                    labels = dict(sensor._iter_instance_labels(self.info[modality].copy(), id=mesh_id))
                # Keep IDs allocated in the same order as the ordinary sensor path, including hidden labels.
                for label in labels.values():
                    if label not in ids_by_label:
                        label_id = len(registry)
                        registry[label_id] = label
                        ids_by_label[label] = label_id
            else:
                labels = sensor._preprocess_semantic_labels(self.info[modality])
            ids = tuple(ids_by_label[labels[i]] for i in range(len(labels)))
            lookup = th.tensor(ids, dtype=th.int32, device=image.device)
            tables[key] = (registry, ids, lookup)
        else:
            _, ids, lookup = cached
        image_keys = observation.visibility.get(modality, observation.visibility_index)
        visible = sorted({ids[raw_id] for raw_id in image_keys})
        remapped = None
        batch = observation.segmentation_batch
        if batch is not None:
            if modality not in batch.remapped:
                raw = batch.images[modality]
                if instance:
                    rows = [tables.get((modality, scene, image.device)) for scene in batch.scenes]
                    if all(row is not None and row[0] is registry for row in rows):
                        lookups = th.stack([row[2] for row in rows])
                        batch.remapped[modality] = lookups.gather(1, raw.flatten(1).long()).view_as(raw)
                    else:
                        # Preserve first use registration order when a camera has no lookup yet.
                        batch.remapped[modality] = None
                else:
                    batch.remapped[modality] = lookup[raw]
            if batch.remapped[modality] is not None:
                remapped = batch.remapped[modality][observation.batch_index]
        if remapped is None:
            remapped = lookup[image]
        return remapped, {label_id: registry[label_id] for label_id in visible}

    def update_water(self, spans):
        if spans != self._water_spans:
            table = np.empty(sum(count for _, count in spans), dtype=np.int32)
            start = 0
            for path, count in spans:
                table[start : start + count] = self._water_ids[path]
                start += count
            self.faces.water_ids = wp.array(table, dtype=wp.int32, device=self._device)
            self._water_spans = spans


@wp.func
def _mark_visible_ids(
    image: wp.array3d(dtype=wp.uint32),
    offset: int,
    words: wp.array2d(dtype=wp.uint32),
    view: int,
    row: int,
    y: int,
    group: int,
):
    start = group * 4
    previous = wp.uint32(0xFFFFFFFF)
    if start > 0:
        previous = image[view, y, start - 1]
    # One atomic write per run of identical IDs along a row.
    for i in range(4):
        x = start + i
        if x < image.shape[2]:
            label = image[view, y, x]
            if label != previous:
                wp.atomic_or(words, row, offset + int(label >> wp.uint32(5)), wp.uint32(1) << (label & wp.uint32(31)))
                previous = label


@wp.kernel(enable_backward=False)
def _capture_visibility(
    semantic: wp.array3d(dtype=wp.uint32),
    instance: wp.array3d(dtype=wp.uint32),
    mesh: wp.array3d(dtype=wp.uint32),
    columns: wp.vec3i,
    start: int,
    words: wp.array2d(dtype=wp.uint32),
):
    view, y, group = wp.tid()
    row = start + view
    if semantic.shape[0] > 0:
        _mark_visible_ids(semantic, columns[0], words, view, row, y, group)
    if instance.shape[0] > 0:
        _mark_visible_ids(instance, columns[1], words, view, row, y, group)
    if mesh.shape[0] > 0:
        _mark_visible_ids(mesh, columns[2], words, view, row, y, group)


class CameraVisibility:
    """Collect segmentation visibility across several geometry batches and copy it to the host once."""

    def __init__(self, labels, modalities, n_views, device):
        self.ranges = {}
        size = 0
        columns = []
        for name in SEGMENTATION:
            columns.append(size)
            if name in modalities:
                # CameraLabels assigns consecutive IDs from zero, including background.
                count = (len(labels.info[name]) + 31) // 32
                self.ranges[name] = slice(size, size + count)
                size += count
        self.columns = wp.vec3i(*columns)
        self.words = wp.zeros((n_views, size), dtype=wp.uint32, device=device)
        self.host = None
        self.decoded = None

    def record(self, buffers, start):
        views, height, width = buffers[next(iter(self.ranges))].shape
        wp.launch(
            _capture_visibility,
            dim=(views, height, (width + 3) // 4),
            inputs=[*(buffers[name] for name in SEGMENTATION), self.columns, start],
            outputs=[self.words],
            device=self.words.device,
        )

    def copy_to_host(self):
        self.host = wp.empty(self.words.shape, dtype=wp.uint32, device="cpu", pinned=True)
        wp.copy(self.host, self.words)

    def get(self, modality, view):
        if self.decoded is None:
            self.decoded = decode_visible_ids((self.host, self.ranges))
        return self.decoded[modality][view]


def decode_visible_ids(visibility):
    """Decode visible IDs for the whole batch after the capture stream has synchronized."""
    host, ranges = visibility
    words = host.numpy()
    visible = {}
    for name, span in ranges.items():
        plane = words[:, span]
        views, columns = np.nonzero(plane)
        # Expand only words containing visible IDs. Large scenes can have sparse visibility.
        nonzero_words = plane[views, columns].view(np.uint8).reshape(-1, 4)
        word_indices, bits = np.nonzero(np.unpackbits(nonzero_words, axis=1, bitorder="little"))
        offsets = np.searchsorted(views[word_indices], np.arange(len(words) + 1))
        labels = (32 * columns[word_indices] + bits).tolist()
        visible[name] = [labels[start:stop] for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]
    return visible


def capture_geometry(renderer, camera, resolution, modalities, clipping, meters_per_unit, faces=None):
    """Return the geometry outputs for an individual camera."""
    outputs = capture_geometry_batch(renderer, [camera], resolution, modalities, [clipping], meters_per_unit, faces)
    return {name: buffer[0] if buffer.shape[0] else buffer.reshape((0, 0)) for name, buffer in outputs.items()}


def capture_geometry_batch(renderer, cameras, resolution, modalities, clipping, meters_per_unit, faces=None):
    """Trace first hits for cameras with the same resolution and requested modalities."""
    width, height = resolution
    batch_shape = (len(cameras), height, width)
    if renderer is None:
        return {
            name: wp.full(batch_shape if name in modalities else (0, 0, 0), value, dtype=dtype, device="cpu")
            for name, dtype, value in _OUTPUTS
        }
    device = renderer.device
    view = GeometryCamera()
    camera_buffer = None
    if len(cameras) == 1:
        camera = cameras[0]
        view.scene_index = renderer.scene_index(camera.get("prim_path", ""))
        view.origin = wp.vec3(*camera["pos"])
        view.rotation = wp.mat33(*camera_rotation(camera).ravel())
        view.tan_half_fov = math.tan(math.radians(camera["fov"]) / 2)
        view.near, view.far = clipping[0]
    else:
        camera_buffer = _camera_buffer(renderer, cameras, clipping, device)
    outputs = _geometry_outputs(math.prod(batch_shape), modalities, device)
    tile_columns = (width + _BATCH_TILE_WIDTH - 1) // _BATCH_TILE_WIDTH
    tile_rows = (height + _BATCH_TILE_HEIGHT - 1) // _BATCH_TILE_HEIGHT
    wp.launch(
        _capture_geometry,
        dim=(len(cameras), tile_rows, tile_columns * _BATCH_TILE_PIXELS),
        inputs=[
            renderer.geo,
            faces if faces is not None else SegmentationFaces(),
            view,
            camera_buffer,
            None,
            None,
            width,
            height,
            meters_per_unit,
        ],
        outputs=list(outputs.values()),
        device=device,
    )
    return {name: buffer.reshape(batch_shape if name in modalities else (0, 0, 0)) for name, buffer in outputs.items()}


def _camera_buffer(renderer, cameras, clipping, device):
    # Fill the struct array by field so the entire batch needs only one upload.
    views = np.empty(len(cameras), dtype=_GEOMETRY_CAMERA_DTYPE)
    views["scene_index"] = [renderer.scene_index(camera.get("prim_path", "")) for camera in cameras]
    views["origin"] = [camera["pos"] for camera in cameras]
    views["rotation"] = [camera_rotation(camera) for camera in cameras]
    views["tan_half_fov"] = [math.tan(math.radians(camera["fov"]) / 2) for camera in cameras]
    views["near"], views["far"] = np.asarray(clipping).T
    return wp.array(views, dtype=GeometryCamera, device=device)


def _geometry_outputs(pixel_count, modalities, device):
    return {
        name: wp.empty(pixel_count if name in modalities else 0, dtype=dtype, device=device)
        for name, dtype, _ in _OUTPUTS
    }


@wp.kernel(enable_backward=False)
def _build_mixed_camera_tiles(ranges: wp.array(dtype=wp.vec2i), tiles: wp.array(dtype=wp.vec3i)):
    index = wp.tid()
    first = int(0)
    last = ranges.shape[0] - 1
    while first < last:
        center = (first + last) // 2
        if ranges[center][0] <= index:
            first = center + 1
        else:
            last = center
    tile = index
    if first > 0:
        tile -= ranges[first - 1][0]
    columns = ranges[first][1]
    tiles[index] = wp.vec3i(first, tile % columns, tile // columns)


def build_mixed_camera_layout(resolutions, device):
    """Map native-sized pixel tiles to camera indices and output ranges."""
    sizes = np.asarray(resolutions, dtype=np.int32)
    pixels = sizes[:, 0] * sizes[:, 1]
    pixel_ends = np.cumsum(pixels, dtype=np.int32)
    layout = wp.array(np.column_stack((sizes, pixel_ends - pixels)), dtype=wp.vec3i, device=device)
    columns = (sizes[:, 0] + _TILE_WIDTH - 1) // _TILE_WIDTH
    rows = (sizes[:, 1] + _TILE_HEIGHT - 1) // _TILE_HEIGHT
    tile_counts = columns * rows
    tile_ends = np.cumsum(tile_counts, dtype=np.int32)
    tile_count = int(tile_ends[-1])
    if wp.get_device(device).is_cuda:
        # A layout miss uploads only the camera ranges, even for a large set of tiles.
        ranges = wp.array(np.column_stack((tile_ends, columns)), dtype=wp.vec2i, device=device)
        tiles = wp.empty(tile_count, dtype=wp.vec3i, device=device)
        wp.launch(_build_mixed_camera_tiles, tile_count, inputs=[ranges], outputs=[tiles], device=device)
    else:
        camera = np.repeat(np.arange(len(resolutions), dtype=np.int32), tile_counts)
        index = np.arange(tile_count, dtype=np.int32) - (tile_ends - tile_counts)[camera]
        y, x = np.divmod(index, columns[camera])
        tiles = wp.array(np.column_stack((camera, x, y)), dtype=wp.vec3i, device=device)
    return layout, tiles, int(pixel_ends[-1])


_mixed_geometry_layout = lru_cache(maxsize=8)(build_mixed_camera_layout)


def capture_geometry_mixed(renderer, cameras, resolutions, modalities, clipping, meters_per_unit, faces=None):
    """Capture one contiguous pixel range per camera in a batch of different resolutions."""
    device = renderer.device
    layout, tiles, pixel_count = _mixed_geometry_layout(resolutions, str(device))
    outputs = _geometry_outputs(pixel_count, modalities, device)
    wp.launch(
        _capture_geometry,
        dim=(len(tiles), 1, MIXED_CAMERA_TILE_PIXELS),
        inputs=[
            renderer.geo,
            faces if faces is not None else SegmentationFaces(),
            GeometryCamera(),
            _camera_buffer(renderer, cameras, clipping, device),
            layout,
            tiles,
            0,
            0,
            meters_per_unit,
        ],
        outputs=list(outputs.values()),
        device=device,
    )
    return outputs
