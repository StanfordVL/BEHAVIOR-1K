"""Pick visible objects and outline the meshes under a selected USD prim."""

import math

import numpy as np
import warp as wp

from omnigibson.render_backends.warp_renderer.ray_tracer import Geometry, look_at_rotation, trace


@wp.func
def _mesh_at_pixel(
    geo: Geometry,
    static_ids: wp.array(dtype=wp.int32),
    dynamic_ids: wp.array(dtype=wp.int32),
    origin: wp.vec3,
    rotation: wp.mat33,
    tan_half_fov: float,
    width: int,
    height: int,
    x: int,
    y: int,
) -> int:
    aspect = float(width) / float(height)
    sx = (2.0 * (float(x) + 0.5) / float(width) - 1.0) * tan_half_fov * aspect
    sy = (1.0 - 2.0 * (float(y) + 0.5) / float(height)) * tan_half_fov
    direction = wp.normalize(rotation * wp.vec3(sx, sy, -1.0))
    hit = trace(geo, origin, direction, 1.0e4)
    if hit.geom == 0:
        return static_ids[hit.face]
    if hit.geom == 1:
        return dynamic_ids[hit.face]
    return 0


@wp.kernel(enable_backward=False)
def _pick_object(
    geo: Geometry,
    static_ids: wp.array(dtype=wp.int32),
    dynamic_ids: wp.array(dtype=wp.int32),
    origin: wp.vec3,
    rotation: wp.mat33,
    tan_half_fov: float,
    width: int,
    height: int,
    x: int,
    y: int,
    result: wp.array(dtype=wp.int32),
):
    result[0] = _mesh_at_pixel(geo, static_ids, dynamic_ids, origin, rotation, tan_half_fov, width, height, x, y)


@wp.kernel(enable_backward=False)
def _selection_mask(
    geo: Geometry,
    static_ids: wp.array(dtype=wp.int32),
    dynamic_ids: wp.array(dtype=wp.int32),
    origin: wp.vec3,
    rotation: wp.mat33,
    tan_half_fov: float,
    width: int,
    height: int,
    selected: wp.array(dtype=wp.bool),
    mask: wp.array2d(dtype=wp.bool),
):
    y, x = wp.tid()
    mesh_id = _mesh_at_pixel(geo, static_ids, dynamic_ids, origin, rotation, tan_half_fov, width, height, x, y)
    mask[y, x] = selected[mesh_id]


class ViewerSelection:
    def __init__(self, renderer, object_paths):
        self.renderer = renderer
        self.owners = [None]
        self.mesh_paths = []
        self._selected_path = self._selected_meshes = None
        scene = renderer.scene
        face_ids = [np.zeros(len(scene.s_pos), dtype=np.int32), np.zeros(len(scene.d_pos), dtype=np.int32)]
        offsets = [0, 0]
        for path, body, count in scene.mesh_paths:
            # Select the owning scene object when the hit mesh is one of its links.
            owner = path
            while owner and owner not in object_paths:
                owner = owner.rpartition("/")[0]
            self.owners.append(owner or path)
            self.mesh_paths.append(path)
            group = int(body >= 0)
            start = offsets[group]
            offsets[group] += count
            face_ids[group][start : offsets[group]] = len(self.mesh_paths)
        self.face_ids = tuple(wp.array(ids, dtype=wp.int32, device=renderer.device) for ids in face_ids)

    def _camera_inputs(self, camera, width, height):
        rotation = look_at_rotation(camera["pos"], camera["look_at"], camera["up"])
        return [
            self.renderer.geo,
            *self.face_ids,
            wp.vec3(*camera["pos"]),
            wp.mat33(*rotation.ravel()),
            math.tan(math.radians(camera["fov"]) / 2),
            width,
            height,
        ]

    def pick(self, camera, width, height, x, y):
        result = self.renderer._buffer("viewer_pick", (1,), wp.int32)
        inputs = self._camera_inputs(camera, width, height)
        wp.launch(_pick_object, dim=1, inputs=[*inputs, x, y], outputs=[result], device=self.renderer.device)
        return self.owners[result.numpy()[0]]

    def outline(self, camera, frame, path):
        if path != self._selected_path:
            prefix = path + "/"
            selected = [False] + [mesh == path or mesh.startswith(prefix) for mesh in self.mesh_paths]
            self._selected_path = path
            self._selected_meshes = (
                wp.array(selected, dtype=wp.bool, device=self.renderer.device) if any(selected) else None
            )
        if self._selected_meshes is None:
            return
        height, width = frame.shape[:2]
        mask = self.renderer._buffer("viewer_selection", (height, width), wp.bool)
        inputs = self._camera_inputs(camera, width, height)
        wp.launch(
            _selection_mask,
            dim=mask.shape,
            inputs=[*inputs, self._selected_meshes],
            outputs=[mask],
            device=self.renderer.device,
        )
        selected = mask.numpy()
        interior = np.zeros_like(selected)
        interior[2:-2, 2:-2] = (
            selected[:-4, 2:-2]
            & selected[4:, 2:-2]
            & selected[2:-2, :-4]
            & selected[2:-2, 4:]
            & selected[1:-3, 2:-2]
            & selected[3:-1, 2:-2]
            & selected[2:-2, 1:-3]
            & selected[2:-2, 3:-1]
        )
        frame[selected & ~interior] = (255, 218, 56)
