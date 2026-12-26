"""USD visual mesh import for the Newton physics backend.

Bake visual-only shapes into the simulation stage in ``physics_backends.newton_backend.NewtonBackend``.
"""

import functools
import inspect
import io
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import blake2b

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade


@dataclass(frozen=True)
class VisualImportResult:
    """Summary of render-only visual shapes added to a Newton builder."""

    shape_indices: tuple
    body_indices: tuple
    mesh_sources: tuple


def is_visual_mesh(prim):
    """The caller has already checked that the USD node is a mesh."""
    return not _is_enabled_collider(prim) and _is_effectively_visible(prim) and _has_render_purpose(prim)


def _visual_meshes(stage, root_path, paths=None):
    if paths is not None:
        for path in paths:
            yield stage.GetPrimAtPath(path)
        return
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if prim.GetTypeName() == "Mesh" and is_visual_mesh(prim):
            yield prim


def add_usd_visual_shapes(
    newton, builder, stage, root_path, path_body_map, *, label_prefix=None, visual_paths=None, mesh_inputs=None
):
    """Add USD meshes (under ``root_path`` on the current stage) as render-only shapes."""
    visual_shape_indices = []
    visual_body_indices = []
    visual_mesh_sources = []

    visual_cfg = newton.ModelBuilder.ShapeConfig(
        has_shape_collision=False,
        has_particle_collision=False,
        is_visible=True,
        is_solid=True,
        density=0.0,
    )

    for prim in _visual_meshes(stage, root_path, visual_paths):
        body_path = _nearest_imported_body_path(prim, path_body_map)
        if body_path is None:
            continue

        body_idx = path_body_map[body_path]
        xform, scale = _mesh_xform_relative_to_body(prim, body_idx, body_path)
        # Bake scale into the mesh points
        meshes = _load_render_meshes(newton, prim, scale, mesh_inputs=mesh_inputs)
        if not meshes:
            continue

        for mesh_label, mesh in meshes:
            label = str(prim.GetPath())
            if mesh_label:
                label = f"{label}/{mesh_label}"
            if label_prefix:
                label = f"{label_prefix}/{label}"
            shape_idx = builder.add_shape_mesh(
                body_idx,
                xform=xform,
                mesh=mesh,
                cfg=visual_cfg,
                color=_viewer_color_for_mesh(mesh),
                label=label,
            )
            visual_shape_indices.append(shape_idx)
            visual_body_indices.append(body_idx)
            visual_mesh_sources.append(mesh)

    return VisualImportResult(tuple(visual_shape_indices), tuple(visual_body_indices), tuple(visual_mesh_sources))


def _load_render_meshes(newton, prim, scale, *, mesh_inputs=None):
    from newton._src.usd import utils as usd_utils

    # Scale is baked into the vertex positions. A translated or rotated
    # parent can reuse them, but even a one-bit scale change requires USD.
    variant = ("visual", bytes(scale)) if mesh_inputs is not None else None
    if mesh_inputs is not None:
        saved = mesh_inputs.take(prim, variant)
        if saved is not None:
            props = _with_mdl_material(usd_utils.resolve_material_properties_for_prim(prim), prim)
            vertices, indices, uvs = saved
            return (("", _render_mesh_from_arrays(newton, vertices, indices, uvs, props)),)

    try:
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    except Exception:
        return None
    if len(points) == 0 or len(indices) == 0 or len(counts) == 0:
        return ()
    points = points * np.array([scale[0], scale[1], scale[2]], dtype=np.float64)

    flip_winding = False
    orientation_attr = mesh.GetOrientationAttr()
    if orientation_attr:
        orientation = orientation_attr.Get()
        flip_winding = bool(orientation and orientation.lower() == "lefthanded")

    uvs = _load_uvs(prim, points, indices, counts)
    material_subsets = _material_subsets(usd_utils, prim, len(counts))
    if material_subsets:
        meshes = []
        covered_faces = set()
        for subset in material_subsets:
            covered_faces.update(subset.face_indices)
            faces, corner_indices = _fan_triangulate_faces(counts, indices, flip_winding, subset.face_indices)
            render_mesh = _make_render_mesh(newton, points, indices, faces, corner_indices, uvs, subset.material_props)
            if render_mesh is not None:
                meshes.append((subset.name, render_mesh))

        # USD materialBind subsets are expected to partition mesh faces. Keep a parent-material
        # fallback for malformed assets so unassigned faces do not silently disappear from the viewer.
        remaining_faces = tuple(face_idx for face_idx in range(len(counts)) if face_idx not in covered_faces)
        if remaining_faces:
            faces, corner_indices = _fan_triangulate_faces(counts, indices, flip_winding, remaining_faces)
            render_mesh = _make_render_mesh(
                newton,
                points,
                indices,
                faces,
                corner_indices,
                uvs,
                _direct_material_properties(usd_utils, prim),
            )
            if render_mesh is not None:
                meshes.append(("unassigned_material", render_mesh))
        return tuple(meshes)

    faces, corner_indices = _fan_triangulate_faces(counts, indices, flip_winding)
    render_mesh = _make_render_mesh(
        newton,
        points,
        indices,
        faces,
        corner_indices,
        uvs,
        _with_mdl_material(usd_utils.resolve_material_properties_for_prim(prim), prim),
    )
    # Subsets have their own face order and fallback materials. Only the
    # single-material path above can be restored from one set of arrays.
    if mesh_inputs is not None and render_mesh is not None:
        mesh_inputs.remember(prim, variant, render_mesh.vertices, render_mesh.indices, render_mesh.uvs)
    return (("", render_mesh),) if render_mesh is not None else ()


def _make_render_mesh(newton, points, indices, faces, corner_indices, uvs, material_props):
    if len(faces) == 0:
        return None

    points, faces, uvs = _compact_mesh(points, indices, faces, corner_indices, uvs)
    return _render_mesh_from_arrays(newton, points, faces, uvs, material_props)


def _render_mesh_from_arrays(newton, points, faces, uvs, material_props):
    texture = material_props.get("texture") if uvs is not None else None
    color = None if texture is not None else material_props.get("color")
    extra = {}
    if _mesh_supports_opacity(newton):
        opacity = material_props.get("opacity")
        if opacity is not None:
            extra["opacity"] = opacity
    return newton.Mesh(
        points,
        faces.reshape(-1),
        uvs=uvs,
        compute_inertia=False,
        is_solid=False,
        color=color,
        roughness=material_props.get("roughness"),
        metallic=material_props.get("metallic"),
        texture=texture,
        **extra,
    )


@functools.lru_cache(maxsize=1)
def _mesh_supports_opacity(newton):
    return "opacity" in inspect.signature(newton.Mesh.__init__).parameters


@dataclass(frozen=True)
class _MaterialSubset:
    name: str
    face_indices: tuple
    material_props: dict


def _material_subsets(usd_utils, prim, face_count):
    subsets = []
    for child in prim.GetChildren():
        if not child.IsA(UsdGeom.Subset):
            continue
        subset = UsdGeom.Subset(child)
        if subset.GetFamilyNameAttr().Get() != UsdShade.Tokens.materialBind:
            continue
        face_indices = subset.GetIndicesAttr().Get()
        if face_indices is None:
            continue
        face_indices = tuple(int(face_idx) for face_idx in face_indices if 0 <= int(face_idx) < face_count)
        if not face_indices:
            continue
        subsets.append(
            _MaterialSubset(
                name=child.GetName(),
                face_indices=face_indices,
                material_props=_with_mdl_material(usd_utils.resolve_material_properties_for_prim(child), child),
            )
        )
    return tuple(subsets)


# OmniGibson's dataset assets express glass with Omniverse's MDL ``OmniGlass`` shader rather than a
# USD Preview Surface ``opacity`` input, so newton renders the objects as opaque. Map the shader itself to an opacity.
_OMNI_GLASS_OPACITY = 0.25


def _bound_material_is_omni_glass(prim):
    """True when ``prim``'s bound material is an MDL OmniGlass shader."""
    try:
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material:
            return False
        for child in Usd.PrimRange(material.GetPrim()):
            if not child.IsA(UsdShade.Shader):
                continue
            shader = UsdShade.Shader(child)
            sub = shader.GetSourceAssetSubIdentifier("mdl")
            if sub and "omniglass" in str(sub).lower():
                return True
            asset = shader.GetSourceAsset("mdl")
            if asset and "omniglass" in str(asset.path).lower():
                return True
    except Exception:
        return False
    return False


def _with_glass_opacity(props, prim):
    if props is not None and props.get("opacity") is None and _bound_material_is_omni_glass(prim):
        props = dict(props)
        props["opacity"] = _OMNI_GLASS_OPACITY
    return props


# OmniGibson's dataset assets mostly bind the MDL ``OmniGibsonVRayMtl``, which keeps a material's specular look
# in separate reflection / glossiness maps. newton's resolver reads only its ``diffuse_texture``.
# Bake the reflection layer into the albedo, and derive the scalar metallic/roughness from the maps.
_VRAY_MIN_REFLECTION = 0.05


def _bound_vray_texture_paths(prim):
    """{name: path} of the ``*_texture`` inputs of ``prim``'s bound OmniGibsonVRayMtl shader, or None."""
    try:
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material:
            return None
        for child in Usd.PrimRange(material.GetPrim()):
            if not child.IsA(UsdShade.Shader):
                continue
            shader = UsdShade.Shader(child)
            if "omnigibsonvraymtl" not in str(shader.GetSourceAssetSubIdentifier("mdl") or "").lower():
                continue
            paths = {}
            for inp in shader.GetInputs():
                name, value = inp.GetBaseName(), inp.Get()
                if name.endswith("_texture") and value:
                    paths[name[: -len("_texture")]] = value.resolvedPath or value.path
            return paths
    except Exception:
        return None
    return None


def _load_texture_unit(path, size=None):
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGBA")
        if size is not None and image.size != size:
            image = image.resize(size, Image.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


@dataclass(frozen=True)
class _TextureSnapshot:
    """Key the cache by content without keeping the decoded image or its bytes alive."""

    digest: bytes
    buffer: io.BytesIO = field(compare=False, repr=False)


def _texture_mean_luminance(path):
    """Read once so a concurrent edit cannot change the contents between lookup and decoding."""
    with open(path, "rb") as source, io.BytesIO(source.read()) as buffer:
        digest = blake2b(buffer.getbuffer()).digest()
        return _cached_texture_mean_luminance(path, _TextureSnapshot(digest, buffer))


# A single house can use over 850 maps. Keep scalar means across rebuilds without retaining image data.
@functools.lru_cache(maxsize=2048)
def _cached_texture_mean_luminance(path, snapshot):
    """Mean of the texture at ``path`` in PIL's "L" mode, in [0, 1]."""
    from PIL import Image, ImageStat

    with Image.open(snapshot.buffer) as image:
        return ImageStat.Stat(image.convert("L")).mean[0] / 255.0


def _scalar_map_paths(stage, root_path, visual_paths=None):
    from newton._src.usd import utils as usd_utils

    for prim in _visual_meshes(stage, root_path, visual_paths):
        # Material subsets have their own selection rules. Let the importer handle them.
        if any(child.IsA(UsdGeom.Subset) for child in prim.GetChildren()):
            continue
        props = usd_utils.resolve_material_properties_for_prim(prim)
        paths = _vray_maps_for_texture(props, prim)
        if paths and "metalness" in paths:
            yield paths["metalness"]
            if props.get("roughness") is None and "glossiness" in paths:
                yield paths["glossiness"]


def _prefetch_mean(path):
    try:
        _texture_mean_luminance(path)
    except Exception:
        # The regular reader handles invalid textures when the object is imported.
        pass


def prefetch_vray_maps(stage, root_paths, resources, *, assets=None):
    """Start independent image reads in import order. Only the caller accesses the USD stage."""
    cache = _cached_texture_mean_luminance.cache_info()
    capacity = (cache.maxsize or 0) - cache.currsize
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    if capacity < 2 or cpus < 2:
        return {}

    pending = {}
    tasks = {}
    pool = resources.enter_context(ThreadPoolExecutor(max_workers=min(4, cpus - 1)))
    for root in root_paths:
        try:
            if assets is None:
                paths = dict.fromkeys(_scalar_map_paths(stage, root))
            else:
                paths = dict.fromkeys(_scalar_map_paths(stage, root, assets[root].visual_paths))
        except Exception:
            # Some objects have no imported body. Defer validation to the regular import path.
            continue
        for path in paths:
            if not path or not os.path.isfile(path):
                continue
            if path not in tasks:
                if len(tasks) >= capacity:
                    continue
                try:
                    tasks[path] = pool.submit(_prefetch_mean, path)
                except RuntimeError:
                    # Worker creation can fail in a process with a thread limit.
                    return pending
            pending.setdefault(root, []).append(tasks[path])
    return pending


@functools.lru_cache(maxsize=512)
def _bake_vray_maps(diffuse_path, reflection_path, glossiness_path):
    """(albedo uint8 RGBA, metallic, roughness) for a VRay material, or None if it has no real reflection layer."""
    try:
        diffuse = _load_texture_unit(diffuse_path)
        size = (diffuse.shape[1], diffuse.shape[0])
        reflection = _load_texture_unit(reflection_path, size)[..., :3]
    except Exception:
        return None
    # Per-texel reflection strength, in the map's own (display) space like the albedo it is mixed into
    weight = reflection @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    if float(weight.mean()) < _VRAY_MIN_REFLECTION:
        return None
    albedo = diffuse.copy()
    albedo[..., :3] = diffuse[..., :3] * (1.0 - weight[..., None]) + reflection * weight[..., None]
    roughness = None
    if glossiness_path is not None:
        try:
            glossiness = _load_texture_unit(glossiness_path, size)[..., 0]
            # Glossiness only matters where the surface reflects
            roughness = float(((1.0 - glossiness) * weight).sum() / max(float(weight.sum()), 1e-6))
        except Exception:
            pass
    albedo = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    return albedo, float(weight.mean()), roughness


def _vray_maps_for_texture(props, prim):
    if props is None or not isinstance(props.get("texture"), str) or props.get("metallic") is not None:
        return None
    return _bound_vray_texture_paths(prim)


def _with_vray_reflection(props, prim):
    paths = _vray_maps_for_texture(props, prim)
    if not paths:
        return props
    if "metalness" in paths:
        # A reflection map is not a metalness map: even dielectrics reflect.
        # Preserve the authored base texture and reduce the PBR maps to scalars for ViewerRTX.
        try:
            converted = dict(props, metallic=_texture_mean_luminance(paths["metalness"]))
            if converted.get("roughness") is None and "glossiness" in paths:
                converted["roughness"] = 1.0 - _texture_mean_luminance(paths["glossiness"])
            return converted
        except (OSError, ValueError):
            pass  # Use the legacy reflection approximation when the authored maps cannot be loaded.
    if "reflection" not in paths:
        return props
    baked = _bake_vray_maps(props["texture"], paths["reflection"], paths.get("glossiness"))
    if baked is None:
        return props
    props = dict(props)
    props["texture"], props["metallic"], roughness = baked
    if roughness is not None and props.get("roughness") is None:
        props["roughness"] = roughness
    return props


def _with_mdl_material(props, prim):
    return _with_vray_reflection(_with_glass_opacity(props, prim), prim)


def _direct_material_properties(usd_utils, prim):
    resolver = getattr(usd_utils, "_resolve_prim_material_properties", None)
    if resolver is not None:
        props = resolver(prim)
        if props is not None:
            return _with_mdl_material(props, prim)
    empty = getattr(usd_utils, "_empty_material_properties", None)
    if empty is not None:
        return empty()
    return {"color": None, "metallic": None, "roughness": None, "texture": None}


def _compact_mesh(points, indices, faces, corner_indices, uvs):
    if uvs is not None and len(uvs) != len(points):
        points = points[indices[corner_indices]]
        uvs = uvs[corner_indices]
        faces = np.arange(len(points), dtype=np.int32).reshape(-1, 3)
        return points, faces, uvs

    # Dense, in-range vertex IDs need no sort. A prefix sum of the used
    # vertices gives the same ascending numbering as unique(return_inverse=True).
    # Keep temporary storage proportional to face data even for a small subset.
    if faces.dtype == np.int32 and 0 < len(points) <= faces.size and faces.min() >= 0 and faces.max() < len(points):
        used = np.zeros(len(points), dtype=bool)
        used[faces] = True
        if used.all():
            return points, faces, uvs
        new_ids = np.cumsum(used, dtype=np.int32) - 1
        return points[used], new_ids[faces], None if uvs is None else uvs[used]

    used_vertex_indices, remapped_faces = np.unique(faces.reshape(-1), return_inverse=True)
    points = points[used_vertex_indices]
    if uvs is not None:
        uvs = uvs[used_vertex_indices]
    faces = remapped_faces.astype(np.int32).reshape(-1, 3)
    return points, faces, uvs


def _viewer_color_for_mesh(mesh):
    # ViewerGL multiplies mesh textures by the per-shape color buffer. Use a neutral color for
    # textured meshes so authored texture albedo is not tinted by USD displayColor or Newton's
    # fallback debug palette.
    if getattr(mesh, "texture", None) is not None:
        return (1.0, 1.0, 1.0)
    return mesh.color if mesh.color is not None else (1.0, 1.0, 1.0)


def _fan_triangulate_faces(counts, indices, flip_winding, selected_face_indices=None):
    """
    (faces (T, 3) int32, corner_indices (3T,) int32): fan triangles (0, k, k + 1) of the selected faces, in face order,
    with their positions in @indices; reversed if @flip_winding. Both are (0,)-shaped if there is no triangle.
    """
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    indices = np.asarray(indices)
    if selected_face_indices is None and counts.size and len(indices) == 3 * len(counts) and np.all(counts == 3):
        corners = np.arange(len(indices), dtype=np.int32)
        if flip_winding:
            corners = corners.reshape(-1, 3)[:, ::-1].flatten()
        return indices[corners].astype(np.int32, copy=False).reshape(-1, 3), corners
    starts = np.cumsum(counts) - counts
    n_tris = np.maximum(counts - 2, 0)
    if selected_face_indices is not None:
        selected = np.zeros(len(counts), dtype=bool)
        wanted = np.fromiter((int(i) for i in selected_face_indices), dtype=np.int64)
        selected[wanted[(wanted >= 0) & (wanted < len(counts))]] = True
        n_tris = np.where(selected, n_tris, 0)
    total = int(n_tris.sum())
    if total == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    face_of_tri = np.repeat(np.arange(len(counts)), n_tris)
    # k = 1 .. count - 2 within each face
    k = np.arange(total) - np.repeat(np.cumsum(n_tris) - n_tris, n_tris) + 1
    cursor = starts[face_of_tri]
    corners = np.stack([cursor, cursor + k, cursor + k + 1], axis=1)
    if flip_winding:
        corners = corners[:, ::-1]
    faces = indices[corners]
    return faces.astype(np.int32), corners.reshape(-1).astype(np.int32)


def _load_uvs(prim, points, indices, counts):
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if not primvar:
        return None

    values = primvar.Get()
    if values is None:
        return None
    uvs = np.array(values, dtype=np.float32)
    if primvar.IsIndexed():
        authored_indices = primvar.GetIndices()
        if authored_indices is None:
            return None
        authored_indices = np.array(authored_indices, dtype=np.int32)
        if len(authored_indices) == len(indices):
            uvs = uvs[authored_indices]

    interpolation = primvar.GetInterpolation()
    if interpolation == UsdGeom.Tokens.faceVarying:
        return uvs if len(uvs) == len(indices) else None
    if len(uvs) == len(points):
        return uvs
    return None


def _nearest_imported_body_path(prim, body_path_map):
    path = prim.GetPath()
    while path != path.absoluteRootPath:
        path_str = str(path)
        if path_str in body_path_map:
            return path_str
        path = path.GetParentPath()
    return None


def _mesh_xform_relative_to_body(prim, body_idx, body_path):
    """Mesh-to-body local transform.

    Uses :func:`raw_world_transform` for BOTH the mesh and the body reference.
    """
    from pxr import Gf

    from omnigibson.physics_backends.newton_backend import raw_world_transform

    mesh_world = raw_world_transform(prim)
    if body_idx == -1:
        rel_mat = mesh_world
        body_world_scale = None
    else:
        body_prim = prim.GetStage().GetPrimAtPath(body_path)
        body_world = raw_world_transform(body_prim)
        rel_mat = mesh_world * body_world.GetInverse()
        body_world_scale = Gf.Transform(body_world).GetScale()

    gf_xf = Gf.Transform(rel_mat)
    t = gf_xf.GetTranslation()
    q = gf_xf.GetRotation().GetQuat()
    s = gf_xf.GetScale()
    if body_world_scale is not None:
        s = (s[0] * body_world_scale[0], s[1] * body_world_scale[1], s[2] * body_world_scale[2])
        # rel_mat's translation is in the body's unscaled frame too, so the mesh's offset from its
        # body needs the same scale
        t = (t[0] * body_world_scale[0], t[1] * body_world_scale[1], t[2] * body_world_scale[2])
    pos = wp.vec3(t[0], t[1], t[2])
    rot = wp.quat(*q.GetImaginary(), q.GetReal())
    scale = wp.vec3(s[0], s[1], s[2])
    return wp.transform(pos, rot), scale


def _is_enabled_collider(prim):
    collider = UsdPhysics.CollisionAPI(prim)
    if not collider:
        return False
    enabled = collider.GetCollisionEnabledAttr().Get()
    return enabled is not False


def _is_effectively_visible(prim):
    imageable = UsdGeom.Imageable(prim)
    return bool(imageable) and imageable.ComputeVisibility() != UsdGeom.Tokens.invisible


def _has_render_purpose(prim):
    # Some BEHAVIOR-1K assets carry a normally-hidden duplicate/proxy mesh with a huge world-space
    # extent, authored with purpose="proxy".
    purpose = UsdGeom.Imageable(prim).GetPurposeAttr().Get()
    return purpose in ("default", "render", "", None)
