"""Translate the composed BEHAVIOR USD stage into scene data for the ray tracer.

Triangulate visible meshes and collect per-corner normals and texture coordinates,
resolved material bindings, deduplicated textures, and authored UsdLux lights.
Store static triangles in world space and rigid-body triangles in their Newton
body frames. The backend extracts this data when it builds the renderer and then
updates rigid-body poses from ``state.body_q`` as the simulation runs.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

MAX_TEXTURE_SIZE = 1024
MAX_GLOSS_TEXTURE_SIZE = 4096
GLOSS_TEXTURE_BUDGET = 128 * 1024**2
MAX_DIFFUSE_TEXTURE_SIZE = 4096
DIFFUSE_TEXTURE_BUDGET = 128 * 1024**2


@dataclass
class Material:
    name: str
    base_color: tuple = (0.6, 0.6, 0.6)  # linear RGB multiplier
    roughness: float = 0.6
    metallic: float = 0.0
    specular: float = 1.0  # VRay reflection intensity I (luminance of the reflection colour)
    spec_tint: tuple = (1.0, 1.0, 1.0)  # reflection lobe tint
    r0: float = 0.04  # coat reflectivity at normal incidence, ((1 - ior) / (1 + ior))^2
    transmission: float = 0.0  # 1 = clear dielectric (glass / water)
    ior: float = 1.5
    tex_diffuse: int = -1
    tex_gloss: int = -1  # VRay reflection glossiness (roughness = 1 - gloss)
    tex_metal: int = -1
    tex_normal: int = -1
    tex_reflection: int = -1
    tex_r0: int = -1  # R0 map derived from VRay's Fresnel IOR map (EXR)
    height_bump: bool = False  # interpret tex_normal as a height field
    outer_coat_ior: float = 0.0  # zero disables the white Fresnel layer
    vray_bitmap: bool | None = None  # older scene packets identify VRay materials by height_bump
    albedo_add: float = 0.0
    emission: tuple = (0.0, 0.0, 0.0)  # linear emitted radiance
    preview_metallic_workflow: bool = False
    preview_specular_workflow: bool = False
    preview_specular_srgb: bool = True
    thin_walled: bool = False
    tex_transmission: int = -1
    tex_roughness: int = -1
    roughness_texture_influence: float = 1.0
    metallic_texture_influence: float = 1.0
    scalar_map_channels: tuple = (-1, -1)  # OmniPBR roughness and metallic channels
    scalar_map_srgb: tuple = (0, 0)
    uv_transform: tuple | None = None
    normal_map_scale: tuple = (1.0, 1.0)
    normal_map_srgb: int = 1
    adapt_mapped_normal: bool = False


@dataclass
class Lights:
    # dicts: kind (0 rect, 1 disk, 2 sphere), center, u, v (half extents / radius-scaled axes), normal, radius, radiance
    rects: list = field(default_factory=list)
    dome: tuple = (0.0, 0.0, 0.0)  # constant radiance
    dome_texture: int = -1
    dome_from_world: np.ndarray = field(default_factory=lambda: np.eye(3))


@dataclass
class RenderScene:
    # static triangles, world space
    s_pos: np.ndarray
    s_nrm: np.ndarray
    s_uv: np.ndarray
    s_mat: np.ndarray
    # dynamic triangles, body space
    d_pos: np.ndarray
    d_nrm: np.ndarray
    d_uv: np.ndarray
    d_mat: np.ndarray
    d_body: np.ndarray
    materials: list
    textures: list  # uint8 RGBA images, or gray and alpha for higher-resolution gloss maps
    texture_paths: list
    lights: Lights
    mesh_paths: list = field(default_factory=list)
    marker_materials: dict = field(default_factory=dict)

    @property
    def triangle_count(self):
        return len(self.s_pos) + len(self.d_pos)


def _matrix(gf_matrix):
    # USD uses row vectors (p' = p M); return the column-vector form.
    return np.array(gf_matrix, dtype=np.float64).T


def _rigid(matrix):
    """Strip scale/shear from a 4x4 transform (Newton bodies are rigid)."""
    out = np.eye(4)
    u, _, vt = np.linalg.svd(matrix[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    out[:3, :3] = r
    out[:3, 3] = matrix[:3, 3]
    return out


def _light_radiance(light):
    color = np.array(light.GetColorAttr().Get() or (1, 1, 1), dtype=np.float64)
    if light.GetEnableColorTemperatureAttr().Get():
        color *= np.asarray(UsdLux.BlackbodyTemperatureAsRgb(light.GetColorTemperatureAttr().Get()))
    return light.GetIntensityAttr().Get() * 2.0 ** (light.GetExposureAttr().Get() or 0.0) * color


class _TextureTable:
    def __init__(self, max_size):
        self.max_size = max_size
        self.paths = []
        self.images = []
        self._index = {}

    def get_r0(self, asset_path):
        """Load a VRay reflection-IOR map (EXR) and store R0 = ((1 - ior) / (1 + ior))^2 as an 8-bit map."""
        if asset_path is None:
            return -1
        path = asset_path.resolvedPath or asset_path.path
        if not path or not Path(path).is_file():
            return -1
        key = path + "#r0"
        if key in self._index:
            return self._index[key]
        import OpenEXR

        with OpenEXR.File(path) as f:
            ior = np.asarray(next(iter(f.channels().values())).pixels, dtype=np.float32)
        if ior.ndim == 3:
            ior = ior[..., 0]
        r0 = np.clip(((1.0 - ior) / (1.0 + ior)) ** 2, 0, 1)
        image = Image.fromarray((r0 * 255 + 0.5).astype(np.uint8)).convert("RGBA")
        if max(image.size) > self.max_size:
            scale = self.max_size / max(image.size)
            image = image.resize(
                (max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale))), Image.BILINEAR
            )
        self._index[key] = len(self.images)
        self.paths.append(key)
        self.images.append(np.ascontiguousarray(np.asarray(image, dtype=np.uint8)))
        return self._index[key]

    def get(self, asset_path):
        if asset_path is None:
            return -1
        path = asset_path.resolvedPath or asset_path.path
        if not path or not Path(path).is_file() or path.endswith(".exr"):
            return -1
        if path in self._index:
            return self._index[path]
        image = Image.open(path).convert("RGBA")
        if max(image.size) > self.max_size:
            scale = self.max_size / max(image.size)
            image = image.resize(
                (max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale))), Image.LANCZOS
            )
        self._index[path] = len(self.images)
        self.paths.append(path)
        self.images.append(np.ascontiguousarray(np.asarray(image, dtype=np.uint8)))
        return self._index[path]

    def preserve_gloss_detail(self, materials, dome_texture):
        """Keep higher resolution for gloss-only grayscale maps within a scene-wide byte budget."""
        gloss = {mat.tex_gloss for mat in materials if mat.tex_gloss >= 0}
        shared = {dome_texture}
        for mat in materials:
            shared.update(
                (
                    mat.tex_diffuse,
                    mat.tex_metal,
                    mat.tex_normal,
                    mat.tex_reflection,
                    mat.tex_r0,
                    getattr(mat, "tex_transmission", -1),
                    getattr(mat, "tex_roughness", -1),
                )
            )

        dimensions = {}
        for index in sorted(gloss - shared):
            with Image.open(self.paths[index]) as image:
                if max(image.size) > self.max_size:
                    dimensions[index] = image.size

        def limited_size(size, limit):
            scale = min(1.0, limit / max(size))
            return tuple(max(1, round(side * scale)) for side in size)

        limit = MAX_GLOSS_TEXTURE_SIZE
        while limit > self.max_size and (
            sum(2 * np.prod(limited_size(size, limit)) for size in dimensions.values()) > GLOSS_TEXTURE_BUDGET
        ):
            limit //= 2
        if limit <= self.max_size:
            return

        for index, size in dimensions.items():
            with Image.open(self.paths[index]) as source:
                image = source.convert("RGBA")
                size = limited_size(size, limit)
                if image.size != size:
                    image = image.resize(size, Image.LANCZOS)
                rgba = np.asarray(image)
            if np.array_equal(rgba[..., 0], rgba[..., 1]) and np.array_equal(rgba[..., 0], rgba[..., 2]):
                self.images[index] = np.ascontiguousarray(rgba[..., (0, 3)])

    def preserve_diffuse_detail(self, materials, dome_texture, *meshes):
        """Spend the additional diffuse texture budget on the maps covering the most geometry."""
        material_textures = np.array([mat.tex_diffuse for mat in materials], dtype=np.int32)
        shared = {dome_texture}
        for mat in materials:
            shared.update(
                (
                    mat.tex_gloss,
                    mat.tex_metal,
                    mat.tex_normal,
                    mat.tex_reflection,
                    mat.tex_r0,
                    getattr(mat, "tex_transmission", -1),
                    getattr(mat, "tex_roughness", -1),
                )
            )
        eligible = set(material_textures) - shared - {-1}
        if not eligible:
            return

        area = np.zeros(len(self.images), dtype=np.float64)
        for points, material_ids in meshes:
            indices = material_textures[material_ids]
            used = np.isin(indices, list(eligible))
            p = points[used]
            double_area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
            area += np.bincount(indices[used], weights=double_area, minlength=len(area))

        budget = DIFFUSE_TEXTURE_BUDGET
        for index in sorted(eligible, key=lambda index: (-area[index], index)):
            if area[index] == 0.0:
                continue
            with Image.open(self.paths[index]) as source:
                long_edge = max(source.size)
                if long_edge <= self.max_size:
                    continue
                limit = min(MAX_DIFFUSE_TEXTURE_SIZE, long_edge)
                while limit > self.max_size:
                    size = tuple(max(1, round(side * limit / long_edge)) for side in source.size)
                    cost = 4 * size[0] * size[1] - self.images[index].nbytes
                    if cost <= budget:
                        image = source.convert("RGBA")
                        if image.size != size:
                            image = image.resize(size, Image.LANCZOS)
                        self.images[index] = np.ascontiguousarray(np.asarray(image))
                        budget -= cost
                        break
                    limit //= 2


def _input(shader, name):
    inp = shader.GetInput(name)
    if not inp:
        return None
    if inp.HasConnectedSource():
        source, _, _ = inp.GetConnectedSource()
        file_input = UsdShade.Shader(source.GetPrim()).GetInput("file")
        return file_input.Get() if file_input else None
    return inp.Get()


def _parse_material(material_prim, textures):
    mat = Material(name=str(material_prim.GetPath()) if material_prim else "default")
    if not material_prim:
        return mat
    for prim in Usd.PrimRange(material_prim):
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        sub = shader.GetSourceAssetSubIdentifier("mdl") or ""
        shader_id = shader.GetIdAttr().Get() or ""
        if sub == "OmniGibsonVRayMtl":
            mat.base_color = (1.0, 1.0, 1.0)
            tint = _input(shader, "diffuse_tint")
            if tint is not None:
                mat.base_color = tuple(float(x) for x in tint)
            intensity = _input(shader, "emission_intensity")
            if intensity is not None and intensity > 0.0:
                emission = _input(shader, "emission_color")
                color = (1.0, 1.0, 1.0) if emission is None else emission
                mat.emission = tuple(float(channel) * intensity / np.pi for channel in color)
            mat.vray_bitmap = True
            mat.albedo_add = float(_input(shader, "albedo_add") or 0.0)
            mat.tex_diffuse = textures.get(_input(shader, "diffuse_texture"))
            mat.tex_gloss = textures.get(_input(shader, "glossiness_texture"))
            mat.tex_metal = textures.get(_input(shader, "metalness_texture"))
            mat.tex_normal = textures.get(_input(shader, "normal_texture"))
            mat.height_bump = True  # OmniGibsonVRayMtl passes this input to VRayBitmap_bump.
            mat.outer_coat_ior = 1.6  # VRayMtl's broad white Fresnel layer.
            mat.tex_reflection = textures.get(_input(shader, "reflection_texture"))
            mat.tex_r0 = textures.get_r0(_input(shader, "reflection_ior_texture"))
            mat.roughness, mat.metallic, mat.specular, mat.r0 = 0.5, 0.0, 1.0, ((1 - 1.6) / (1 + 1.6)) ** 2
            return mat
        if sub in ("OmniGlass", "OmniSurfaceGlass") or "glass" in sub.lower():
            color = _input(shader, "glass_color")
            mat.base_color = tuple(float(x) for x in color) if color is not None else (1.0, 1.0, 1.0)
            mat.tex_transmission = textures.get(_input(shader, "glass_color_texture"))
            ior = _input(shader, "glass_ior")
            # The stock OmniGlass.mdl parameter is often left unauthored in the dataset.
            default_ior = 1.491 if sub == "OmniGlass" else 1.5
            mat.ior = float(ior) if ior is not None else default_ior
            reflection = _input(shader, "reflection_color")
            if reflection is not None:
                mat.spec_tint = tuple(float(x) for x in reflection)
            mat.tex_reflection = textures.get(_input(shader, "reflection_color_texture"))
            mat.thin_walled = bool(_input(shader, "thin_walled"))
            rough = _input(shader, "frosting_roughness")
            mat.roughness = float(rough) if rough is not None else 0.0
            influence = _input(shader, "roughness_texture_influence")
            if influence is not None:
                mat.roughness_texture_influence = float(np.clip(influence, 0.0, 1.0))
            if mat.roughness_texture_influence > 0.0:
                mat.tex_roughness = textures.get(_input(shader, "roughness_texture"))
            mat.transmission, mat.metallic, mat.specular = 1.0, 0.0, 1.0
            return mat
        if sub == "OmniPBR":
            color = _input(shader, "diffuse_color_constant")
            if color is not None:
                # OmniPBR uses the authored MDL color directly as linear reflectance.
                mat.base_color = tuple(float(channel) for channel in color)
            mat.tex_diffuse = textures.get(_input(shader, "diffuse_texture"))
            if mat.tex_diffuse >= 0:
                mat.base_color = (1.0, 1.0, 1.0)
            roughness = _input(shader, "reflection_roughness_constant")
            mat.roughness = 0.5 if roughness is None else float(roughness)
            mat.metallic = float(_input(shader, "metallic_constant") or 0.0)
            mat.roughness_texture_influence = float(
                np.clip(_input(shader, "reflection_roughness_texture_influence") or 0.0, 0.0, 1.0)
            )
            mat.metallic_texture_influence = float(
                np.clip(_input(shader, "metallic_texture_influence") or 0.0, 0.0, 1.0)
            )
            packed = bool(_input(shader, "enable_ORM_texture"))
            rough_input = "ORM_texture" if packed else "reflectionroughness_texture"
            metallic_input = "ORM_texture" if packed else "metallic_texture"
            mat.scalar_map_channels = (1, 2) if packed else (0, 0)
            if mat.roughness_texture_influence > 0.0:
                mat.tex_roughness = textures.get(_input(shader, rough_input))
            if mat.metallic_texture_influence > 0.0:
                mat.tex_metal = textures.get(_input(shader, metallic_input))
            # Kit decodes untagged color textures. A raw tag keeps scalar values linear.
            mat.scalar_map_srgb = tuple(
                int(str(shader.GetInput(name).GetAttr().GetColorSpace()).lower() != "raw") if index >= 0 else 0
                for name, index in ((rough_input, mat.tex_roughness), (metallic_input, mat.tex_metal))
            )
            normal_strength = _input(shader, "bump_factor")
            normal_strength = 1.0 if normal_strength is None else float(normal_strength)
            if normal_strength != 0.0:
                mat.tex_normal = textures.get(_input(shader, "normalmap_texture"))
            if mat.tex_normal >= 0:
                mat.adapt_mapped_normal = True
                flip_u = bool(_input(shader, "flip_tangent_u"))
                flip_v = _input(shader, "flip_tangent_v")
                flip_v = True if flip_v is None else bool(flip_v)
                mat.normal_map_scale = (
                    -normal_strength if flip_u else normal_strength,
                    -normal_strength if flip_v else normal_strength,
                )
                normal_input = shader.GetInput("normalmap_texture")
                mat.normal_map_srgb = int(str(normal_input.GetAttr().GetColorSpace()).lower() != "raw")
            if not _input(shader, "project_uvw") and not _input(shader, "uv_space_index"):
                scale = _input(shader, "texture_scale")
                offset = _input(shader, "texture_translate")
                sx, sy = (1.0, 1.0) if scale is None else scale
                tx, ty = (0.0, 0.0) if offset is None else offset
                angle = float(_input(shader, "texture_rotate") or 0.0)
                if angle or (sx, sy) != (1.0, 1.0) or (tx, ty) != (0.0, 0.0):
                    radians = np.deg2rad(angle)
                    c, s = np.cos(radians), np.sin(radians)
                    # OmniPBR rotates clockwise, then scales and translates the result.
                    mat.uv_transform = ((c * sx, -s * sy), (s * sx, c * sy), (tx, ty))
            if _input(shader, "enable_emission"):
                emission = _input(shader, "emissive_color")
                color = (1.0, 0.1, 0.1) if emission is None else emission
                intensity = _input(shader, "emissive_intensity")
                intensity = 40.0 if intensity is None else float(intensity)
                mat.emission = tuple(float(channel) * intensity / np.pi for channel in color)
            return mat
        if shader_id == "UsdPreviewSurface":
            emission = _input(shader, "emissiveColor")
            if isinstance(emission, Gf.Vec3f):
                # Convert unitless Preview Surface emission to the same scale as UsdLux lights.
                # A unit emitter measured about 1130 light units in Kit's linear HDR output.
                mat.emission = tuple(float(channel) * 1130.0 for channel in emission)
            color = _input(shader, "diffuseColor")
            if isinstance(color, Gf.Vec3f):
                mat.base_color = tuple(float(x) for x in color)
            elif color is not None:  # connected texture
                mat.tex_diffuse = textures.get(color)
                mat.base_color = (1.0, 1.0, 1.0)
            roughness = _input(shader, "roughness")
            mat.roughness = 0.5 if roughness is None else float(roughness)
            mat.metallic = float(_input(shader, "metallic") or 0.0)
            ior = _input(shader, "ior")
            mat.ior = float(ior) if isinstance(ior, (int, float)) and ior > 0.0 else 1.5
            opacity = _input(shader, "opacity")
            if opacity is not None and float(opacity) < 0.5:
                mat.transmission = 1.0
            specular_workflow = _input(shader, "useSpecularWorkflow") == 1
            mat.preview_specular_workflow = specular_workflow and mat.transmission == 0.0
            mat.preview_metallic_workflow = not specular_workflow
            if mat.preview_metallic_workflow:
                mat.r0 = ((1.0 - mat.ior) / (1.0 + mat.ior)) ** 2
            elif mat.preview_specular_workflow:
                mat.metallic = 0.0
                specular = _input(shader, "specularColor")
                mat.spec_tint = (0.0, 0.0, 0.0)
                if isinstance(specular, Gf.Vec3f):
                    mat.spec_tint = tuple(float(x) for x in np.clip(specular, 0.0, 1.0))
                elif isinstance(specular, Sdf.AssetPath):
                    mat.tex_reflection = textures.get(specular)
                    connection = shader.GetInput("specularColor").GetConnectedSource()
                    if connection:
                        texture = UsdShade.Shader(connection[0].GetPrim())
                        mat.preview_specular_srgb = _input(texture, "sourceColorSpace") != "raw"
            return mat
    return mat


def _corner_attribute(values, interpolation, vertex_indices, corner_count):
    """Expand a primvar to one value per face-vertex corner."""
    if values is None:
        return None
    values = np.asarray(values)
    if interpolation == UsdGeom.Tokens.faceVarying and len(values) == corner_count:
        return values
    if interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(values) > vertex_indices.max():
        return values[vertex_indices]
    return None


def _rebuild_corner_normals(positions, authored_normals=None):
    """Rebuild smooth normals with sharp edges and planar facets, without changing geometry or UVs."""
    corners = positions.reshape(-1, 3)
    keys = corners
    if authored_normals is not None:
        authored = authored_normals.reshape(-1, 3)
        authored = authored / np.maximum(np.linalg.norm(authored, axis=-1, keepdims=True), 1e-12)
        # Weld UV-split vertices for shading, but preserve authored normal discontinuities.
        keys = np.concatenate([corners, authored], axis=1)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(vertices=unique[:, :3], faces=inverse.reshape(-1, 3), process=False)
    # Trimesh splits sharp edges and large coplanar facets out of curved smoothing regions.
    smooth = trimesh.graph.smooth_shade(mesh, angle=np.radians(30))
    normals = smooth.vertex_normals[smooth.faces]
    components = smooth.metadata.get("original_components")
    if components is not None:
        ordered = np.empty_like(normals)
        ordered[np.concatenate(components)] = normals
        normals = ordered
    return normals


def _triangulate(counts):
    """Fan-triangulate polygons; returns (T, 3) indices into the face-vertex corner array, and face id per tri."""
    counts = np.asarray(counts, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ntri = np.maximum(counts - 2, 0)
    face = np.repeat(np.arange(len(counts)), ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    s = starts[face]
    return np.stack([s, s + k + 1, s + k + 2], axis=1), face


def _is_renderable(prim, time, marker_paths=()):
    if not prim.IsA(UsdGeom.Mesh):
        return False
    path = str(prim.GetPath())
    if "/collisions" in path or ("/meta__" in path and path not in marker_paths):
        return False
    imageable = UsdGeom.Imageable(prim)
    if imageable.ComputeVisibility(time) == UsdGeom.Tokens.invisible:
        return False
    return imageable.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)


def extract_scene(stage, body_labels, extra_materials=None, max_texture_size=None, *, marker_paths=()):
    """Collect every renderable mesh under /World.

    Args:
        stage: composed Usd.Stage
        body_labels: Newton ``model.body_label`` (prim paths of simulated bodies)
        max_texture_size: optional explicit size cap for every texture
        marker_paths: visual state marker meshes registered by OmniGibson
    """
    time = Usd.TimeCode.Default()
    cache = UsdGeom.XformCache(time)
    body_index = {label: i for i, label in enumerate(body_labels)}
    body_inv = {}
    for label, i in body_index.items():
        prim = stage.GetPrimAtPath(label)
        if prim:
            body_inv[i] = np.linalg.inv(_rigid(_matrix(cache.GetLocalToWorldTransform(prim))))

    textures = _TextureTable(max_size=MAX_TEXTURE_SIZE if max_texture_size is None else max_texture_size)
    materials, material_index = [], {}
    marker_materials = {}
    marker_paths = set(marker_paths)

    def material_id(material_prim):
        key = str(material_prim.GetPath()) if material_prim else ""
        if key not in material_index:
            material_index[key] = len(materials)
            materials.append(_parse_material(material_prim, textures))
        return material_index[key]

    static, dynamic, mesh_paths = [], [], []
    predicate = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), predicate):
        if not _is_renderable(prim, time, marker_paths):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get(time)
        counts = mesh.GetFaceVertexCountsAttr().Get(time)
        indices = mesh.GetFaceVertexIndicesAttr().Get(time)
        if not points or not counts or not indices:
            continue
        points = np.asarray(points, dtype=np.float64)
        indices = np.asarray(indices, dtype=np.int64)
        tri_corners, tri_face = _triangulate(counts)
        if len(tri_corners) == 0:
            continue
        tri_vertex = indices[tri_corners]

        # per-corner normals (authored or flat), uvs
        normals = _corner_attribute(
            mesh.GetNormalsAttr().Get(time), mesh.GetNormalsInterpolation(), indices, len(indices)
        )
        primvars = UsdGeom.PrimvarsAPI(prim)
        st = primvars.GetPrimvar("st") or primvars.GetPrimvar("st0") or primvars.GetPrimvar("uv")
        uvs = None
        if st and st.HasValue():
            uvs = _corner_attribute(st.ComputeFlattened(time), st.GetInterpolation(), indices, len(indices))

        world = _matrix(cache.GetLocalToWorldTransform(prim))
        # find owning body
        body, ancestor = -1, prim
        while ancestor and ancestor.GetPath() != ancestor.GetPath().absoluteRootPath:
            if str(ancestor.GetPath()) in body_index:
                body = body_index[str(ancestor.GetPath())]
                break
            ancestor = ancestor.GetParent()
        frame = body_inv[body] @ world if body >= 0 else world

        p = points @ frame[:3, :3].T + frame[:3, 3]
        pos = p[tri_vertex]  # (T,3,3)
        if normals is not None:
            nmat = np.linalg.inv(frame[:3, :3]).T
            n = np.asarray(normals, dtype=np.float64)[tri_corners] @ nmat.T
        else:
            n = None
        uv = np.asarray(uvs, dtype=np.float64)[tri_corners] if uvs is not None else np.zeros((len(tri_corners), 3, 2))
        if len(uv) != len(pos):
            uv = np.zeros((len(pos), 3, 2))
        if uvs is not None and np.asarray(uvs).ndim == 2 and len(uvs) and len(uv) and uv.shape[-1] != 2:
            uv = np.zeros((len(pos), 3, 2))
        left_handed = mesh.GetOrientationAttr().Get(time) == UsdGeom.Tokens.leftHanded
        mirrored = np.linalg.det(frame[:3, :3]) < 0
        if left_handed != mirrored:
            pos, uv = pos[:, ::-1], uv[:, ::-1]
            if n is not None:
                n = n[:, ::-1]
        n = _rebuild_corner_normals(pos, n)

        # material per triangle (with GeomSubset support)
        binding = UsdShade.MaterialBindingAPI(prim)
        bound_material = binding.ComputeBoundMaterial()[0].GetPrim()
        path = str(prim.GetPath())
        display = None
        marker = path in marker_paths and not bound_material
        if marker:
            display = mesh.GetDisplayColorAttr().Get(time)
        elif not bound_material:
            color = primvars.FindPrimvarWithInheritance("displayColor")
            if color and color.GetInterpolation() == UsdGeom.Tokens.constant:
                display = color.ComputeFlattened(time)
        if marker or (display and len(display) == 1):
            material = Material(name=path)
            if display:
                material.base_color = tuple(display[0])
            index = len(materials)
            if marker:
                # Keep the display color legible under bright lights while retaining the button's highlight.
                material.specular = 0.16
                marker_materials[path] = index
            materials.append(material)
        else:
            index = material_id(bound_material)
        mats = np.full(len(tri_corners), index, dtype=np.int32)
        used_materials = {index}
        for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
            faces = np.asarray(subset.GetIndicesAttr().Get(time) or [], dtype=np.int64)
            sub_mat = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
            if len(faces) and sub_mat:
                subset_index = material_id(sub_mat.GetPrim())
                mats[np.isin(tri_face, faces)] = subset_index
                used_materials.add(subset_index)

        for used_index in used_materials:
            transform = materials[used_index].uv_transform
            if transform is not None:
                mask = mats == used_index
                uv[mask] = uv[mask] @ transform[:2] + transform[2]

        entry = (pos.astype(np.float32), n.astype(np.float32), uv.astype(np.float32), mats)
        if body >= 0:
            dynamic.append(entry + (np.full(len(pos), body, dtype=np.int32),))
        else:
            static.append(entry)
        mesh_paths.append((str(prim.GetPath()), body, len(pos)))

    def cat(items, i, shape, dtype):
        return np.concatenate([x[i] for x in items]) if items else np.zeros(shape, dtype=dtype)

    lights = Lights()
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.RectLight) or prim.IsA(UsdLux.DiskLight) or prim.IsA(UsdLux.SphereLight):
            if UsdGeom.Imageable(prim).ComputeVisibility(time) == UsdGeom.Tokens.invisible:
                continue
            light = UsdLux.LightAPI(prim)
            m = _matrix(cache.GetLocalToWorldTransform(prim))
            radiance = _light_radiance(light)
            # USD lights emit along local -Z; a scaled light's extent scales with it
            sx, sy, sz = (np.linalg.norm(m[:3, k]) for k in range(3))
            entry = dict(center=m[:3, 3], normal=-m[:3, 2] / sz, radius=0.0)
            if prim.IsA(UsdLux.RectLight):
                rect = UsdLux.RectLight(prim)
                w, h = rect.GetWidthAttr().Get() * 0.5, rect.GetHeightAttr().Get() * 0.5
                entry.update(kind=0, u=m[:3, 0] * w, v=m[:3, 1] * h)
                surface = 4 * w * h * sx * sy
            elif prim.IsA(UsdLux.DiskLight):
                r = UsdLux.DiskLight(prim).GetRadiusAttr().Get()
                entry.update(kind=1, u=m[:3, 0] * r, v=m[:3, 1] * r, radius=r * max(sx, sy))
                surface = np.pi * entry["radius"] ** 2
            else:
                r = UsdLux.SphereLight(prim).GetRadiusAttr().Get() * max(sx, sy, sz)
                entry.update(kind=2, u=np.array([r, 0, 0]), v=np.array([0, r, 0]), radius=r)
                surface = 4 * np.pi * r**2
            if light.GetNormalizeAttr().Get():
                # "normalize": intensity is power-like, divided by the emitting surface area
                radiance = radiance / max(surface, 1e-12)
            if not np.any(radiance > 0):
                continue
            entry["radiance"] = radiance
            entry["diffuse"] = max(0.0, float(light.GetDiffuseAttr().Get()))
            entry["specular"] = max(0.0, float(light.GetSpecularAttr().Get()))
            shaping = UsdLux.ShapingAPI(prim)
            if shaping:
                angle = float(np.clip(shaping.GetShapingConeAngleAttr().Get(time), 0.0, 180.0))
                softness = float(np.clip(shaping.GetShapingConeSoftnessAttr().Get(time), 0.0, 1.0))
                if softness > 0.0 or angle < (180.0 if prim.IsA(UsdLux.SphereLight) else 90.0):
                    entry["cone_angle"] = angle
                    entry["cone_softness"] = softness
            entry["prim_path"] = str(prim.GetPath())
            lights.rects.append(entry)
        elif prim.IsA(UsdLux.DomeLight):
            light = UsdLux.DomeLight(prim)
            lights.dome = tuple(_light_radiance(light))
            lights.dome_texture = (
                textures.get(light.GetTextureFileAttr().Get())
                if light.GetTextureFormatAttr().Get() in ("automatic", "latlong")
                else -1
            )
            lights.dome_from_world = _rigid(_matrix(cache.GetLocalToWorldTransform(prim)))[:3, :3].T
            if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
                # Match Kit's Z-up lat-long lookup: +Z is north, -X is the center
                # meridian, and +Y runs toward increasing texture U.
                z_up_to_lookup = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
                lights.dome_from_world = z_up_to_lookup @ lights.dome_from_world

    s_pos = cat(static, 0, (0, 3, 3), np.float32)
    s_mat = cat(static, 3, (0,), np.int32)
    d_pos = cat(dynamic, 0, (0, 3, 3), np.float32)
    d_mat = cat(dynamic, 3, (0,), np.int32)
    if max_texture_size is None:
        textures.preserve_gloss_detail(materials, lights.dome_texture)
        textures.preserve_diffuse_detail(materials, lights.dome_texture, (s_pos, s_mat), (d_pos, d_mat))

    return RenderScene(
        s_pos=s_pos,
        s_nrm=cat(static, 1, (0, 3, 3), np.float32),
        s_uv=cat(static, 2, (0, 3, 2), np.float32),
        s_mat=s_mat,
        d_pos=d_pos,
        d_nrm=cat(dynamic, 1, (0, 3, 3), np.float32),
        d_uv=cat(dynamic, 2, (0, 3, 2), np.float32),
        d_mat=d_mat,
        d_body=cat(dynamic, 4, (0,), np.int32),
        materials=materials,
        textures=textures.images,
        texture_paths=textures.paths,
        lights=lights,
        mesh_paths=mesh_paths,
        marker_materials=marker_materials,
    )
