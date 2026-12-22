"""Trace camera rays with CUDA compute kernels and Warp's software BVH.

The renderer uploads extracted scene data into GPU buffers and uses ``wp.Mesh``
for ray intersections. This supports compute GPUs such as the A100 and H100.
Each render can produce HDR radiance and shading guides such as albedo, normals,
and depth for the denoising pipeline.

Geometry: three BVHs -- static triangles (built once), dynamic rigid-body triangles (re-posed from
``body_q`` and refit every frame), and the water surface (rebuilt per frame). Lights: UsdLux rect area
lights plus a dome (constant or latitude-longitude texture). Materials: BEHAVIOR's baked VRay maps (diffuse, glossiness,
metalness, normal, reflection), glass/water dielectrics, UsdPreviewSurface metals.

Quality tiers (``preset``), all sharing one shading implementation:

``direct``  rl-tools-style: GGX + Lambert direct lighting from each light's centre with a hard shadow ray,
            constant ambient, one specular continuation (glass refraction / metal mirror). Deterministic.
``probe``   + soft area-light shadows, glossy GGX-sampled reflections and Fresnel-split glass, and diffuse
            global illumination from an irradiance-probe grid baked once per (static) scene by path tracing
            (ambient cubes, DDGI-like invalid-probe rejection). A few spp + optional a-trous denoise.
``pt``      unidirectional path tracer with next-event estimation, Russian roulette, dielectrics; N spp +
            edge-aware a-trous denoiser guided by albedo/normal/depth taken through specular chains.
"""

import math
import time
from contextlib import contextmanager
from functools import cache, lru_cache
from typing import Any

import numpy as np
import warp as wp

from omnigibson.render_backends.warp_renderer import packed_bvh

# Fast (approximate) division/sqrt/transcendentals: ~8% faster, no measurable image change (SSIM/PSNR identical).
wp.set_module_options({"fast_math": True})

PI = wp.constant(math.pi)
# Keep a finite-width lobe at zero authored roughness without widening polished reflections.
MIN_GGX_ALPHA = wp.constant(0.00075)
GEOM_STATIC = wp.constant(0)
GEOM_DYNAMIC = wp.constant(1)
GEOM_WATER = wp.constant(2)
WATER_HISTORY_ID = wp.constant(-2)
MAX_LIGHTS = 64
LIGHT_RECT = wp.constant(0)
LIGHT_DISK = wp.constant(1)
LIGHT_SPHERE = wp.constant(2)
PREVIEW_METALLIC = wp.constant(1)
PREVIEW_SPECULAR = wp.constant(2)
PREVIEW_SPECULAR_RAW = wp.constant(3)
# Measured on Rs_int (RTX 5090): the megakernel is register-bound, so small blocks keep more SMs busy (-11% vs
# 256), and 2-triangle BVH leaves trace ~7% faster than the default 4.
RENDER_BLOCK_DIM = 64
# Keep nearby rays in the same 32-thread CUDA warp to improve traversal locality.
RENDER_TILE_WIDTH = wp.constant(4)
RENDER_TILE_HEIGHT = wp.constant(8)
RENDER_TILE_PIXELS = wp.constant(RENDER_TILE_WIDTH * RENDER_TILE_HEIGHT)
RENDER_MAX_REGISTERS = 80
BVH_LEAF_SIZE = 2


# ----------------------------------------------------------------------------------------------------------
# GPU data
# ----------------------------------------------------------------------------------------------------------


@wp.struct
class Geometry:
    mesh: wp.array(dtype=wp.uint64)  # [static, dynamic, water], 0 = absent
    roots: wp.array2d(dtype=wp.int32)  # Per scene: static and dynamic opaque/glass pairs, then water.
    # per-corner attributes, one array per BVH (corner index = 3 * face + k)
    s_nrm: wp.array(dtype=wp.vec3)
    s_uv: wp.array(dtype=wp.vec2)
    s_mat: wp.array(dtype=wp.int32)
    s_pts: wp.array(dtype=wp.vec3)
    d_nrm: wp.array(dtype=wp.vec3)
    d_uv: wp.array(dtype=wp.vec2)
    d_mat: wp.array(dtype=wp.int32)
    d_body: wp.array(dtype=wp.int32)
    d_pts: wp.array(dtype=wp.vec3)
    w_pts: wp.array(dtype=wp.vec3)
    w_idx: wp.array(dtype=wp.int32)
    w_nrm: wp.array(dtype=wp.vec3)
    water_mat: wp.int32
    s_medium: wp.array(dtype=wp.int32)
    d_medium: wp.array(dtype=wp.int32)
    medium_ior: wp.array(dtype=wp.float32)


@wp.struct
class SceneGeometry:
    base: Geometry
    index: wp.int32


@wp.struct
class PackedGeometry:
    base: Geometry
    packed_nodes: wp.array(dtype=wp.vec4)
    instances: wp.array(dtype=packed_bvh.Instance)
    packed_roots: wp.array(dtype=wp.int32)
    index: wp.int32


@wp.struct
class Materials:
    has_emission: wp.bool
    has_scalar_roughness: wp.bool
    emission: wp.array(dtype=wp.vec3)
    base: wp.array(dtype=wp.vec3)
    albedo_add: wp.array(dtype=wp.float32)
    vray_bitmap: wp.array(dtype=wp.bool)
    preview_workflow: wp.array(dtype=wp.int32)
    rough: wp.array(dtype=wp.float32)
    metal: wp.array(dtype=wp.float32)
    spec: wp.array(dtype=wp.float32)  # VRay reflection intensity I (luminance of the reflection colour)
    tint: wp.array(dtype=wp.vec3)  # reflection colour / I
    r0: wp.array(dtype=wp.float32)  # normal-incidence reflectivity of the coat, ((1 - ior) / (1 + ior))^2
    trans: wp.array(dtype=wp.float32)
    ior: wp.array(dtype=wp.float32)
    parallel_pane: wp.array(dtype=wp.bool)
    thin_walled: wp.array(dtype=wp.bool)
    tex_diffuse: wp.array(dtype=wp.int32)
    tex_gloss: wp.array(dtype=wp.int32)
    tex_metal: wp.array(dtype=wp.int32)
    tex_normal: wp.array(dtype=wp.int32)
    tex_transmission: wp.array(dtype=wp.int32)
    tex_roughness: wp.array(dtype=wp.int32)
    roughness_texture_influence: wp.array(dtype=wp.float32)
    metallic_texture_influence: wp.array(dtype=wp.float32)
    scalar_map_channels: wp.array(dtype=wp.vec2i)
    scalar_map_srgb: wp.array(dtype=wp.vec2i)
    height_bump: wp.array(dtype=wp.bool)
    normal_map_scale: wp.array(dtype=wp.vec2)
    normal_map_srgb: wp.array(dtype=wp.int32)
    adapt_mapped_normal: wp.array(dtype=wp.bool)
    outer_coat_ior: wp.array(dtype=wp.float32)
    tex_refl: wp.array(dtype=wp.int32)
    tex_r0: wp.array(dtype=wp.int32)
    # Negative texture offsets address the separate gray/alpha pool.
    texels: wp.array(dtype=wp.uint32)
    gloss_texels: wp.array(dtype=wp.uint16)
    tex_offset: wp.array(dtype=wp.int32)
    tex_w: wp.array(dtype=wp.int32)
    tex_h: wp.array(dtype=wp.int32)
    srgb_lut: wp.array(dtype=wp.float32)


@wp.struct
class LightRange:
    """Scene-local indices into the shared emitter and sampling buffers."""

    start: wp.int32
    count: wp.int32
    max_luminance: wp.float32
    has_lobe_control: wp.bool
    has_cones: wp.bool
    proposal_start: wp.int32
    proposal_origin: wp.vec3
    proposal_cell: wp.float32
    proposal_shape: wp.vec3i


@wp.struct
class LightSet:
    region: LightRange
    regions: wp.array(dtype=LightRange)
    kind: wp.array(dtype=wp.int32)  # LIGHT_RECT / LIGHT_DISK / LIGHT_SPHERE
    center: wp.array(dtype=wp.vec3)
    u: wp.array(dtype=wp.vec3)  # half extent vectors (rect), radius-scaled axes (disk)
    v: wp.array(dtype=wp.vec3)
    normal: wp.array(dtype=wp.vec3)  # emission direction (rect, disk; one-sided)
    radius: wp.array(dtype=wp.float32)  # disk, sphere
    radiance: wp.array(dtype=wp.vec3)
    lobe_scale: wp.array(dtype=wp.vec2)
    cone: wp.array(dtype=wp.vec4)
    area: wp.array(dtype=wp.float32)  # sampled area: rect, disk, and a sphere's facing disk (pi r^2)
    power: wp.array(dtype=wp.float32)  # luminance x area, for light selection
    dome: wp.vec3
    dome_texture: wp.int32
    dome_from_world: wp.mat33
    ambient: wp.vec3  # constant ambient radiance for the 'direct' preset
    proposal_probability: wp.array(dtype=wp.float32)
    proposal_alias: wp.array(dtype=wp.int32)
    proposal_pdf: wp.array(dtype=wp.float32)


@wp.struct
class ProbeGrid:
    enabled: wp.int32
    origin: wp.vec3
    cell: wp.float32
    nx: wp.int32
    ny: wp.int32
    nz: wp.int32
    cube: wp.array(dtype=wp.vec3)  # 6 per probe (+x,-x,+y,-y,+z,-z), outgoing radiance of a white lambertian
    valid: wp.array(dtype=wp.float32)


@wp.struct
class Settings:
    primary_bodies: wp.array3d(dtype=wp.int32)
    scene_indices: wp.array(dtype=wp.int32)
    clear_surface_guides: wp.bool
    water_receiver_guides: wp.bool
    max_opaque_bounces: wp.int32
    spp: wp.int32
    early_roulette: wp.int32
    polished_light_hits: wp.int32
    ambient_fill: wp.float32
    marker_material: wp.array(dtype=wp.bool)
    third_bounce_survival: wp.float32
    optical_bounce_survival: wp.float32
    mirror_guides: wp.int32
    reflection_history: wp.int32
    moved_bodies: wp.array(dtype=wp.bool)
    motion_body_offsets: wp.array(dtype=wp.int32)
    motion_body_stride: int
    max_depth: wp.int32
    soft_shadows: wp.int32  # 0: light centre, 1: stochastic point on the light, n>=2: n x n fixed grid
    indirect: wp.int32  # 0: constant ambient, 1: probe grid, 2: path traced
    glossy_sampling: wp.int32  # 0: mirror reflections, 1: GGX-sampled
    seed: wp.int32
    share_camera_seed: wp.bool
    exposure: wp.float32
    lights_visible: wp.int32
    clamp: wp.float32  # per-sample luminance clamp (fireflies)
    indirect_water_limit: wp.float32
    nested_media: wp.bool
    light_samples: wp.int32  # 0: every light at every vertex; k >= 1: k power-weighted light picks
    light_samples_bounce: wp.int32  # the same after the first diffuse/glossy vertex (indirect light)


@wp.struct
class Hit:
    t: wp.float32
    geom: wp.int32
    face: wp.int32
    u: wp.float32
    v: wp.float32


@wp.struct
class Surface:
    p: wp.vec3
    ng: wp.vec3  # geometric normal, facing the incoming ray
    n: wp.vec3  # shading normal, facing the incoming ray
    front: wp.int32  # 1 if the ray hit the outward side
    preview_workflow: wp.int32
    albedo: wp.vec3
    rough: wp.float32
    metal: wp.float32
    spec: wp.float32
    tint: wp.vec3
    r0: wp.float32
    trans: wp.float32
    ior: wp.float32
    coat_ior: wp.float32
    outer_coat: wp.float32
    delta_direct: wp.int32
    trace_refraction: wp.bool
    focus_rectangle_light: wp.bool
    diffuse_normalization: float


# ----------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------


@wp.func
def unpack_rgba(c: wp.uint32, mat: Materials, srgb: wp.int32) -> wp.vec4:
    r = wp.int32(c & wp.uint32(255))
    g = wp.int32((c >> wp.uint32(8)) & wp.uint32(255))
    b = wp.int32((c >> wp.uint32(16)) & wp.uint32(255))
    a = wp.int32((c >> wp.uint32(24)) & wp.uint32(255))
    if srgb != 0:
        return wp.vec4(mat.srgb_lut[r], mat.srgb_lut[g], mat.srgb_lut[b], wp.float32(a) / 255.0)
    return wp.vec4(wp.float32(r) / 255.0, wp.float32(g) / 255.0, wp.float32(b) / 255.0, wp.float32(a) / 255.0)


@wp.func
def texture_coordinates(mat: Materials, tex: wp.int32, uv: wp.vec2):
    w = mat.tex_w[tex]
    h = mat.tex_h[tex]
    x = (uv[0] - wp.floor(uv[0])) * wp.float32(w) - 0.5
    y = (1.0 - (uv[1] - wp.floor(uv[1]))) * wp.float32(h) - 0.5
    x0f = wp.floor(x)
    y0f = wp.floor(y)
    fx = x - x0f
    fy = y - y0f
    x0 = wp.int32(x0f)
    y0 = wp.int32(y0f)
    x0 = wp.where(x0 < 0, x0 + w, x0)
    y0 = wp.where(y0 < 0, y0 + h, y0)
    x1 = wp.where(x0 + 1 == w, 0, x0 + 1)
    y1 = wp.where(y0 + 1 == h, 0, y0 + 1)
    return y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1, fx, fy


@wp.func
def sample_tex(mat: Materials, tex: wp.int32, uv: wp.vec2, srgb: wp.int32) -> wp.vec4:
    """Bilinear, repeat-wrapped lookup (V flipped for USD bottom-left coordinates)."""
    t00, t10, t01, t11, fx, fy = texture_coordinates(mat, tex, uv)
    off = mat.tex_offset[tex]
    c00 = unpack_rgba(mat.texels[off + t00], mat, srgb)
    c10 = unpack_rgba(mat.texels[off + t10], mat, srgb)
    c01 = unpack_rgba(mat.texels[off + t01], mat, srgb)
    c11 = unpack_rgba(mat.texels[off + t11], mat, srgb)
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


@wp.func
def gloss_texel(mat: Materials, address: wp.int32) -> wp.vec2:
    texel = wp.uint32(mat.gloss_texels[address])
    gray = wp.int32(texel & wp.uint32(255))
    alpha = wp.int32(texel >> wp.uint32(8))
    return wp.vec2(mat.srgb_lut[gray], wp.float32(alpha) / 255.0)


@wp.func
def sample_gloss(mat: Materials, tex: wp.int32, uv: wp.vec2) -> wp.vec4:
    off = mat.tex_offset[tex]
    if off >= 0:
        return sample_tex(mat, tex, uv, 1)
    t00, t10, t01, t11, fx, fy = texture_coordinates(mat, tex, uv)
    off = -off - 1
    c00 = gloss_texel(mat, off + t00)
    c10 = gloss_texel(mat, off + t10)
    c01 = gloss_texel(mat, off + t01)
    c11 = gloss_texel(mat, off + t11)
    gray_alpha = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy
    return wp.vec4(gray_alpha[0], gray_alpha[0], gray_alpha[0], gray_alpha[1])


@wp.func
def bump_texel_height(mats: Materials, address: wp.int32) -> wp.float32:
    rgba = mats.texels[address]
    r = mats.srgb_lut[wp.int32(rgba & wp.uint32(255))]
    g = mats.srgb_lut[wp.int32((rgba >> wp.uint32(8)) & wp.uint32(255))]
    b = mats.srgb_lut[wp.int32((rgba >> wp.uint32(16)) & wp.uint32(255))]
    return (r + g + b) / 3.0


@wp.func
def bump_height_gradient(mats: Materials, tex: wp.int32, uv: wp.vec2) -> wp.vec2:
    """Reuse the four central texels shared by the U and V height differences."""
    w, h = mats.tex_w[tex], mats.tex_h[tex]
    off = mats.tex_offset[tex]
    x = (uv[0] - wp.floor(uv[0])) * wp.float32(w)
    y = (uv[1] - wp.floor(uv[1])) * wp.float32(h)
    x0, y0 = int(x), int(y)
    u, v = x - wp.float32(x0), y - wp.float32(y0)
    x0 = wp.where(x0 == w, 0, x0)
    y0 = wp.where(y0 == h, 0, y0)
    u = u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
    v = v * v * v * (v * (v * 6.0 - 15.0) + 10.0)
    xm = wp.where(x0 > 0, x0 - 1, w - 1)
    x1 = wp.where(x0 + 1 == w, 0, x0 + 1)
    x2 = wp.where(x1 + 1 == w, 0, x1 + 1)
    ym = wp.where(y0 > 0, y0 - 1, h - 1)
    y1 = wp.where(y0 + 1 == h, 0, y0 + 1)
    y2 = wp.where(y1 + 1 == h, 0, y1 + 1)
    row_m = off + (h - 1 - ym) * w
    row_0 = off + (h - 1 - y0) * w
    row_1 = off + (h - 1 - y1) * w
    row_2 = off + (h - 1 - y2) * w
    middle_00 = bump_texel_height(mats, row_0 + x0)
    middle_10 = bump_texel_height(mats, row_0 + x1)
    middle_01 = bump_texel_height(mats, row_1 + x0)
    middle_11 = bump_texel_height(mats, row_1 + x1)
    dx0 = wp.lerp(middle_10 - bump_texel_height(mats, row_0 + xm), bump_texel_height(mats, row_0 + x2) - middle_00, u)
    dx1 = wp.lerp(middle_11 - bump_texel_height(mats, row_1 + xm), bump_texel_height(mats, row_1 + x2) - middle_01, u)
    dy0 = wp.lerp(middle_01 - bump_texel_height(mats, row_m + x0), middle_11 - bump_texel_height(mats, row_m + x1), u)
    dy1 = wp.lerp(bump_texel_height(mats, row_2 + x0) - middle_00, bump_texel_height(mats, row_2 + x1) - middle_10, u)
    return wp.vec2(wp.lerp(dx0, dx1, v), wp.lerp(dy0, dy1, v))


@wp.func
def sample_dome(lights: LightSet, mats: Materials, direction: wp.vec3) -> wp.vec3:
    if lights.dome_texture < 0:
        return lights.dome
    local = lights.dome_from_world * direction
    u = 0.5 - wp.atan2(local[0], local[2]) * (0.5 / wp.pi)
    v = 0.5 + wp.asin(wp.clamp(local[1], -1.0, 1.0)) / wp.pi
    # Longitude wraps, but the two latitude poles must not blend into each other.
    half_texel = 0.5 / wp.float32(mats.tex_h[lights.dome_texture])
    color = sample_tex(mats, lights.dome_texture, wp.vec2(u, wp.clamp(v, half_texel, 1.0 - half_texel)), 1)
    return wp.cw_mul(lights.dome, wp.vec3(color[0], color[1], color[2]))


@wp.func
def reflect(d: wp.vec3, n: wp.vec3) -> wp.vec3:
    return d - n * (2.0 * wp.dot(d, n))


@wp.func
def luminance(c: wp.vec3) -> wp.float32:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


@wp.func
def onb_u(n: wp.vec3) -> wp.vec3:
    s = wp.where(n[2] >= 0.0, 1.0, -1.0)
    a = -1.0 / (s + n[2])
    b = n[0] * n[1] * a
    return wp.vec3(1.0 + s * n[0] * n[0] * a, s * b, -s * n[0])


@wp.func
def onb_v(n: wp.vec3) -> wp.vec3:
    s = wp.where(n[2] >= 0.0, 1.0, -1.0)
    a = -1.0 / (s + n[2])
    b = n[0] * n[1] * a
    return wp.vec3(b, s + n[1] * n[1] * a, -n[1])


@wp.func
def cosine_dir(n: wp.vec3, r1: wp.float32, r2: wp.float32) -> wp.vec3:
    phi = 2.0 * PI * r1
    sr = wp.sqrt(r2)
    return wp.normalize(onb_u(n) * (wp.cos(phi) * sr) + onb_v(n) * (wp.sin(phi) * sr) + n * wp.sqrt(1.0 - r2))


@wp.func
def ggx_sample_h(n: wp.vec3, alpha: wp.float32, r1: wp.float32, r2: wp.float32) -> wp.vec3:
    phi = 2.0 * PI * r1
    complement = 1.0 - r2
    tangent_squared = alpha * alpha * r2
    denom = complement + tangent_squared
    cos_t = wp.sqrt(complement / denom)
    # Computing the sine from the cosine loses precision for narrow lobes.
    sin_t = wp.sqrt(tangent_squared / denom)
    return wp.normalize(onb_u(n) * (wp.cos(phi) * sin_t) + onb_v(n) * (wp.sin(phi) * sin_t) + n * cos_t)


@wp.func
def visible_ggx_half(n: wp.vec3, wo: wp.vec3, alpha: float, r1: float, r2: float) -> wp.vec3:
    # Sample the spherical cap of the stretched view vector (Dupuy and Benyoub, 2023).
    u = onb_u(n)
    v = onb_v(n)
    view = wp.normalize(wp.vec3(alpha * wp.dot(wo, u), alpha * wp.dot(wo, v), wp.dot(wo, n)))
    z = 1.0 - (1.0 + view[2]) * r2
    radius = wp.sqrt(wp.max(0.0, 1.0 - z * z))
    phi = 2.0 * PI * r1
    half = wp.vec3(radius * wp.cos(phi), radius * wp.sin(phi), z) + view
    return wp.normalize(alpha * half[0] * u + alpha * half[1] * v + wp.max(0.0, half[2]) * n)


@wp.func
def ggx_d(ndh: wp.float32, alpha: wp.float32) -> wp.float32:
    a2 = alpha * alpha
    cosine_squared = wp.min(ndh * ndh, 1.0)
    # Keep the sharp lobe's peak consistent with the half-vector sampler.
    d = (1.0 - cosine_squared) + a2 * cosine_squared
    return a2 / (PI * d * d)


@wp.func
def smith_g1(ndx: wp.float32, alpha: wp.float32) -> wp.float32:
    a2 = alpha * alpha
    return 2.0 * ndx / (ndx + wp.sqrt(a2 + (1.0 - a2) * ndx * ndx) + 1.0e-7)


@wp.func
def fresnel_schlick(f0: wp.vec3, cos_t: wp.float32) -> wp.vec3:
    m = wp.pow(wp.clamp(1.0 - cos_t, 0.0, 1.0), 5.0)
    return f0 + (wp.vec3(1.0) - f0) * m


@wp.func
def fresnel_dielectric(cos_i: wp.float32, eta: wp.float32) -> wp.float32:
    """Unpolarised Fresnel reflectance; eta = n_t / n_i."""
    c = wp.abs(cos_i)
    g2 = eta * eta - 1.0 + c * c
    if g2 < 0.0:
        return 1.0
    g = wp.sqrt(g2)
    a = (g - c) / (g + c)
    b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0)
    return 0.5 * a * a * (1.0 + b * b)


@wp.func
def coat_weight(s: Surface, cos_t: wp.float32) -> wp.float32:
    """VRayMtl's reflection layer weight: color_custom_curve_layer(R0 * I, I) (see vray_materials.mdl)."""
    return s.spec * (s.r0 + (1.0 - s.r0) * wp.pow(wp.clamp(1.0 - cos_t, 0.0, 1.0), 5.0))


@wp.func
def glossy_reflectance(s: Surface, cos_t: wp.float32) -> wp.vec3:
    """Albedo of the two GGX lobes: the tinted reflection coat plus the metallic base (tinted by diffuse)."""
    if s.preview_workflow >= PREVIEW_SPECULAR:
        return fresnel_schlick(s.tint, cos_t)
    w = coat_weight(s, cos_t)
    if s.preview_workflow == PREVIEW_METALLIC:
        # Preview Surface interpolates dielectric Fresnel with the metal's constant albedo reflectance.
        return s.albedo * s.metal + wp.vec3(w * (1.0 - s.metal))
    return s.tint * w + s.albedo * ((1.0 - w) * s.metal)


@wp.func
def diffuse_reflectance(s: Surface, cos_t: wp.float32) -> wp.vec3:
    if s.preview_workflow >= PREVIEW_SPECULAR:
        return wp.cw_mul(s.albedo, wp.vec3(1.0) - fresnel_schlick(s.tint, cos_t)) * (1.0 - s.trans)
    w = coat_weight(s, cos_t)
    return s.albedo * ((1.0 - w) * (1.0 - s.metal) * (1.0 - s.trans))


@wp.func
def keep_reflection_above_surface(n: wp.vec3, ng: wp.vec3, wo: wp.vec3) -> wp.vec3:
    n_view = wp.dot(n, wo)
    n_geom = wp.dot(n, ng)
    target = wp.dot(wo, ng) + 0.01
    c = 2.0 * n_view * n_geom - target
    if c >= 0.0:
        return n
    # Move along the gradient of the reflected direction's height, then solve
    # the quadratic for the step that puts the reflection above the surface.
    slope = ng * n_view + wo * n_geom
    a = 2.0 * wp.dot(slope, wo) * wp.dot(slope, ng) - target * wp.dot(slope, slope)
    b = 2.0 * (wp.dot(slope, wo) * n_geom + wp.dot(slope, ng) * n_view - target * wp.dot(slope, n))
    discriminant = b * b - 4.0 * a * c
    if discriminant >= 0.0:
        denominator = b + wp.sqrt(discriminant)
        if denominator > 1.0e-8:
            return wp.normalize(n + slope * (-2.0 * c / denominator))
    return wp.normalize(wo + ng)


@wp.func
def clipped_cosine_sample(n: wp.vec3, ng: wp.vec3, r1: float, r2: float) -> wp.vec3:
    # Cosine-weighted directions project uniformly onto a disk around n.
    # The geometry horizon cuts one half into an ellipse with minor radius cos(tilt).
    alignment = wp.clamp(wp.dot(n, ng), 0.0, 1.0)
    wide_probability = 1.0 / (1.0 + alignment)
    radius = wp.sqrt(r2)
    axis = wp.normalize(wp.cross(ng, n))
    toward_below = wp.cross(axis, n)
    angle = float(0.0)
    side_scale = float(-1.0)
    if r1 < wide_probability:
        angle = PI * r1 / wide_probability
    else:
        angle = PI * (r1 - wide_probability) / (1.0 - wide_probability)
        side_scale = alignment
    x = radius * wp.cos(angle)
    y = radius * wp.sin(angle) * side_scale
    z = wp.sqrt(wp.max(0.0, 1.0 - x * x - y * y))
    return axis * x + toward_below * y + n * z


@wp.func
def eval_brdf_cos(
    s: Surface,
    wo: wp.vec3,
    wi: wp.vec3,
    omit_sharp: wp.int32,
    diffuse_scale: wp.float32 = 1.0,
    specular_scale: wp.float32 = 1.0,
) -> wp.vec3:
    """Evaluate the tinted base and the optional broad dielectric coat, times cos(theta_i)."""
    ndl = wp.dot(s.n, wi)
    ndv = wp.dot(s.n, wo)
    if ndl <= 0.0 or ndv <= 0.0 or wp.dot(s.ng, wi) <= 0.0:
        return wp.vec3(0.0)
    sharp = wp.vec3(0.0)
    h = wp.normalize(wi + wo)
    vdh = wp.clamp(wp.dot(wo, h), 0.0, 1.0)
    if omit_sharp == 0:
        ndh = wp.max(wp.dot(s.n, h), 0.0)
        alpha = wp.max(s.rough * s.rough, MIN_GGX_ALPHA)
        dg = ggx_d(ndh, alpha) * smith_g1(ndl, alpha) * smith_g1(ndv, alpha) / (4.0 * ndl * ndv + 1.0e-6)
        sharp = glossy_reflectance(s, ndv) * (dg * specular_scale)
    diffuse = diffuse_reflectance(s, ndv) * diffuse_scale / PI
    if s.diffuse_normalization > 1.0:
        diffuse *= s.diffuse_normalization
    base = (sharp + diffuse) * ndl
    if s.outer_coat > 0.0:
        # MDL weights the glossy coat by the half vector and attenuates the base
        # using the larger of the incident and outgoing Fresnel reflectances.
        coat = (ndl / PI) / ((1.0 + ndl) * (1.0 + ndv))
        base_attenuation = 1.0 - wp.max(s.outer_coat, fresnel_dielectric(ndl, s.coat_ior))
        return base * base_attenuation + wp.vec3(coat * fresnel_dielectric(vdh, s.coat_ior) * specular_scale)
    return base


# ----------------------------------------------------------------------------------------------------------
# tracing
# ----------------------------------------------------------------------------------------------------------


@wp.func
def trace(geo: Geometry, o: wp.vec3, d: wp.vec3, tmax: wp.float32) -> Hit:
    hit = Hit()
    hit.t = tmax
    hit.geom = -1
    for g in range(3):
        mid = geo.mesh[g]
        if mid != wp.uint64(0):
            q = wp.mesh_query_ray(mid, o, d, hit.t)
            if q.result and q.t < hit.t:
                hit.t = q.t
                hit.geom = g
                hit.face = q.face
                hit.u = q.u
                hit.v = q.v
    return hit


@wp.func
def trace_camera(geo: Geometry, index: int, o: wp.vec3, d: wp.vec3, tmax: float) -> Hit:
    if index == 0:
        return trace(geo, o, d, tmax)
    # Check the shared stage and this camera's scene. Warp treats a missing root (-1) as the entire tree.
    hit = Hit()
    hit.t = tmax
    hit.geom = -1
    for i in range(2 * geo.roots.shape[1]):
        column = i // 2
        slot = wp.where(i % 2 == 0, 0, index)
        root = geo.roots[slot, column]
        if root >= 0:
            group = column // 2
            q = wp.mesh_query_ray(geo.mesh[group], o, d, hit.t, root)
            if q.result and q.t < hit.t:
                hit.t = q.t
                hit.geom = group
                hit.face = q.face
                hit.u = q.u
                hit.v = q.v
    return hit


@wp.func
def trace_scene(scene: SceneGeometry, o: wp.vec3, d: wp.vec3, tmax: float) -> Hit:
    return trace_camera(scene.base, scene.index, o, d, tmax)


@wp.func
def trace_static_mesh(geo: Geometry, o: wp.vec3, d: wp.vec3, tmax: wp.float32) -> Hit:
    hit = Hit()
    hit.t = tmax
    hit.geom = -1
    q = wp.mesh_query_ray(geo.mesh[GEOM_STATIC], o, d, tmax)
    if q.result and q.t < tmax:
        hit.t = q.t
        hit.geom = GEOM_STATIC
        hit.face = q.face
        hit.u = q.u
        hit.v = q.v
    return hit


@wp.func
def trace_dynamic_mesh(geo: Geometry, o: wp.vec3, d: wp.vec3, tmax: wp.float32, root: int = -1) -> Hit:
    hit = Hit()
    hit.t = tmax
    hit.geom = -1
    q = wp.mesh_query_ray(geo.mesh[GEOM_DYNAMIC], o, d, tmax, root)
    if q.result and q.t < tmax:
        hit.t = q.t
        hit.geom = GEOM_DYNAMIC
        hit.face = q.face
        hit.u = q.u
        hit.v = q.v
    return hit


@wp.func
def trace_packed(geo: PackedGeometry, o: wp.vec3, d: wp.vec3, tmax: wp.float32) -> Hit:
    result = packed_bvh.query(
        geo.packed_nodes, geo.packed_roots[geo.index], geo.instances, geo.base.d_pts, o, d, tmax, False
    )
    hit = Hit()
    hit.t = result[0]
    hit.u = result[1]
    hit.v = result[2]
    hit.face = packed_bvh.face_id(result[3])
    # Resolve coincident surfaces using the original tree's face ordering.
    if hit.face == -2:
        root = wp.where(geo.index == 0, -1, geo.base.roots[geo.index, 2])
        return trace_dynamic_mesh(geo.base, o, d, tmax, root)
    hit.geom = wp.where(hit.face >= 0, GEOM_DYNAMIC, -1)
    return hit


@wp.func
def trace_static_and_dynamic(geo: Geometry, o: wp.vec3, d: wp.vec3, tmax: wp.float32) -> Hit:
    hit = trace_static_mesh(geo, o, d, tmax)
    q = wp.mesh_query_ray(geo.mesh[GEOM_DYNAMIC], o, d, hit.t)
    if q.result and q.t < hit.t:
        hit.t = q.t
        hit.geom = GEOM_DYNAMIC
        hit.face = q.face
        hit.u = q.u
        hit.v = q.v
    return hit


@wp.func_native("return nextafterf(value, 3.402823466e38F);")
def next_trace_distance(value: wp.float32) -> wp.float32: ...


@wp.func
def trace_dynamic_and_static(geo: Geometry, o: wp.vec3, d: wp.vec3, tmax: wp.float32) -> Hit:
    hit = trace_dynamic_mesh(geo, o, d, tmax)
    # The query's upper bound is exclusive. Include equal-distance static hits so they still win ties.
    cutoff = hit.t if hit.geom < 0 else next_trace_distance(hit.t)
    q = wp.mesh_query_ray(geo.mesh[GEOM_STATIC], o, d, cutoff)
    if q.result and q.t <= hit.t and q.t < tmax:
        hit.t = q.t
        hit.geom = GEOM_STATIC
        hit.face = q.face
        hit.u = q.u
        hit.v = q.v
    return hit


@wp.func
def trace_dynamic_and_water(geo: Geometry, o: wp.vec3, d: wp.vec3, tmax: wp.float32) -> Hit:
    hit = trace_dynamic_mesh(geo, o, d, tmax)
    q = wp.mesh_query_ray(geo.mesh[GEOM_WATER], o, d, hit.t)
    if q.result and q.t < hit.t:
        hit.t = q.t
        hit.geom = GEOM_WATER
        hit.face = q.face
        hit.u = q.u
        hit.v = q.v
    return hit


@wp.func
def corner_pts(geo: Geometry, geom: wp.int32, face: wp.int32, k: wp.int32) -> wp.vec3:
    if geom == GEOM_STATIC:
        return geo.s_pts[3 * face + k]
    if geom == GEOM_DYNAMIC:
        return geo.d_pts[3 * face + k]
    return geo.w_pts[geo.w_idx[3 * face + k]]


@wp.func
def material_of(geo: Geometry, hit: Hit) -> wp.int32:
    if hit.geom == GEOM_STATIC:
        return geo.s_mat[hit.face]
    if hit.geom == GEOM_DYNAMIC:
        return geo.d_mat[hit.face]
    return geo.water_mat


@wp.func
def transmittance_of(geo: Geometry, mats: Materials, hit: Hit) -> wp.float32:
    return mats.trans[material_of(geo, hit)]


@wp.func
def sample_transmission_texture(mats: Materials, texture: wp.int32, uv: wp.vec2) -> wp.vec3:
    color = sample_tex(mats, texture, uv, 1)
    return wp.vec3(color[0], color[1], color[2])


@wp.func
def sample_glass_roughness(mats: Materials, m: wp.int32, texture: wp.int32, uv: wp.vec2) -> wp.float32:
    color = sample_tex(mats, texture, uv, 1)
    map_roughness = wp.max(color[0], wp.max(color[1], color[2]))
    return wp.lerp(mats.rough[m], map_roughness, mats.roughness_texture_influence[m])


# Keep the same rounding when CUDA specializes the tracer for different camera and light layouts.
# A tiny change in the normal can send a reflected or refracted ray to a different surface.
@wp.func_native("return sqrtf(fmaf(z, z, fmaf(x, x, y * y)));")
def _normal_length(x: float, y: float, z: float) -> float: ...


@wp.func
def shade_surface(geo: Geometry, mats: Materials, hit: Hit, o: wp.vec3, d: wp.vec3) -> Surface:
    s = Surface()
    w0 = hit.u
    w1 = hit.v
    w2 = 1.0 - hit.u - hit.v
    p0 = corner_pts(geo, hit.geom, hit.face, 0)
    p1 = corner_pts(geo, hit.geom, hit.face, 1)
    p2 = corner_pts(geo, hit.geom, hit.face, 2)
    s.p = p0 * w0 + p1 * w1 + p2 * w2
    ng = wp.cross(p1 - p0, p2 - p0)
    ngl = wp.length(ng)
    if ngl > 0.0:
        ng = ng / ngl
    else:
        ng = -d
    uv = wp.vec2(0.0)
    n = ng
    m = wp.int32(0)
    if hit.geom == GEOM_STATIC:
        c = 3 * hit.face
        n = geo.s_nrm[c] * w0 + geo.s_nrm[c + 1] * w1 + geo.s_nrm[c + 2] * w2
        uv = geo.s_uv[c] * w0 + geo.s_uv[c + 1] * w1 + geo.s_uv[c + 2] * w2
        m = geo.s_mat[hit.face]
    elif hit.geom == GEOM_DYNAMIC:
        c = 3 * hit.face
        n = geo.d_nrm[c] * w0 + geo.d_nrm[c + 1] * w1 + geo.d_nrm[c + 2] * w2
        uv = geo.d_uv[c] * w0 + geo.d_uv[c + 1] * w1 + geo.d_uv[c + 2] * w2
        m = geo.d_mat[hit.face]
    else:
        i0 = geo.w_idx[3 * hit.face]
        i1 = geo.w_idx[3 * hit.face + 1]
        i2 = geo.w_idx[3 * hit.face + 2]
        n = geo.w_nrm[i0] * w0 + geo.w_nrm[i1] * w1 + geo.w_nrm[i2] * w2
        m = geo.water_mat
    nl = _normal_length(n[0], n[1], n[2])
    if nl > 1.0e-6:
        n = n / nl
    else:
        n = ng
    # keep the interpolated normal on the same side as the geometric one
    if wp.dot(n, ng) < 0.0:
        n = -n

    s.front = wp.where(wp.dot(ng, d) < 0.0, 1, 0)
    albedo = mats.base[m]
    vray_bitmap = mats.vray_bitmap[m]
    rough = mats.rough[m]
    metal = mats.metal[m]
    spec = mats.spec[m]
    td = mats.tex_diffuse[m]
    if td >= 0:
        tc = sample_tex(mats, td, uv, 1)
        diffuse = wp.vec3(tc[0], tc[1], tc[2])
        if vray_bitmap:
            # VRayBitmap offsets linear RGB before multiplying by the sampled alpha.
            diffuse = wp.max(diffuse + wp.vec3(mats.albedo_add[m]), wp.vec3(0.0)) * tc[3]
        albedo = wp.cw_mul(albedo, diffuse)
    if mats.trans[m] > 0.5:
        tt = mats.tex_transmission[m]
        if tt >= 0:
            albedo = sample_transmission_texture(mats, tt, uv)
        rough_map = mats.tex_roughness[m]
        if rough_map >= 0:
            rough = sample_glass_roughness(mats, m, rough_map, uv)
    elif mats.has_scalar_roughness:
        rough_map = mats.tex_roughness[m]
        if rough_map >= 0:
            channel = mats.scalar_map_channels[m][0]
            if channel >= 0:
                value = sample_tex(mats, rough_map, uv, mats.scalar_map_srgb[m][0])[channel]
                rough = wp.lerp(rough, value, mats.roughness_texture_influence[m])
    tg = mats.tex_gloss[m]
    if tg >= 0:
        tc_gloss = sample_gloss(mats, tg, uv)
        gloss = tc_gloss[0]
        if vray_bitmap:
            gloss = (tc_gloss[0] + tc_gloss[1] + tc_gloss[2]) * tc_gloss[3] / 3.0
        rough = 1.0 - gloss
    tm = mats.tex_metal[m]
    if tm >= 0:
        if vray_bitmap:
            tc_metal = sample_tex(mats, tm, uv, 1)
            metal = (tc_metal[0] + tc_metal[1] + tc_metal[2]) * tc_metal[3] / 3.0
        else:
            channel = mats.scalar_map_channels[m][1]
            if channel >= 0:
                value = sample_tex(mats, tm, uv, mats.scalar_map_srgb[m][1])[channel]
                metal = wp.lerp(metal, value, mats.metallic_texture_influence[m])
            else:
                metal = sample_tex(mats, tm, uv, 1)[0]
    tint = mats.tint[m]
    s.preview_workflow = mats.preview_workflow[m]
    tr = mats.tex_refl[m]
    if tr >= 0:
        rc = sample_tex(mats, tr, uv, wp.int32(s.preview_workflow != PREVIEW_SPECULAR_RAW))
        rcol = wp.vec3(rc[0], rc[1], rc[2])
        if vray_bitmap:
            rcol *= rc[3]
        # VRayMtl uses the luminance for its layer weight and the RGB for the lobe tint.
        spec = luminance(rcol)
        tint = rcol
    r0 = mats.r0[m]
    tr0 = mats.tex_r0[m]
    if tr0 >= 0:
        r0 = sample_tex(mats, tr0, uv, 0)[0]
    tn = mats.tex_normal[m]
    if tn >= 0 and hit.geom != GEOM_WATER:
        # per-triangle tangent frame from UV derivatives
        c = 3 * hit.face
        uv0 = wp.vec2(0.0)
        uv1 = wp.vec2(0.0)
        uv2 = wp.vec2(0.0)
        if hit.geom == GEOM_STATIC:
            uv0 = geo.s_uv[c]
            uv1 = geo.s_uv[c + 1]
            uv2 = geo.s_uv[c + 2]
        else:
            uv0 = geo.d_uv[c]
            uv1 = geo.d_uv[c + 1]
            uv2 = geo.d_uv[c + 2]
        e1 = p1 - p0
        e2 = p2 - p0
        du1 = uv1[0] - uv0[0]
        dv1 = uv1[1] - uv0[1]
        du2 = uv2[0] - uv0[0]
        dv2 = uv2[1] - uv0[1]
        det = du1 * dv2 - du2 * dv1
        if wp.abs(det) > 1.0e-12:
            tangent = (e1 * dv2 - e2 * dv1) / det
            tangent = tangent - n * wp.dot(n, tangent)
            tl = wp.length(tangent)
            if tl > 1.0e-8:
                tangent = tangent / tl
                bitangent = wp.cross(n, tangent) * wp.where(det < 0.0, -1.0, 1.0)
                if mats.height_bump[m]:
                    gradient = bump_height_gradient(mats, tn, uv)
                    # VRayBitmap_bump's default height gradient strength is 10.
                    tsn = wp.vec3(-10.0 * gradient[0], -10.0 * gradient[1], 1.0)
                else:
                    tc = sample_tex(mats, tn, uv, mats.normal_map_srgb[m])
                    scale = mats.normal_map_scale[m]
                    tsn = wp.vec3((tc[0] * 2.0 - 1.0) * scale[0], (tc[1] * 2.0 - 1.0) * scale[1], tc[2] * 2.0 - 1.0)
                pn = wp.normalize(tangent * tsn[0] + bitangent * tsn[1] + n * wp.max(tsn[2], 0.05))
                if wp.dot(pn, ng) > 0.05:
                    n = pn

    # face the incoming ray
    if s.front == 0:
        ng = -ng
        n = -n
    view_cos = wp.dot(n, -d)
    if view_cos < 0.01:
        # Project along the geometric normal far enough to face the viewer. Without the
        # denominator, smoothed normals can remain back-facing at grazing angles and shade black.
        n = wp.normalize(n + ng * ((0.01 - view_cos) / wp.max(wp.dot(ng, -d), 1.0e-6)))
    s.diffuse_normalization = 1.0
    if tn >= 0 and mats.adapt_mapped_normal[m]:
        n = keep_reflection_above_surface(n, ng, -d)
        alignment = wp.clamp(wp.dot(n, ng), 0.0, 1.0)
        if alignment < 0.999:
            s.diffuse_normalization = 2.0 / (1.0 + alignment)
    s.ng = ng
    s.n = n
    s.albedo = albedo
    s.rough = wp.where(mats.trans[m] > 0.5, rough, wp.clamp(rough, 0.02, 1.0))
    s.metal = wp.clamp(metal, 0.0, 1.0)
    s.spec = wp.clamp(spec, 0.0, 1.0)
    s.tint = tint
    s.r0 = wp.clamp(r0, 0.0, 1.0)
    s.trans = mats.trans[m]
    s.ior = mats.ior[m]
    coat_ior = mats.outer_coat_ior[m]
    s.coat_ior = coat_ior
    if coat_ior > 0.0:
        s.outer_coat = fresnel_dielectric(wp.clamp(wp.dot(n, -d), 0.0, 1.0), coat_ior)
    return s


@wp.kernel(enable_backward=False)
def cache_scene_roots(mesh: wp.array(dtype=wp.uint64), roots: wp.array2d(dtype=wp.int32)):
    scene, index = wp.tid()
    mid = mesh[index // 2]
    root = int(-1)
    if mid != wp.uint64(0):
        root = wp.mesh_get_group_root(mid, 2 * scene + index % 2)
    roots[scene, index] = root


@wp.func
def shadow_transmittance(
    geo: PackedGeometry, mats: Materials, o: wp.vec3, d: wp.vec3, dist: wp.float32, trace_refraction: wp.bool
) -> wp.vec3:
    blocker = packed_bvh.query(
        geo.packed_nodes, geo.packed_roots[geo.index], geo.instances, geo.base.d_pts, o, d, dist, True
    )
    return wp.vec3(wp.where(blocker[0] < dist, 0.0, 1.0))


@wp.func
def shadow_in_group(
    geo: Geometry, index: int, mats: Materials, o: wp.vec3, d: wp.vec3, dist: wp.float32, trace_refraction: wp.bool
) -> wp.vec3:
    """Visibility along a straight shadow ray, including approximate transmission through parallel panes.

    The static and dynamic BVHs are grouped (0: opaque, 1: transmissive triangles), so opacity is one any-hit
    query that stops at the first blocker; only transmissive triangles (and water) need closest-hit stepping."""
    for g in range(2):
        mid = geo.mesh[g]
        if mid != wp.uint64(0):
            root = geo.roots[index, g * 2]
            if root >= 0:
                if wp.mesh_query_ray_anyhit(mid, o, d, dist, root):
                    return wp.vec3(0.0)
    tr = wp.vec3(1.0)
    for g in range(3):
        mid = geo.mesh[g]
        if mid == wp.uint64(0):
            continue
        root = geo.roots[index, wp.min(g * 2 + 1, 4)]
        if root < 0:
            continue
        start = o
        remaining = dist
        for _ in range(6):
            q = wp.mesh_query_ray(mid, start, d, remaining, root)
            if not q.result:
                break
            m = geo.water_mat
            if g == GEOM_STATIC:
                m = geo.s_mat[q.face]
            elif g == GEOM_DYNAMIC:
                m = geo.d_mat[q.face]
            tint = mats.base[m]
            tt = mats.tex_transmission[m]
            rough = mats.rough[m]
            rough_map = mats.tex_roughness[m]
            if (tt >= 0 or rough_map >= 0) and g != GEOM_WATER:
                uv_corner = 3 * q.face
                w2 = 1.0 - q.u - q.v
                uv = wp.vec2(0.0)
                if g == GEOM_STATIC:
                    uv = geo.s_uv[uv_corner] * q.u + geo.s_uv[uv_corner + 1] * q.v + geo.s_uv[uv_corner + 2] * w2
                else:
                    uv = geo.d_uv[uv_corner] * q.u + geo.d_uv[uv_corner + 1] * q.v + geo.d_uv[uv_corner + 2] * w2
                if tt >= 0:
                    tint = sample_transmission_texture(mats, tt, uv)
                if rough_map >= 0:
                    rough = sample_glass_roughness(mats, m, rough_map, uv)
            if mats.thin_walled[m]:
                if trace_refraction and rough > 0.0 and mats.ior[m] != 1.0:
                    # The rough sheet redirects transmitted light away from a straight shadow ray.
                    return wp.vec3(0.0)
                a = corner_pts(geo, g, q.face, 0)
                b = corner_pts(geo, g, q.face, 1)
                c = corner_pts(geo, g, q.face, 2)
                normal = wp.normalize(wp.cross(b - a, c - a))
                fresnel = fresnel_dielectric(wp.abs(wp.dot(normal, d)), mats.ior[m])
                tr = wp.cw_mul(tr, tint * (1.0 - fresnel))
            elif trace_refraction and mats.trans[m] > 0.5 and mats.ior[m] != 1.0:
                if not mats.parallel_pane[m] or (rough_map >= 0 and rough > 0.0):
                    return wp.vec3(0.0)
                a = corner_pts(geo, g, q.face, 0)
                b = corner_pts(geo, g, q.face, 1)
                c = corner_pts(geo, g, q.face, 2)
                normal = wp.normalize(wp.cross(b - a, c - a))
                fresnel = fresnel_dielectric(wp.abs(wp.dot(normal, d)), mats.ior[m])
                # The two interfaces together transmit (1 - F) / (1 + F), including internal reflections.
                pane_transmission = (1.0 - fresnel) / (1.0 + fresnel)
                if tt >= 0:
                    tr = wp.cw_mul(tr, tint * wp.sqrt(pane_transmission))
                else:
                    color = tint * pane_transmission
                    tr = wp.cw_mul(tr, wp.vec3(wp.sqrt(color[0]), wp.sqrt(color[1]), wp.sqrt(color[2])))
            else:
                tr = wp.cw_mul(tr, tint) * 0.92
            start = start + d * (q.t + 1.0e-3)
            remaining = remaining - q.t - 1.0e-3
            if remaining <= 0.0:
                break
    return tr


@wp.func
def shadow_transmittance(  # noqa: F811 - Warp overload for regular meshes
    geo: Geometry, mats: Materials, o: wp.vec3, d: wp.vec3, dist: wp.float32, trace_refraction: wp.bool
) -> wp.vec3:
    return shadow_in_group(geo, 0, mats, o, d, dist, trace_refraction)


@wp.func
def shadow_transmittance(  # noqa: F811 - Warp overload for scene cameras
    scene: SceneGeometry, mats: Materials, o: wp.vec3, d: wp.vec3, dist: wp.float32, trace_refraction: wp.bool
) -> wp.vec3:
    tr = wp.vec3(1.0)
    for part in range(wp.where(scene.index == 0, scene.base.roots.shape[0], 2)):
        slot = wp.where(scene.index == 0, part, part * scene.index)
        tr = wp.cw_mul(tr, shadow_in_group(scene.base, slot, mats, o, d, dist, trace_refraction))
    return tr


@wp.func
def focus_rectangle(
    o: wp.vec3,
    direction: wp.vec3,
    center: wp.vec3,
    axis_u: wp.vec3,
    axis_v: wp.vec3,
    light_normal: wp.vec3,
    alpha: float,
    r1: float,
    r2: float,
) -> wp.vec3:
    # Return rectangle coordinates and the ratio of uniform-area to proposal densities.
    standard = wp.vec3(2.0 * r1 - 1.0, 2.0 * r2 - 1.0, 1.0)
    cosine = wp.dot(direction, light_normal)
    if cosine >= -0.05:
        return standard
    distance = wp.dot(center - o, light_normal) / cosine
    if distance <= 0.0:
        return standard
    offset = o + direction * distance - center
    half_u = wp.length(axis_u)
    half_v = wp.length(axis_v)
    if wp.min(half_u, half_v) <= 1.0e-6:
        return standard
    mean_u = wp.dot(offset, axis_u) / (half_u * half_u)
    mean_v = wp.dot(offset, axis_v) / (half_v * half_v)
    project_u = wp.dot(direction, axis_u) / (cosine * half_u)
    project_v = wp.dot(direction, axis_v) / (cosine * half_v)
    radius_u = wp.max(0.002, 2.0 * distance * alpha / half_u * wp.sqrt(1.0 + project_u * project_u))
    radius_v = wp.max(0.002, 2.0 * distance * alpha / half_v * wp.sqrt(1.0 + project_v * project_v))
    outside_u = wp.max(0.0, wp.abs(mean_u) - 1.0) / radius_u
    outside_v = wp.max(0.0, wp.abs(mean_v) - 1.0) / radius_v
    transition = wp.clamp((wp.max(outside_u, outside_v) - 1.0) / 5.0, 0.0, 1.0)
    # Gradually return to uniform sampling as the reflection moves away from the light.
    mixture = 0.82 * (1.0 - transition * transition * (3.0 - 2.0 * transition))
    if mixture <= 1.0e-4:
        return standard
    lo_u = wp.atan((-1.0 - mean_u) / radius_u)
    lo_v = wp.atan((-1.0 - mean_v) / radius_v)
    # Compute the angular spans directly to avoid subtracting nearly equal angles.
    span_u = wp.atan2(2.0 * radius_u, radius_u * radius_u + mean_u * mean_u - 1.0)
    span_v = wp.atan2(2.0 * radius_v, radius_v * radius_v + mean_v * mean_v - 1.0)
    if wp.min(span_u, span_v) <= 1.0e-5:
        return standard
    x = 2.0 * ((r1 - mixture) / (1.0 - mixture)) - 1.0
    y = 2.0 * r2 - 1.0
    if r1 < mixture:
        x = wp.clamp(mean_u + radius_u * wp.tan(lo_u + span_u * (r1 / mixture)), -1.0, 1.0)
        y = wp.clamp(mean_v + radius_v * wp.tan(lo_v + span_v * r2), -1.0, 1.0)
    u = (x - mean_u) / radius_u
    v = (y - mean_v) / radius_v
    density = 1.0 / (span_u * radius_u * (1.0 + u * u) * span_v * radius_v * (1.0 + v * v))
    return wp.vec3(x, y, 0.25 / (0.25 * (1.0 - mixture) + mixture * density))


@wp.func
def light_cone_scale(lights: LightSet, li: wp.int32, outward: wp.vec3) -> wp.float32:
    cone = lights.cone[li]
    if cone[0] <= -1.0 and cone[3] == 0.0:
        return 1.0
    alignment = wp.dot(lights.normal[li], outward)
    if alignment < cone[0]:
        return 0.0
    if cone[3] == 0.0 or alignment >= cone[1]:
        return 1.0
    angle = wp.acos(wp.clamp(alignment, -1.0, 1.0))
    t = wp.clamp((angle - cone[2]) * cone[3], 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


# Let Warp specialize lighting on the geometry type so ordinary renders do not
# compile the packed shadow query or check for it at every light sample.
@wp.func
def light_contrib(
    geo: Any,
    mats: Materials,
    lights: LightSet,
    li: wp.int32,
    s: Surface,
    wo: wp.vec3,
    o: wp.vec3,
    soft: wp.int32,
    r1: wp.float32,
    r2: wp.float32,
    trace_visibility: wp.bool = True,
) -> wp.vec3:
    """Direct light from light ``li``. soft: 0 = light centre (hard shadow), 1 = one random point
    (noisy, unbiased), n >= 2 = fixed n x n stratified grid of points (n*n shadow rays), each point at offset
    (r1, r2) inside its cell (0.5 = cell centre; shifted per AA sample)."""
    out = wp.vec3(0.0)
    grid_n = wp.max(soft, 1)
    inv_n = 1.0 / wp.float32(grid_n)
    li += lights.region.start
    kind = lights.kind[li]
    c = lights.center[li]
    nrm = lights.normal[li]
    uu = lights.u[li]
    vv = lights.v[li]
    if kind == LIGHT_SPHERE:
        # a small sphere seen from o: sample the disk of the same radius facing o (same solid angle)
        nrm = wp.normalize(o - c)
        uu = onb_u(nrm) * lights.radius[li]
        vv = onb_v(nrm) * lights.radius[li]
    lobe_scale = wp.vec2(1.0)
    if lights.region.has_lobe_control:
        lobe_scale = lights.lobe_scale[li]
    for k in range(grid_n * grid_n):
        # sample offset in [-1, 1]^2: light centre, one random point, or a stratified grid cell
        sa = float(0.0)
        sb = float(0.0)
        area_weight = float(1.0)
        if soft == 1:
            sa = 2.0 * r1 - 1.0
            sb = 2.0 * r2 - 1.0
            if kind == LIGHT_RECT and s.focus_rectangle_light:
                alpha = wp.max(MIN_GGX_ALPHA, s.rough * s.rough)
                focused = focus_rectangle(o, reflect(-wo, s.n), c, uu, vv, nrm, alpha, r1, r2)
                sa, sb, area_weight = focused[0], focused[1], focused[2]
        elif soft >= 2:
            sa = 2.0 * (wp.float32(k % grid_n) + r1) * inv_n - 1.0
            sb = 2.0 * (wp.float32(k // grid_n) + r2) * inv_n - 1.0
        if kind != LIGHT_RECT:
            # Shirley-Chiu concentric square -> disk mapping (keeps the strata)
            rr = float(0.0)
            phi = float(0.0)
            if sa * sa > sb * sb:
                rr = sa
                phi = (PI / 4.0) * (sb / sa)
            elif sb != 0.0:
                rr = sb
                phi = (PI / 2.0) - (PI / 4.0) * (sa / sb)
            sa = rr * wp.cos(phi)
            sb = rr * wp.sin(phi)
        lp = c + uu * sa + vv * sb
        to_l = lp - o
        dist2 = wp.dot(to_l, to_l)
        dist = wp.sqrt(dist2)
        wi = to_l / dist
        cos_l = wp.dot(nrm, -wi)
        if cos_l <= 0.0:
            continue
        cone_scale = float(1.0)
        if lights.region.has_cones:
            cone_scale = light_cone_scale(lights, li, -wi)
            if cone_scale <= 0.0:
                continue
        f = eval_brdf_cos(s, wo, wi, s.delta_direct, lobe_scale[0], lobe_scale[1])
        if f[0] + f[1] + f[2] <= 0.0:
            continue
        shadow_dist = dist
        if kind == LIGHT_SPHERE:
            # Keep the disk sample for direct-light weighting, but stop the visibility ray
            # at the first sphere intersection. Geometry behind that surface cannot occlude it.
            radius2 = lights.radius[li] * lights.radius[li]
            offset2 = radius2 * (sa * sa + sb * sb)
            center_projection = (dist2 - offset2) / dist
            lateral2 = offset2 * center_projection / dist
            near = center_projection - wp.sqrt(wp.max(0.0, radius2 - lateral2))
            # Keep the disk estimate when the shading point is inside the sphere.
            shadow_dist = wp.where(near > 0.0, near, dist)
        vis = wp.vec3(1.0)
        if trace_visibility:
            vis = shadow_transmittance(geo, mats, o, wi, wp.max(0.0, shadow_dist - 1.0e-3), s.trace_refraction)
        g = cos_l * lights.area[li] / dist2 * inv_n * inv_n * area_weight * cone_scale
        out = out + wp.cw_mul(wp.cw_mul(f, lights.radiance[li]), vis) * g
    return out


@wp.func
def light_weight(lights: LightSet, li: wp.int32, s: Surface, o: wp.vec3) -> wp.float32:
    """Unshadowed contribution estimate of light ``li`` at ``o`` (power / distance^2 x both cosines at the light
    centre), the light-selection pdf. The cosine floors keep every light selectable, so selection stays unbiased."""
    li += lights.region.start
    to_c = lights.center[li] - o
    r = lights.radius[li]
    d2 = wp.max(wp.dot(to_c, to_c), r * r + 1.0e-4)
    wi = to_c / wp.sqrt(wp.dot(to_c, to_c) + 1.0e-12)
    cos_s = wp.max(wp.dot(s.n, wi), 0.0)
    cos_l = float(1.0)
    if lights.kind[li] != LIGHT_SPHERE:
        cos_l = wp.max(wp.dot(lights.normal[li], -wi), 0.0)
    return lights.power[li] / d2 * (0.02 + cos_s) * (0.02 + cos_l)


@wp.func
def direct_light_exact(
    geo: Any,
    mats: Materials,
    lights: LightSet,
    s: Surface,
    wo: wp.vec3,
    soft: wp.int32,
    r1: wp.float32,
    r2: wp.float32,
    n_samples: wp.int32,
    r_sel: wp.float32,
) -> wp.vec3:
    """Area-light direct lighting (see ``light_contrib`` for ``soft``). n_samples = 0 evaluates every light;
    n_samples = k >= 1 picks k lights (stratified, with replacement) in proportion to ``light_weight`` and
    divides by the selection pdf, so the cost no longer grows with the number of lights."""
    out = wp.vec3(0.0)
    o = s.p + s.ng * 2.0e-4
    if n_samples <= 0 or lights.region.count <= n_samples:
        for li in range(lights.region.count):
            out = out + light_contrib(geo, mats, lights, li, s, wo, o, soft, r1, r2)
        return out
    total = float(0.0)
    for li in range(lights.region.count):
        total = total + light_weight(lights, li, s, o)
    if total <= 0.0:
        return out
    inv_k = 1.0 / wp.float32(n_samples)
    for j in range(n_samples):
        target = (wp.float32(j) + r_sel) * inv_k * total
        acc = float(0.0)
        pick = lights.region.count - 1
        w = float(0.0)
        for li in range(lights.region.count):
            w = light_weight(lights, li, s, o)
            acc = acc + w
            if acc >= target:
                pick = li
                break
        w = light_weight(lights, pick, s, o)
        if w <= 0.0:
            continue
        # decorrelate the point on the light between the k picks
        q1 = r1 + wp.float32(j) * 0.7548777
        q2 = r2 + wp.float32(j) * 0.5698403
        q1 = q1 - wp.floor(q1)
        q2 = q2 - wp.floor(q2)
        out = out + light_contrib(geo, mats, lights, pick, s, wo, o, soft, q1, q2) * (total / w * inv_k)
    return out


@wp.struct
class GlossyLightProposal:
    first: wp.int32
    second: wp.int32
    first_probability: wp.float32


@wp.func
def glossy_light_proposal(lights: LightSet, o: wp.vec3, s: Surface, wo: wp.vec3) -> GlossyLightProposal:
    proposal = GlossyLightProposal()
    proposal.first = -1
    proposal.second = -1
    strongest, runner_up = float(0.0), float(0.0)
    mirror = reflect(-wo, s.n)
    alpha = wp.max(MIN_GGX_ALPHA, s.rough * s.rough)
    for local_index in range(lights.region.count):
        index = lights.region.start + local_index
        if lights.kind[index] != LIGHT_RECT:
            continue
        power = luminance(lights.radiance[index])
        if power <= runner_up:
            continue
        normal = lights.normal[index]
        angle = wp.dot(mirror, normal)
        if angle >= -0.03:
            continue
        center = lights.center[index]
        t = wp.dot(center - o, normal) / angle
        if t <= 0.0:
            continue
        # Evaluate a cheap highlight estimate at the nearest point on the rectangle.
        offset = o + t * mirror - center
        u, v = lights.u[index], lights.v[index]
        a = wp.clamp(wp.dot(offset, u) / wp.max(wp.dot(u, u), 1.0e-12), -1.0, 1.0)
        b = wp.clamp(wp.dot(offset, v) / wp.max(wp.dot(v, v), 1.0e-12), -1.0, 1.0)
        to_light = center + a * u + b * v - o
        distance2 = wp.max(wp.dot(to_light, to_light), 1.0e-10)
        wi = to_light / wp.sqrt(distance2)
        if wp.dot(s.ng, wi) <= 0.0:
            continue
        half_vector = wp.normalize(wi + wo)
        ndf = ggx_d(wp.max(wp.dot(s.n, half_vector), 0.0), alpha)
        projected_area = lights.area[index] * wp.max(-wp.dot(wi, normal), 0.0)
        score = power * wp.min(1.0, projected_area * ndf / distance2)
        if score > strongest:
            proposal.second = proposal.first
            runner_up = strongest
            proposal.first = local_index
            strongest = score
        elif score > runner_up:
            proposal.second = local_index
            runner_up = score
    proposal.first_probability = 1.0
    if proposal.second >= 0:
        proposal.first_probability = strongest / (strongest + runner_up)
    return proposal


@wp.func
def sample_direct_light(
    geo: Any,
    mats: Materials,
    lights: LightSet,
    s: Surface,
    wo: wp.vec3,
    soft: wp.int32,
    r1: wp.float32,
    r2: wp.float32,
    n_samples: wp.int32,
    r_sel: wp.float32,
    extra_seed: wp.int32,
    pixel_id: wp.int32,
    replicas: wp.int32,
) -> wp.vec3:
    result = wp.vec3(0.0)
    if lights.region.proposal_shape[0] == 0 or n_samples <= 0 or lights.region.count <= n_samples:
        for replica in range(replicas):
            draws = wp.vec3(r1, r2, r_sel)
            if replica > 0:
                light_rng = wp.rand_init(extra_seed + 1031 * (replica - 1), pixel_id)
                draws = wp.vec3(wp.randf(light_rng), wp.randf(light_rng), wp.randf(light_rng))
            result += direct_light_exact(geo, mats, lights, s, wo, soft, draws[0], draws[1], n_samples, draws[2])
        return result / wp.float32(replicas)
    o = s.p + s.ng * 2.0e-4
    loc = (o - lights.region.proposal_origin) / lights.region.proposal_cell
    nx, ny, nz = lights.region.proposal_shape[0], lights.region.proposal_shape[1], lights.region.proposal_shape[2]
    x = wp.clamp(int(wp.floor(loc[0])), 0, nx - 1)
    y = wp.clamp(int(wp.floor(loc[1])), 0, ny - 1)
    z = wp.clamp(int(wp.floor(loc[2])), 0, nz - 1)
    base = lights.region.proposal_start + (x + nx * (y + ny * z)) * lights.region.count
    select_point = s.focus_rectangle_light and soft == 1
    # More point proposals help narrow highlights without increasing the shadow-ray budget.
    candidate_count = wp.where(select_point, wp.max(6, n_samples), n_samples)
    proposal = GlossyLightProposal()
    proposal.first = -1
    proposal.second = -1
    proposal.first_probability = 1.0
    if select_point:
        proposal = glossy_light_proposal(lights, o, s, wo)
    reserve_each_replica = wp.bool(False)
    if proposal.first >= 0:
        # Give the glossy proposal more slots when its lights are rarely drawn by the spatial table.
        alias_probability = lights.proposal_pdf[base + proposal.first] * proposal.first_probability
        if proposal.second >= 0:
            alias_probability += lights.proposal_pdf[base + proposal.second] * (1.0 - proposal.first_probability)
        reserve_each_replica = alias_probability < 0.07
    for replica in range(replicas):
        draws = wp.vec3(r1, r2, r_sel)
        if replica > 0:
            light_rng = wp.rand_init(extra_seed + 1031 * (replica - 1), pixel_id)
            draws = wp.vec3(wp.randf(light_rng), wp.randf(light_rng), wp.randf(light_rng))
        total = float(0.0)
        selected = int(0)
        selected_weight = float(0.0)
        rng = wp.rand_init(int(draws[2] * 16581375.0), int(draws[0] * 16581375.0))
        # Resample inexpensive proposals, then trace one shadow ray with the corresponding weight.
        fixed_preferred = proposal.first >= 0 and (reserve_each_replica or replica % 2 == 0)
        preferred_fraction = wp.where(fixed_preferred, 1.0 / wp.float32(candidate_count), 0.0)
        chosen_u, chosen_v = draws[0], draws[1]
        for candidate in range(candidate_count):
            draw = wp.randf(rng)
            picked = wp.where(draw < proposal.first_probability, proposal.first, proposal.second)
            if not fixed_preferred or candidate != 0:
                slot = draw * wp.float32(lights.region.count)
                i = wp.min(int(slot), lights.region.count - 1)
                picked = wp.where(
                    slot - wp.float32(i) < lights.proposal_probability[base + i], i, lights.proposal_alias[base + i]
                )
            weight = float(0.0)
            u, v = draws[0], draws[1]
            if select_point:
                u, v = wp.randf(rng), wp.randf(rng)
                # The unshadowed estimate includes the point's area sampling weight.
                incident = light_contrib(geo, mats, lights, picked, s, wo, o, soft, u, v, False)
                weight = luminance(incident)
            else:
                weight = light_weight(lights, picked, s, o)
            # Balance the reserved proposal against the alias draws so the mean remains unbiased.
            proposal_pdf = (1.0 - preferred_fraction) * lights.proposal_pdf[base + picked]
            if picked == proposal.first:
                proposal_pdf += preferred_fraction * proposal.first_probability
            elif picked == proposal.second:
                proposal_pdf += preferred_fraction * (1.0 - proposal.first_probability)
            resampling = weight / proposal_pdf
            total += resampling
            if wp.randf(rng) * total < resampling:
                selected = picked
                selected_weight = weight
                chosen_u, chosen_v = u, v
        if selected_weight > 0.0:
            shadowed = light_contrib(geo, mats, lights, selected, s, wo, o, soft, chosen_u, chosen_v)
            result += shadowed * (total / selected_weight / wp.float32(candidate_count))
    return result / wp.float32(replicas)


@wp.func
def direct_light(
    geo: Any,
    mats: Materials,
    lights: LightSet,
    s: Surface,
    wo: wp.vec3,
    soft: wp.int32,
    r1: wp.float32,
    r2: wp.float32,
    n_samples: wp.int32,
    r_sel: wp.float32,
) -> wp.vec3:
    return sample_direct_light(geo, mats, lights, s, wo, soft, r1, r2, n_samples, r_sel, 0, 0, 1)


@wp.func
def probe_index(grid: ProbeGrid, ix: wp.int32, iy: wp.int32, iz: wp.int32) -> wp.int32:
    return (iz * grid.ny + iy) * grid.nx + ix


@wp.func
def probe_irradiance(grid: ProbeGrid, p: wp.vec3, n: wp.vec3) -> wp.vec3:
    """Trilinear ambient-cube lookup; returns outgoing radiance of a white lambertian at p facing n."""
    q = (p + n * (0.5 * grid.cell) - grid.origin) / grid.cell
    fx = wp.clamp(q[0], 0.0, wp.float32(grid.nx - 1) - 1.0e-3)
    fy = wp.clamp(q[1], 0.0, wp.float32(grid.ny - 1) - 1.0e-3)
    fz = wp.clamp(q[2], 0.0, wp.float32(grid.nz - 1) - 1.0e-3)
    x0 = wp.int32(wp.floor(fx))
    y0 = wp.int32(wp.floor(fy))
    z0 = wp.int32(wp.floor(fz))
    tx = fx - wp.float32(x0)
    ty = fy - wp.float32(y0)
    tz = fz - wp.float32(z0)
    nn = wp.cw_mul(n, n)
    total = wp.vec3(0.0)
    wsum = float(0.0)
    for c in range(8):
        dx = c & 1
        dy = (c >> 1) & 1
        dz = (c >> 2) & 1
        idx = probe_index(grid, x0 + dx, y0 + dy, z0 + dz)
        w = wp.where(dx == 1, tx, 1.0 - tx) * wp.where(dy == 1, ty, 1.0 - ty) * wp.where(dz == 1, tz, 1.0 - tz)
        # reject probes behind the surface and probes buried in geometry
        probe_p = grid.origin + wp.vec3(wp.float32(x0 + dx), wp.float32(y0 + dy), wp.float32(z0 + dz)) * grid.cell
        facing = wp.dot(wp.normalize(probe_p - p + n * 1.0e-3), n)
        w = w * grid.valid[idx] * wp.max(0.05, (facing + 1.0) * 0.5)
        if w <= 0.0:
            continue
        b = 6 * idx
        e = (
            grid.cube[b + wp.where(n[0] >= 0.0, 0, 1)] * nn[0]
            + grid.cube[b + wp.where(n[1] >= 0.0, 2, 3)] * nn[1]
            + grid.cube[b + wp.where(n[2] >= 0.0, 4, 5)] * nn[2]
        )
        total = total + e * w
        wsum = wsum + w
    if wsum <= 0.0:
        return wp.vec3(0.0)
    return total / wsum


@wp.func
def hit_light(lights: LightSet, o: wp.vec3, d: wp.vec3, tmax: wp.float32, reflected: wp.bool = False) -> wp.vec3:
    """Radiance of the nearest light hit before tmax (rect and disk lights: front side only)."""
    best = tmax
    out = wp.vec3(0.0)
    for li in range(lights.region.start, lights.region.start + lights.region.count):
        scale = float(1.0)
        if reflected and lights.region.has_lobe_control:
            scale = wp.max(0.0, lights.lobe_scale[li][1])
            if scale == 0.0:
                continue
        c = lights.center[li]
        if lights.kind[li] == LIGHT_SPHERE:
            oc = o - c
            bq = wp.dot(oc, d)
            disc = bq * bq - (wp.dot(oc, oc) - lights.radius[li] * lights.radius[li])
            if disc < 0.0:
                continue
            t = -bq - wp.sqrt(disc)
            if t > 1.0e-4 and t < best:
                if lights.region.has_cones:
                    scale *= light_cone_scale(lights, li, -d)
                if scale > 0.0:
                    best = t
                    out = lights.radiance[li] * scale
            continue
        nrm = lights.normal[li]
        denom = wp.dot(nrm, d)
        if denom >= 0.0:
            continue
        t = wp.dot(c - o, nrm) / denom
        if t <= 1.0e-4 or t >= best:
            continue
        rel = o + d * t - c
        uu = lights.u[li]
        vv = lights.v[li]
        a = wp.dot(rel, uu) / wp.dot(uu, uu)
        b = wp.dot(rel, vv) / wp.dot(vv, vv)
        inside = wp.abs(a) <= 1.0 and wp.abs(b) <= 1.0
        if lights.kind[li] == LIGHT_DISK:
            inside = a * a + b * b <= 1.0
        if inside:
            if lights.region.has_cones:
                scale *= light_cone_scale(lights, li, -d)
            if scale > 0.0:
                best = t
                out = lights.radiance[li] * scale
    return out


# ----------------------------------------------------------------------------------------------------------
# the megakernel
# ----------------------------------------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def camera_media(
    geo: Geometry,
    scene_indices: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=wp.vec3),
    seen: wp.array2d(dtype=wp.uint32),
    stacks: wp.array(dtype=wp.vec4i),
    counts: wp.array(dtype=wp.int32),
):
    camera = wp.tid()
    origin = positions[camera]
    direction = wp.normalize(wp.vec3(0.274, 0.649, 0.710))
    exiting = wp.vec4i(-1)
    count = int(0)
    complete = bool(False)
    for _ in range(128):
        best = float(1.0e5)
        mesh = int(-1)
        face = int(-1)
        index = scene_indices[camera]
        for part in range(wp.where(index == 0, geo.roots.shape[0], 2)):
            slot = wp.where(index == 0, part, part * index)
            for group in range(2):
                root = geo.roots[slot, group * 2 + 1]
                if root < 0:
                    continue
                query = wp.mesh_query_ray(geo.mesh[group], origin, direction, best, root)
                if query.result and query.t < best:
                    best = query.t
                    mesh = group
                    face = query.face
        if mesh < 0:
            complete = True
            break
        medium = int(-1)
        if mesh == GEOM_STATIC:
            medium = geo.s_medium[face]
        else:
            medium = geo.d_medium[face]
        fresh = False
        if medium >= 0:
            word = medium // 32
            bit = wp.uint32(1) << wp.uint32(medium % 32)
            bits = seen[camera, word]
            fresh = (bits & bit) == wp.uint32(0)
            seen[camera, word] = bits | bit
        if fresh:
            a = corner_pts(geo, mesh, face, 0)
            b = corner_pts(geo, mesh, face, 1)
            c = corner_pts(geo, mesh, face, 2)
            # For a closed oriented volume, an outward first crossing means the camera is inside.
            if wp.dot(direction, wp.cross(b - a, c - a)) > 0.0:
                if count == 4:
                    break
                exiting[count] = medium
                count += 1
        origin += direction * (best + wp.max(1.0e-6, best * 1.0e-6))
    stack = wp.vec4i(-1)
    if complete:
        for i in range(count):
            stack[i] = exiting[count - i - 1]
    stacks[camera] = stack
    counts[camera] = wp.where(complete, count, -1)


@wp.struct
class _PathState:
    """An opaque ray that survived sampling and Russian roulette."""

    origin: wp.vec3
    direction: wp.vec3
    throughput: wp.vec3
    radiance: wp.vec3
    # The second hit needs the ambient term. The third needs the sharp reflection weight instead.
    ambient_or_sharp: wp.vec3
    rng: wp.uint32
    pixel: wp.int32
    optical_primary: wp.bool
    sharp_camera_ray: wp.bool
    budget_opaque_reflection: wp.bool
    layered_reflector: wp.bool


@wp.struct
class _PathQueues:
    counts: wp.array(dtype=wp.int32)
    paths: wp.array2d(dtype=_PathState)


@wp.struct
class _MixedRayImage:
    cfg: Settings
    cam_pos: wp.array(dtype=wp.vec3)
    initial_media: wp.array(dtype=wp.vec4i)
    initial_media_count: wp.array(dtype=wp.int32)
    cam_rot: wp.array(dtype=wp.mat33)
    cam_tan: wp.array(dtype=wp.float32)
    width: wp.int32
    height: wp.int32
    camera_pack_shift: wp.int32
    tile_layout: wp.vec3i
    radiance_out: wp.array3d(dtype=wp.vec3)
    albedo_out: wp.array3d(dtype=wp.vec3)
    normal_out: wp.array3d(dtype=wp.vec3)
    depth_out: wp.array3d(dtype=wp.float32)
    reflection_id_out: wp.array3d(dtype=wp.int32)
    filter_normal_out: wp.array3d(dtype=wp.vec3)
    gloss_out: wp.array3d(dtype=wp.float32)
    marker_out: wp.array3d(dtype=wp.vec3)


# The megakernel otherwise takes all 255 registers (plus stack spills), leaving ~16% occupancy for a latency-bound
# BVH traversal; capping at 80 trades a few spills for ~3x the resident warps (Rs_int 1080p: 45 -> 28 ms, same image).
@cache
def _make_render_kernel(
    single_sample_pt,
    kit_reflection_budget=False,
    glossy_direct_resampling=False,
    trace_ray=trace,
    opaque_limit=4,
    marker_reflections=False,
    split_primary_water=False,
    interleave_camera_blocks=False,
    mixed_resolutions=False,
    single_view=False,
    record_bodies=False,
    bounce=None,
):
    # A single launch follows the whole path unless we compact surviving rays between bounces.
    resume = bounce is not None and bounce > 0
    enqueue = bounce is not None and bounce < opaque_limit - 1
    start_depth = bounce or 0
    packed = trace_ray is trace_packed
    scoped = trace_ray is trace_scene
    scene_type = PackedGeometry if packed else Geometry
    # Split passes carry less live state, so they can use the default cap and keep more warps resident.
    registers = 128 if packed and bounce is None else RENDER_MAX_REGISTERS

    @wp.kernel(enable_backward=False, cuda_max_registers=registers, module="unique")
    def render_kernel(
        stage: scene_type,
        mats: Materials,
        light_data: LightSet,
        grid: ProbeGrid,
        uniform_cfg: Settings,
        uniform_cam_pos: wp.array(dtype=wp.vec3),
        uniform_initial_media: wp.array(dtype=wp.vec4i),
        uniform_initial_media_count: wp.array(dtype=wp.int32),
        uniform_cam_rot: wp.array(dtype=wp.mat33),  # columns: right, up, back (camera looks down -Z)
        uniform_cam_tan: wp.array(dtype=wp.float32),  # tan(vfov / 2)
        uniform_width: wp.int32,
        uniform_height: wp.int32,
        uniform_camera_pack_shift: wp.int32,
        uniform_tile_layout: wp.vec3i,
        image_jobs: wp.array(dtype=_MixedRayImage),
        image_blocks: wp.array(dtype=wp.vec2i),
        queues: _PathQueues,
        uniform_radiance_out: wp.array3d(dtype=wp.vec3),
        uniform_albedo_out: wp.array3d(dtype=wp.vec3),
        uniform_normal_out: wp.array3d(dtype=wp.vec3),
        uniform_depth_out: wp.array3d(dtype=wp.float32),
        uniform_reflection_id_out: wp.array3d(dtype=wp.int32),
        uniform_filter_normal_out: wp.array3d(dtype=wp.vec3),
        uniform_gloss_out: wp.array3d(dtype=wp.float32),
        uniform_marker_out: wp.array3d(dtype=wp.vec3),
    ):
        geo = stage.base if wp.static(packed) else stage
        if wp.static(mixed_resolutions):
            thread = wp.tid()
            block = image_blocks[thread // RENDER_BLOCK_DIM]
            job = image_jobs[block[0]]
            cfg = job.cfg
            cam_pos, cam_rot, cam_tan = job.cam_pos, job.cam_rot, job.cam_tan
            initial_media, initial_media_count = job.initial_media, job.initial_media_count
            width, height, tile_layout = job.width, job.height, job.tile_layout
            camera_pack_shift = job.camera_pack_shift
            radiance_out, albedo_out, normal_out = job.radiance_out, job.albedo_out, job.normal_out
            depth_out, reflection_id_out = job.depth_out, job.reflection_id_out
            filter_normal_out, gloss_out, marker_out = job.filter_normal_out, job.gloss_out, job.marker_out
        else:
            cfg = uniform_cfg
            cam_pos, cam_rot, cam_tan = uniform_cam_pos, uniform_cam_rot, uniform_cam_tan
            initial_media, initial_media_count = uniform_initial_media, uniform_initial_media_count
            width, height, tile_layout = uniform_width, uniform_height, uniform_tile_layout
            camera_pack_shift = 0 if wp.static(single_view) else uniform_camera_pack_shift
            radiance_out, albedo_out, normal_out = uniform_radiance_out, uniform_albedo_out, uniform_normal_out
            depth_out, reflection_id_out = uniform_depth_out, uniform_reflection_id_out
            filter_normal_out, gloss_out, marker_out = uniform_filter_normal_out, uniform_gloss_out, uniform_marker_out
        if wp.static(single_sample_pt):
            spp = 1
            indirect = 2
            soft_shadows = 1
            glossy_sampling = 1
            early_roulette = 1
            polished_light_hits = 1
            max_opaque_bounces = wp.static(opaque_limit)
            light_samples_bounce = 1
            light_samples = 4
        else:
            spp = cfg.spp
            indirect = cfg.indirect
            soft_shadows = cfg.soft_shadows
            glossy_sampling = cfg.glossy_sampling
            early_roulette = cfg.early_roulette
            polished_light_hits = cfg.polished_light_hits
            max_opaque_bounces = cfg.max_opaque_bounces
            light_samples_bounce = cfg.light_samples_bounce
            light_samples = cfg.light_samples
        if wp.static(resume):
            slot = wp.tid()
            if slot >= queues.counts[start_depth - 1]:
                return
            state = queues.paths[start_depth - 1, slot]
            cam = state.pixel // (height * width)
            px = state.pixel % width
            py = (state.pixel // width) % height
        elif wp.static(mixed_resolutions):
            camera_groups = tile_layout[0]
            local_block = block[1] // camera_groups
            cam = block[1] - local_block * camera_groups
            local = local_block * RENDER_BLOCK_DIM + thread % RENDER_BLOCK_DIM
            if local >= tile_layout[2]:
                return
            tile_row = local // tile_layout[1]
            thread_x = local - tile_row * tile_layout[1]
        elif wp.static(interleave_camera_blocks):
            thread = wp.tid()
            camera_groups, row_threads, camera_threads = tile_layout[0], tile_layout[1], tile_layout[2]
            block = thread // RENDER_BLOCK_DIM
            if wp.static(packed):
                # Keep nearby blocks on the same camera to reuse its mesh nodes in cache.
                # The last group of blocks may be shorter for non-aligned image sizes.
                blocks_per_camera = (camera_threads + RENDER_BLOCK_DIM - 1) // RENDER_BLOCK_DIM
                band_size = wp.static(16)
                band = block // (band_size * camera_groups)
                offset = block - band * (band_size * camera_groups)
                span = wp.min(band_size, blocks_per_camera - band * band_size)
                cam = offset // span
                local_block = band * band_size + offset - cam * span
            else:
                local_block = block // camera_groups
                cam = block - local_block * camera_groups
            local = local_block * RENDER_BLOCK_DIM + thread % RENDER_BLOCK_DIM
            if local >= camera_threads:
                return
            tile_row = local // row_threads
            thread_x = local - tile_row * row_threads
        else:
            cam, tile_row, thread_x = wp.tid()
        if wp.static(not resume):
            pixel_in_tile = thread_x % RENDER_TILE_PIXELS
            tile_width = wp.min(RENDER_TILE_WIDTH, RENDER_TILE_PIXELS >> camera_pack_shift)
            tile_height = RENDER_TILE_HEIGHT
            if camera_pack_shift > 0:
                # One warp traces a small tile from each neighboring camera view.
                cam = (cam << camera_pack_shift) + (pixel_in_tile >> (5 - camera_pack_shift))
                if cam >= cam_pos.shape[0]:
                    return
                pixel_in_tile &= (RENDER_TILE_PIXELS >> camera_pack_shift) - 1
                tile_height = wp.max(1, tile_height >> camera_pack_shift)
        if wp.static(packed):
            scene = PackedGeometry(geo, stage.packed_nodes, stage.instances, stage.packed_roots, cfg.scene_indices[cam])
        elif wp.static(scoped):
            scene = SceneGeometry(geo, cfg.scene_indices[cam])
        else:
            scene = geo
        lights = light_data
        if wp.static(packed or scoped):
            lights.region = light_data.regions[cfg.scene_indices[cam]]
        if wp.static(single_view):
            motion_start = 0
        else:
            motion_start = cam * cfg.motion_body_stride
            if cfg.motion_body_offsets.shape[0] > 0:
                motion_start = cfg.motion_body_offsets[cam]
        clamp = cfg.clamp
        if clamp < 0.0:
            clamp = wp.max(lights.region.max_luminance, cfg.ambient_fill)
        water_limit = cfg.indirect_water_limit * lights.region.max_luminance
        if wp.static(not resume):
            px = (thread_x // RENDER_TILE_PIXELS) * tile_width + pixel_in_tile % tile_width
            py = tile_row * tile_height + pixel_in_tile // tile_width
            if px >= width or py >= height:
                return
        seed_camera = wp.where(cfg.share_camera_seed, 0, cam)
        pixel_seed = (seed_camera * height + py) * width + px
        rng = wp.rand_init(cfg.seed, pixel_seed)
        aspect = wp.float32(width) / wp.float32(height)
        rot = cam_rot[cam]
        total = wp.vec3(0.0)
        aov_albedo = wp.vec3(0.0)
        aov_normal = wp.vec3(0.0)
        aov_depth = float(0.0)
        primary_body = int(-1)
        reflection_id = int(-1)
        gloss = float(0.0)
        marker_glint = wp.vec3(0.0)
        filter_normal = wp.vec3(0.0)
        split_water = bool(False)
        primary_water_normal = wp.vec3(0.0)
        split_water_paths = wp.static(split_primary_water)
        for sample in range(spp + wp.int32(split_water_paths)):
            if sample >= spp and not split_water:
                break
            path_weight = float(1.0)
            jx = float(0.5)
            jy = float(0.5)
            if spp > 1:
                if indirect != 2:
                    # deterministic tiers: fixed stratified grid (ceil(sqrt(spp))^2 cells, spp of them used)
                    g = wp.int32(wp.ceil(wp.sqrt(wp.float32(spp))))
                    jx = (wp.float32(sample % g) + 0.5) / wp.float32(g)
                    jy = (wp.float32(sample // g) + 0.5) / wp.float32(g)
                else:
                    jx = wp.randf(rng)
                    jy = wp.randf(rng)
            sx = (2.0 * (wp.float32(px) + jx) / wp.float32(width) - 1.0) * cam_tan[cam] * aspect
            sy = (1.0 - 2.0 * (wp.float32(py) + jy) / wp.float32(height)) * cam_tan[cam]
            d = wp.normalize(rot * wp.vec3(sx, sy, -1.0))
            o = cam_pos[cam]
            throughput = wp.vec3(1.0)
            radiance = wp.vec3(0.0)
            specular_path = int(1)  # camera ray or only specular bounces so far
            first_ambient = wp.vec3(0.0)
            refracted_light_path = bool(False)
            mirror_glass_connection = bool(False)
            first_hit_water = bool(False)
            optical_primary = bool(False)
            alive = int(1)  # cleared when the path terminates on its own (vs. running out of depth)
            aov_done = int(0)
            path_len = float(0.0)
            media = wp.vec4i(-1)
            medium_count = int(0)
            track_media = cfg.nested_media and initial_media_count[cam] >= 0
            if track_media:
                media = initial_media[cam]
                medium_count = initial_media_count[cam]
            opaque_bounces = int(0)
            if wp.static(kit_reflection_budget and glossy_direct_resampling):
                primary_gloss_ray = bool(False)
            if wp.static(kit_reflection_budget):
                camera_mirror = bool(False)
                budget_opaque_reflection = bool(False)
                sharp_camera_ray = bool(False)
                layered_reflector = bool(False)
                sharp_fraction = wp.vec3(0.0)
                glass_fraction = wp.vec3(0.0)
                budgeted_fraction = wp.vec3(0.0)
                before_receiver = wp.vec3(0.0)
                reflected_ambient = wp.vec3(0.0)
            end_depth = cfg.max_depth
            if wp.static(resume):
                o = state.origin
                d = state.direction
                throughput = state.throughput
                radiance = state.radiance
                rng = state.rng
                optical_primary = state.optical_primary
                specular_path = int(0)
                aov_done = int(1)
                opaque_bounces = wp.int32(start_depth)
                if wp.static(start_depth == 1):
                    first_ambient = state.ambient_or_sharp
                if wp.static(kit_reflection_budget):
                    sharp_camera_ray = state.sharp_camera_ray
                    budget_opaque_reflection = state.budget_opaque_reflection
                    layered_reflector = state.layered_reflector
                    if wp.static(start_depth == 2):
                        sharp_fraction = state.ambient_or_sharp
            if wp.static(enqueue):
                end_depth = wp.min(cfg.max_depth, start_depth + 1)
            for depth in range(start_depth, end_depth):
                hit = trace_ray(scene, o, d, 1.0e4)
                if depth == 1 and hit.geom >= 0 and hit.t < 0.7:
                    if transmittance_of(geo, mats, hit) < 0.5:
                        # Fade the ambient occlusion to zero at the end of the local visibility range.
                        radiance -= first_ambient * (1.0 - hit.t / 0.7)
                if depth == 0:
                    first_hit_water = hit.geom == GEOM_WATER
                if (specular_path == 1 or refracted_light_path) and (depth > 0 or cfg.lights_visible != 0):
                    le = hit_light(lights, o, d, hit.t, depth > 0)
                    if le[0] + le[1] + le[2] > 0.0:
                        contribution = wp.cw_mul(throughput, le)
                        if (
                            water_limit > 0.0
                            and first_hit_water
                            and opaque_bounces > 0
                            and refracted_light_path
                            and specular_path == 0
                        ):
                            sample_lum = luminance(contribution)
                            if sample_lum > water_limit:
                                contribution *= water_limit / sample_lum
                        radiance = radiance + contribution
                        if aov_done == 0:
                            aov_albedo = aov_albedo + wp.vec3(1.0)
                            aov_normal = aov_normal + (-d)
                            aov_depth = aov_depth + path_len + hit.t
                            aov_done = 1
                        alive = int(0)
                        break
                if hit.geom < 0:
                    radiance = radiance + wp.cw_mul(throughput, sample_dome(lights, mats, d))
                    if aov_done == 0:
                        aov_albedo = aov_albedo + wp.vec3(1.0)
                        aov_depth = aov_depth + 1.0e3
                        aov_done = 1
                    alive = int(0)
                    break
                path_len = path_len + hit.t
                s = shade_surface(geo, mats, hit, o, d)
                if depth == 0:
                    optical_primary = s.trans > 0.5 or s.rough <= 0.075
                    if wp.static(record_bodies):
                        # Reflections and transmitted rays can show a different surface than the moving body.
                        if hit.geom == GEOM_DYNAMIC and not optical_primary:
                            primary_body = geo.d_body[hit.face]
                if mats.has_emission and s.front == 1:
                    emission = mats.emission[material_of(geo, hit)]
                    radiance += wp.cw_mul(throughput, emission)
                wo = -d
                if wp.static(marker_reflections):
                    if depth == 0 and cfg.marker_material[material_of(geo, hit)]:
                        reflected = wp.normalize(reflect(d, s.n))
                        if wp.dot(reflected, s.ng) > 0.0:
                            origin = s.p + s.ng * 2.0e-4
                            u = onb_u(reflected)
                            v = wp.cross(reflected, u)
                            emitter = wp.vec3(0.0)
                            # Sample a narrow lobe around the reflected direction. Each sample
                            # uses the actual light shape and stops at the nearest blocker.
                            for tap in range(7):
                                angle = 1.0471975512 * wp.float32(tap)
                                spread = wp.where(tap == 0, 0.0, 0.045)
                                ray = wp.normalize(reflected + spread * (u * wp.cos(angle) + v * wp.sin(angle)))
                                if wp.dot(ray, s.ng) > 0.0:
                                    blocker = trace_ray(scene, origin, ray, 1.0e4)
                                    emitter += hit_light(lights, origin, ray, blocker.t, True)
                            fresnel = fresnel_dielectric(wp.dot(s.n, wo), s.ior)
                            marker_glint = emitter * (fresnel * (0.3 / 7.0))
                r1 = wp.randf(rng)
                r2 = wp.randf(rng)
                r3 = wp.randf(rng)
                r4 = wp.randf(rng)

                if wp.static(kit_reflection_budget):
                    if depth == 1 and s.trans <= 0.5:
                        glass_fraction = wp.vec3(0.0)
                    if depth == 2 and s.trans <= 0.5:
                        if luminance(glass_fraction) > 0.0:
                            # A sharp mirror ray reflected at the glass interface.
                            before_receiver = radiance
                            budgeted_fraction = glass_fraction
                        elif layered_reflector and luminance(sharp_fraction) > 0.0:
                            # Approximate the continuation through a layered reflector's sharp lobe.
                            # An uncoated mirror keeps its original path to the lit receiver.
                            receiver_diffuse = diffuse_reflectance(s, wp.max(wp.dot(s.n, wo), 0.0))
                            if luminance(receiver_diffuse * (1.0 - s.outer_coat)) > 1.0e-4:
                                before_receiver = radiance
                                budgeted_fraction = sharp_fraction
                                dome_luminance = luminance(lights.dome)
                                ambient_tint = wp.vec3(1.0)
                                if dome_luminance > 0.0:
                                    ambient_tint = lights.dome / dome_luminance
                                reflected_ambient = (
                                    wp.cw_mul(wp.cw_mul(throughput, sharp_fraction), ambient_tint) * cfg.ambient_fill
                                )

                # ---- clear dielectric (glass, water): Fresnel split ----
                if wp.static(not packed) and s.trans > 0.5:
                    if depth == 1 and mirror_glass_connection:
                        # Search for an emitter after the reflected ray interacts with the dielectric.
                        refracted_light_path = True
                    if cfg.clear_surface_guides and depth == 0 and sample < spp:
                        if cfg.reflection_history != 0 and hit.geom == GEOM_WATER:
                            reflection_id = WATER_HISTORY_ID
                        # Give OIDN a consistent guide while Fresnel sampling alternates the light path.
                        aov_albedo = wp.vec3(1.0)
                        aov_normal = s.n
                        aov_depth = path_len
                        aov_done = 1
                    material = material_of(geo, hit)
                    thin = mats.thin_walled[material]
                    eta = wp.where(s.front == 1 or thin, s.ior, 1.0 / s.ior)
                    medium = int(-1)
                    transition = int(-1)
                    if track_media and thin and medium_count > 0:
                        eta = s.ior / geo.medium_ior[media[medium_count - 1]]
                    if track_media and not thin:
                        if hit.geom == GEOM_STATIC:
                            medium = geo.s_medium[hit.face]
                        elif hit.geom == GEOM_DYNAMIC:
                            medium = geo.d_medium[hit.face]
                        if medium >= 0:
                            incident = float(1.0)
                            if medium_count > 0:
                                incident = geo.medium_ior[media[medium_count - 1]]
                            if s.front != 0:
                                if medium_count < 4:
                                    transition = medium_count
                                    eta = s.ior / incident
                            else:
                                for layer in range(medium_count - 1, -1, -1):
                                    if media[layer] == medium:
                                        transition = layer
                                        break
                                if transition >= 0:
                                    eta = 1.0
                                    if transition == medium_count - 1:
                                        target_ior = float(1.0)
                                        if medium_count > 1:
                                            target_ior = geo.medium_ior[media[medium_count - 2]]
                                        eta = target_ior / incident
                    interface_normal = s.n
                    macro_normal = s.n
                    alpha = float(0.0)
                    if indirect == 2 and s.ior != 1.0:
                        roughness = s.rough
                        if roughness > 0.0:
                            if wp.dot(macro_normal, wo) <= 0.0:
                                macro_normal = s.ng
                            alpha = roughness * roughness
                            if depth == 0 and sample >= spp:
                                # Both branches use the same microfacet at the first water hit.
                                interface_normal = primary_water_normal
                            else:
                                interface_normal = visible_ggx_half(macro_normal, wo, alpha, r2, r3)
                                if depth == 0:
                                    primary_water_normal = interface_normal
                    cos_i = wp.dot(interface_normal, wo)
                    fr = fresnel_dielectric(cos_i, eta)
                    refl = wp.normalize(reflect(d, interface_normal))
                    # refraction direction (Snell), eta_ratio = n_i / n_t
                    k = 1.0 / eta
                    c2 = 1.0 - k * k * (1.0 - cos_i * cos_i)
                    refracted = d * k + interface_normal * (k * cos_i - wp.sqrt(wp.max(c2, 0.0)))
                    if thin:
                        c2 = 1.0
                        refracted = d
                        if alpha > 0.0:
                            # Fold the glossy reflection direction through the sheet to the transmitted side.
                            refracted = reflect(refl, macro_normal)
                    if indirect == 2 and (
                        wp.dot(refl, s.ng) <= 0.0
                        or (c2 > 0.0 and wp.dot(refracted, s.ng) >= 0.0)
                        or (
                            alpha > 0.0
                            and (
                                wp.dot(refl, macro_normal) <= 0.0
                                or (c2 > 0.0 and wp.dot(refracted, macro_normal) >= 0.0)
                            )
                        )
                    ):
                        # Use the geometric interface if shading would send a branch across the wrong hemisphere.
                        alpha = 0.0
                        cos_i = wp.clamp(wp.dot(s.ng, wo), 0.0, 1.0)
                        fr = fresnel_dielectric(cos_i, eta)
                        refl = wp.normalize(reflect(d, s.ng))
                        c2 = 1.0 - k * k * (1.0 - cos_i * cos_i)
                        refracted = d * k + s.ng * (k * cos_i - wp.sqrt(wp.max(c2, 0.0)))
                        if thin:
                            c2 = 1.0
                            refracted = d
                    transmitted = bool(False)
                    if indirect != 2:
                        # deterministic: follow refraction, add the reflection's environment estimate (a random
                        # reflect-or-refract choice per sample would leave salt-and-pepper speckle at low spp)
                        if c2 <= 0.0:
                            d = refl
                        else:
                            env = lights.ambient
                            if indirect == 1:
                                env = probe_irradiance(grid, s.p, refl)
                            radiance = radiance + wp.cw_mul(throughput, wp.cw_mul(env, s.tint)) * fr
                            d = wp.normalize(refracted)
                            throughput = throughput * (1.0 - fr)
                            transmitted = True
                    else:
                        reflect_ray = c2 <= 0.0 or r1 < fr
                        if split_water_paths and depth == 0 and first_hit_water and c2 > 0.0 and fr > 0.0:
                            # Evaluate both branches for the camera-visible water interface only.
                            split_water = True
                            reflect_ray = sample >= spp
                            path_weight = wp.where(reflect_ray, fr, 1.0 - fr)
                            if reflect_ray:
                                aov_done = 1  # The transmitted pass already wrote the guides.
                        if reflect_ray:
                            if wp.static(kit_reflection_budget):
                                if depth == 1:
                                    # Preserve more of the strong reflection at grazing incidence.
                                    passing = 1.0 - fr
                                    glass_fraction *= wp.where(hit.geom == GEOM_WATER, 0.0, passing * passing)
                            d = refl
                        else:
                            if wp.static(kit_reflection_budget):
                                if depth == 1:
                                    glass_fraction = wp.vec3(0.0)
                            d = wp.normalize(refracted)
                            transmitted = True
                    if alpha > 0.0:
                        # Visible-normal sampling accounts for incident masking. Apply the outgoing term.
                        throughput *= smith_g1(wp.abs(wp.dot(macro_normal, d)), alpha)
                    # Apply the transmission color only to rays crossing the interface.
                    if transmitted:
                        if transition >= 0:
                            if s.front != 0:
                                media[transition] = medium
                                medium_count += 1
                            else:
                                for layer in range(transition, medium_count - 1):
                                    media[layer] = media[layer + 1]
                                medium_count -= 1
                        bends_light = not mats.parallel_pane[material] and not thin
                        if thin or mats.tex_roughness[material] >= 0:
                            bends_light = bends_light or s.rough > 0.0
                        if indirect == 2 and s.ior != 1.0 and bends_light:
                            # Emitter hits along this path are absent from the direct-light estimate.
                            refracted_light_path = True
                        tint = s.albedo
                        # OmniGlass texture tint is evaluated independently at each interface.
                        if not thin and mats.tex_transmission[material] < 0:
                            tint = wp.vec3(wp.sqrt(tint[0]), wp.sqrt(tint[1]), wp.sqrt(tint[2]))
                        throughput = wp.cw_mul(throughput, tint)
                    else:
                        throughput = wp.cw_mul(throughput, s.tint)
                    o = s.p + d * 5.0e-4
                    if indirect == 2:
                        # Move onto the intended side without a large normal offset at grazing angles.
                        normal_step = wp.clamp(5.0e-4 * wp.abs(wp.dot(d, s.ng)), 2.0e-6, 2.0e-4)
                        o = s.p + s.ng * wp.where(transmitted, -normal_step, normal_step)
                    continue

                guide_normal = wp.vec3(s.n)
                guide_depth = float(path_len)

                if (
                    polished_light_hits != 0
                    and indirect == 2
                    and depth == 0
                    and lights.region.count > 0
                    and s.rough <= 0.035
                ):
                    cos_view = wp.max(0.0, wp.dot(s.n, wo))
                    glossy = glossy_reflectance(s, cos_view) * (1.0 - s.outer_coat)
                    diffuse = diffuse_reflectance(s, cos_view) * (1.0 - s.outer_coat)
                    if luminance(glossy) > 0.12 and luminance(diffuse) + s.outer_coat < 0.5 * luminance(glossy):
                        reflected = wp.normalize(reflect(d, s.n))
                        if wp.dot(reflected, s.ng) > 0.0:
                            if wp.static(kit_reflection_budget):
                                camera_mirror = True
                            origin = s.p + s.ng * 2.0e-4
                            blocker = trace_ray(scene, origin, reflected, 1.0e4)
                            # Estimate the sharp lobe with a reflected ray to the first surface.
                            s.delta_direct = 1
                            emitted = hit_light(lights, origin, reflected, blocker.t, True)
                            radiance += wp.cw_mul(throughput, wp.cw_mul(glossy, emitted))
                            clear_blocker = blocker.geom >= 0 and transmittance_of(geo, mats, blocker) >= 0.5
                            if clear_blocker:
                                mirror_glass_connection = luminance(emitted) <= 0.0
                            else:
                                if wp.static(kit_reflection_budget):
                                    budget_opaque_reflection = True
                                if cfg.mirror_guides != 0 and blocker.geom >= 0 and luminance(emitted) <= 0.0:
                                    # Reuse the mirror hit to guide denoising and reproject the virtual image.
                                    # Only the native history filter needs a material ID and motion mask.
                                    p0 = corner_pts(geo, blocker.geom, blocker.face, 0)
                                    p1 = corner_pts(geo, blocker.geom, blocker.face, 1)
                                    p2 = corner_pts(geo, blocker.geom, blocker.face, 2)
                                    normal = wp.cross(p1 - p0, p2 - p0)
                                    if wp.length(normal) > 1.0e-9:
                                        normal = wp.normalize(normal)
                                        if wp.dot(normal, reflected) > 0.0:
                                            normal = -normal
                                        guide_normal = reflect(normal, s.n)
                                        guide_depth = path_len + blocker.t
                                        if cfg.reflection_history != 0:
                                            moving = False
                                            if hit.geom == GEOM_DYNAMIC:
                                                moving = bool(cfg.moved_bodies[motion_start + geo.d_body[hit.face]])
                                            if blocker.geom == GEOM_DYNAMIC:
                                                moving = (
                                                    moving or cfg.moved_bodies[motion_start + geo.d_body[blocker.face]]
                                                )
                                            if not moving:
                                                reflection_id = material_of(geo, hit) * mats.base.shape[
                                                    0
                                                ] + material_of(geo, blocker)

                if cfg.reflection_history != 0 and depth == 0 and reflection_id < 0 and s.rough >= 0.05:
                    stable = True
                    if hit.geom == GEOM_DYNAMIC:
                        stable = not cfg.moved_bodies[motion_start + geo.d_body[hit.face]]
                    if stable:
                        # The direct world-space point uses a distinct ID from every virtual mirror surface.
                        material_count = mats.base.shape[0]
                        reflection_id = material_count * material_count + material_of(geo, hit)

                # first non-specular vertex: denoiser guides
                if aov_done == 0:
                    aov_albedo = aov_albedo + s.albedo
                    aov_normal = aov_normal + guide_normal
                    aov_depth = aov_depth + guide_depth
                    aov_done = 1

                if (
                    cfg.water_receiver_guides
                    and sample < spp
                    and first_hit_water
                    and refracted_light_path
                    and opaque_bounces == 0
                ):
                    # OIDN follows the material seen through the water. The temporal
                    # filter still reprojects the water's front-surface normal and depth.
                    aov_albedo = s.albedo
                    filter_normal = s.n

                # ---- direct lighting ----
                s.trace_refraction = indirect == 2
                l1 = r1
                l2 = r2
                if soft_shadows >= 2:
                    l1 = wp.float32(0.5) + wp.float32(sample) * 0.7548777
                    l2 = wp.float32(0.5) + wp.float32(sample) * 0.5698403
                    l1 = l1 - wp.floor(l1)
                    l2 = l2 - wp.floor(l2)
                n_lights = wp.where(specular_path == 1, light_samples, light_samples_bounce)
                r_sel = wp.randf(rng)
                if wp.static(glossy_direct_resampling):
                    textured_gloss = (
                        depth == 0
                        and s.rough >= 0.045
                        and s.rough <= 0.22
                        and mats.tex_gloss[material_of(geo, hit)] >= 0
                    )
                    s.focus_rectangle_light = textured_gloss
                    if textured_gloss and cfg.reflection_history:
                        gloss = wp.log(s.rough)
                    replicas = wp.where(textured_gloss, 2, 1)
                    direct = sample_direct_light(
                        scene,
                        mats,
                        lights,
                        s,
                        wo,
                        soft_shadows,
                        l1,
                        l2,
                        n_lights,
                        r_sel,
                        cfg.seed + 19477,
                        pixel_seed,
                        replicas,
                    )
                else:
                    direct = direct_light(scene, mats, lights, s, wo, soft_shadows, l1, l2, n_lights, r_sel)
                radiance = radiance + wp.cw_mul(throughput, direct)
                if wp.static(kit_reflection_budget and glossy_direct_resampling):
                    # Keep lighting at the first two opaque surfaces seen in a glossy reflection.
                    if primary_gloss_ray and depth == 2 and opaque_bounces == 2:
                        break

                ndv = wp.max(wp.dot(s.n, wo), 1.0e-4)
                fspec = glossy_reflectance(s, ndv)
                kd = diffuse_reflectance(s, ndv)

                if indirect == 2:
                    if depth == 0 and cfg.ambient_fill > 0.0:
                        ambient_response = kd * (1.0 - s.outer_coat)
                        m = material_of(geo, hit)
                        if mats.vray_bitmap[m] and mats.tex_refl[m] >= 0:
                            # Kit's scene ambient uses normal-incidence reflectivity for authored VRay maps.
                            # An unauthored VRayBitmap IOR evaluates to zero, which gives R0 = 1 here.
                            r0 = wp.where(mats.tex_r0[m] >= 0, s.r0, 1.0)
                            maximum = wp.max(s.tint[0], wp.max(s.tint[1], s.tint[2]))
                            reflectivity = s.spec * maximum * r0
                            # Convert the measured VRay diffuse response to the shared ambient-fill scale.
                            ambient_response = s.albedo * ((1.0 - s.metal) * (1.0 - reflectivity) * 1.091)
                        first_ambient = wp.cw_mul(throughput, ambient_response) * cfg.ambient_fill
                        radiance += first_ambient
                    # Transmission continues above without spending the opaque-surface budget.
                    opaque_bounces += 1
                    if max_opaque_bounces > 0 and opaque_bounces >= max_opaque_bounces:
                        break
                    # ---- path tracing: sample the diffuse, tinted GGX, or white coat lobe ----
                    p_spec = wp.clamp(luminance(fspec) / (luminance(fspec) + luminance(kd) + 1.0e-6), 0.1, 0.9)
                    if luminance(kd) < 1.0e-4:
                        p_spec = 1.0
                    p_coat = float(0.0)
                    if s.outer_coat > 0.0:
                        base_energy = (1.0 - s.outer_coat) * luminance(fspec + kd)
                        p_coat = wp.clamp(s.outer_coat / (s.outer_coat + base_energy), 0.03, 0.98)
                    if wp.static(kit_reflection_budget):
                        if depth == 0 and camera_mirror:
                            sharp_camera_ray = r3 >= p_coat and r3 < p_coat + (1.0 - p_coat) * p_spec
                    if depth == 0:
                        mirror_glass_connection = (
                            mirror_glass_connection and r3 >= p_coat and r3 < p_coat + (1.0 - p_coat) * p_spec
                        )
                    # Only a diffuse continuation samples the hemisphere for ambient visibility.
                    if depth == 0 and r3 < p_coat + (1.0 - p_coat) * p_spec:
                        first_ambient = wp.vec3(0.0)
                    wi = wp.vec3(0.0)
                    if r3 < p_coat:
                        hvec = ggx_sample_h(s.n, 1.0, wp.randf(rng), wp.randf(rng))
                        wi = reflect(-wo, hvec)
                    elif r3 < p_coat + (1.0 - p_coat) * p_spec:
                        if wp.static(kit_reflection_budget and glossy_direct_resampling):
                            if depth == 0:
                                primary_gloss_ray = textured_gloss
                        alpha = wp.max(s.rough * s.rough, MIN_GGX_ALPHA)
                        hvec = ggx_sample_h(s.n, alpha, wp.randf(rng), wp.randf(rng))
                        wi = reflect(-wo, hvec)
                    else:
                        r_diff_u = wp.randf(rng)
                        r_diff_v = wp.randf(rng)
                        if s.diffuse_normalization > 1.0:
                            wi = clipped_cosine_sample(s.n, s.ng, r_diff_u, r_diff_v)
                        else:
                            wi = cosine_dir(s.n, r_diff_u, r_diff_v)
                    ndl = wp.dot(s.n, wi)
                    if ndl <= 0.0 or wp.dot(s.ng, wi) <= 0.0:
                        alive = int(0)
                        break
                    # Use the full mixture PDF for all three sampling branches.
                    alpha2 = wp.max(s.rough * s.rough, MIN_GGX_ALPHA)
                    hh = wp.normalize(wi + wo)
                    ndh = wp.max(wp.dot(s.n, hh), 1.0e-4)
                    half_to_ray = ndh / (4.0 * wp.max(wp.dot(wo, hh), 1.0e-4))
                    pdf_spec = ggx_d(ndh, alpha2) * half_to_ray
                    pdf_diff = ndl / PI
                    if s.diffuse_normalization > 1.0:
                        pdf_diff *= s.diffuse_normalization
                    pdf = p_spec * pdf_spec + (1.0 - p_spec) * pdf_diff
                    if p_coat > 0.0:
                        pdf = pdf * (1.0 - p_coat) + p_coat * half_to_ray / PI
                    brdf = eval_brdf_cos(s, wo, wi, 0)
                    if wp.static(kit_reflection_budget):
                        if depth == 0 and sharp_camera_ray:
                            broad = eval_brdf_cos(s, wo, wi, 1)
                            glass_fraction = wp.cw_div(
                                wp.max(brdf - broad, wp.vec3(0.0)), wp.max(brdf, wp.vec3(1.0e-10))
                            )
                        if depth == 1 and sharp_camera_ray and budget_opaque_reflection and s.rough <= 0.075:
                            broad = eval_brdf_cos(s, wo, wi, 1)
                            sharp_fraction = wp.cw_div(
                                wp.max(brdf - broad, wp.vec3(0.0)), wp.max(brdf, wp.vec3(1.0e-10))
                            )
                            layered_reflector = s.outer_coat > 0.0
                    throughput = wp.cw_mul(throughput, brdf) / wp.max(pdf, 1.0e-6)
                    specular_path = 0
                    refracted_light_path = False
                    energy = wp.max(throughput[0], wp.max(throughput[1], throughput[2]))
                    normal_roulette = depth >= 2 or (early_roulette != 0 and depth == 1 and energy < 0.65)
                    budget_thinning = opaque_bounces == 2 and cfg.third_bounce_survival < 1.0
                    if normal_roulette or budget_thinning:
                        q = wp.where(normal_roulette, wp.clamp(energy, 0.05, 0.95), 1.0)
                        if budget_thinning:
                            # Protect indirect light after mirror and transmission events. Weight the
                            # surviving paths by the full probability to preserve the expected radiance.
                            q *= wp.where(optical_primary, cfg.optical_bounce_survival, cfg.third_bounce_survival)
                        if r4 > q:
                            alive = int(0)
                            break
                        throughput = throughput / q
                    o = s.p + s.ng * 2.0e-4
                    d = wi
                    if wp.static(enqueue):
                        if depth + 1 < cfg.max_depth:
                            next_ray = _PathState()
                            next_ray.origin = o
                            next_ray.direction = d
                            next_ray.throughput = throughput
                            next_ray.radiance = radiance
                            next_ray.rng = rng
                            next_ray.pixel = (cam * height + py) * width + px
                            next_ray.optical_primary = optical_primary
                            next_ray.ambient_or_sharp = first_ambient
                            if wp.static(kit_reflection_budget):
                                next_ray.sharp_camera_ray = sharp_camera_ray
                                next_ray.budget_opaque_reflection = budget_opaque_reflection
                                next_ray.layered_reflector = layered_reflector
                                if wp.static(start_depth == 1):
                                    next_ray.ambient_or_sharp = sharp_fraction
                            dest = wp.atomic_add(queues.counts, start_depth, 1)
                            queues.paths[start_depth, dest] = next_ray
                        break
                    continue

                # ---- approximate indirect diffuse ----
                env_d = lights.ambient
                if indirect == 1:
                    env_d = probe_irradiance(grid, s.p, s.n)
                # Approximate the broad coat with the same ambient or probe term as diffuse,
                # weighted by the hemispherical integral of its alpha=1 BRDF.
                coat_response = s.outer_coat * (2.0 * (1.0 - wp.log(2.0))) / (1.0 + ndv)
                broad_response = kd * (1.0 - s.outer_coat) + wp.vec3(coat_response)
                radiance = radiance + wp.cw_mul(throughput, wp.cw_mul(broad_response, env_d))
                fspec = fspec * (1.0 - s.outer_coat)

                # ---- specular continuation for shiny surfaces, environment estimate for the rest ----
                if s.rough < 0.3 and luminance(fspec) > 0.05:
                    wi = reflect(d, s.n)
                    if glossy_sampling != 0:
                        alpha = wp.max(s.rough * s.rough, MIN_GGX_ALPHA)
                        hvec = ggx_sample_h(s.n, alpha, r3, r4)
                        wi = reflect(d, hvec)
                    if wp.dot(wi, s.ng) <= 0.0:
                        alive = int(0)
                        break
                    throughput = wp.cw_mul(throughput, fspec)
                    o = s.p + s.ng * 2.0e-4
                    d = wp.normalize(wi)
                    continue
                env_s = lights.ambient
                if indirect == 1:
                    env_s = probe_irradiance(grid, s.p, wp.normalize(reflect(d, s.n)))
                radiance = radiance + wp.cw_mul(throughput, wp.cw_mul(fspec, env_s))
                alive = int(0)
                break
            if alive == 1 and indirect != 2:
                # out of depth inside a specular chain (e.g. glass walls + water): close with the ambient estimate
                env = lights.ambient
                if indirect == 1:
                    env = probe_irradiance(grid, o, d)
                radiance = radiance + wp.cw_mul(throughput, env)
            if wp.static(kit_reflection_budget):
                if luminance(budgeted_fraction) > 0.0:
                    sharp_tail = wp.cw_mul(wp.max(radiance - before_receiver, wp.vec3(0.0)), budgeted_fraction)
                    radiance += reflected_ambient - sharp_tail
            # Apply the same firefly clamp as stochastic Fresnel, before weighting either branch.
            lum = luminance(radiance)
            if lum > clamp:
                radiance = radiance * (clamp / lum)
            total = total + radiance * path_weight
        inv = 1.0 / wp.float32(spp)
        radiance_out[cam, py, px] = total * inv
        if wp.static(resume):
            # The primary pass already wrote this pixel's denoising guides.
            return
        albedo_out[cam, py, px] = aov_albedo * inv
        nl = wp.length(aov_normal)
        geometric_guide = wp.where(nl > 0.0, aov_normal / nl, wp.vec3(0.0))
        normal_out[cam, py, px] = geometric_guide
        if cfg.water_receiver_guides:
            filter_normal_out[cam, py, px] = wp.where(wp.length(filter_normal) > 0.0, filter_normal, geometric_guide)
        depth_out[cam, py, px] = aov_depth * inv
        if wp.static(record_bodies):
            cfg.primary_bodies[cam, py, px] = primary_body
        if wp.static(marker_reflections):
            marker_out[cam, py, px] = marker_glint
        if cfg.reflection_history != 0:
            reflection_id_out[cam, py, px] = reflection_id
        if wp.static(glossy_direct_resampling):
            if cfg.reflection_history:
                gloss_out[cam, py, px] = gloss

    wp.set_module_options({"fast_math": True}, module=render_kernel.module)
    return render_kernel


# ----------------------------------------------------------------------------------------------------------
# probe bake
# ----------------------------------------------------------------------------------------------------------


@wp.kernel
def bake_probes_kernel(
    geo: Geometry,
    mats: Materials,
    lights: LightSet,
    prev: ProbeGrid,
    use_prev: wp.int32,
    origin: wp.vec3,
    cell: wp.float32,
    nx: wp.int32,
    ny: wp.int32,
    samples: wp.int32,
    seed: wp.int32,
    cube_out: wp.array(dtype=wp.vec3),
    backface_out: wp.array(dtype=wp.float32),
):
    probe, axis = wp.tid()
    ix = probe % nx
    iy = (probe // nx) % ny
    iz = probe // (nx * ny)
    p = origin + wp.vec3(wp.float32(ix), wp.float32(iy), wp.float32(iz)) * cell
    sgn = wp.where(axis % 2 == 0, 1.0, -1.0)
    ax = axis // 2
    n = wp.vec3(wp.where(ax == 0, sgn, 0.0), wp.where(ax == 1, sgn, 0.0), wp.where(ax == 2, sgn, 0.0))
    rng = wp.rand_init(seed, probe * 6 + axis)
    acc = wp.vec3(0.0)
    back = float(0.0)
    for _ in range(samples):
        d = cosine_dir(n, wp.randf(rng), wp.randf(rng))
        hit = trace(geo, p, d, 1.0e4)
        # emitters are excluded: shading adds direct light itself, probes only carry indirect light
        le = hit_light(lights, p, d, hit.t)
        if le[0] + le[1] + le[2] > 0.0:
            continue
        if hit.geom < 0:
            acc = acc + sample_dome(lights, mats, d)
            continue
        s = shade_surface(geo, mats, hit, p, d)
        if s.front == 0 and s.trans < 0.5:
            back = back + 1.0
            continue
        if s.trans > 0.5:
            # see through glass/water approximately: skip it
            continue
        wo = -d
        # diffuse-only outgoing radiance at the hit: direct + previous-bounce indirect
        s.albedo = s.albedo * (1.0 - s.outer_coat)
        s.outer_coat = 0.0
        s.metal = 0.0
        s.spec = 0.0
        lo = direct_light(geo, mats, lights, s, wo, 1, wp.randf(rng), wp.randf(rng), 0, 0.5)
        if use_prev != 0:
            lo = lo + wp.cw_mul(s.albedo, probe_irradiance(prev, s.p, s.n))
        acc = acc + lo
    cube_out[probe * 6 + axis] = acc / wp.float32(samples)
    backface_out[probe * 6 + axis] = back / wp.float32(samples)


# ----------------------------------------------------------------------------------------------------------
# dynamic geometry update, denoise, tonemap
# ----------------------------------------------------------------------------------------------------------


@wp.kernel
def smooth_normals_scatter(idx: wp.array(dtype=wp.int32), nrm: wp.array(dtype=wp.vec3), acc: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    i0 = idx[3 * t]
    i1 = idx[3 * t + 1]
    i2 = idx[3 * t + 2]
    total = nrm[i0] + nrm[i1] + nrm[i2]
    wp.atomic_add(acc, i0, total)
    wp.atomic_add(acc, i1, total)
    wp.atomic_add(acc, i2, total)


@wp.kernel
def normalize_kernel(acc: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    n = wp.length(acc[i])
    if n > 1.0e-12:
        out[i] = acc[i] / n


@wp.kernel
def pose_dynamic_kernel(
    local_pts: wp.array(dtype=wp.vec3),
    local_nrm: wp.array(dtype=wp.vec3),
    body: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    moved: wp.array(dtype=wp.bool),
    out_pts: wp.array(dtype=wp.vec3),
    out_nrm: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    body_index = body[i // 3]
    if moved.shape[0] and not moved[body_index]:
        return
    x = body_q[body_index]
    out_pts[i] = wp.transform_point(x, local_pts[i])
    out_nrm[i] = wp.transform_vector(x, local_nrm[i])


@wp.kernel
def atrous_kernel(
    color_in: wp.array(dtype=wp.vec3, ndim=3),
    albedo: wp.array(dtype=wp.vec3, ndim=3),
    normal: wp.array(dtype=wp.vec3, ndim=3),
    depth: wp.array(dtype=wp.float32, ndim=3),
    step: wp.int32,
    sigma_l: wp.float32,
    color_out: wp.array(dtype=wp.vec3, ndim=3),
):
    """One iteration of an edge-avoiding a-trous wavelet filter on demodulated irradiance."""
    cam, y, x = wp.tid()
    h = color_in.shape[1]
    w = color_in.shape[2]
    c0 = color_in[cam, y, x]
    n0 = normal[cam, y, x]
    z0 = depth[cam, y, x]
    l0 = luminance(c0)
    acc = wp.vec3(0.0)
    wsum = float(0.0)
    for j in range(-2, 3):
        for i in range(-2, 3):
            xx = wp.clamp(x + i * step, 0, w - 1)
            yy = wp.clamp(y + j * step, 0, h - 1)
            k = (1.0 - 0.375 * wp.float32(wp.abs(i))) * (1.0 - 0.375 * wp.float32(wp.abs(j)))  # ~B3 spline
            c = color_in[cam, yy, xx]
            nn = normal[cam, yy, xx]
            wn = wp.pow(wp.max(0.0, wp.dot(n0, nn)), 64.0)
            if wp.dot(n0, n0) < 0.5 and wp.dot(nn, nn) < 0.5:
                wn = 1.0  # both background / emitter pixels
            wz = wp.exp(-wp.abs(depth[cam, yy, xx] - z0) / (0.02 * z0 * wp.float32(step) + 1.0e-3))
            wl = wp.exp(-wp.abs(luminance(c) - l0) / (sigma_l * (l0 + 0.05) + 1.0e-4))
            wgt = k * wn * wz * wl
            acc = acc + c * wgt
            wsum = wsum + wgt
    color_out[cam, y, x] = acc / wp.max(wsum, 1.0e-6)


@wp.kernel
def outlier_clamp_kernel(color_in: wp.array(dtype=wp.vec3, ndim=3), color_out: wp.array(dtype=wp.vec3, ndim=3)):
    """Clamp each pixel to the min/max of its 8 neighbours (removes isolated fireflies and dark speckles,
    which the edge-stopping a-trous filter would otherwise preserve as 'edges')."""
    cam, y, x = wp.tid()
    h = color_in.shape[1]
    w = color_in.shape[2]
    lo = wp.vec3(1.0e30)
    hi = wp.vec3(-1.0e30)
    for j in range(-1, 2):
        for i in range(-1, 2):
            if i != 0 or j != 0:
                c = color_in[cam, wp.clamp(y + j, 0, h - 1), wp.clamp(x + i, 0, w - 1)]
                lo = wp.min(lo, c)
                hi = wp.max(hi, c)
    color_out[cam, y, x] = wp.min(wp.max(color_in[cam, y, x], lo), hi)


@wp.kernel
def demodulate_kernel(
    color: wp.array(dtype=wp.vec3, ndim=3),
    albedo: wp.array(dtype=wp.vec3, ndim=3),
    out: wp.array(dtype=wp.vec3, ndim=3),
):
    cam, y, x = wp.tid()
    a = albedo[cam, y, x]
    c = color[cam, y, x]
    out[cam, y, x] = wp.vec3(c[0] / wp.max(a[0], 0.02), c[1] / wp.max(a[1], 0.02), c[2] / wp.max(a[2], 0.02))


@wp.kernel
def remodulate_kernel(
    irr: wp.array(dtype=wp.vec3, ndim=3), albedo: wp.array(dtype=wp.vec3, ndim=3), out: wp.array(dtype=wp.vec3, ndim=3)
):
    cam, y, x = wp.tid()
    a = albedo[cam, y, x]
    out[cam, y, x] = wp.cw_mul(irr[cam, y, x], wp.vec3(wp.max(a[0], 0.02), wp.max(a[1], 0.02), wp.max(a[2], 0.02)))


@wp.func
def aces(x: wp.float32) -> wp.float32:
    # Narkowicz ACES filmic fit
    return wp.clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


@wp.func
def to_srgb(x: wp.float32) -> wp.float32:
    if x <= 0.0031308:
        return 12.92 * x
    return 1.055 * wp.pow(x, 1.0 / 2.4) - 0.055


@wp.func
def write_tonemapped_rgb(c: wp.vec3, cam: int, y: int, x: int, out: wp.array4d(dtype=wp.uint8)):
    out[cam, y, x, 0] = wp.uint8(wp.int32(to_srgb(aces(c[0])) * 255.0 + 0.5))
    out[cam, y, x, 1] = wp.uint8(wp.int32(to_srgb(aces(c[1])) * 255.0 + 0.5))
    out[cam, y, x, 2] = wp.uint8(wp.int32(to_srgb(aces(c[2])) * 255.0 + 0.5))
    if out.shape[3] == 4:
        out[cam, y, x, 3] = wp.uint8(255)


@wp.kernel
def tonemap_kernel(color: wp.array(dtype=wp.vec3, ndim=3), exposure: wp.float32, out: wp.array(dtype=wp.uint8, ndim=4)):
    cam, y, x = wp.tid()
    write_tonemapped_rgb(color[cam, y, x] * exposure, cam, y, x, out)


@wp.kernel
def tonemap_with_marker_glint(
    color: wp.array3d(dtype=wp.vec3),
    marker_glint: wp.array3d(dtype=wp.vec3),
    exposure: float,
    out: wp.array4d(dtype=wp.uint8),
):
    cam, y, x = wp.tid()
    rgb = color[cam, y, x] + marker_glint[cam, y, x]
    write_tonemapped_rgb(rgb * exposure, cam, y, x, out)


# ----------------------------------------------------------------------------------------------------------
# host side
# ----------------------------------------------------------------------------------------------------------

PRESETS = {
    # name: settings + denoise iterations
    "direct": dict(spp=1, max_depth=10, soft_shadows=0, indirect=0, glossy_sampling=0, denoise=0),
    "direct_aa4": dict(spp=4, max_depth=10, soft_shadows=0, indirect=0, glossy_sampling=0, denoise=0),
    "probe": dict(spp=1, max_depth=10, soft_shadows=0, indirect=1, glossy_sampling=0, denoise=0),
    "probe_soft": dict(spp=1, max_depth=10, soft_shadows=2, indirect=1, glossy_sampling=0, denoise=0),
    "probe_aa4": dict(spp=4, max_depth=10, soft_shadows=2, indirect=1, glossy_sampling=0, denoise=0),
    # pt*: 4 power-weighted light picks at the first diffuse/glossy vertex, 1 at later bounces (per-light cost no
    # longer scales with the light count; pt1024, the reference, still evaluates every light).
    "pt4": dict(
        spp=4,
        max_depth=8,
        soft_shadows=1,
        indirect=2,
        glossy_sampling=1,
        denoise=5,
        light_samples=4,
        light_samples_bounce=1,
    ),
    "pt16": dict(
        spp=16,
        max_depth=10,
        soft_shadows=1,
        indirect=2,
        glossy_sampling=1,
        denoise=5,
        light_samples=4,
        light_samples_bounce=1,
    ),
    "pt64": dict(
        spp=64,
        max_depth=12,
        soft_shadows=1,
        indirect=2,
        glossy_sampling=1,
        denoise=4,
        light_samples=4,
        light_samples_bounce=1,
    ),
    "pt1024": dict(spp=1024, max_depth=16, soft_shadows=1, indirect=2, glossy_sampling=1, denoise=0),
}


def look_at_rotation(pos, target, up=(0.0, 0.0, 1.0)):
    """Construct a camera basis for one view or for a batch of views."""
    pos, target, up = (np.asarray(x, dtype=np.float64) for x in (pos, target, up))
    back = pos - target
    axis = None if back.ndim == 1 else -1
    back /= np.linalg.norm(back, axis=axis, keepdims=True)
    right = np.cross(up, back)
    right /= np.linalg.norm(right, axis=axis, keepdims=True)
    true_up = np.cross(back, right)
    return np.stack([right, true_up, back], axis=-1)


def camera_rotation(camera):
    rotation = camera.get("ray_rotation")
    if rotation is None:
        rotation = look_at_rotation(camera["pos"], camera["look_at"], camera.get("up", (0.0, 0.0, 1.0)))
    return rotation


def _empty(dtype, device):
    return wp.zeros(1, dtype=dtype, device=device)


def _parallel_panes(scene):
    """Mark materials used exclusively on thin geometry with two broad, opposing faces."""
    panes = np.zeros(len(scene.materials) + 1, dtype=bool)  # The final slot is the fluid surface.
    for index, material in enumerate(scene.materials):
        if material.transmission <= 0.5 or material.ior == 1.0 or material.roughness > 0.0:
            continue
        static = scene.s_pos[scene.s_mat == index]
        dynamic = scene.d_mat == index
        groups = [static] if len(static) else []
        groups.extend(scene.d_pos[dynamic & (scene.d_body == body)] for body in np.unique(scene.d_body[dynamic]))
        if not groups:
            continue
        for triangles in groups:
            tri = triangles.astype(np.float64)
            points = np.unique(tri.reshape(-1, 3), axis=0)
            if len(points) < 6:
                break
            _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
            extent = np.ptp(points @ axes.T, axis=0)
            thickness_ratio = extent[-1] / max(extent[1], 1.0e-12)
            if not 1.0e-5 < thickness_ratio <= 0.05:
                break
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            area = np.linalg.norm(cross, axis=1)
            projected = cross @ axes[-1]
            front, back = projected > 0.999 * area, projected < -0.999 * area
            if min(area[front].sum(), area[back].sum()) < 0.4 * area.sum():
                break
        else:
            panes[index] = True
    return panes


@lru_cache(maxsize=16)
def _mixed_ray_blocks(device, image_layouts):
    # Interleave GPU blocks from the different images so small views can share the launch.
    counts = np.array(
        [groups * ((threads + RENDER_BLOCK_DIM - 1) // RENDER_BLOCK_DIM) for groups, threads in image_layouts]
    )
    images = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    starts = np.cumsum(counts) - counts
    blocks = np.arange(len(images)) - starts[images]
    order = np.argsort(blocks, kind="stable")
    return wp.array(np.column_stack((images[order], blocks[order])).astype(np.int32), dtype=wp.vec2i, device=device)


class MixedRayBatch:
    """Trace different camera resolutions in one launch using each image's own buffers."""

    def __init__(self):
        self._images = []
        self._after_trace = []

    def add(self, kernel_options, inputs, outputs):
        if not self._images:
            self._kernel_options, self._first_inputs, self._first_outputs = kernel_options, inputs, outputs
        image = _MixedRayImage()
        for name, value in zip(_MixedRayImage.vars, (*inputs, *outputs), strict=True):
            setattr(image, name, value)
        self._images.append(image)

    def after_trace(self, kernel, dim, **kwargs):
        self._after_trace.append((kernel, dim, kwargs))

    def launch(self, renderer):
        device = wp.get_device(renderer.device)
        blocks = _mixed_ray_blocks(
            device.alias, tuple((image.tile_layout[0], image.tile_layout[2]) for image in self._images)
        )
        jobs = wp.array(self._images, dtype=_MixedRayImage, device=device)
        wp.launch(
            _make_render_kernel(**self._kernel_options, mixed_resolutions=True),
            dim=blocks.shape[0] * RENDER_BLOCK_DIM,
            inputs=[
                renderer._trace_geometry(self._kernel_options),
                renderer.mats,
                renderer.lights,
                renderer.grid,
                *self._first_inputs,
                jobs,
                blocks,
                _PathQueues(),
            ],
            outputs=self._first_outputs,
            device=device,
            block_dim=RENDER_BLOCK_DIM,
        )
        for kernel, dim, kwargs in self._after_trace:
            wp.launch(kernel, dim, **kwargs)


class CameraTraceGraphCache:
    """Reuse ray launches for recurring camera batches."""

    def __init__(self):
        self._geometry = None
        self._graphs = {}
        self._candidates = {}
        self._request = 0
        self._capture_failed = False

    def launch(self, renderer, signature, camera_inputs, masks, trace, direct):
        if self._geometry is not renderer.geo.mesh:
            self._geometry = renderer.geo.mesh
            self._graphs.clear()
            self._candidates.clear()
            self._capture_failed = False
        # A reconstructed fluid surface replaces pointers used by the ray kernel every frame.
        if renderer.w_mesh is not None or self._capture_failed:
            return direct()
        stream = wp.get_stream(renderer.device)
        if stream.is_capturing:
            return direct()
        active = tuple(mask is not None for mask in masks)
        stride = next((len(mask) for mask in masks if mask is not None), 0)
        # A larger batch can replace the scratch buffers captured by the three ray launches.
        paths = renderer._path_queues.paths
        capacity = 0 if paths is None else paths.shape[1]
        key = stream.cuda_stream, signature, renderer.lights_visible, active, stride, capacity
        self._request += 1
        entry = self._graphs.pop(key, None)
        previous = self._candidates.pop(key, None)
        full = len(self._graphs) == 16
        # Keep cycling layouts from repeatedly evicting warmed graphs.
        if entry is None and (previous is None or (full and self._request - previous > len(self._graphs))):
            if len(self._candidates) == 16:
                del self._candidates[next(iter(self._candidates))]
            self._candidates[key] = self._request
            return direct()

        packed_masks = None
        if any(active):
            data = np.frombuffer(
                b"".join(mask if mask is not None else bytes(stride) for mask in masks), dtype=np.bool_
            )
            packed_masks = wp.array(data, dtype=wp.bool, device=renderer.device)
        if entry is not None:
            graph, jobs, stable_inputs, stable_masks = entry
            for target, source in zip(stable_inputs, camera_inputs[:4], strict=True):
                wp.copy(target, source)
            if stride:
                wp.copy(stable_masks, packed_masks)
            self._graphs[key] = entry
        else:
            # The first call allocated the per-resolution buffers. Keep the input addresses stable for replay.
            stable_inputs = tuple(wp.clone(array) for array in camera_inputs[:4])
            mask_views = [
                (packed_masks[i * stride : (i + 1) * stride] if stride else packed_masks) if enabled else None
                for i, enabled in enumerate(active)
            ]
            try:
                with wp.ScopedCapture(stream=stream, force_module_load=False) as capture:
                    jobs = trace((*stable_inputs, *camera_inputs[4:]), mask_views)
            except RuntimeError:
                self._capture_failed = True
                self._graphs.clear()
                self._candidates.clear()
                return direct()
            if full:
                del self._graphs[next(iter(self._graphs))]
            graph = capture.graph
            self._graphs[key] = graph, jobs, stable_inputs, packed_masks
        wp.capture_launch(graph, stream=stream)
        return jobs


def _world_child(path):
    """Return the direct child of /World containing a camera or light."""
    return "/".join(path.split("/", 3)[:3])


class WarpRenderer:
    def __init__(
        self,
        scene,
        device="cuda:0",
        ambient=0.0,
        water_ior=1.333,
        lights_visible=True,
        *,
        water_roughness=0.0,
        approximate_pane_shadows=False,
        scene_paths=(),
    ):
        self.device = device
        self.scene = scene
        wp.init()
        with wp.ScopedDevice(device):
            self._build_materials(scene, water_ior, water_roughness, approximate_pane_shadows)
            self._build_lights(scene, ambient, scene_paths)
            self._build_geometry(scene)
        self.grid = ProbeGrid()
        self.grid.enabled = 0
        self.grid.cube = _empty(wp.vec3, device)
        self.grid.valid = _empty(wp.float32, device)
        self.grid.nx = self.grid.ny = self.grid.nz = 1
        self.grid.cell = 1.0
        self.grid.origin = wp.vec3(0.0)
        self.lights_visible = lights_visible
        # The water surface changes topology every frame, so its BVH is rebuilt (not refit): LBVH builds fastest.
        self.water_bvh = "lbvh"
        self.water_smooth = 3  # neighbour-averaging passes for inferred normals
        self.bake_seconds = 0.0
        self._buffers = {}
        self._path_queues = _PathQueues()
        self._camera_wave_shape = None
        self._camera_wave_capacities = {}
        self._camera_wave_views = {}
        self._last_mesh_poses = None
        self.body_poses = None

    # -- setup --
    def _build_materials(self, scene, water_ior, water_roughness, approximate_pane_shadows):
        mats = list(scene.materials)
        from omnigibson.render_backends.warp_renderer.usd_scene_extraction import Material

        mats.append(
            Material(
                name="water", base_color=(1.0, 1.0, 1.0), roughness=water_roughness, transmission=1.0, ior=water_ior
            )
        )
        self.water_mat = len(mats) - 1
        markers = getattr(scene, "marker_materials", {})
        self._marker_material = None
        if markers:
            marker_flags = np.zeros(len(mats), dtype=bool)
            marker_flags[list(markers.values())] = True
            self._marker_material = wp.array(marker_flags, dtype=wp.bool, device=self.device)
        m = Materials()
        dev = self.device
        m.base = wp.array(np.array([x.base_color for x in mats], dtype=np.float32), dtype=wp.vec3, device=dev)
        emission = np.maximum(np.array([getattr(x, "emission", (0.0, 0.0, 0.0)) for x in mats], dtype=np.float32), 0.0)
        m.has_emission = bool(np.any(emission))
        m.emission = wp.array(emission, dtype=wp.vec3, device=dev)
        self.max_emission_luminance = float(np.max(emission @ np.array([0.2126, 0.7152, 0.0722])))
        albedo_offsets = np.array([getattr(x, "albedo_add", 0.0) for x in mats], dtype=np.float32)
        m.albedo_add = wp.array(albedo_offsets, dtype=wp.float32, device=dev)
        bitmap_flags = [getattr(x, "vray_bitmap", None) for x in mats]
        m.vray_bitmap = wp.array(
            np.array([x.height_bump if flag is None else flag for x, flag in zip(mats, bitmap_flags)], dtype=np.bool_),
            dtype=wp.bool,
            device=dev,
        )
        workflow = []
        for material in mats:
            if getattr(material, "preview_specular_workflow", False):
                workflow.append(PREVIEW_SPECULAR if material.preview_specular_srgb else PREVIEW_SPECULAR_RAW)
            else:
                workflow.append(PREVIEW_METALLIC if getattr(material, "preview_metallic_workflow", False) else 0)
        m.preview_workflow = wp.array(workflow, dtype=wp.int32, device=dev)
        m.rough = wp.array(np.array([x.roughness for x in mats], dtype=np.float32), device=dev)
        m.metal = wp.array(np.array([x.metallic for x in mats], dtype=np.float32), device=dev)
        m.spec = wp.array(np.array([x.specular for x in mats], dtype=np.float32), device=dev)
        m.tint = wp.array(np.array([x.spec_tint for x in mats], dtype=np.float32), dtype=wp.vec3, device=dev)
        m.r0 = wp.array(np.array([x.r0 for x in mats], dtype=np.float32), device=dev)
        m.tex_r0 = wp.array(np.array([x.tex_r0 for x in mats], dtype=np.int32), device=dev)
        m.trans = wp.array(np.array([x.transmission for x in mats], dtype=np.float32), device=dev)
        m.ior = wp.array(np.array([x.ior for x in mats], dtype=np.float32), device=dev)
        panes = _parallel_panes(scene) if approximate_pane_shadows else np.zeros(len(mats), dtype=bool)
        m.parallel_pane = wp.array(panes, dtype=wp.bool, device=dev)
        m.thin_walled = wp.array(
            [getattr(material, "thin_walled", False) for material in mats], dtype=wp.bool, device=dev
        )
        m.outer_coat_ior = wp.array(np.array([x.outer_coat_ior for x in mats], dtype=np.float32), device=dev)
        self.has_gloss_textures = any(material.tex_gloss >= 0 for material in mats)
        for field in ("tex_diffuse", "tex_gloss", "tex_metal", "tex_normal"):
            setattr(m, field, wp.array(np.array([getattr(x, field) for x in mats], dtype=np.int32), device=dev))
        m.height_bump = wp.array(np.array([x.height_bump for x in mats], dtype=np.bool_), dtype=wp.bool, device=dev)
        m.normal_map_scale = wp.array(
            np.asarray([getattr(x, "normal_map_scale", (1.0, 1.0)) for x in mats], np.float32),
            dtype=wp.vec2,
            device=dev,
        )
        m.normal_map_srgb = wp.array([getattr(x, "normal_map_srgb", 1) for x in mats], dtype=wp.int32, device=dev)
        m.tex_refl = wp.array(np.array([x.tex_reflection for x in mats], dtype=np.int32), device=dev)
        m.tex_transmission = wp.array([getattr(x, "tex_transmission", -1) for x in mats], dtype=wp.int32, device=dev)
        m.adapt_mapped_normal = wp.array(
            [getattr(x, "adapt_mapped_normal", False) for x in mats], dtype=wp.bool, device=dev
        )
        rough_influence = [getattr(x, "roughness_texture_influence", 1.0) for x in mats]
        rough_textures = [
            getattr(x, "tex_roughness", -1) if influence > 0.0 else -1 for x, influence in zip(mats, rough_influence)
        ]
        scalar_map_channels = [getattr(x, "scalar_map_channels", (-1, -1)) for x in mats]
        m.has_scalar_roughness = any(
            texture >= 0 and channels[0] >= 0 for texture, channels in zip(rough_textures, scalar_map_channels)
        )
        m.tex_roughness = wp.array(rough_textures, dtype=wp.int32, device=dev)
        m.metallic_texture_influence = wp.array(
            [getattr(x, "metallic_texture_influence", 1.0) for x in mats], dtype=wp.float32, device=dev
        )
        m.scalar_map_channels = wp.array(np.asarray(scalar_map_channels, np.int32), dtype=wp.vec2i, device=dev)
        m.scalar_map_srgb = wp.array(
            np.asarray([getattr(x, "scalar_map_srgb", (0, 0)) for x in mats], np.int32), dtype=wp.vec2i, device=dev
        )
        m.roughness_texture_influence = wp.array(rough_influence, dtype=wp.float32, device=dev)
        texels, offsets, ws, hs, off = [], [], [], [], 0
        stored = {}
        scalar_texels, scalar_off = [], 0
        for img in scene.textures:
            h, w = img.shape[:2]
            # Use sparse comparisons to find candidates, then check all texels before sharing data.
            preview = img[:: max(1, h // 8), :: max(1, w // 8)]
            if np.all(preview == img[0, 0]) and np.all(img == img[0, 0]):
                img = img[:1, :1]
                preview = img
                h = w = 1
            compact = img.shape[-1] == 2
            key = (h, w, compact, preview.tobytes())
            matches = stored.setdefault(key, [])
            offset = next((pos for match, pos in matches if np.array_equal(img, match)), None)
            if offset is None:
                # The sampler reads the first byte from the least significant bits.
                # Reinterpret the contiguous bytes directly without widening each channel first.
                pixels = np.ascontiguousarray(img, dtype=np.uint8)
                if compact:
                    scalar_texels.append(pixels.view("<u2").reshape(-1))
                    offset = -scalar_off - 1
                    scalar_off += w * h
                else:
                    texels.append(pixels.view("<u4").reshape(-1))
                    offset = off
                    off += w * h
                matches.append((img, offset))
            offsets.append(offset)
            ws.append(w)
            hs.append(h)
        m.texels = wp.array(np.concatenate(texels) if texels else np.zeros(1, np.uint32), dtype=wp.uint32, device=dev)
        m.gloss_texels = wp.array(
            np.concatenate(scalar_texels) if scalar_texels else np.zeros(1, np.uint16), dtype=wp.uint16, device=dev
        )
        m.tex_offset = wp.array(np.array(offsets or [0], np.int32), device=dev)
        m.tex_w = wp.array(np.array(ws or [1], np.int32), device=dev)
        m.tex_h = wp.array(np.array(hs or [1], np.int32), device=dev)
        c = np.arange(256) / 255.0
        m.srgb_lut = wp.array(
            np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32), device=dev
        )
        self.mats = m
        self.texture_bytes = int(off * 4 + scalar_off * 2)

    def _build_lights(self, scene, ambient, scene_paths):
        # Slot zero preserves the stage view for the viewer and cameras outside any scene.
        rects = scene.lights.rects
        groups = [rects[:MAX_LIGHTS]]
        self._scene_indices = {}
        if len(scene_paths) > 1:
            local = {root: [] for root in scene_paths}
            shared = []
            for rect in rects:
                local.get(_world_child(rect.get("prim_path", "")), shared).append(rect)
            for root, emitters in local.items():
                self._scene_indices[root] = len(groups)
                groups.append((emitters + shared)[:MAX_LIGHTS])

        # Pass the array descriptors once per kernel. Each ray only needs its scene's range.
        lights = self.lights = LightSet()
        dev = self.device
        rects = [r for group in groups for r in group]

        def arr(key):
            return wp.array(np.array([r[key] for r in rects] or [[0, 0, 0]], np.float32), dtype=wp.vec3, device=dev)

        def area(r):
            if r.get("kind", 0) == 0:
                return 4 * np.linalg.norm(r["u"]) * np.linalg.norm(r["v"])
            return np.pi * r["radius"] ** 2

        lights.kind = wp.array(np.array([r.get("kind", 0) for r in rects] or [0], np.int32), device=dev)
        lights.center, lights.u, lights.v = arr("center"), arr("u"), arr("v")
        lights.normal, lights.radiance = arr("normal"), arr("radiance")
        lobe_scales = [(float(r.get("diffuse", 1.0)), float(r.get("specular", 1.0))) for r in rects]
        lights.lobe_scale = wp.array(lobe_scales or [(1.0, 1.0)], dtype=wp.vec2, device=dev)
        cones = []
        for emitter in rects:
            outer = math.radians(emitter.get("cone_angle", 180.0))
            spread = outer * emitter.get("cone_softness", 0.0)
            inner = outer - spread
            cones.append((math.cos(outer), math.cos(inner), inner, 1.0 / spread if spread > 0.0 else 0.0))
        lights.cone = wp.array(cones or [(-1.0, -1.0, 0.0, 0.0)], dtype=wp.vec4, device=dev)
        lights.radius = wp.array(np.array([r.get("radius", 0.0) for r in rects] or [0], np.float32), device=dev)
        lights.area = wp.array(np.array([area(r) for r in rects] or [0], np.float32), device=dev)
        power = [
            area(r) * (0.2126 * r["radiance"][0] + 0.7152 * r["radiance"][1] + 0.0722 * r["radiance"][2]) for r in rects
        ]
        lights.power = wp.array(np.array(power or [0], np.float32), device=dev)
        lights.dome = wp.vec3(*scene.lights.dome)
        lights.dome_texture = scene.lights.dome_texture
        lights.dome_from_world = wp.mat33(*scene.lights.dome_from_world.reshape(-1).tolist())
        lights.ambient = wp.vec3(ambient, ambient, ambient)
        regions, tables = [], []
        start = proposal_start = 0
        for group in groups:
            region = LightRange()
            region.start, region.count = start, len(group)
            end = start + len(group)
            region.has_lobe_control = any(scale != (1.0, 1.0) for scale in lobe_scales[start:end])
            region.has_cones = any("cone_angle" in emitter for emitter in group)
            # Keep each room's firefly clamp independent of brighter lights elsewhere.
            lum = [
                0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                for c in [r["radiance"] for r in group] + [scene.lights.dome]
            ]
            region.max_luminance = float(max(lum + [self.max_emission_luminance, ambient, 1.0]))
            if region.count > 4:
                table = self._build_light_proposals(region, group, power[start:end], scene.s_pos)
                if table is not None:
                    region.proposal_start = proposal_start
                    proposal_start += table[0].size
                    tables.append(table)
            regions.append(region)
            start = end

        lights.region = regions[0]
        lights.regions = wp.array(regions, dtype=LightRange, device=dev)
        if tables:
            probability, alias, pdf = (np.concatenate(parts) for parts in zip(*tables))
            lights.proposal_probability = wp.array(probability, device=dev)
            lights.proposal_alias = wp.array(alias, device=dev)
            lights.proposal_pdf = wp.array(pdf, device=dev)

    @staticmethod
    def _build_light_proposals(lights, emitters, power, static_positions):
        """Build a spatial alias table with indices relative to the scene's first light."""
        power = np.maximum(np.asarray(power, dtype=np.float64), 0.0)
        if not np.isfinite(power).all() or power.sum() <= 0.0:
            return
        power /= power.sum()
        centers = np.asarray([r["center"] for r in emitters], dtype=np.float64)
        if not np.isfinite(centers).all():
            return
        # Cover the emitters and the adjacent space. Rays outside the grid can still sample every light.
        cell = 2.0
        origin, upper = centers.min(axis=0) - cell, centers.max(axis=0) + cell
        if lights.has_cones and len(static_positions):
            origin = np.minimum(origin, static_positions.min(axis=(0, 1)))
            upper = np.maximum(upper, static_positions.max(axis=(0, 1)))
        shape = np.maximum(np.ceil((upper - origin) / cell), 1.0)
        while np.prod(shape) > 16000:
            cell *= 1.25
            shape = np.maximum(np.ceil((upper - origin) / cell), 1.0)
        nx, ny, nz = (int(length) for length in shape)
        z, y, x = np.indices((nz, ny, nx), dtype=np.float64)
        positions = origin + (np.stack((x, y, z), axis=-1).reshape(-1, 3) + 0.5) * cell
        delta = positions[:, None, :] - centers
        normals = np.asarray([r["normal"] for r in emitters])
        radii = np.asarray([r.get("radius", 0.0) for r in emitters])
        sphere = np.asarray([r.get("kind", 0) == 2 for r in emitters])
        distance_sq = np.maximum(np.sum(delta * delta, axis=2), np.maximum(radii * radii, 0.2))
        cosine = np.maximum(np.sum(delta * normals, axis=2) / np.sqrt(distance_sq), 0.05)
        cosine[:, sphere] = 1.0
        mass = power * cosine / distance_sq
        if lights.has_cones:
            axes = np.sum(delta * normals, axis=2) / np.maximum(np.linalg.norm(delta, axis=2), 1e-6)
            angle = np.arccos(np.clip(axes, -1.0, 1.0))
            outer = np.deg2rad([r.get("cone_angle", 180.0) for r in emitters])
            spread = outer * np.array([r.get("cone_softness", 0.0) for r in emitters])
            transition = np.clip((angle - (outer - spread)) / np.maximum(spread, 1e-9), 0.0, 1.0)
            # The global power mixture below still gives off-center emitters a chance to be sampled.
            mass *= 1.0 - transition * transition * (3.0 - 2.0 * transition)
        mass /= np.maximum(mass.sum(axis=1, keepdims=True), 1.0e-20)
        # The global power mixture and floor keep every light selectable, including outside the grid.
        mass = 0.9 * mass + 0.1 * power + 1.0e-7
        mass /= mass.sum(axis=1, keepdims=True)
        probabilities = np.ones_like(mass, dtype=np.float32)
        aliases = np.tile(np.arange(lights.count, dtype=np.int32), (len(mass), 1))
        for row, weights in enumerate(mass * lights.count):
            small = np.flatnonzero(weights < 1.0).tolist()
            large = np.flatnonzero(weights >= 1.0).tolist()
            while small and large:
                lo, hi = small.pop(), large.pop()
                probabilities[row, lo] = weights[lo]
                aliases[row, lo] = hi
                weights[hi] -= 1.0 - weights[lo]
                (small if weights[hi] < 1.0 else large).append(hi)

        lights.proposal_origin = wp.vec3(*origin)
        lights.proposal_cell = cell
        lights.proposal_shape = wp.vec3i(nx, ny, nz)
        return probabilities.ravel(), aliases.ravel(), mass.astype(np.float32).ravel()

    def _attach_closed_media(self, scene, geo):
        """Assign an optical medium only to a single outward-facing, watertight shell."""
        groups = ((scene.s_pos, scene.s_mat), (scene.d_pos, scene.d_mat))
        offsets = [0, 0]
        assignments = []
        indices_of_refraction = []
        material_ior = np.asarray([m.ior for m in scene.materials])
        clear = (
            np.asarray(
                [m.transmission > 0.5 and not getattr(m, "thin_walled", False) for m in scene.materials], dtype=bool
            )
            & np.isfinite(material_ior)
            & (material_ior > 0.0)
        )
        for _, body, count in getattr(scene, "mesh_paths", ()):
            group = int(body >= 0)
            start = offsets[group]
            offsets[group] += count
            positions, materials = groups[group]
            if count < 4 or offsets[group] > len(positions):
                continue
            span = slice(start, offsets[group])
            tags = materials[span]
            if not np.all(clear[tags]) or np.ptp(material_ior[tags]) > 1.0e-6:
                continue
            triangles = positions[span]
            _, vertices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
            vertices = vertices.reshape(-1, 3)
            directed = np.stack((vertices, np.roll(vertices, -1, axis=1)), axis=-1).reshape(-1, 2)
            if np.any(directed[:, 0] == directed[:, 1]):
                continue
            edges = np.sort(directed, axis=1)
            order = np.lexsort((edges[:, 1], edges[:, 0]))
            edges = edges[order]
            ascending = directed[order, 0] < directed[order, 1]
            if (
                len(edges) % 2
                or not np.array_equal(edges[::2], edges[1::2])
                or np.any(ascending[::2] == ascending[1::2])
                or np.any(np.all(edges[:-2] == edges[2:], axis=1))
            ):
                continue
            # Pairing the directed edges gives the neighboring face across each edge.
            neighbors = np.empty((count, 3), dtype=np.int32)
            neighbors.reshape(-1)[order] = (order.reshape(-1, 2)[:, ::-1] // 3).ravel()
            visited = {0}
            pending = [0]
            while pending:
                for neighbor in neighbors[pending.pop()].tolist():
                    if neighbor not in visited:
                        visited.add(neighbor)
                        pending.append(neighbor)
            if len(visited) != count:
                continue
            local = triangles.astype(np.float64) - triangles[0, 0]
            volume = np.einsum("ij,ij->", local[:, 0], np.cross(local[:, 1], local[:, 2]))
            if not np.isfinite(volume) or volume <= 0.0:
                continue
            assignments.append((group, span))
            indices_of_refraction.append(float(material_ior[tags[0]]))

        self.closed_dielectrics = 0
        if len(assignments) >= 2 and offsets == [len(scene.s_pos), len(scene.d_pos)]:
            identities = [np.full(len(positions), -1, np.int32) for positions, _ in groups]
            for medium, (group, span) in enumerate(assignments):
                identities[group][span] = medium
            geo.s_medium = wp.array(identities[0], dtype=wp.int32, device=self.device)
            geo.d_medium = wp.array(identities[1], dtype=wp.int32, device=self.device)
            geo.medium_ior = wp.array(indices_of_refraction, dtype=wp.float32, device=self.device)
            self.closed_dielectrics = len(assignments)

    def scene_index(self, path):
        """Use the full stage for the viewer and cameras outside the vectorized scenes."""
        return self._scene_indices.get(_world_child(path), 0)

    def _face_groups(self, materials, dynamic):
        # Group by scene and opacity so every query keeps the original face IDs.
        groups = self._transmissive[materials]
        if self._scene_indices:
            start = 0
            for path, body, count in self.scene.mesh_paths:
                if (body >= 0) == dynamic:
                    groups[start : start + count] += 2 * self.scene_index(path)
                    start += count
        return groups

    def _update_mesh_ids(self):
        self.geo.mesh = wp.array(self._mesh_ids, dtype=wp.uint64, device=self.device)
        wp.launch(cache_scene_roots, self.geo.roots.shape, [self.geo.mesh, self.geo.roots], device=self.device)

    def _build_geometry(self, scene):
        dev = self.device
        g = Geometry()
        g.water_mat = self.water_mat
        self._attach_closed_media(scene, g)
        sp = scene.s_pos.reshape(-1, 3)
        # BVH groups: 0 opaque, 1 transmissive (glass), so shadow rays can use any-hit queries on the opaque group
        self._transmissive = np.array([m.transmission > 0.0 for m in scene.materials] + [True], np.int32)
        self.s_mesh = None
        if len(sp):
            g.s_pts = wp.array(sp, dtype=wp.vec3, device=dev)
            g.s_nrm = wp.array(scene.s_nrm.reshape(-1, 3), dtype=wp.vec3, device=dev)
            g.s_uv = wp.array(scene.s_uv.reshape(-1, 2), dtype=wp.vec2, device=dev)
            g.s_mat = wp.array(scene.s_mat, dtype=wp.int32, device=dev)
            self.s_mesh = wp.Mesh(
                points=g.s_pts,
                indices=wp.array(np.arange(len(sp), dtype=np.int32), device=dev),
                bvh_constructor="sah",
                bvh_leaf_size=BVH_LEAF_SIZE,
                groups=wp.array(self._face_groups(scene.s_mat, False), dtype=wp.int32, device=dev),
            )
        else:
            g.s_pts = _empty(wp.vec3, dev)
            g.s_nrm = _empty(wp.vec3, dev)
            g.s_uv = _empty(wp.vec2, dev)
            g.s_mat = _empty(wp.int32, dev)
        nd = len(scene.d_pos)
        self.d_mesh = None
        self._rigid_bvh = None
        self._pack_dynamic = (
            bool(self._scene_indices)
            and self.s_mesh is None
            and not self._transmissive[scene.d_mat].any()
            and wp.get_device(dev).is_cuda
        )
        self._mesh_body_indices, self._mesh_body_triangle_counts = np.unique(scene.d_body, return_counts=True)
        if nd:
            self.d_local = wp.array(scene.d_pos.reshape(-1, 3), dtype=wp.vec3, device=dev)
            self.d_local_n = wp.array(scene.d_nrm.reshape(-1, 3), dtype=wp.vec3, device=dev)
            self.d_body = wp.array(scene.d_body, dtype=wp.int32, device=dev)
            self.d_pts = wp.zeros(nd * 3, dtype=wp.vec3, device=dev)
            self.d_nrm = wp.zeros(nd * 3, dtype=wp.vec3, device=dev)
            g.d_pts, g.d_nrm = self.d_pts, self.d_nrm
            g.d_uv = wp.array(scene.d_uv.reshape(-1, 2), dtype=wp.vec2, device=dev)
            g.d_mat = wp.array(scene.d_mat, dtype=wp.int32, device=dev)
        else:
            g.d_pts, g.d_nrm = _empty(wp.vec3, dev), _empty(wp.vec3, dev)
            g.d_uv, g.d_mat = _empty(wp.vec2, dev), _empty(wp.int32, dev)
        g.w_pts, g.w_nrm, g.w_idx = _empty(wp.vec3, dev), _empty(wp.vec3, dev), _empty(wp.int32, dev)
        self.w_mesh = None
        g.d_body = self.d_body if nd else _empty(wp.int32, dev)
        self.geo = g
        self._mesh_ids = np.zeros(3, dtype=np.uint64)
        if self.s_mesh is not None:
            self._mesh_ids[0] = self.s_mesh.id
        self.geo.roots = wp.empty((len(self._scene_indices) + 1, 5), dtype=wp.int32, device=dev)
        self._update_mesh_ids()

    # -- per frame --
    def set_body_q(self, body_q):
        if self.d_mesh is None and len(self.scene.d_pos) == 0:
            return
        poses = np.asarray(body_q, np.float32)
        # Camera and physics-only bodies can move without changing the dynamic render mesh.
        mesh_poses = poses if len(poses) == len(self._mesh_body_indices) else poses[self._mesh_body_indices]
        moved = None
        if self.d_mesh is not None:
            changed = np.any(mesh_poses != self._last_mesh_poses, axis=1)
            if not changed.any():
                return
            # Skip vertex writes when most of the dynamic mesh held still.
            if 2 * self._mesh_body_triangle_counts[changed].sum() < len(self.scene.d_pos):
                mask = np.zeros(len(poses), dtype=bool)
                mask[self._mesh_body_indices[changed]] = True
                moved = wp.array(mask, dtype=wp.bool, device=self.device)
        bq = wp.array(poses, dtype=wp.transform, device=self.device)
        self.body_poses = bq
        n = len(self.scene.d_pos) * 3
        wp.launch(
            pose_dynamic_kernel,
            dim=n,
            inputs=[self.d_local, self.d_local_n, self.d_body, bq, moved],
            outputs=[self.d_pts, self.d_nrm],
            device=self.device,
        )
        if self.d_mesh is None:
            groups = self._face_groups(self.scene.d_mat, True)
            self.d_mesh = wp.Mesh(
                points=self.d_pts,
                indices=wp.array(np.arange(n, dtype=np.int32), device=self.device),
                bvh_constructor="sah",
                bvh_leaf_size=BVH_LEAF_SIZE,
                groups=wp.array(groups, dtype=wp.int32, device=self.device),
            )
            self._mesh_ids[1] = self.d_mesh.id
            if self._pack_dynamic:
                self._rigid_bvh = packed_bvh.build(self.scene, self.device, bq, groups, len(self._scene_indices))
                if self._rigid_bvh is not None:
                    self._packed_geo = PackedGeometry()
                    self._packed_geo.instances = self._rigid_bvh.instances
                    self._packed_geo.packed_roots = self._rigid_bvh.roots
                    self._packed_geo.packed_nodes = self._rigid_bvh.nodes
            self._update_mesh_ids()
        else:
            self.d_mesh.refit()
            if self._rigid_bvh is not None:
                self._rigid_bvh.refit(bq)
        self._last_mesh_poses = mesh_poses.copy()

    def set_water(self, points, indices, normals=None, *, spans=()):
        dev = self.device
        if points is None or len(points) == 0 or len(indices) == 0:
            self.w_mesh = None
            self._mesh_ids[2] = 0
            self._update_mesh_ids()
            return
        if (
            isinstance(points, wp.array)
            and points.dtype == wp.vec3
            and isinstance(indices, wp.array)
            and indices.dtype == wp.int32
            and isinstance(normals, wp.array)
            and normals.dtype == wp.vec3
            and len(normals) == len(points)
        ):
            # Newton can reuse its extraction buffers for another camera or viewer.
            # Own the mesh arrays so another extraction cannot invalidate this BVH.
            self.geo.w_pts = wp.clone(points, device=dev)
            self.geo.w_idx = wp.clone(indices.flatten(), device=dev)
            self.geo.w_nrm = wp.clone(normals, device=dev)
        else:
            points = points.numpy() if isinstance(points, wp.array) else points
            indices = indices.numpy() if isinstance(indices, wp.array) else indices
            normals = normals.numpy() if isinstance(normals, wp.array) else normals
            points = np.asarray(points, np.float32)
            indices = np.asarray(indices, np.int32).reshape(-1)
            inferred_normals = normals is None or len(normals) != len(points)
            if inferred_normals:
                tri = indices.reshape(-1, 3)
                fn = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
                normals = np.zeros_like(points)
                for k in range(3):
                    np.add.at(normals, tri[:, k], fn)
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            self.geo.w_pts = wp.array(points, dtype=wp.vec3, device=dev)
            self.geo.w_idx = wp.array(indices, dtype=wp.int32, device=dev)
            self.geo.w_nrm = wp.array(np.asarray(normals, np.float32), dtype=wp.vec3, device=dev)
            # Fluid reconstruction already smooths its supplied normals.
            if inferred_normals and self.water_smooth > 0:
                acc = wp.empty_like(self.geo.w_nrm)
                for _ in range(self.water_smooth):
                    acc.zero_()
                    wp.launch(
                        smooth_normals_scatter,
                        dim=len(indices) // 3,
                        inputs=[self.geo.w_idx, self.geo.w_nrm],
                        outputs=[acc],
                        device=dev,
                    )
                    wp.launch(normalize_kernel, dim=len(points), inputs=[acc], outputs=[self.geo.w_nrm], device=dev)
        groups = None
        if self._scene_indices and spans:
            slots = [2 * self.scene_index(path) for path, _ in spans]
            groups = wp.array(np.repeat(slots, [size for _, size in spans]), dtype=wp.int32, device=dev)
        self.w_mesh = wp.Mesh(
            points=self.geo.w_pts, indices=self.geo.w_idx, bvh_constructor=self.water_bvh, groups=groups
        )
        self._mesh_ids[2] = self.w_mesh.id
        self._update_mesh_ids()

    def bake_probes(self, lo, hi, cell=0.15, samples=256, bounces=2, seed=7):
        """Bake the irradiance-probe grid over the box [lo, hi] (static lighting; call after set_body_q)."""
        t0 = time.perf_counter()
        lo = np.asarray(lo, np.float64)
        hi = np.asarray(hi, np.float64)
        dims = np.maximum(np.ceil((hi - lo) / cell).astype(int) + 1, 2)
        count = int(np.prod(dims))
        dev = self.device
        grid = ProbeGrid()
        grid.enabled = 1
        grid.origin = wp.vec3(*lo.astype(np.float32))
        grid.cell = float(cell)
        grid.nx, grid.ny, grid.nz = (int(x) for x in dims)
        grid.valid = wp.ones(count, dtype=wp.float32, device=dev)
        grid.cube = wp.zeros(count * 6, dtype=wp.vec3, device=dev)
        back = wp.zeros(count * 6, dtype=wp.float32, device=dev)
        for b in range(bounces):
            cube = wp.zeros(count * 6, dtype=wp.vec3, device=dev)
            wp.launch(
                bake_probes_kernel,
                dim=(count, 6),
                inputs=[
                    self.geo,
                    self.mats,
                    self.lights,
                    grid,
                    int(b > 0),
                    grid.origin,
                    grid.cell,
                    grid.nx,
                    grid.ny,
                    samples,
                    seed + b,
                ],
                outputs=[cube, back],
                device=dev,
            )
            grid.cube = cube
            if b == 0:
                frac = back.numpy().reshape(count, 6).mean(axis=1)
                grid.valid = wp.array((frac < 0.25).astype(np.float32), device=dev)
        wp.synchronize_device(dev)
        self.grid = grid
        self.bake_seconds = time.perf_counter() - t0
        self.probe_count = count
        return self.bake_seconds

    def camera_wave_scratch_shape(self, width, height, count):
        """Keep temporary RGB storage large enough for the largest wave used at this size."""
        key = (width, height, self.w_mesh is not None)
        capacity = max(count, self._camera_wave_capacities.get(key, 0))
        self._camera_wave_capacities[key] = capacity
        return capacity, height, width

    @contextmanager
    def camera_wave_scratch(self, shape):
        """Share temporary RGB buffers with a larger wave of the same resolution."""
        previous = self._camera_wave_shape
        self._camera_wave_shape = shape
        try:
            yield
        finally:
            self._camera_wave_shape = previous

    def _buffer(self, name, shape, dtype):
        wave = self._camera_wave_shape
        if wave is not None and shape[1:] == wave[1:] and shape[0] < wave[0]:
            backing = self._buffer(name, wave, dtype)
            key = (backing.ptr, shape[0])
            view = self._camera_wave_views.get(key)
            if view is None:
                view = self._camera_wave_views[key] = backing[: shape[0]]
            return view
        key = (name, shape)
        if key not in self._buffers:
            self._buffers[key] = wp.zeros(shape, dtype=dtype, device=self.device)
        return self._buffers[key]

    def set_material_colors(self, colors):
        """Update linear base colors for the given material indices."""
        for index, color in colors.items():
            value = wp.array([color], dtype=wp.vec3, device=self.device)
            wp.copy(self.mats.base, value, dest_offset=index, count=1)

    def prepare_camera_inputs(self, cameras, *, nested_media):
        """Upload camera optics and find the dielectric volumes enclosing each camera."""
        device = self.device
        positions = wp.array(np.asarray([c["pos"] for c in cameras], np.float32), dtype=wp.vec3, device=device)
        rotations = wp.array(
            np.asarray([camera_rotation(c) for c in cameras], np.float32), dtype=wp.mat33, device=device
        )
        tangents = wp.array(
            np.asarray([math.tan(math.radians(c["fov"]) / 2) for c in cameras], np.float32), device=device
        )
        scene_indices = wp.array(
            [self.scene_index(c.get("prim_path", "")) for c in cameras], dtype=wp.int32, device=device
        )
        return self.camera_inputs_with_media(positions, rotations, tangents, scene_indices, nested_media)

    def camera_inputs_with_media(self, positions, rotations, tangents, scene_indices, nested_media):
        """Attach the initial optical media to camera arrays already on the device."""
        count = len(positions)
        device = self.device
        media = self._buffer("initial_media", (count,), wp.vec4i)
        media_counts = self._buffer("initial_media_count", (count,), wp.int32)
        if nested_media and self.closed_dielectrics >= 2:
            # One bit per closed medium keeps scratch small when many cameras share a stage.
            words = (self.closed_dielectrics + 31) // 32
            seen = self._buffer("seen_media", (count, words), wp.uint32)
            seen.zero_()
            wp.launch(
                camera_media,
                count,
                inputs=[self.geo, scene_indices, positions, seen],
                outputs=[media, media_counts],
                device=device,
            )
        return positions, rotations, tangents, scene_indices, media, media_counts

    def _trace_geometry(self, kernel_options):
        if kernel_options["trace_ray"] is trace_packed:
            self._packed_geo.base = self.geo
            return self._packed_geo
        return self.geo

    def render(
        self,
        cameras,
        width,
        height,
        preset="probe",
        exposure=1.0,
        seed=0,
        return_aovs=False,
        *,
        tonemap=True,
        camera_inputs=None,
        record_bodies=False,
        camera_capacity=None,
        pack_camera_rays=False,
        cameras_per_warp=4,
        mixed_ray_batch=None,
        **overrides,
    ):
        """Render RGB and optionally return AOVs. With tonemap=False, the RGB result is None."""
        if not tonemap and not return_aovs:
            raise ValueError("Render without tonemapping requires return_aovs=True.")
        p = dict(PRESETS[preset])
        p.update(overrides)
        if p["indirect"] == 1 and not self.grid.enabled:
            raise RuntimeError("preset needs bake_probes() first")
        if p["soft_shadows"] != 1 and p["indirect"] != 2 and p["glossy_sampling"] == 0:
            # Deterministic lighting: keep the anti-aliasing jitter pattern fixed across frames, so static pixels
            # do not shimmer in video (only stochastic tiers take a per-frame seed).
            seed = 0
        cfg = Settings()
        cfg.max_opaque_bounces = int(p.get("max_opaque_bounces", 0))
        cfg.spp, cfg.max_depth = p["spp"], p["max_depth"]
        cfg.clear_surface_guides = bool(p.get("clear_surface_guides", False)) and cfg.spp == 1
        cfg.water_receiver_guides = bool(p.get("water_receiver_guides", False)) and cfg.clear_surface_guides
        # Compile out the second camera path when primary water splitting is disabled.
        split_primary_water = (
            bool(p.get("split_primary_water", False))
            and self.w_mesh is not None
            and cfg.clear_surface_guides
            and p["indirect"] == 2
        )
        cfg.early_roulette = int(p.get("early_roulette", False))
        cfg.polished_light_hits = int(p.get("polished_light_hits", False))
        cfg.ambient_fill = float(p.get("ambient_fill", 0.0))
        cfg.third_bounce_survival = float(p.get("third_bounce_survival", 1.0))
        cfg.optical_bounce_survival = float(p.get("optical_bounce_survival", cfg.third_bounce_survival))
        moved_bodies = p.get("reflection_history_bodies")
        cfg.reflection_history = int(moved_bodies is not None and cfg.spp == 1)
        cfg.mirror_guides = int(cfg.reflection_history or p.get("mirror_guides", False))
        if cfg.reflection_history:
            cfg.moved_bodies = moved_bodies
            cfg.motion_body_stride = int(p.get("reflection_history_body_stride", 0))
            motion_offsets = p.get("reflection_history_body_offsets")
            if motion_offsets is not None:
                cfg.motion_body_offsets = motion_offsets
        cfg.soft_shadows, cfg.indirect, cfg.glossy_sampling = p["soft_shadows"], p["indirect"], p["glossy_sampling"]
        cfg.seed, cfg.exposure, cfg.lights_visible = seed, exposure, int(self.lights_visible)
        cfg.share_camera_seed = bool(p.get("share_camera_seed", False))
        cfg.clamp = float(p.get("clamp", -1.0))
        # Limit rare indirect emitter hits before denoising. Keep direct
        # transmission and specular paths at their original intensity.
        cfg.indirect_water_limit = 0.2 if self.w_mesh is not None and p.get("filter_water_fireflies", False) else 0.0
        cfg.light_samples = int(p.get("light_samples", 0))
        cfg.light_samples_bounce = int(p.get("light_samples_bounce", cfg.light_samples))
        n = len(cameras)
        dev = self.device
        cfg.nested_media = cfg.indirect == 2 and self.closed_dielectrics >= 2
        single_view = (
            n == 1
            and camera_inputs is None
            and mixed_ray_batch is None
            and not pack_camera_rays
            and p.get("reflection_history_body_offsets") is None
        )
        if camera_inputs is None:
            camera_inputs = self.prepare_camera_inputs(cameras, nested_media=cfg.nested_media)
        cam_pos, cam_rot, cam_tan, cfg.scene_indices, initial_media, initial_media_count = camera_inputs
        shape = (n, height, width)
        # The RGB launch still covers active cameras only. OIDN can replay against the larger buffers.
        filter_shape = (camera_capacity, height, width) if camera_capacity is not None else shape
        radiance = self._buffer("radiance", filter_shape, wp.vec3)
        albedo = self._buffer("albedo", filter_shape, wp.vec3)
        normal = self._buffer("normal", filter_shape, wp.vec3)
        depth = self._buffer("depth", shape, wp.float32)
        if record_bodies:
            cfg.primary_bodies = self._buffer("primary_bodies", shape, wp.int32)
        reflection_shape = shape if cfg.reflection_history else (1, 1, 1)
        reflection_id = self._buffer("reflection_id", reflection_shape, wp.int32)
        guide_shape = filter_shape if cfg.water_receiver_guides else (1, 1, 1)
        filter_normal = self._buffer("filter_normal", guide_shape, wp.vec3)
        cameras_per_warp = cameras_per_warp if pack_camera_rays else 1
        if cameras_per_warp not in (1, 4, 8, 32):
            raise ValueError("RGB ray packing supports one, four, eight, or 32 cameras per warp.")
        camera_pack_shift = cameras_per_warp.bit_length() - 1
        tile_width = min(RENDER_TILE_WIDTH, RENDER_TILE_PIXELS // cameras_per_warp)
        tile_columns = (width + tile_width - 1) // tile_width
        tile_height = max(1, RENDER_TILE_HEIGHT // cameras_per_warp)
        tile_rows = (height + tile_height - 1) // tile_height
        camera_groups = (n + cameras_per_warp - 1) // cameras_per_warp
        row_threads = tile_columns * RENDER_TILE_PIXELS
        camera_threads = tile_rows * row_threads
        interleave_camera_blocks = camera_groups > 1
        launch_dim = (camera_groups, tile_rows, row_threads)
        if interleave_camera_blocks:
            blocks_per_camera = (camera_threads + RENDER_BLOCK_DIM - 1) // RENDER_BLOCK_DIM
            launch_dim = camera_groups * blocks_per_camera * RENDER_BLOCK_DIM
        use_single_sample_pt = (
            cfg.spp == 1
            and cfg.indirect == 2
            and cfg.soft_shadows == 1
            and cfg.glossy_sampling == 1
            and cfg.early_roulette == 1
            and cfg.polished_light_hits == 1
            and cfg.max_opaque_bounces in (3, 4)
            and cfg.light_samples_bounce == 1
            and cfg.light_samples == 4
        )
        use_reflection_budget = cfg.indirect == 2 and cfg.polished_light_hits and p.get("kit_reflection_budget", False)
        use_glossy_resampling = p.get("glossy_direct_resampling", False)
        gloss_detail = use_single_sample_pt and use_glossy_resampling and cfg.reflection_history
        gloss = self._buffer("gloss", shape if gloss_detail else (1, 1, 1), wp.float32)
        marker_reflections = bool(
            p.get("marker_reflections", False)
            and use_single_sample_pt
            and self._marker_material is not None
            and return_aovs
            and not tonemap
        )
        if marker_reflections:
            cfg.marker_material = self._marker_material
        marker_glint = self._buffer("marker_glint", shape if marker_reflections else (1, 1, 1), wp.vec3)
        trace_ray = None
        if use_single_sample_pt:
            # Compile away absent mesh queries while keeping the same closest-hit order.
            if self.s_mesh is None and self.d_mesh is not None:
                trace_ray = trace_dynamic_mesh if self.w_mesh is None else trace_dynamic_and_water
                if self._rigid_bvh is not None and self.w_mesh is None:
                    trace_ray = trace_packed
            elif self.s_mesh is not None and self.w_mesh is None:
                if self.d_mesh is None:
                    trace_ray = trace_static_mesh
                elif 4 * len(self.scene.d_pos) < len(self.scene.s_pos):
                    # An early hit in a small moving mesh can prune the much larger static tree.
                    trace_ray = trace_dynamic_and_static
                else:
                    trace_ray = trace_static_and_dynamic
        if self._scene_indices and trace_ray is not trace_packed:
            trace_ray = trace_scene
        kernel_options = dict(
            single_sample_pt=use_single_sample_pt,
            kit_reflection_budget=bool(use_reflection_budget),
            glossy_direct_resampling=bool(use_single_sample_pt and use_glossy_resampling),
            trace_ray=trace_ray or trace,
            opaque_limit=cfg.max_opaque_bounces if use_single_sample_pt else 4,
            marker_reflections=marker_reflections,
            split_primary_water=split_primary_water,
            interleave_camera_blocks=interleave_camera_blocks,
            single_view=single_view,
            record_bodies=record_bodies,
        )
        trace_inputs = [
            cfg,
            cam_pos,
            initial_media,
            initial_media_count,
            cam_rot,
            cam_tan,
            width,
            height,
            camera_pack_shift,
            wp.vec3i(camera_groups, row_threads, camera_threads),
        ]
        trace_outputs = [radiance, albedo, normal, depth, reflection_id, filter_normal, gloss, marker_glint]
        if mixed_ray_batch is not None:
            mixed_ray_batch.add(kernel_options, trace_inputs, trace_outputs)
        else:
            # Only opaque rigid paths can resume without a stack of refractive media.
            # Reuse two queues across all camera shapes, sized for the largest active batch.
            queues = self._path_queues
            split = trace_ray is trace_packed and cfg.max_opaque_bounces == 3
            pixels = n * width * height
            if split:
                if queues.paths is None or queues.paths.shape[1] < pixels:
                    queues.counts = wp.empty(2, dtype=wp.int32, device=dev)
                    queues.paths = wp.empty((2, pixels), dtype=_PathState, device=dev)
                queues.counts.zero_()
            inputs = [
                self._trace_geometry(kernel_options),
                self.mats,
                self.lights,
                self.grid,
                *trace_inputs,
                self._buffer("no_mixed_ray_jobs", (0,), _MixedRayImage),
                self._buffer("no_mixed_ray_blocks", (0,), wp.vec2i),
                queues,
            ]
            for bounce in range(3) if split else (None,):
                wp.launch(
                    _make_render_kernel(**kernel_options, bounce=bounce),
                    dim=pixels if bounce else launch_dim,
                    inputs=inputs,
                    outputs=trace_outputs,
                    device=dev,
                    block_dim=RENDER_BLOCK_DIM,
                )
        color = radiance
        if p["denoise"] > 0:
            a = self._buffer("tmp_a", shape, wp.vec3)
            b = self._buffer("tmp_b", shape, wp.vec3)
            wp.launch(demodulate_kernel, dim=shape, inputs=[radiance, albedo], outputs=[b], device=dev)
            wp.launch(outlier_clamp_kernel, dim=shape, inputs=[b], outputs=[a], device=dev)
            for it in range(p["denoise"]):
                wp.launch(
                    atrous_kernel, dim=shape, inputs=[a, albedo, normal, depth, 1 << it, 0.8], outputs=[b], device=dev
                )
                a, b = b, a
            color = self._buffer("denoised", shape, wp.vec3)
            wp.launch(remodulate_kernel, dim=shape, inputs=[a, albedo], outputs=[color], device=dev)
        out = None
        if tonemap:
            out = self._buffer("ldr", (n, height, width, 3), wp.uint8)
            wp.launch(tonemap_kernel, dim=shape, inputs=[color, float(exposure)], outputs=[out], device=dev)
        if return_aovs:
            aovs = dict(radiance=color, albedo=albedo, normal=normal, depth=depth)
            if record_bodies:
                aovs["primary_bodies"] = cfg.primary_bodies
            if cfg.water_receiver_guides:
                aovs["filter_normal"] = filter_normal
            if marker_reflections:
                aovs["marker_glint"] = marker_glint
            if gloss_detail:
                aovs["gloss"] = gloss
            if cfg.reflection_history:
                aovs["reflection_id"] = reflection_id
            return out, aovs
        return out
