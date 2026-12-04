"""Preserve diffuse and gloss texture detail through denoising."""

import warp as wp

from omnigibson.render_backends.warp_renderer.ray_tracer import write_tonemapped_rgb


@wp.kernel(enable_backward=False)
def remove_albedo_detail(
    beauty: wp.array3d(dtype=wp.vec3),
    albedo: wp.array3d(dtype=wp.vec3),
    tags: wp.array3d(dtype=int),
    depth: wp.array3d(dtype=float),
    gloss: wp.array3d(dtype=float),
    first_opaque: int,
    demodulated: wp.array3d(dtype=wp.vec3),
    factor: wp.array3d(dtype=wp.vec3),
):
    cam, y, x = wp.tid()
    scale = wp.vec3(1.0)
    tag = tags[cam, y, x]
    center = albedo[cam, y, x]
    center_minimum = wp.min(center[0], wp.min(center[1], center[2]))
    diffuse_detail = gloss[cam, y, x] == 0.0 and center_minimum > 0.05
    center_luma = wp.dot(center, wp.vec3(0.2126, 0.7152, 0.0722))
    if (
        tag >= first_opaque
        and (diffuse_detail or center_luma < 0.24)
        and x > 0
        and x + 1 < beauty.shape[2]
        and y > 0
        and y + 1 < beauty.shape[1]
    ):
        z = depth[cam, y, x]
        mean = wp.vec3(0.0)
        valid = int(0)
        for i in range(4):
            nx = x + (i % 2 * 2 - 1) * (1 - i // 2)
            ny = y + (i % 2 * 2 - 1) * (i // 2)
            if tags[cam, ny, nx] == tag and wp.abs(depth[cam, ny, nx] - z) < wp.max(0.012, 0.007 * z):
                mean += albedo[cam, ny, nx]
                valid += 1
        if valid == 4:
            mean *= 0.25
            if diffuse_detail:
                delta = wp.cw_div(center - mean, wp.max(mean, wp.vec3(0.05)))
                delta = wp.max(wp.min(delta, wp.vec3(0.16)), wp.vec3(-0.16))
                scale += 0.5 * delta
            # Preserve fine contrast in dark textures while leaving room for additive reflections.
            local_luma = wp.dot(mean, wp.vec3(0.2126, 0.7152, 0.0722))
            contrast = (center_luma - local_luma) / wp.max(local_luma, 0.025)
            contrast_weight = wp.smoothstep(0.28, 0.55, wp.abs(contrast))
            dark = (1.0 - wp.smoothstep(0.09, 0.16, local_luma)) * wp.smoothstep(0.01, 0.03, local_luma)
            texture_scale = 1.0 + 0.38 * wp.clamp(contrast, -0.80, 0.85)
            scale = wp.lerp(scale, wp.vec3(texture_scale), contrast_weight * dark)
    factor[cam, y, x] = scale
    demodulated[cam, y, x] = wp.cw_div(beauty[cam, y, x], scale)


@wp.kernel(enable_backward=False)
def restore_albedo_detail(
    beauty: wp.array3d(dtype=wp.vec3),
    factor: wp.array3d(dtype=wp.vec3),
):
    cam, y, x = wp.tid()
    beauty[cam, y, x] = wp.cw_mul(beauty[cam, y, x], factor[cam, y, x])


@wp.kernel(enable_backward=False)
def gloss_features(
    color: wp.array3d(dtype=wp.vec3),
    guide: wp.array3d(dtype=float),
    ids: wp.array3d(dtype=int),
    depth: wp.array3d(dtype=float),
    first_opaque: int,
    features: wp.array3d(dtype=wp.vec2),
):
    view, y, x = wp.tid()
    features[view, y, x] = wp.vec2(0.0)
    tag = ids[view, y, x]
    rough = guide[view, y, x]
    if tag < first_opaque or rough == 0.0:
        return
    z = depth[view, y, x]
    rgb_to_y = wp.vec3(0.2126, 0.7152, 0.0722)
    g = float(0.0)
    c = float(0.0)
    n = float(0.0)
    for axis in range(4):
        xx = x + wp.where(axis == 0, -2, wp.where(axis == 1, 2, 0))
        yy = y + wp.where(axis == 2, -2, wp.where(axis == 3, 2, 0))
        if xx >= 0 and xx < color.shape[2] and yy >= 0 and yy < color.shape[1]:
            neighbor = guide[view, yy, xx]
            if ids[view, yy, xx] == tag and neighbor != 0.0 and wp.abs(depth[view, yy, xx] - z) < 0.025 * z:
                g += neighbor
                c += wp.dot(color[view, yy, xx], rgb_to_y)
                n += 1.0
    if n < 3.0:
        return
    avg = c / n
    features[view, y, x] = wp.vec2(
        rough - g / n, wp.clamp((wp.dot(color[view, y, x], rgb_to_y) - avg) / wp.max(avg, 8.0), -0.18, 0.18)
    )


@wp.kernel(enable_backward=False)
def fit_gloss_response(
    features: wp.array3d(dtype=wp.vec2),
    ids: wp.array3d(dtype=int),
    stride: int,
    coefficients: wp.array3d(dtype=float),
):
    view, j, i = wp.tid()
    x = wp.min(i * stride, features.shape[2] - 1)
    y = wp.min(j * stride, features.shape[1] - 1)
    coefficients[view, j, i] = 0.0
    tag = ids[view, y, x]
    if features[view, y, x][0] == 0.0:
        return
    sx, sy, sxx, sxy, syy, n = float(0.0), float(0.0), float(0.0), float(0.0), float(0.0), float(0.0)
    for oy in range(-4, 5):
        for ox in range(-4, 5):
            xx, yy = x + 3 * ox, y + 3 * oy
            if xx < 0 or xx >= features.shape[2] or yy < 0 or yy >= features.shape[1]:
                continue
            if ids[view, yy, xx] == tag:
                f = features[view, yy, xx]
                if f[0] == 0.0:
                    continue
                sx += f[0]
                sy += f[1]
                sxx += f[0] * f[0]
                sxy += f[0] * f[1]
                syy += f[1] * f[1]
                n += 1.0
    if n >= 28.0:
        cov = sxy - sx * sy / n
        var_x = wp.max(0.0, sxx - sx * sx / n)
        var_y = wp.max(0.0, syy - sy * sy / n)
        corr = wp.abs(cov) / wp.sqrt(wp.max(1.0e-9, var_x * var_y))
        confidence = wp.smoothstep(0.15, 0.42, corr)
        coefficients[view, j, i] = confidence * wp.clamp(cov / (var_x + 0.00004 * n), -0.65, 0.65)


@wp.func
def gloss_detail_pixel(
    color: wp.array3d(dtype=wp.vec3),
    features: wp.array3d(dtype=wp.vec2),
    ids: wp.array3d(dtype=int),
    coefficients: wp.array3d(dtype=float),
    stride: int,
    view: int,
    y: int,
    x: int,
) -> wp.vec3:
    base = color[view, y, x]
    g = features[view, y, x][0]
    if g == 0.0:
        return base
    tag = ids[view, y, x]
    left, top = x // stride, y // stride
    tx, ty = wp.float32(x % stride) / wp.float32(stride), wp.float32(y % stride) / wp.float32(stride)
    slope = float(0.0)
    for j in range(2):
        for i in range(2):
            xx = wp.min((left + i) * stride, color.shape[2] - 1)
            yy = wp.min((top + j) * stride, color.shape[1] - 1)
            if ids[view, yy, xx] == tag:
                weight = wp.where(i == 0, 1.0 - tx, tx) * wp.where(j == 0, 1.0 - ty, ty)
                slope += coefficients[view, top + j, left + i] * weight
    predicted = slope * g
    # Recover the coherent material signal and reduce the unexplained variation.
    gate = wp.smoothstep(0.08, 0.28, wp.abs(slope))
    gain = 1.1 * predicted - 0.32 * gate * (features[view, y, x][1] - predicted)
    return base * (1.0 + wp.clamp(gain, -0.08, 0.08))


@wp.kernel(enable_backward=False)
def apply_gloss_detail(
    color: wp.array3d(dtype=wp.vec3),
    features: wp.array3d(dtype=wp.vec2),
    ids: wp.array3d(dtype=int),
    coefficients: wp.array3d(dtype=float),
    stride: int,
    output: wp.array3d(dtype=wp.vec3),
):
    view, y, x = wp.tid()
    output[view, y, x] = gloss_detail_pixel(color, features, ids, coefficients, stride, view, y, x)


@wp.kernel(enable_backward=False, module="unique")
def apply_gloss_detail_and_tonemap(
    color: wp.array3d(dtype=wp.vec3),
    features: wp.array3d(dtype=wp.vec2),
    ids: wp.array3d(dtype=int),
    coefficients: wp.array3d(dtype=float),
    stride: int,
    glint: wp.array3d(dtype=wp.vec3),
    has_glint: bool,
    exposure: float,
    output: wp.array4d(dtype=wp.uint8),
):
    view, y, x = wp.tid()
    rgb = gloss_detail_pixel(color, features, ids, coefficients, stride, view, y, x)
    if has_glint:
        rgb += glint[view, y, x]
    write_tonemapped_rgb(rgb * exposure, view, y, x, output)


# Match the regular tone mapper's arithmetic while preserving that of the fit.
wp.set_module_options({"fast_math": True}, module=apply_gloss_detail_and_tonemap.module)


def _gloss_detail_inputs(renderer, color, aovs):
    shape = color.shape
    batches, height, width = shape
    device = renderer.device
    stride = 10
    grid = (batches, (height - 1) // stride + 2, (width - 1) // stride + 2)
    ids = aovs["reflection_id"]
    material_count = renderer.mats.base.shape[0]
    features = renderer._buffer("gloss_features", shape, wp.vec2)
    coefficients = renderer._buffer("gloss_coefficients", grid, wp.float32)
    wp.launch(
        gloss_features,
        shape,
        inputs=[color, aovs["gloss"], ids, aovs["depth"], material_count**2],
        outputs=[features],
        device=device,
    )
    wp.launch(fit_gloss_response, grid, inputs=[features, ids, stride], outputs=[coefficients], device=device)
    return [color, features, ids, coefficients, stride]


def restore_gloss_detail(renderer, color, aovs):
    """Apply the fitted gloss detail to an HDR image."""
    output = renderer._buffer("gloss_output", color.shape, wp.vec3)
    wp.launch(
        apply_gloss_detail,
        color.shape,
        inputs=_gloss_detail_inputs(renderer, color, aovs),
        outputs=[output],
        device=renderer.device,
    )
    return output


def tonemap_gloss_detail(renderer, color, aovs, exposure, output):
    """Apply gloss detail and write RGB(A) without a second HDR buffer."""
    wp.launch(
        apply_gloss_detail_and_tonemap,
        color.shape,
        inputs=[
            *_gloss_detail_inputs(renderer, color, aovs),
            aovs.get("marker_glint", color),
            "marker_glint" in aovs,
            float(exposure),
        ],
        outputs=[output],
        device=renderer.device,
    )
