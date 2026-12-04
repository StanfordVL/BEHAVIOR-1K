"""Keep deterministic diffuse texture detail outside the denoiser."""

import warp as wp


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
