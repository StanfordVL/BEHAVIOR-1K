"""Run with OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=warp.

Requires the newton environment, a CUDA GPU, and CUDA-enabled OIDN.
"""

import numpy as np
import pytest
import torch as th

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.objects import PrimitiveObject


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_toggle_marker_geometry_and_colors():
    from pxr import Usd, UsdGeom

    from omnigibson.render_backends.warp_backend import WarpRenderBackend
    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    body = "/Object/meta__toggle"
    marker_path = f"{body}/visuals/Marker"
    collision_path = f"{body}/collisions/Shape"
    for path in (marker_path, f"{body}/visuals/Other", collision_path):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    color = UsdGeom.Mesh.Get(stage, marker_path).CreateDisplayColorAttr([(1, 0, 0)])
    scene = extract_scene(stage, [body], marker_paths=[marker_path, collision_path])
    assert scene.mesh_paths == [(marker_path, 0, 1)]
    index = scene.marker_materials[marker_path]
    assert scene.materials[index].base_color == (1, 0, 0)
    assert scene.materials[index].specular == pytest.approx(0.16)

    backend = WarpRenderBackend()
    backend._renderer = WarpRenderer(scene, device="cpu")
    backend._marker_colors = {index: (color, (1, 0, 0))}
    backend._sync_marker_colors()
    assert backend._history_epoch == 0
    assert color.Set([(0, 1, 0)])
    backend._sync_marker_colors()
    assert backend._history_epoch == 1
    np.testing.assert_array_equal(backend._renderer.mats.base.numpy()[index], [0, 1, 0])
    backend.close()


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_toggle_glint_tracks_light_visibility_and_preserves_display_color():
    from pxr import Usd, UsdGeom, UsdLux

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    marker = UsdGeom.Mesh.Define(stage, "/Marker")
    marker.CreatePointsAttr([(-0.22, -0.22, 0), (0.22, -0.22, 0), (0.22, 0.22, 0), (-0.22, 0.22, 0)])
    marker.CreateFaceVertexCountsAttr([4])
    marker.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    marker.CreateDisplayColorAttr([(1, 0, 0)])
    light = UsdLux.RectLight.Define(stage, "/Lamp")
    light.AddTranslateOp().Set((0, 2, 1.5))
    light.CreateIntensityAttr(1200.0)
    light.CreateWidthAttr(0.8)
    light.CreateHeightAttr(0.8)
    camera = dict(pos=[0, -2, 1.5], look_at=[0, 0, 0], fov=30)

    def sample(renderer):
        _, aovs = renderer.render(
            [camera],
            32,
            32,
            preset="pt4",
            spp=1,
            denoise=0,
            max_opaque_bounces=3,
            polished_light_hits=True,
            early_roulette=True,
            marker_reflections=True,
            tonemap=False,
            return_aovs=True,
        )
        return aovs["albedo"].numpy().copy(), aovs["marker_glint"].numpy().copy()

    scene = extract_scene(stage, [], marker_paths=["/Marker"])
    renderer = WarpRenderer(scene, device="cpu", lights_visible=False)
    red, glint = sample(renderer)
    hit = np.any(glint != 0.0, axis=-1)
    assert hit.any()
    renderer.set_material_colors({scene.marker_materials["/Marker"]: (0, 1, 0)})
    green, green_glint = sample(renderer)
    np.testing.assert_array_equal(green_glint, glint)
    np.testing.assert_array_equal(red[hit], np.tile([1, 0, 0], (hit.sum(), 1)))
    np.testing.assert_array_equal(green[hit], np.tile([0, 1, 0], (hit.sum(), 1)))

    blocker = UsdGeom.Mesh.Define(stage, "/Blocker")
    blocker.CreatePointsAttr([(-0.65, 0.35, 0.75), (0.65, 0.35, 0.75), (0.65, 1.65, 0.75), (-0.65, 1.65, 0.75)])
    blocker.CreateFaceVertexCountsAttr([4])
    blocker.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    scene = extract_scene(stage, [], marker_paths=["/Marker"])
    _, blocked = sample(WarpRenderer(scene, device="cpu", lights_visible=False))
    assert not np.any(blocked)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone Warp")
def test_warp_gloss_filter_preserves_constant_material_detail():
    from types import SimpleNamespace

    import warp as wp

    from omnigibson.render_backends.warp_renderer.gloss_detail import restore_gloss_detail

    shape = (1, 24, 24)
    rgb = np.random.default_rng(23).uniform(20.0, 100.0, size=(*shape, 3)).astype(np.float32)
    color = wp.array(rgb, dtype=wp.vec3, device="cpu")
    renderer = SimpleNamespace(
        device="cpu",
        mats=SimpleNamespace(base=np.empty(4)),
        _buffer=lambda _name, shape, dtype: wp.empty(shape, dtype=dtype, device="cpu"),
    )
    guides = {
        "gloss": wp.full(shape, -2.0, dtype=wp.float32, device="cpu"),
        "reflection_id": wp.full(shape, 17, dtype=wp.int32, device="cpu"),
        "depth": wp.full(shape, 2.0, dtype=wp.float32, device="cpu"),
    }

    np.testing.assert_array_equal(restore_gloss_detail(renderer, color, guides).numpy(), rgb)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires Newton")
def test_warp_viewer_retains_history_between_captures(monkeypatch):
    from omnigibson.render_backends.warp_backend import WarpRenderBackend

    backend = WarpRenderBackend()
    history = object()
    previous_histories = []

    def render_pixels(camera, width, height, *, resource, water_mesh):
        previous_histories.append(resource.history)
        if backend.reflection_history:
            resource.history = history

    monkeypatch.setattr(backend, "_render_pixels", render_pixels)
    backend.reflection_history = True
    backend._capture({}, 4, 4)
    backend._capture({}, 4, 4)
    backend.reflection_history = False
    backend._capture({}, 4, 4)

    assert previous_histories == [None, history, None]
    backend.close()


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires Newton")
def test_warp_settled_accumulation_resets_on_camera_body_scene_and_water_changes(monkeypatch):
    from types import SimpleNamespace

    import warp as wp

    from omnigibson.render_backends.warp_backend import WarpRenderBackend
    from omnigibson.render_backends.warp_renderer import oidn

    backend = WarpRenderBackend()
    backend._renderer = SimpleNamespace(w_mesh=None, device="cpu")
    backend._body_q = np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=np.float32)
    monkeypatch.setattr(backend, "_ensure_renderer", lambda: True)
    backend.reflection_history = False
    backend.settled_accumulation = True
    camera = {"pos": [0, 0, 1], "look_at": [0, 1, 0], "fov": 60}
    resource = SimpleNamespace()
    frame = 0

    def render(renderer, denoiser, cameras, width, height, *, seed=0, postprocess=None, **kwargs):
        nonlocal reported_seed
        reported_seed = seed
        color = wp.full((1, height, width), wp.vec3(float(frame)), dtype=wp.vec3, device="cpu")
        return postprocess(color, {}) if postprocess else color

    reported_seed = None
    monkeypatch.setattr(oidn, "warp_with_oidn", render)

    def capture(expected, *, accumulating, width=2, target=resource):
        nonlocal frame
        frame += 1
        rgb = backend._render_pixels(camera, width, 2, resource=target).numpy()
        assert bool(reported_seed) == accumulating
        np.testing.assert_allclose(rgb, expected)

    capture(1, accumulating=False)
    capture(2, accumulating=True)
    capture(2.5, accumulating=True)

    camera["pos"][0] = 0.1
    capture(4, accumulating=False)
    capture(5, accumulating=True)
    backend._body_q[0, 0] = 0.2
    capture(6, accumulating=False)
    capture(7, accumulating=True)
    backend._history_epoch += 1
    capture(8, accumulating=False)
    capture(9, accumulating=True)
    capture(10, accumulating=False, width=3)
    capture(11, accumulating=True, width=3)
    capture(12, accumulating=False, width=3, target=SimpleNamespace())

    backend._renderer.w_mesh = object()
    capture(13, accumulating=False, width=3)
    capture(14, accumulating=False, width=3)
    backend._renderer.w_mesh = None
    capture(15, accumulating=False, width=3)
    capture(16, accumulating=True, width=3)
    backend.settled_accumulation = False
    capture(17, accumulating=False, width=3)
    assert resource.settled_history is None


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD")
def test_warp_uses_constant_display_color_for_unbound_meshes():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene

    stage = Usd.Stage.CreateInMemory()
    group = UsdGeom.Xform.Define(stage, "/Group")
    inherited = UsdGeom.PrimvarsAPI(group).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant
    )
    inherited.Set([(0, 0, 0), (0.13, 0.18, 0.23)])
    inherited.SetIndices([1])
    for path in ("/Group/Inherited", "/Direct", "/Bound", "/Default"):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        if path in ("/Direct", "/Bound"):
            mesh.CreateDisplayColorAttr([(0.25, 0.5, 0.75)])
        if path == "/Bound":
            material = UsdShade.Material.Define(stage, "/Material")
            shader = UsdShade.Shader.Define(stage, "/Material/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.75, 0.5, 0.25))
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    scene = extract_scene(stage, [])
    colors = {path: scene.materials[index].base_color for (path, _, _), index in zip(scene.mesh_paths, scene.s_mat)}
    np.testing.assert_allclose(colors["/Group/Inherited"], [0.13, 0.18, 0.23])
    np.testing.assert_allclose(colors["/Direct"], [0.25, 0.5, 0.75])
    np.testing.assert_allclose(colors["/Bound"], [0.75, 0.5, 0.25])
    np.testing.assert_allclose(colors["/Default"], [0.6, 0.6, 0.6])
    assert not scene.marker_materials


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD")
def test_newton_preserves_authored_dielectric_texture(tmp_path, monkeypatch):
    from PIL import Image

    from omnigibson.physics_backends import newton_visuals

    metalness = tmp_path / "metalness.png"
    Image.new("L", (4, 4), 0).save(metalness)
    monkeypatch.setattr(
        newton_visuals, "_bound_vray_texture_paths", lambda _: {"metalness": str(metalness), "reflection": "unused.png"}
    )
    props = newton_visuals._with_vray_reflection({"texture": "wood.png", "metallic": None}, None)
    assert props["texture"] == "wood.png"
    assert props["metallic"] == 0.0


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("up_axis", ["Y", "Z"])
@pytest.mark.parametrize("dome_yaw", [0, 90])
def test_warp_dome_texture(tmp_path, up_axis, dome_yaw):
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdLux

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    texture = tmp_path / "sky.png"
    sky = np.zeros((4, 8, 3), dtype=np.uint8)
    sky[:2, :, 2] = 255
    sky[2:, :, 0] = 255
    sky[:, 4:, 1] = 255
    Image.fromarray(sky).save(texture)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, up_axis)
    dome = UsdLux.DomeLight.Define(stage, "/Dome")
    dome.CreateTextureFileAttr(str(texture))
    dome.CreateTextureFormatAttr("latlong")
    pole = Gf.Vec3d(0, 1, 0) if up_axis == "Y" else Gf.Vec3d(0, 0, 1)
    equator = Gf.Vec3d(1, 0, 0) if up_axis == "Y" else Gf.Vec3d(0, 1, 0)
    yaw = dome.AddRotateYOp() if up_axis == "Y" else dome.AddRotateZOp()
    yaw.Set(dome_yaw)
    equator = Gf.Rotation(pole, dome_yaw).TransformDir(equator)
    renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
    camera = dict(pos=[0.0, 0.0, 0.0], fov=20)
    north, south, positive, negative = renderer.render(
        [
            dict(camera, look_at=tuple(direction), up=tuple(up))
            for direction, up in ((pole, equator), (-pole, equator), (equator, pole), (-equator, pole))
        ],
        4,
        4,
        preset="direct",
    ).numpy()
    assert np.all(north[..., 2] > north[..., 0])
    assert np.all(south[..., 0] > south[..., 2])
    if up_axis == "Z":
        assert np.all(positive[..., 1] > negative[..., 1])
    else:
        assert np.all(negative[..., 1] > positive[..., 1])


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_light_color_temperature():
    from pxr import Gf, Usd, UsdLux

    from omnigibson.render_backends.warp_renderer.extract import extract_scene

    stage = Usd.Stage.CreateInMemory()
    sources = [UsdLux.RectLight.Define(stage, "/Rect"), UsdLux.DomeLight.Define(stage, "/Dome")]
    rgb = (0.75, 0.5, 0.25)
    for source in sources:
        light = UsdLux.LightAPI(source)
        light.CreateColorAttr(Gf.Vec3f(*rgb))
        light.CreateIntensityAttr(40.0)
        light.CreateExposureAttr(1.0)
        light.CreateColorTemperatureAttr(3200.0)
        light.CreateEnableColorTemperatureAttr(True)

    lit = extract_scene(stage, []).lights
    expected = np.asarray(rgb) * 80.0 * np.asarray(UsdLux.BlackbodyTemperatureAsRgb(3200.0))
    np.testing.assert_allclose(lit.rects[0]["radiance"], expected)
    np.testing.assert_allclose(lit.dome, expected)

    for source in sources:
        UsdLux.LightAPI(source).GetEnableColorTemperatureAttr().Set(False)
    lit = extract_scene(stage, []).lights
    np.testing.assert_allclose(lit.rects[0]["radiance"], np.asarray(rgb) * 80.0)
    np.testing.assert_allclose(lit.dome, np.asarray(rgb) * 80.0)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("softness, expected", [(0.0, [1.0, 1.0, 0.0]), (0.5, [1.0, 0.5, 0.0])])
def test_warp_light_cone_applies_to_lighting_and_reflections(softness, expected):
    import math

    import warp as wp
    from pxr import Usd, UsdLux

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import (
        Geometry,
        LightSet,
        Materials,
        Surface,
        WarpRenderer,
        hit_light,
        light_contrib,
    )

    @wp.kernel(enable_backward=False)
    def evaluate(
        geo: Geometry,
        mats: Materials,
        lights: LightSet,
        positions: wp.array(dtype=wp.vec3),
        output: wp.array2d(dtype=float),
    ):
        i = wp.tid()
        origin = positions[i]
        direction = wp.normalize(lights.center[0] - origin)
        surface = Surface()
        surface.n = wp.vec3(0.0, 0.0, 1.0)
        surface.ng = surface.n
        surface.albedo = wp.vec3(1.0)
        surface.rough = 1.0
        output[i, 0] = hit_light(lights, origin, direction, 10.0, True)[0]
        output[i, 1] = light_contrib(geo, mats, lights, 0, surface, surface.n, origin, 0, 0.5, 0.5, False)[0]

    stage = Usd.Stage.CreateInMemory()
    lamp = UsdLux.RectLight.Define(stage, "/Light")
    lamp.AddTranslateOp().Set((0.0, 0.0, 2.0))
    lamp.CreateIntensityAttr(1.0)
    positions = wp.array([(2 * math.tan(math.radians(a)), 0, 0) for a in (10, 30, 50)], dtype=wp.vec3, device="cpu")
    result = wp.empty((3, 2), dtype=float, device="cpu")
    unshaped = WarpRenderer(extract_scene(stage, []), device="cpu")
    wp.launch(
        evaluate, 3, inputs=[unshaped.geo, unshaped.mats, unshaped.lights, positions], outputs=[result], device="cpu"
    )
    baseline = result.numpy().copy()
    assert np.all(baseline > 0)

    shaping = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
    shaping.CreateShapingConeAngleAttr(40.0)
    shaping.CreateShapingConeSoftnessAttr(softness)
    shaped = WarpRenderer(extract_scene(stage, []), device="cpu")
    wp.launch(evaluate, 3, inputs=[shaped.geo, shaped.mats, shaped.lights, positions], outputs=[result], device="cpu")
    np.testing.assert_allclose(result.numpy() / baseline, np.repeat(np.array(expected)[:, None], 2, axis=1), atol=1e-5)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_light_proposals_prefer_cones_that_cover_the_receiver():
    from pxr import Usd, UsdGeom, UsdLux

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    floor = UsdGeom.Mesh.Define(stage, "/Floor")
    floor.CreatePointsAttr([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    for i in range(5):
        lamp = UsdLux.RectLight.Define(stage, f"/Light{i}")
        lamp.AddTranslateOp().Set((0, 0, 2.3))
        lamp.CreateIntensityAttr(100.0)
        if i > 0:
            lamp.AddRotateXOp().Set(180.0)
        UsdLux.ShapingAPI.Apply(lamp.GetPrim()).CreateShapingConeAngleAttr(60.0)
    lights = WarpRenderer(extract_scene(stage, []), device="cpu").lights
    dimensions = tuple(lights.proposal_shape)
    probabilities = lights.proposal_pdf.numpy().reshape(*dimensions[::-1], 5)
    x, y, z = (int(-value / lights.proposal_cell) for value in lights.proposal_origin)
    row = probabilities[z, y, x]
    np.testing.assert_allclose(row.sum(), 1.0)
    assert row[0] > 0.9
    assert np.all(row[1:] > 0.0)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_authored_area_light_diffuse_and_specular_scales():
    import warp as wp
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import LightSet, WarpRenderer, hit_light

    @wp.kernel(enable_backward=False)
    def emitter(lights: LightSet, out: wp.array(dtype=wp.vec3)):
        origin = wp.vec3(0.0, 0.0, 2.0)
        direction = wp.vec3(0.0, 0.0, 1.0)
        out[0] = hit_light(lights, origin, direction, 10.0)
        out[1] = hit_light(lights, origin, direction, 10.0, True)

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Plane")
    mesh.CreatePointsAttr([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    material = UsdShade.Material.Define(stage, "/Surface")
    shader = UsdShade.Shader.Define(stage, "/Surface/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.6))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    lamp = UsdLux.RectLight.Define(stage, "/Lamp")
    lamp.AddTranslateOp().Set((0.0, 0.0, 3.0))
    lamp.CreateWidthAttr(0.5)
    lamp.CreateHeightAttr(0.5)
    lamp.CreateIntensityAttr(100.0)
    light = UsdLux.LightAPI(lamp)
    camera = dict(pos=[0, 0, 2], look_at=[0, 0, 0], up=[0, 1, 0], fov=1.0)

    def capture():
        renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
        _, aovs = renderer.render(
            [camera],
            4,
            4,
            preset="pt4",
            max_depth=1,
            spp=1,
            denoise=0,
            return_aovs=True,
        )
        return renderer, aovs["radiance"].numpy()

    _, full = capture()
    light.CreateSpecularAttr(0.0)
    renderer, diffuse = capture()
    out = wp.empty(2, dtype=wp.vec3, device="cpu")
    wp.launch(emitter, dim=1, inputs=[renderer.lights], outputs=[out], device="cpu")
    np.testing.assert_allclose(out.numpy(), [[100.0] * 3, [0.0] * 3])

    light.GetSpecularAttr().Set(1.0)
    light.CreateDiffuseAttr(0.0)
    _, specular = capture()
    assert np.all(diffuse > 0) and np.all(specular > 0)
    np.testing.assert_allclose(diffuse + specular, full, atol=1e-6)

    light.GetDiffuseAttr().Set(0.25)
    light.GetSpecularAttr().Set(0.5)
    renderer, weighted = capture()
    np.testing.assert_allclose(weighted, 0.25 * diffuse + 0.5 * specular, atol=1e-6)
    wp.launch(emitter, dim=1, inputs=[renderer.lights], outputs=[out], device="cpu")
    np.testing.assert_allclose(out.numpy(), [[100.0] * 3, [50.0] * 3])


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_spatial_light_sampling():
    from pxr import Usd, UsdGeom, UsdLux

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Surface")
    mesh.CreatePointsAttr([(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    for index, (x, y, intensity) in enumerate([(-1, 0, 100), (0, 0, 800), (2, 0, 150), (0, -1, 400), (0, 2, 250)]):
        lamp = UsdLux.RectLight.Define(stage, f"/Light{index}")
        lamp.AddTranslateOp().Set((x, y, 1.5))
        lamp.CreateIntensityAttr(intensity)

    scene = extract_scene(stage, [])
    renderer = WarpRenderer(scene, device="cpu")
    assert renderer.lights.proposal_shape[0] > 0
    camera = dict(pos=[0.0, -0.2, 2.0], look_at=[0.0, 0.0, 0.0], fov=25)
    means = []
    for picks in (0, 4):
        _, aovs = renderer.render([camera], 64, 48, preset="direct", light_samples=picks, return_aovs=True)
        means.append(aovs["radiance"].numpy().mean())
    assert means[0] > 1.0
    assert means[1] == pytest.approx(means[0], rel=0.04)

    def render_resampling(engine, enabled, **options):
        _, aovs = engine.render(
            [camera],
            32,
            24,
            preset="pt4",
            spp=1,
            max_opaque_bounces=4,
            polished_light_hits=True,
            early_roulette=True,
            denoise=0,
            glossy_direct_resampling=enabled,
            return_aovs=True,
            **options,
        )
        return {name: array.numpy().copy() for name, array in aovs.items()}

    diffuse = render_resampling(renderer, False)
    np.testing.assert_array_equal(diffuse["radiance"], render_resampling(renderer, True)["radiance"])
    scene.materials[int(scene.s_mat[0])].tex_gloss = len(scene.textures)
    scene.textures.append(np.tile(np.array([242, 242, 242, 255], dtype=np.uint8), (2, 2, 1)))
    scene.texture_paths.append("test-gloss")
    glossy = WarpRenderer(scene, device="cpu")
    before, after = render_resampling(glossy, False), render_resampling(glossy, True)
    assert not np.array_equal(before["radiance"], after["radiance"])
    for guide in ("albedo", "normal", "depth"):
        np.testing.assert_array_equal(before[guide], after[guide])

    def average_direct(light_samples):
        return np.mean(
            [
                render_resampling(glossy, True, light_samples=light_samples, seed=seed, max_depth=1, clamp=1.0e6)[
                    "radiance"
                ].mean()
                for seed in range(16)
            ]
        )

    # Selecting a joint light/point candidate must preserve mean direct-light energy.
    assert average_direct(4) == pytest.approx(average_direct(0), rel=0.04)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_surface_history_rejects_moving_and_transmissive_geometry():
    import warp as wp
    from pxr import Usd, UsdGeom

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WATER_HISTORY_ID, WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Body")
    mesh = UsdGeom.Mesh.Define(stage, "/Body/Plane")
    mesh.CreatePointsAttr([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    scene = extract_scene(stage, ["/Body"])
    camera = dict(pos=[0.0, 0.0, 2.0], look_at=[0.0, 0.0, 0.0], up=[0.0, 1.0, 0.0], fov=25)
    body_pose = np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=np.float32)

    def surface_ids(renderer, moved, **options):
        renderer.set_body_q(body_pose)
        _, aovs = renderer.render(
            [camera],
            16,
            16,
            preset="pt4",
            max_depth=2,
            spp=1,
            denoise=0,
            return_aovs=True,
            reflection_history_bodies=wp.array([moved], dtype=wp.bool, device="cpu"),
            **options,
        )
        return aovs["reflection_id"].numpy()

    renderer = WarpRenderer(scene, device="cpu")
    material_count = len(scene.materials) + 1  # The renderer adds its water material.
    expected = material_count**2 + int(scene.d_mat[0])
    assert np.all(surface_ids(renderer, False) == expected)
    assert np.all(surface_ids(renderer, True) == -1)

    scene.materials[scene.d_mat[0]].transmission = 1.0
    assert np.all(surface_ids(WarpRenderer(scene, device="cpu"), False) == -1)

    renderer.set_water([(-2, -2, 0.5), (2, -2, 0.5), (2, 2, 0.5), (-2, 2, 0.5)], [[0, 1, 2], [0, 2, 3]])
    assert np.all(surface_ids(renderer, False, clear_surface_guides=True) == int(WATER_HISTORY_ID))


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("mirrored", [False, True])
def test_warp_respects_left_handed_mesh_orientation(mirrored):
    from pxr import Gf, Usd, UsdGeom

    from omnigibson.render_backends.warp_renderer.extract import extract_scene

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/World/Pane")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 2, 1])
    mesh.CreateOrientationAttr(UsdGeom.Tokens.leftHanded)
    if mirrored:
        mesh.AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))

    scene = extract_scene(stage, [])
    p0, p1, p2 = scene.s_pos[0]
    np.testing.assert_allclose(np.cross(p1 - p0, p2 - p0), [0.0, 0.0, 1.0])
    np.testing.assert_allclose(scene.s_nrm[0], [[0, 0, 1]] * 3)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_preserves_supplied_water_normals():
    from pxr import Usd

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    renderer = WarpRenderer(extract_scene(Usd.Stage.CreateInMemory(), []), device="cpu")
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    indices = np.array([0, 1, 2, 0, 3, 1], dtype=np.int32)
    normals = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 1, 0]], dtype=np.float32)

    renderer.set_water(points, indices, normals)
    np.testing.assert_array_equal(renderer.geo.w_nrm.numpy(), normals)
    renderer.set_water(points, indices)
    inferred = renderer.geo.w_nrm.numpy()
    np.testing.assert_allclose(np.linalg.norm(inferred, axis=1), 1.0, atol=1e-6)
    assert not np.array_equal(inferred, normals)
    renderer.set_water(points, indices, normals[:-1])
    np.testing.assert_allclose(renderer.geo.w_nrm.numpy(), inferred, atol=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_water_receiver_guides_preserve_front_surface_history():
    import warp as wp
    from pxr import Usd, UsdGeom

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WATER_HISTORY_ID, WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Receiver")
    mesh.CreatePointsAttr([(-2, -2, -0.4), (2, -2, 0.4), (2, 2, 0.4), (-2, 2, -0.4)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    base_color = (0.2, 0.5, 0.7)
    mesh.CreateDisplayColorAttr([base_color])
    renderer = WarpRenderer(extract_scene(stage, []), device="cpu", water_ior=1.05)
    renderer.set_water([(-2, -2, 0.8), (2, -2, 0.8), (2, 2, 0.8), (-2, 2, 0.8)], [[0, 1, 2], [0, 2, 3]])
    camera = dict(pos=[0, 0, 2], look_at=[0, 0, 0], up=[0, 1, 0], fov=30)

    def capture(receiver_guides):
        _, aovs = renderer.render(
            [camera],
            1,
            1,
            preset="pt4",
            spp=1,
            max_depth=2,
            denoise=0,
            tonemap=False,
            return_aovs=True,
            clear_surface_guides=True,
            water_receiver_guides=receiver_guides,
            reflection_history_bodies=wp.empty(0, dtype=wp.bool, device="cpu"),
        )
        return {name: value.numpy().copy() for name, value in aovs.items()}

    original, receiver = capture(False), capture(True)
    for name in ("depth", "normal", "reflection_id", "radiance"):
        np.testing.assert_array_equal(receiver[name], original[name])
    np.testing.assert_allclose(receiver["depth"], 1.2)
    assert receiver["reflection_id"].item() == int(WATER_HISTORY_ID)
    np.testing.assert_allclose(receiver["albedo"][0, 0, 0], base_color)
    np.testing.assert_allclose(receiver["normal"][0, 0, 0], [0, 0, 1])
    np.testing.assert_allclose(receiver["filter_normal"][0, 0, 0], np.array([-0.2, 0, 1]) / np.sqrt(1.04))


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone Warp")
def test_warp_water_history_rejects_disocclusion():
    import warp as wp

    from omnigibson.render_backends.warp_renderer.reflection_history import ReflectionHistory
    from omnigibson.render_backends.warp_renderer.renderer import WATER_HISTORY_ID

    shape = (1, 8, 8)
    history = ReflectionHistory("cpu", shape, 0)
    camera = dict(pos=[0, 0, 2], look_at=[0, 0, 0], up=[0, 1, 0], fov=25)
    body_q = np.empty((0, 7), dtype=np.float32)

    def frame(value, distance, normal, surface=int(WATER_HISTORY_ID)):
        color = wp.full(shape, wp.vec3(value), dtype=wp.vec3, device="cpu")
        guides = {
            "depth": wp.full(shape, distance, dtype=wp.float32, device="cpu"),
            "normal": wp.full(shape, wp.vec3(*normal), dtype=wp.vec3, device="cpu"),
            "reflection_id": wp.full(shape, surface, dtype=wp.int32, device="cpu"),
        }
        return history.update(color, guides, camera, body_q).numpy()[0, 4, 4].copy()

    up = (0, 0, 1)
    np.testing.assert_allclose(frame(1.1, 2.0, up), 1.1)
    assert np.all(frame(1.0, 2.0, up) > 1.0)
    np.testing.assert_allclose(frame(1.0, 2.02, up), 1.0)
    np.testing.assert_allclose(frame(1.1, 2.02, (0, 1, 0)), 1.1)
    np.testing.assert_allclose(frame(1.0, 2.02, (0, 1, 0), 0), 1.0)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone Warp")
def test_warp_water_history_preserves_mean_radiance():
    import warp as wp

    from omnigibson.render_backends.warp_renderer.reflection_history import ReflectionHistory
    from omnigibson.render_backends.warp_renderer.renderer import WATER_HISTORY_ID

    shape = (1, 17, 19)
    history = ReflectionHistory("cpu", shape, 0)
    camera = dict(pos=[0, 0, 2], look_at=[0, 0, 0], up=[0, 1, 0], fov=25)
    body_q = np.empty((0, 7), dtype=np.float32)
    tags = np.full(shape, int(WATER_HISTORY_ID), dtype=np.int32)
    tags[:, 0] = 0

    def frame(surface, preserve=True):
        color = wp.full(shape, wp.vec3(10), dtype=wp.vec3, device="cpu")
        guides = {
            "radiance": wp.full(shape, wp.vec3(12.5), dtype=wp.vec3, device="cpu"),
            "depth": wp.full(shape, 2.0, dtype=wp.float32, device="cpu"),
            "normal": wp.full(shape, wp.vec3(0, 0, 1), dtype=wp.vec3, device="cpu"),
            "reflection_id": wp.array(surface, dtype=wp.int32, device="cpu"),
        }
        return history.update(color, guides, camera, body_q, preserve_water_radiance=preserve).numpy()

    first = frame(tags)
    np.testing.assert_allclose(first[:, 1:], 10.36, atol=1e-5)
    np.testing.assert_array_equal(first[:, 0], 10.0)
    assert np.all(frame(tags)[:, 1:] > 10.36)
    np.testing.assert_array_equal(frame(np.full_like(tags, -1)), 10.0)
    np.testing.assert_allclose(frame(tags)[:, 1:], 10.36, atol=1e-5)
    frame(np.full_like(tags, -1), preserve=False)
    assert history.water_radiance is None


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone Warp")
def test_warp_cubic_history_preserves_opaque_detail_and_rejects_boundary_taps():
    import math

    import warp as wp

    from omnigibson.render_backends.warp_renderer.reflection_history import ReflectionHistory

    shape = (1, 8, 8)
    opaque_id = 9
    fov = 25
    camera = dict(pos=[0, 0, 2], look_at=[0, 0, 0], up=[0, 1, 0], fov=fov)
    tangent = math.tan(math.radians(fov) / 2)
    ray_z = 2 / math.sqrt(1 + 2 * (tangent / 8) ** 2)
    offset = tangent * ray_z / 8  # Half a pixel at the test depth.
    moved_camera = dict(camera, pos=[offset, 0, 2], look_at=[offset, 0, 0])
    depth = wp.full(shape, 2.0, dtype=wp.float32, device="cpu")
    normal = wp.full(shape, wp.vec3(0, 0, 1), dtype=wp.vec3, device="cpu")
    body_q = np.empty((0, 7), dtype=np.float32)

    previous = np.ones((*shape, 3), dtype=np.float32)
    previous[:, :, [3, 6]] = 0.8
    old_color = wp.array(previous, dtype=wp.vec3, device="cpu")
    new_color = wp.full(shape, wp.vec3(1.0), dtype=wp.vec3, device="cpu")

    def reproject(index, crossed_boundary=False):
        history = ReflectionHistory("cpu", shape, 0, first_opaque_id=opaque_id)
        old_ids = np.full(shape, index, dtype=np.int32)
        if crossed_boundary:
            old_ids[:, :, 3] = index + 1
        old_guides = dict(depth=depth, normal=normal, reflection_id=wp.array(old_ids, device="cpu"))
        new_guides = dict(depth=depth, normal=normal, reflection_id=wp.full(shape, index, dtype=wp.int32, device="cpu"))
        history.update(old_color, old_guides, camera, body_q)
        return history.update(new_color, new_guides, moved_camera, body_q).numpy()[0, 4, 4]

    assert np.all(reproject(opaque_id) > 1.004)
    np.testing.assert_allclose(reproject(opaque_id, crossed_boundary=True), 1.0, atol=1e-6)
    np.testing.assert_allclose(reproject(opaque_id - 1), 1.0, atol=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_live_water_reuses_surface_until_particles_or_colliders_move():
    from types import SimpleNamespace

    import warp as wp
    from pxr import Usd

    from omnigibson.render_backends.warp_backend import WarpRenderBackend
    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    points = wp.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], dtype=wp.vec3, device="cpu")
    indices = wp.array([0, 1, 2], dtype=wp.int32, device="cpu")
    normals = wp.full(3, wp.vec3(0, 0, 1), dtype=wp.vec3, device="cpu")
    surface = (points, indices, normals)
    calls = []
    another = None

    def capture_surface(system):
        calls.append(system)
        return {"/World/scene_0/water/instancer0": surface, "/World/scene_0/water/instancer1": another}

    physics = SimpleNamespace(
        _mpm_in_place=True,
        _fluid_surface_revision=1,
        get_fluid_surface_meshes=capture_surface,
    )
    backend = WarpRenderBackend(SimpleNamespace(physics_backend=physics))
    renderer = backend._renderer = WarpRenderer(extract_scene(Usd.Stage.CreateInMemory(), []), device="cpu")
    backend._body_q = np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=np.float32)

    backend._sync_water_surface(None)
    original_mesh = renderer.w_mesh
    assert original_mesh is not None and calls == ["water"]
    assert backend._history_epoch == 1
    backend._sync_water_surface(None)
    assert renderer.w_mesh is original_mesh and calls == ["water"]

    # A viewer can overwrite Newton's reconstruction buffers between captures.
    points.fill_(wp.vec3(2, 0, 0))
    np.testing.assert_array_equal(renderer.geo.w_pts.numpy()[1], [1, 0, 0])
    points.assign(np.array([(0, 0, 0), (2, 0, 0), (0, 1, 0)], dtype=np.float32))
    physics._fluid_surface_revision += 1
    backend._sync_water_surface(None)
    assert renderer.w_mesh is not original_mesh and len(calls) == 2
    np.testing.assert_array_equal(renderer.geo.w_pts.numpy()[1], [2, 0, 0])

    backend._body_q[0, 0] = 1.0
    backend._sync_water_surface(None)
    assert len(calls) == 3
    surface = None
    physics._fluid_surface_revision += 1
    backend._sync_water_surface(None)
    assert renderer.w_mesh is None and backend._history_epoch == 2
    backend._sync_water_surface(None)
    assert len(calls) == 4

    surface = (points, indices, normals)
    shifted = wp.array([(4, 0, 0), (5, 0, 0), (4, 1, 0)], dtype=wp.vec3, device="cpu")
    another = (shifted, indices, normals)
    physics._fluid_surface_revision += 1
    backend._sync_water_surface(None)
    np.testing.assert_array_equal(renderer.geo.w_idx.numpy(), [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(renderer.geo.w_pts.numpy()[3], [4, 0, 0])


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_nested_refraction_from_each_initial_medium():
    import math

    import warp as wp

    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    winding = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    for name, extent, bottom, top, ior in (
        ("Glass", 4.5, 0.0, 2.0, 1.5),
        ("Water", 4.0, 0.36, 1.42, 1.333),
    ):
        path = f"/{name}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(
            [
                (x, y, z)
                for z in (bottom, top)
                for x, y in (
                    (-extent, -extent),
                    (extent, -extent),
                    (extent, extent),
                    (-extent, extent),
                )
            ]
        )
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(winding)
        material = UsdShade.Material.Define(stage, f"{path}/Material")
        shader = UsdShade.Shader.Define(stage, f"{path}/Material/Shader")
        shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(ior)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    lamp = UsdLux.RectLight.Define(stage, "/Receiver")
    lamp.AddTranslateOp().Set((0.0, 0.0, -0.31))
    lamp.AddRotateXOp().Set(180)
    lamp.CreateWidthAttr(0.035)
    lamp.CreateHeightAttr(0.035)
    lamp.CreateIntensityAttr(1000.0)

    theta = math.radians(25)
    cameras = []
    for z, incident, distances in (
        (3.0, 1.0, (1.31, 0.94, 1.06)),
        (1.72, 1.5, (0.31, 0.66, 1.06)),
        (1.02, 1.333, (0.31, 0.36, 0.66)),
    ):
        invariant = incident * math.sin(theta)
        offset = sum(
            length * math.tan(math.asin(invariant / index))
            for length, index in zip(
                distances,
                (1.0, 1.5, 1.333),
                strict=True,
            )
        )
        cameras.append(
            dict(
                pos=[0.0, -offset, z],
                look_at=[0.0, math.sin(theta) - offset, z - math.cos(theta)],
                up=[0.0, 0.0, 1.0],
                fov=0.05,
            )
        )

    renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
    assert renderer.closed_dielectrics == 2
    for order in ((0, 1, 2), (2, 0, 1)):
        _, aovs = renderer.render(
            [cameras[i] for i in order],
            16,
            16,
            preset="pt4",
            spp=1,
            max_depth=16,
            denoise=0,
            tonemap=False,
            return_aovs=True,
        )
        # The narrow source lies on the path predicted by Snell's law for all three starting media.
        assert np.all(np.mean(aovs["radiance"].numpy()[..., 0] > 100.0, axis=(1, 2)) > 0.8)

    moving = WarpRenderer(extract_scene(stage, ["/Glass", "/Water"]), device="cpu")
    poses = np.zeros((2, 7), dtype=np.float32)
    poses[:, 6] = 1.0
    counts = moving._buffer("initial_media_count", (3,), wp.int32)
    for translate_x, expected in ((0.0, [0, 1, 2]), (20.0, [0, 0, 0]), (0.0, [0, 1, 2])):
        poses[:, 0] = translate_x
        moving.set_body_q(poses)
        moving.render(cameras, 8, 8, preset="pt4", max_depth=16, denoise=0)
        np.testing.assert_array_equal(counts.numpy(), expected)

    opened = UsdGeom.Mesh.Get(stage, "/Glass")
    opened.GetFaceVertexCountsAttr().Set([4] * 5)
    opened.GetFaceVertexIndicesAttr().Set(winding[:-4])
    assert WarpRenderer(extract_scene(stage, []), device="cpu").closed_dielectrics == 0


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_polished_light_reflection_respects_occlusion():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()

    def plane(name, half_extent, height):
        e = half_extent
        mesh = UsdGeom.Mesh.Define(stage, name)
        mesh.CreatePointsAttr([(-e, -e, height), (e, -e, height), (e, e, height), (-e, e, height)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        return mesh

    mirror = plane("/Mirror", 3.0, 0.0)
    material = UsdShade.Material.Define(stage, "/Polished")
    shader = UsdShade.Shader.Define(stage, "/Polished/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.02)
    UsdShade.MaterialBindingAPI.Apply(mirror.GetPrim()).Bind(material)

    lamp = UsdLux.RectLight.Define(stage, "/Lamp")
    lamp.AddTranslateOp().Set((0.0, 0.0, 3.0))
    lamp.CreateWidthAttr(0.16)
    lamp.CreateHeightAttr(0.16)
    lamp.CreateIntensityAttr(1000.0)
    camera = dict(pos=[0.0, 0.0, 2.0], look_at=[0.0, 0.0, 0.0], up=[0.0, 1.0, 0.0], fov=35)

    def radiance():
        renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
        _, guides = renderer.render(
            [camera],
            64,
            64,
            preset="pt4",
            max_depth=1,
            spp=1,
            denoise=0,
            return_aovs=True,
            polished_light_hits=True,
        )
        return guides["radiance"].numpy()[0]

    visible = radiance()
    assert np.all(visible[31:33, 31:33] > 100.0)
    assert np.all(visible[8, 8] == 0.0)

    plane("/Blocker", 0.25, 2.5)
    assert np.all(radiance()[31:33, 31:33] == 0.0)

    stage.RemovePrim("/Blocker")
    pane = plane("/Pane", 3.0, 2.5)
    pane.GetFaceVertexIndicesAttr().Set([3, 2, 1, 0])
    glass = UsdShade.Material.Define(stage, "/Glass")
    glass_shader = UsdShade.Shader.Define(stage, "/Glass/Shader")
    glass_shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    glass_shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.5)
    UsdShade.MaterialBindingAPI.Apply(pane.GetPrim()).Bind(glass)

    # The mirror ray has a 1:2 slope. Refraction shifts the hit from x=1.5 to about x=1.406.
    translate = lamp.GetOrderedXformOps()[0]
    lamp.CreateWidthAttr(0.06)
    lamp.CreateHeightAttr(0.06)
    oblique = dict(camera, pos=[-1.0, 0.0, 2.0], fov=0.05)

    def transmitted(position):
        translate.Set((position, 0.0, 3.0))
        renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
        _, guides = renderer.render(
            [oblique],
            6,
            6,
            preset="pt4",
            max_depth=4,
            spp=32,
            denoise=0,
            return_aovs=True,
            polished_light_hits=True,
        )
        return guides["radiance"].numpy().mean()

    refracted = transmitted(1.406)
    straight = transmitted(1.5)
    assert refracted > 100.0
    assert straight < 0.02 * refracted


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone Warp")
@pytest.mark.parametrize("return_surface", ("mirror", "glass"))
def test_warp_kit_reflection_budget_distinguishes_mirror_and_glass_transport(return_surface):
    from omnigibson.render_backends.warp_renderer.extract import Lights, Material, RenderScene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    def panel(center, right, half_width):
        across = np.asarray(right) * half_width
        up = np.array([0.0, 0.0, 0.8])
        corners = np.asarray(center) + np.asarray([-across - up, across - up, across + up, -across + up])
        return corners[[[0, 1, 2], [0, 2, 3]]]

    angle = np.deg2rad(25)
    points = np.concatenate(
        [
            panel((0.1, 0.0, 0.0), (-1.0, 0.0, 0.0), 1.0),
            panel((0.42, 1.8, 0.0), (np.cos(angle), np.sin(angle), 0.0), 0.65),
            panel((1.8, 1.1, 0.0), (0.0, -1.0, 0.0), 0.95),
        ]
    ).astype(np.float32)
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mirror = Material(name="mirror", base_color=(0.86,) * 3, roughness=0.023, metallic=1.0)
    light = dict(
        center=(1.28, 0.95, 1.4),
        u=(0.5, 0.0, 0.0),
        v=(0.0, 0.45, 0.0),
        normal=(0.0, 0.0, -1.0),
        radiance=(2400.0,) * 3,
    )
    scene = RenderScene(
        s_pos=points,
        s_nrm=np.repeat(normals[:, None, :], 3, axis=1),
        s_uv=np.zeros((6, 3, 2), np.float32),
        s_mat=np.repeat([0, 2 if return_surface == "glass" else 0, 1], 2).astype(np.int32),
        d_pos=np.empty((0, 3, 3), np.float32),
        d_nrm=np.empty((0, 3, 3), np.float32),
        d_uv=np.empty((0, 3, 2), np.float32),
        d_mat=np.empty(0, np.int32),
        d_body=np.empty(0, np.int32),
        materials=[
            mirror,
            Material(name="matte", base_color=(0.74, 0.24, 0.10)),
            Material(name="glass", base_color=(1.0,) * 3, transmission=1.0, ior=1.491),
        ],
        textures=[],
        texture_paths=[],
        lights=Lights(rects=[light]),
    )
    renderer = WarpRenderer(scene, device="cpu")
    double_reflection = dict(pos=[-0.01, 0.95, 0.0], look_at=[0.15, 0.0, 0.0], fov=57)
    direct = dict(pos=[1.0, 1.1, 0.0], look_at=[1.8, 1.1, 0.0], fov=57)

    def radiance(camera, enabled, size=1):
        _, guides = renderer.render(
            [camera],
            size,
            size,
            preset="pt4",
            spp=1,
            denoise=0,
            return_aovs=True,
            tonemap=False,
            max_opaque_bounces=4,
            polished_light_hits=True,
            kit_reflection_budget=enabled,
            ambient_fill=252.0,
        )
        return guides["radiance"].numpy()[0].copy()

    if return_surface == "mirror":
        unrestricted = radiance(double_reflection, False)
        assert unrestricted.max() > 10.0
        np.testing.assert_allclose(radiance(double_reflection, True), unrestricted, atol=1e-4)
    else:
        unrestricted = radiance(double_reflection, False, size=48)
        limited = radiance(double_reflection, True, size=48)
        assert np.count_nonzero(limited < unrestricted * 0.9) > 10
        assert np.all(limited <= unrestricted + 1e-4)
    np.testing.assert_allclose(radiance(direct, True), radiance(direct, False), atol=1e-4)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_sphere_shadows_stop_at_emitting_surface():
    from pxr import Gf, Usd, UsdGeom, UsdLux

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()

    def plane(path, half_extent, height):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(
            [
                (-half_extent, -half_extent, height),
                (half_extent, -half_extent, height),
                (half_extent, half_extent, height),
                (-half_extent, half_extent, height),
            ]
        )
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        return mesh

    plane("/Target", 1.2, 0.0)
    lamp = UsdLux.SphereLight.Define(stage, "/Lamp")
    lamp.CreateRadiusAttr(0.25)
    lamp.CreateIntensityAttr(100.0)
    UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.0))
    camera = dict(pos=[0.0, -1.65, 2.2], look_at=[0.0, 0.0, 0.0], up=[0.0, 0.0, 1.0], fov=38)

    def radiance():
        renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
        _, guides = renderer.render([camera], 1, 1, preset="direct", max_depth=1, return_aovs=True, tonemap=False)
        return guides["radiance"].numpy().copy()

    clear = radiance()
    assert np.all(clear > 0.0)
    blocker = plane("/Blocker", 0.32, 0.965)
    np.testing.assert_array_equal(radiance(), clear)
    blocker.GetPointsAttr().Set([(-0.32, -0.32, 0.7), (0.32, -0.32, 0.7), (0.32, 0.32, 0.7), (-0.32, 0.32, 0.7)])
    np.testing.assert_array_equal(radiance(), np.zeros_like(clear))


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("reflection_source", ["default", "constant", "texture"])
def test_warp_dielectric_reflection_and_transmission_tints(tmp_path, reflection_source):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    pane = UsdGeom.Mesh.Define(stage, "/Pane")
    pane.CreatePointsAttr([(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)])
    pane.CreateFaceVertexCountsAttr([4])
    pane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    material = UsdShade.Material.Define(stage, "/Glass")
    shader = UsdShade.Shader.Define(stage, "/Glass/Shader")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    tint = (0.04, 0.25, 1.0)
    reflection = (1.0, 1.0, 1.0)
    if reflection_source != "default":
        reflection = (0.8, 0.2, 0.1)
        shader.CreateInput("reflection_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*reflection))
    if reflection_source == "texture":
        from PIL import Image

        texture = tmp_path / "reflection.png"
        Image.new("RGB", (2, 2), (255, 0, 0)).save(texture)
        shader.CreateInput("reflection_color_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
        reflection = (1.0, 0.0, 0.0)

    shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.5)
    UsdShade.MaterialBindingAPI.Apply(pane.GetPrim()).Bind(material)
    scene = extract_scene(stage, [])
    scene.lights.dome = (1.0, 1.0, 1.0)
    renderer = WarpRenderer(scene, device="cpu", ambient=1.0)

    exterior = dict(pos=[0, 0, 1], look_at=[0, 0, 0], up=[0, 1, 0], fov=0.05)
    # This interior view hits the interface at about 54 degrees, above the critical angle.
    interior = dict(exterior, pos=[-1.4, 0, -1])
    for preset, spp in (("direct", 1), ("pt4", 32)):
        _, aovs = renderer.render(
            [exterior, interior],
            80,
            64,
            preset=preset,
            spp=spp,
            max_depth=3,
            clamp=10.0,
            denoise=0,
            tonemap=False,
            return_aovs=True,
        )
        exterior_rgb, interior_rgb = aovs["radiance"].numpy().mean(axis=(1, 2), dtype=np.float64)
        np.testing.assert_allclose(exterior_rgb, 0.04 * np.asarray(reflection) + 0.96 * np.sqrt(tint), atol=0.004)
        np.testing.assert_allclose(interior_rgb, reflection, atol=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_glass_transmission_texture_filters_camera_and_shadow_rays(tmp_path):
    import warp as wp
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import (
        Geometry,
        Materials,
        WarpRenderer,
        shadow_transmittance,
    )

    @wp.kernel
    def trace_pane(geo: Geometry, mats: Materials, result: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        result[i] = shadow_transmittance(
            geo, mats, wp.vec3(2.0 * float(i) - 1.0, 0.0, 1.0), wp.vec3(0.0, 0.0, -1.0), 2.0, True
        )

    colors = np.array([[128, 0, 0], [0, 128, 0]], dtype=np.uint8)
    texture = tmp_path / "transmission.png"
    Image.fromarray(np.tile(np.repeat(colors, 8, axis=0)[None], (16, 1, 1))).save(texture)

    stage = Usd.Stage.CreateInMemory()
    pane = UsdGeom.Mesh.Define(stage, "/Pane")
    pane.CreatePointsAttr([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)])
    pane.CreateFaceVertexCountsAttr([4])
    pane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    uv = UsdGeom.PrimvarsAPI(pane).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    material = UsdShade.Material.Define(stage, "/Glass")
    shader = UsdShade.Shader.Define(stage, "/Glass/Shader")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.6, 0.15, 0.3))
    shader.CreateInput("glass_color_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.5)
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
    UsdShade.MaterialBindingAPI.Apply(pane.GetPrim()).Bind(material)
    scene = extract_scene(stage, [])
    scene.lights.dome = (1.0, 1.0, 1.0)
    renderer = WarpRenderer(scene, device="cpu", ambient=1.0)

    cameras = [dict(pos=[x, 0, 1], look_at=[x, 0, 0], up=[0, 1, 0], fov=0.05) for x in (-1, 1)]
    _, aovs = renderer.render(
        cameras,
        8,
        8,
        preset="direct",
        denoise=0,
        tonemap=False,
        return_aovs=True,
    )
    rgb = colors / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    expected_transmission = 0.96 * linear
    np.testing.assert_allclose(aovs["radiance"].numpy().mean(axis=(1, 2)), 0.04 + expected_transmission, atol=1e-4)
    shadow = wp.empty(2, dtype=wp.vec3, device="cpu")
    wp.launch(trace_pane, dim=2, inputs=[renderer.geo, renderer.mats], outputs=[shadow], device="cpu")
    np.testing.assert_allclose(shadow.numpy(), expected_transmission, atol=1e-5)

    # A solid also applies the full texture tint when rays cross a single interface.
    scene.materials[0].thin_walled = False
    renderer = WarpRenderer(scene, device="cpu", ambient=1.0)
    _, aovs = renderer.render(cameras, 8, 8, preset="direct", denoise=0, tonemap=False, return_aovs=True)
    np.testing.assert_allclose(aovs["radiance"].numpy().mean(axis=(1, 2)), 0.04 + expected_transmission, atol=1e-4)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_adjusts_mapped_normals_that_reflect_below_geometry():
    import warp as wp

    from omnigibson.render_backends.warp_renderer.renderer import keep_reflection_above_surface

    @wp.kernel(enable_backward=False)
    def correct(normals: wp.array(dtype=wp.vec3), views: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        out[i] = keep_reflection_above_surface(normals[i], wp.vec3(0.0, 0.0, 1.0), views[i])

    normals = np.array([[0.6, 0.0, 0.8], [0.0, 0.0, 1.0]], dtype=np.float32)
    views = np.array([[-0.8, 0.0, 0.6], [0.8, 0.0, 0.6]], dtype=np.float32)
    dev = "cpu"
    out = wp.empty(2, dtype=wp.vec3, device=dev)
    wp.launch(
        correct,
        2,
        inputs=[wp.array(normals, dtype=wp.vec3, device=dev), wp.array(views, dtype=wp.vec3, device=dev)],
        outputs=[out],
        device=dev,
    )
    corrected = out.numpy()
    reflected = 2.0 * (corrected * views).sum(axis=-1, keepdims=True) * corrected - views
    np.testing.assert_allclose(reflected[:, 2], [0.01, 0.6], atol=1e-6)
    np.testing.assert_array_equal(corrected[1], normals[1])


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_samples_diffuse_on_both_visible_halves_of_tilted_surface():
    import warp as wp

    from omnigibson.render_backends.warp_renderer.renderer import Surface, clipped_cosine_sample, eval_brdf_cos

    @wp.kernel(enable_backward=False)
    def sample(samples: wp.array(dtype=wp.vec3), energy: wp.array(dtype=wp.float32)):
        u, v = wp.tid()
        s = Surface()
        s.n = wp.vec3(0.6, 0.0, 0.8)
        s.ng = wp.vec3(0.0, 0.0, 1.0)
        s.albedo = wp.vec3(1.0)
        s.diffuse_normalization = 2.0 / (1.0 + 0.8)
        tx = (float(u) + 0.5) / 64.0
        ty = (float(v) + 0.5) / 64.0
        samples[u * 64 + v] = clipped_cosine_sample(s.n, s.ng, tx, ty)
        # Integrate the diffuse lobe with uniform directions over the geometric hemisphere.
        azimuth = 2.0 * wp.pi * tx
        radius = wp.sqrt(1.0 - ty * ty)
        wi = wp.vec3(radius * wp.cos(azimuth), radius * wp.sin(azimuth), ty)
        energy[u * 64 + v] = eval_brdf_cos(s, s.ng, wi, 1)[0] * (2.0 * wp.pi)

    values = wp.empty(64 * 64, dtype=wp.vec3, device="cpu")
    energy = wp.empty(64 * 64, dtype=wp.float32, device="cpu")
    wp.launch(sample, (64, 64), outputs=[values, energy], device="cpu")
    directions = values.numpy()
    assert np.min(directions[:, 2]) >= 0.0
    assert np.min(directions @ [0.6, 0.0, 0.8]) >= 0.0
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1.0, atol=1e-6)
    # One half of the projected cosine disk is compressed by the normal alignment.
    projected_mean = np.mean(directions @ [0.8, 0.0, -0.6])
    np.testing.assert_allclose(projected_mean, (0.8 - 1.0) * 4.0 / (3.0 * np.pi), atol=0.01)
    np.testing.assert_allclose(np.mean(energy.numpy()), 1.0, atol=0.005)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize(
    ("color_space", "strength", "flip_u", "flip_v"),
    [("raw", None, False, None), ("raw", 0.5, True, False), (None, 1.0, False, False), ("raw", 0.0, True, True)],
)
def test_warp_omnipbr_normal_map(tmp_path, color_space, strength, flip_u, flip_v):
    import warp as wp
    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import (
        Geometry,
        Materials,
        WarpRenderer,
        shade_surface,
        trace,
    )

    @wp.kernel(enable_backward=False)
    def sample(geo: Geometry, mats: Materials, result: wp.array(dtype=wp.vec3)):
        origin = wp.vec3(0.0, 0.0, 1.0)
        direction = wp.vec3(0.0, 0.0, -1.0)
        hit = trace(geo, origin, direction, 2.0)
        result[0] = shade_surface(geo, mats, hit, origin, direction).n

    rgb = (166, 140, 250)
    texture = tmp_path / "normal.png"
    Image.new("RGB", (8, 8), rgb).save(texture)
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Panel")
    mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    material = UsdShade.Material.Define(stage, "/Material")
    shader = UsdShade.Shader.Define(stage, "/Material/Shader")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    texture_input = shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset)
    texture_input.Set(Sdf.AssetPath(str(texture)))
    if color_space is not None:
        texture_input.GetAttr().SetColorSpace(color_space)
    if strength is not None:
        shader.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(strength)
    shader.CreateInput("flip_tangent_u", Sdf.ValueTypeNames.Bool).Set(flip_u)
    if flip_v is not None:
        shader.CreateInput("flip_tangent_v", Sdf.ValueTypeNames.Bool).Set(flip_v)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    renderer = WarpRenderer(extract_scene(stage, []), device="cpu")

    values = np.asarray(rgb) / 255.0
    if color_space is None:
        values = ((values + 0.055) / 1.055) ** 2.4
    expected = 2.0 * values - 1.0
    expected[:2] *= (1.0 if strength is None else strength) * np.array(
        [-1.0 if flip_u else 1.0, 1.0 if flip_v is False else -1.0]
    )
    expected /= np.linalg.norm(expected)
    result = wp.empty(1, dtype=wp.vec3, device="cpu")
    wp.launch(sample, 1, inputs=[renderer.geo, renderer.mats], outputs=[result], device="cpu")
    np.testing.assert_allclose(result.numpy()[0], expected, atol=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("dynamic", [False, True])
def test_warp_omnipbr_texture_transform_respects_material_subsets(dynamic):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/World/Panel")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])

    material = UsdShade.Material.Define(stage, "/World/Material")
    shader = UsdShade.Shader.Define(stage, "/World/Material/Shader")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(2.0, 0.5))
    shader.CreateInput("texture_rotate", Sdf.ValueTypeNames.Float).Set(90.0)
    shader.CreateInput("texture_translate", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.25, 0.5))
    subset = UsdShade.MaterialBindingAPI(mesh.GetPrim()).CreateMaterialBindSubset("Transformed", [1])
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)

    scene = extract_scene(stage, [str(mesh.GetPath())] if dynamic else [])
    corners = scene.d_uv if dynamic else scene.s_uv
    np.testing.assert_array_equal(corners[0], [(0, 0), (1, 0), (1, 1)])
    np.testing.assert_allclose(corners[1], [(0.25, 0.5), (2.25, 0.0), (2.25, 0.5)], atol=1e-7)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize(
    ("packed", "color_space", "influences"),
    [(False, "raw", (0.75, 0.5)), (False, None, (0.75, 0.5)), (True, "raw", (0.75, 0.5)), (True, "raw", None)],
)
def test_warp_omnipbr_scalar_maps(tmp_path, packed, color_space, influences):
    import warp as wp
    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import (
        Geometry,
        Materials,
        WarpRenderer,
        shade_surface,
        trace,
    )

    @wp.kernel(enable_backward=False)
    def sample(geo: Geometry, mats: Materials, result: wp.array(dtype=wp.vec2)):
        origin = wp.vec3(0.0, 0.0, 1.0)
        direction = wp.vec3(0.0, 0.0, -1.0)
        hit = trace(geo, origin, direction, 2.0)
        surface = shade_surface(geo, mats, hit, origin, direction)
        result[0] = wp.vec2(surface.rough, surface.metal)

    texture = tmp_path / "scalars.png"
    Image.new("RGB", (8, 8), (128, 64, 192)).save(texture)
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Panel")
    mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    material = UsdShade.Material.Define(stage, "/Material")
    shader = UsdShade.Shader.Define(stage, "/Material/Shader")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.4)
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.2)
    shader.CreateInput("enable_ORM_texture", Sdf.ValueTypeNames.Bool).Set(packed)
    for name in ("ORM_texture",) if packed else ("reflectionroughness_texture", "metallic_texture"):
        texture_input = shader.CreateInput(name, Sdf.ValueTypeNames.Asset)
        texture_input.Set(Sdf.AssetPath(str(texture)))
        if color_space is not None:
            texture_input.GetAttr().SetColorSpace(color_space)
    if influences is not None:
        shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(influences[0])
        shader.CreateInput("metallic_texture_influence", Sdf.ValueTypeNames.Float).Set(influences[1])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    renderer = WarpRenderer(extract_scene(stage, []), device="cpu")

    values = np.asarray((64, 192) if packed else (128, 128)) / 255.0
    if color_space is None:
        values = ((values + 0.055) / 1.055) ** 2.4
    base = np.array([0.4, 0.2])
    expected = base if influences is None else base + (values - base) * influences
    result = wp.empty(1, dtype=wp.vec2, device="cpu")
    wp.launch(sample, 1, inputs=[renderer.geo, renderer.mats], outputs=[result], device="cpu")
    np.testing.assert_allclose(result.numpy()[0], expected, atol=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("influence", [0.0, 0.75, None])
def test_warp_glass_roughness_texture_filters_camera_and_shadow_rays(tmp_path, influence):
    import warp as wp
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import (
        Geometry,
        Materials,
        WarpRenderer,
        shade_surface,
        shadow_transmittance,
        trace,
    )

    @wp.kernel(enable_backward=False)
    def trace_pane(geo: Geometry, mats: Materials, rough: wp.array(dtype=wp.float32), shadow: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        origin = wp.vec3(2.0 * float(i) - 1.0, 0.0, 1.0)
        direction = wp.vec3(0.0, 0.0, -1.0)
        hit = trace(geo, origin, direction, 2.0)
        rough[i] = shade_surface(geo, mats, hit, origin, direction).rough
        shadow[i] = shadow_transmittance(geo, mats, origin, direction, 2.0, True)

    colors = np.array([[0, 0, 0], [0, 255, 0]], dtype=np.uint8)
    texture = tmp_path / "roughness.png"
    Image.fromarray(np.tile(np.repeat(colors, 8, axis=0)[None], (16, 1, 1))).save(texture)

    stage = Usd.Stage.CreateInMemory()
    pane = UsdGeom.Mesh.Define(stage, "/Pane")
    pane.CreatePointsAttr([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)])
    pane.CreateFaceVertexCountsAttr([4])
    pane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    uv = UsdGeom.PrimvarsAPI(pane).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    uv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    material = UsdShade.Material.Define(stage, "/Glass")
    shader = UsdShade.Shader.Define(stage, "/Glass/Shader")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    shader.CreateInput("roughness_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    if influence is not None:
        shader.CreateInput("roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(influence)
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.5)
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
    UsdShade.MaterialBindingAPI.Apply(pane.GetPrim()).Bind(material)
    renderer = WarpRenderer(extract_scene(stage, []), device="cpu")

    rough = wp.empty(2, dtype=wp.float32, device="cpu")
    shadow = wp.empty(2, dtype=wp.vec3, device="cpu")
    wp.launch(trace_pane, dim=2, inputs=[renderer.geo, renderer.mats], outputs=[rough, shadow], device="cpu")
    weight = 1.0 if influence is None else influence
    np.testing.assert_allclose(rough.numpy(), [0.0, weight], atol=1e-6)
    np.testing.assert_allclose(shadow.numpy(), [[0.96] * 3, [0.0 if weight else 0.96] * 3], atol=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_thin_glass_transmits_with_the_same_fresnel_on_both_sides():
    import math

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    pane = UsdGeom.Mesh.Define(stage, "/Pane")
    pane.CreatePointsAttr([(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)])
    pane.CreateFaceVertexCountsAttr([4])
    pane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    material = UsdShade.Material.Define(stage, "/Glass")
    shader = UsdShade.Shader.Define(stage, "/Glass/Shader")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    tint, ior = np.array([0.04, 0.25, 1.0]), 1.5
    shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(ior)
    UsdShade.MaterialBindingAPI.Apply(pane.GetPrim()).Bind(material)
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
    scene = extract_scene(stage, [])
    scene.lights.dome = (1.0, 1.0, 1.0)
    renderer = WarpRenderer(scene, device="cpu", ambient=1.0)
    common = dict(look_at=[0, 0, 0], up=[0, 1, 0], fov=0.05)
    cameras = [dict(common, pos=[-1.4, 0, side]) for side in (1, -1)]
    _, aovs = renderer.render(
        cameras, 24, 24, "direct", max_depth=3, clamp=10.0, denoise=0, tonemap=False, return_aovs=True
    )
    cos_incident = 1.0 / math.hypot(1.4, 1)
    cos_transmitted = math.sqrt(1.0 - (1.0 - cos_incident**2) / ior**2)
    rs = (cos_incident - ior * cos_transmitted) / (cos_incident + ior * cos_transmitted)
    rp = (ior * cos_incident - cos_transmitted) / (ior * cos_incident + cos_transmitted)
    fresnel = 0.5 * (rs**2 + rp**2)
    target = np.tile(fresnel + (1.0 - fresnel) * tint, (2, 1))
    rgb = aovs["radiance"].numpy().mean(axis=(1, 2), dtype=np.float64)
    np.testing.assert_allclose(rgb, target, atol=0.003)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("thin_walled", [False, True])
def test_warp_authored_glass_frosting_spreads_transmission(thin_walled):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()

    def make_quad(name, points, material):
        mesh = UsdGeom.Mesh.Define(stage, f"/{name}")
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    glass = UsdShade.Material.Define(stage, "/Glass")
    shader = UsdShade.Shader.Define(stage, "/Glass/Shader")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    frosting = shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float)
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(thin_walled)
    make_quad("Pane", [(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)], glass)

    # Aim just right of the boundary. Only the frosted pane should reveal the
    # green receiver on the other side of the boundary.
    for name, left, right, color in (("Green", -6, 0, (0, 1, 0)), ("Red", 0, 6, (1, 0, 0))):
        material = UsdShade.Material.Define(stage, f"/{name}Material")
        receiver = UsdShade.Shader.Define(stage, f"/{name}Material/Shader")
        receiver.CreateIdAttr("UsdPreviewSurface")
        receiver.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        make_quad(name, [(left, -5, -2), (right, -5, -2), (right, 5, -2), (left, 5, -2)], material)

    camera = dict(pos=[0.09, 0, 1], look_at=[0.09, 0, 0], up=[0, 1, 0], fov=0.2)
    green_fractions = []
    for roughness in (0.0, 0.45):
        frosting.Set(roughness)
        scene = extract_scene(stage, [])
        scene.lights.dome = (0, 0, 0)
        renderer = WarpRenderer(scene, device="cpu", ambient=0.0)
        _, aovs = renderer.render(
            [camera], 24, 24, "pt4", spp=64, max_depth=3, denoise=0, tonemap=False, return_aovs=True, clamp=4.0
        )
        rgb = aovs["radiance"].numpy().mean(axis=(0, 1, 2))
        green_fractions.append(rgb[1] / rgb.sum())
    assert green_fractions[0] < 0.01
    assert green_fractions[1] > 0.05


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("water_roughness", [0.0, 0.12])
def test_warp_dielectric_reflection_stays_above_the_interface(water_roughness):
    from pxr import Usd

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    scene = extract_scene(Usd.Stage.CreateInMemory(), [])
    scene.lights.dome = (1.0, 1.0, 1.0)
    scene.lights.dome_texture = 0
    scene.lights.dome_from_world = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
    # The red half of the dome is above the water. The green half is below it.
    sky = np.zeros((64, 16, 4), dtype=np.uint8)
    sky[:32, :, 0] = 255
    sky[32:, :, 1] = 255
    sky[..., 3] = 255
    scene.textures = [sky]
    ior = 1.333
    renderer = WarpRenderer(scene, device="cpu", water_ior=ior, water_roughness=water_roughness)
    points = [(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)]
    normals = [(np.sqrt(0.75), 0, 0.5)] * 4
    renderer.set_water(points, [(0, 1, 2), (0, 2, 3)], normals)

    camera = dict(pos=[0, 0, 1], look_at=[0, 0, 0], up=[0, 1, 0], fov=0.05)
    _, aovs = renderer.render(
        [camera], 48, 48, "pt4", spp=12, max_depth=4, denoise=0, tonemap=False, return_aovs=True, clamp=4.0
    )
    expected = ((ior - 1.0) / (ior + 1.0)) ** 2
    np.testing.assert_allclose(
        aovs["radiance"].numpy().mean(axis=(0, 1, 2)), [expected, 1.0 - expected, 0.0], atol=0.0025
    )
    for seed in (0, 17):
        _, split_aovs = renderer.render(
            [camera],
            1,
            1,
            "pt4",
            spp=1,
            seed=seed,
            max_depth=4,
            denoise=0,
            tonemap=False,
            return_aovs=True,
            clamp=4.0,
            clear_surface_guides=True,
            split_primary_water=True,
        )
        np.testing.assert_allclose(
            split_aovs["radiance"].numpy()[0, 0, 0],
            [expected, 1.0 - expected, 0.0],
            atol=1e-6,
        )
        np.testing.assert_allclose(split_aovs["depth"].numpy(), 1.0)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("medium", ["water", "glass"])
def test_warp_path_traces_refracted_lighting(medium):
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    receiver = UsdGeom.Mesh.Define(stage, "/Receiver")
    receiver.CreatePointsAttr([(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)])
    receiver.CreateFaceVertexCountsAttr([4])
    receiver.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    lamp = UsdLux.RectLight.Define(stage, "/Lamp")
    lamp.CreateWidthAttr(200.0)
    lamp.CreateHeightAttr(200.0)
    lamp.CreateIntensityAttr(1.0)
    lamp.AddTranslateOp().Set((0, 0, 2))
    # A wide, flat slab and a light spanning almost the entire hemisphere above it.
    points = np.array(
        [(x, y, z) for z in (0.4, 0.7) for x, y in ((-100, -100), (100, -100), (100, 100), (-100, 100))],
        dtype=np.float32,
    )
    triangles = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    normals = np.array([(0, 0, -1)] * 4 + [(0, 0, 1)] * 4, dtype=np.float32)
    ior = 1.333
    if medium == "glass":
        slab = UsdGeom.Mesh.Define(stage, "/Slab")
        slab.CreatePointsAttr(points.tolist())
        slab.CreateFaceVertexCountsAttr([3] * len(triangles))
        slab.CreateFaceVertexIndicesAttr(triangles.ravel().tolist())
        material = UsdShade.Material.Define(stage, "/Slab/Glass")
        shader = UsdShade.Shader.Define(stage, "/Slab/Glass/Shader")
        shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(ior)
        UsdShade.MaterialBindingAPI.Apply(slab.GetPrim()).Bind(material)

    scene = extract_scene(stage, [])
    scene.materials[0].base_color = (0.8,) * 3
    scene.materials[0].specular = 0.0
    scene.lights.rects[0]["radiance"] = (1.0,) * 3
    renderer = WarpRenderer(scene, device="cpu")
    if medium == "water":
        renderer.set_water(points, triangles, normals)

    camera = dict(pos=[0, 0, 0.2], look_at=[0, 0, 0], up=[0, 1, 0], fov=5)
    _, aovs = renderer.render(
        [camera],
        96,
        64,
        preset="pt4",
        spp=48,
        seed=7,
        max_depth=16,
        max_opaque_bounces=2,
        denoise=0,
        tonemap=False,
        return_aovs=True,
        clamp=10.0,
    )
    # Sum all internal slab reflections and integrate transmitted energy against cosine-weighted incidence.
    cosine = (np.arange(10000) + 0.5) / 10000
    transmitted_cosine = np.sqrt(1.0 - (1.0 - cosine**2) / ior**2)
    rs = (cosine - ior * transmitted_cosine) / (cosine + ior * transmitted_cosine)
    rp = (ior * cosine - transmitted_cosine) / (ior * cosine + transmitted_cosine)
    fresnel = 0.5 * (rs**2 + rp**2)
    expected = 0.8 * np.mean(2.0 * cosine * (1.0 - fresnel) / (1.0 + fresnel))
    np.testing.assert_allclose(aovs["radiance"].numpy().mean(axis=(0, 1, 2)), expected, atol=0.012)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_parallel_pane_shadow_transmission():
    import warp as wp
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import (
        Geometry,
        Materials,
        WarpRenderer,
        shadow_transmittance,
    )

    stage = Usd.Stage.CreateInMemory()
    ior = 1.5
    for name, x, depths in (("Pane", 0.0, (0.5, 0.52)), ("Sheet", 10.0, (0.5,))):
        mesh = UsdGeom.Mesh.Define(stage, f"/{name}")
        points = [(x + dx, y, z) for z in depths for dx, y in ((-2, -2), (2, -2), (2, 2), (-2, 2))]
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * len(depths))
        mesh.CreateFaceVertexIndicesAttr([3, 2, 1, 0, 4, 5, 6, 7][: len(points)])
        material = UsdShade.Material.Define(stage, f"/{name}/Glass")
        shader = UsdShade.Shader.Define(stage, f"/{name}/Glass/Shader")
        shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(ior)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    @wp.kernel(enable_backward=False)
    def visibility(geo: Geometry, mats: Materials, out: wp.array(dtype=wp.vec3)):
        out[0] = shadow_transmittance(geo, mats, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), 2.0, True)
        out[1] = shadow_transmittance(geo, mats, wp.vec3(0.0), wp.vec3(0.0, 0.8660254, 0.5), 2.0, True)
        out[2] = shadow_transmittance(geo, mats, wp.vec3(10.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0), 2.0, True)

    renderer = WarpRenderer(extract_scene(stage, []), device="cpu", approximate_pane_shadows=True)
    output = wp.empty(3, dtype=wp.vec3, device="cpu")
    wp.launch(visibility, dim=1, inputs=[renderer.geo, renderer.mats], outputs=[output], device="cpu")
    cosine = np.array([1.0, 0.5])
    ct = np.sqrt(1.0 - (1.0 - cosine**2) / ior**2)
    f = 0.5 * (((cosine - ior * ct) / (cosine + ior * ct)) ** 2 + ((ior * cosine - ct) / (ior * cosine + ct)) ** 2)
    expected = np.repeat(np.append((1.0 - f) / (1.0 + f), 0.0)[:, None], 3, axis=1)
    np.testing.assert_allclose(output.numpy(), expected, atol=1.0e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_dynamic_mesh_keeps_closest_hit_when_water_changes(monkeypatch):
    from pxr import Usd, UsdGeom

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Body")
    points = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], dtype=np.float32)
    mesh.CreatePointsAttr(points.tolist())
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    renderer = WarpRenderer(extract_scene(stage, ["/Body"]), device="cpu")
    poses = np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=np.float32)
    renderer.set_body_q(poses)
    assert renderer.s_mesh is None and renderer.d_mesh is not None
    refit = renderer.d_mesh.refit
    refit_calls = []

    def count_refit():
        refit_calls.append(True)
        refit()

    monkeypatch.setattr(renderer.d_mesh, "refit", count_refit)
    camera = dict(pos=[0.0, 0.0, 2.0], look_at=[0.0, 0.0, 0.0], up=[0.0, 1.0, 0.0], fov=25)

    def depth():
        _, guides = renderer.render(
            [camera],
            1,
            1,
            preset="pt4",
            spp=1,
            max_opaque_bounces=4,
            early_roulette=True,
            polished_light_hits=True,
            clear_surface_guides=True,
            denoise=0,
            return_aovs=True,
            tonemap=False,
        )
        return guides["depth"].numpy().item()

    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (4, 1))
    assert depth() == pytest.approx(2.0)
    renderer.set_water(points - [0, 0, 1], triangles, normals)
    assert depth() == pytest.approx(2.0)
    renderer.set_water(points + [0, 0, 1], triangles, normals)
    assert depth() == pytest.approx(1.0)
    renderer.set_water(None, None)
    assert depth() == pytest.approx(2.0)
    renderer.set_body_q(poses.copy())
    assert not refit_calls
    poses[0, 2] = 0.5
    renderer.set_body_q(poses)
    assert len(refit_calls) == 1
    assert depth() == pytest.approx(1.5)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_opaque_bounce_limit_keeps_clear_paths():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    material = UsdShade.Material.Define(stage, "/Clear")
    shader = UsdShade.Shader.Define(stage, "/Clear/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.1)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.0)
    for height in range(1, 9):
        mesh = UsdGeom.Mesh.Define(stage, f"/Pane{height}")
        mesh.CreatePointsAttr([(-1, -1, height), (1, -1, height), (1, 1, height), (-1, 1, height)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    lamp = UsdLux.SphereLight.Define(stage, "/Lamp")
    lamp.CreateRadiusAttr(0.1)
    lamp.CreateIntensityAttr(100.0)
    camera = dict(pos=[0.0, 0.0, 9.0], look_at=[0.0, 0.0, 0.0], up=[0.0, 1.0, 0.0], fov=35)
    renderer = WarpRenderer(extract_scene(stage, []), device="cpu")

    def render_guides(max_depth, max_opaque_bounces=0, **options):
        _, guides = renderer.render(
            [camera],
            1,
            1,
            preset="pt4",
            max_depth=max_depth,
            max_opaque_bounces=max_opaque_bounces,
            spp=1,
            denoise=0,
            return_aovs=True,
            tonemap=False,
            **options,
        )
        return {name: array.numpy().copy() for name, array in guides.items()}

    unrestricted = render_guides(16)["radiance"]
    assert np.all(unrestricted > 0.0)
    np.testing.assert_array_equal(render_guides(16, max_opaque_bounces=4)["radiance"], unrestricted)
    np.testing.assert_array_equal(
        render_guides(16, max_opaque_bounces=4, polished_light_hits=True, kit_reflection_budget=True)["radiance"],
        unrestricted,
    )
    assert np.all(render_guides(8, max_opaque_bounces=4)["radiance"] == 0.0)

    front = render_guides(16, max_opaque_bounces=4, clear_surface_guides=True)
    np.testing.assert_array_equal(front["radiance"], unrestricted)
    np.testing.assert_allclose(front["normal"][0, 0, 0], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(front["depth"], 1.0)

    backdrop = UsdGeom.Mesh.Define(stage, "/Backdrop")
    backdrop.CreatePointsAttr([(-1, -1, 0.5), (1, -1, 0.5), (1, 1, 0.5), (-1, 1, 0.5)])
    backdrop.CreateFaceVertexCountsAttr([4])
    backdrop.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
    np.testing.assert_array_equal(render_guides(16, ambient_fill=100.0)["radiance"], render_guides(16)["radiance"])
    camera["pos"] = [0.0, 0.0, 0.75]
    assert np.all(render_guides(16, ambient_fill=100.0)["radiance"] > render_guides(16)["radiance"])


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_texture_atlas_shares_only_identical_data():
    from pxr import Usd

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    first = np.zeros((16, 16, 4), dtype=np.uint8)
    first[0, 0, 0] = 17
    second = first.copy()
    second[1, 1, 0] = 93  # The sparse comparison does not visit this texel.
    flat = np.full_like(first, 61)
    scene = extract_scene(Usd.Stage.CreateInMemory(), [])
    scene.textures = [first, second, first.copy(), flat]

    renderer = WarpRenderer(scene, device="cpu")
    np.testing.assert_array_equal(renderer.mats.tex_offset.numpy(), [0, 256, 0, 512])
    np.testing.assert_array_equal(renderer.mats.tex_w.numpy(), [16, 16, 16, 1])
    np.testing.assert_array_equal(renderer.mats.tex_h.numpy(), [16, 16, 16, 1])
    assert renderer.texture_bytes == (2 * 16 * 16 + 1) * 4


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_texture_atlas_packs_rgba_and_compact_gloss():
    from pxr import Usd

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    scene = extract_scene(Usd.Stage.CreateInMemory(), [])
    rgba = np.array([[[4, 8, 16, 32], [64, 128, 200, 255]]], dtype=np.uint8)
    gloss = np.array([[[17, 201], [32, 250]]], dtype=np.uint8)
    scene.textures = [rgba[:, ::-1], gloss[:, ::-1]]
    renderer = WarpRenderer(scene, device="cpu")

    np.testing.assert_array_equal(renderer.mats.texels.numpy(), [0xFFC88040, 0x20100804])
    np.testing.assert_array_equal(renderer.mats.gloss_texels.numpy(), [0xFA20, 0xC911])
    np.testing.assert_array_equal(renderer.mats.tex_offset.numpy(), [0, -1])
    np.testing.assert_array_equal(renderer.mats.tex_w.numpy(), [2, 2])
    np.testing.assert_array_equal(renderer.mats.tex_h.numpy(), [1, 1])


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_preserves_grayscale_gloss_with_alpha(tmp_path):
    import warp as wp
    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import Materials, WarpRenderer, sample_gloss, sample_tex

    cols = np.arange(2048, dtype=np.int32)
    image = np.empty((4, len(cols), 4), dtype=np.uint8)
    for row in range(len(image)):
        image[row, :, :3] = ((cols * 11 + row * 31) % 256)[:, None]
        image[row, :, 3] = (cols * 13 + row * 79) % 256
    texture = tmp_path / "gloss.png"
    Image.fromarray(image).save(texture)
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Floor")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    material = UsdShade.Material.Define(stage, "/Material")
    shader = UsdShade.Shader.Define(stage, "/Material/Shader")
    shader.SetSourceAssetSubIdentifier("OmniGibsonVRayMtl", "mdl")
    shader.CreateInput("glossiness_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    scene = extract_scene(stage, [])
    assert scene.textures[0].shape == (4, 2048, 2)
    np.testing.assert_array_equal(scene.textures[0], image[..., (0, 3)])
    assert extract_scene(stage, [], max_texture_size=1024).textures[0].shape == (2, 1024, 4)
    scene.textures.append(image)
    renderer = WarpRenderer(scene, device="cpu")
    assert renderer.texture_bytes == image.shape[0] * image.shape[1] * 6

    @wp.kernel(enable_backward=False)
    def compare(mats: Materials, uv: wp.array(dtype=wp.vec2), result: wp.array2d(dtype=wp.vec4)):
        index = wp.tid()
        result[0, index] = sample_gloss(mats, 0, uv[index])
        result[1, index] = sample_tex(mats, 1, uv[index], 1)

    coords = wp.array([(0.0, 0.0), (1.0, 1.0), (-0.003, 1.2), (0.53, -0.49)], dtype=wp.vec2, device="cpu")
    result = wp.empty((2, len(coords)), dtype=wp.vec4, device="cpu")
    wp.launch(compare, len(coords), inputs=[renderer.mats, coords], outputs=[result], device="cpu")
    compact, original = result.numpy()
    np.testing.assert_array_equal(compact, original)

    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    shared = extract_scene(stage, [])
    assert shared.materials[0].tex_diffuse == shared.materials[0].tex_gloss
    assert shared.textures[0].shape == (2, 1024, 4)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_prioritizes_diffuse_texture_detail_by_surface_area(tmp_path, monkeypatch):
    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer import extract

    stage = Usd.Stage.CreateInMemory()
    for name, side, channel in (("Small", 1, 0), ("Large", 2, 1)):
        image = np.full((4, 2048, 4), 255, dtype=np.uint8)
        image[:, ::2, channel] = 0
        path = tmp_path / f"{name}.png"
        Image.fromarray(image).save(path)
        mesh = UsdGeom.Mesh.Define(stage, f"/{name}")
        mesh.CreatePointsAttr([(0, 0, 0), (side, 0, 0), (0, side, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        material = UsdShade.Material.Define(stage, f"/{name}/Material")
        shader = UsdShade.Shader.Define(stage, f"/{name}/Material/Shader")
        shader.SetSourceAssetSubIdentifier("OmniGibsonVRayMtl", "mdl")
        shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    monkeypatch.setattr(extract, "DIFFUSE_TEXTURE_BUDGET", (4 * 2048 - 2 * 1024) * 4)
    default = extract.extract_scene(stage, [])
    capped = extract.extract_scene(stage, [], max_texture_size=1024)
    by_name = {mat.name: default.textures[mat.tex_diffuse] for mat in default.materials}
    assert by_name["/Small/Material"].shape == (2, 1024, 4)
    assert by_name["/Large/Material"].shape == (4, 2048, 4)
    np.testing.assert_array_equal(by_name["/Large/Material"][..., 1], np.tile([0, 255], (4, 1024)))
    assert all(texture.shape == (2, 1024, 4) for texture in capped.textures)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_omniglass_uses_mdl_default_ior():
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Glass")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    material = UsdShade.Material.Define(stage, "/Glass/Material")
    shader = UsdShade.Shader.Define(stage, "/Glass/Material/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    assert extract_scene(stage, []).materials[0].ior == 1.491
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.6)
    assert extract_scene(stage, []).materials[0].ior == pytest.approx(1.6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_preserves_linear_omnipbr_diffuse_constant():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Panel")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    material = UsdShade.Material.Define(stage, "/Material")
    shader = UsdShade.Shader.Define(stage, "/Material/Shader")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    color = (0.13, 0.18, 0.23)
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    scene = extract_scene(stage, [])
    assert scene.materials[0].base_color == pytest.approx(color)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("shader_type", ["UsdPreviewSurface", "OmniPBR"])
def test_warp_preserves_authored_zero_roughness(shader_type):
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene

    stage = Usd.Stage.CreateInMemory()
    for name, value in (("Polished", 0.0), ("Satin", 0.25), ("Default", None)):
        mesh = UsdGeom.Mesh.Define(stage, f"/{name}")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        material = UsdShade.Material.Define(stage, f"/{name}/Material")
        shader = UsdShade.Shader.Define(stage, f"/{name}/Material/Shader")
        if shader_type == "OmniPBR":
            shader.SetSourceAssetSubIdentifier(shader_type, "mdl")
            input_name = "reflection_roughness_constant"
        else:
            shader.CreateIdAttr(shader_type)
            input_name = "roughness"
        if value is not None:
            shader.CreateInput(input_name, Sdf.ValueTypeNames.Float).Set(value)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    scene = extract_scene(stage, [])
    assert {material.name: material.roughness for material in scene.materials} == {
        "/Polished/Material": 0.0,
        "/Satin/Material": 0.25,
        "/Default/Material": 0.5,
    }


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("shader_type", ["UsdPreviewSurface", "OmniPBR", "OmniGibsonVRayMtl"])
def test_warp_renders_authored_surface_emission(shader_type):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Emitter")
    mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    material = UsdShade.Material.Define(stage, "/Material")
    shader = UsdShade.Shader.Define(stage, "/Material/Shader")
    color = (0.5, 0.125, 0.25)
    if shader_type == "UsdPreviewSurface":
        shader.CreateIdAttr(shader_type)
        color_input = "emissiveColor"
        scale = 1130.0
    else:
        shader.SetSourceAssetSubIdentifier(shader_type, "mdl")
        scale = 240.0 / np.pi
        if shader_type == "OmniPBR":
            color_input = "emissive_color"
            intensity_input = "emissive_intensity"
            enabled = shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool)
            enabled.Set(True)
        else:
            color_input = "emission_color"
            intensity_input = "emission_intensity"
        shader.CreateInput(intensity_input, Sdf.ValueTypeNames.Float).Set(240.0)
    shader.CreateInput(color_input, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    def render(scene, z):
        renderer = WarpRenderer(scene, device="cpu")
        camera = dict(pos=[0, 0, z], look_at=[0, 0, 0], up=[0, 1, 0], fov=40)
        _, aovs = renderer.render([camera], 1, 1, preset="pt4", spp=1, denoise=0, return_aovs=True, tonemap=False)
        return aovs["radiance"].numpy()[0, 0, 0]

    scene = extract_scene(stage, [])
    np.testing.assert_allclose(render(scene, 1), np.asarray(color) * scale, rtol=2e-6)
    np.testing.assert_array_equal(render(scene, -1), np.zeros(3))
    if shader_type == "OmniPBR":
        enabled.Set(False)
        np.testing.assert_array_equal(render(extract_scene(stage, []), 1), np.zeros(3))


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_preview_surface_fresnel(tmp_path):
    import warp as wp
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import (
        Geometry,
        Materials,
        WarpRenderer,
        glossy_reflectance,
        shade_surface,
        trace,
    )

    @wp.kernel(enable_backward=False)
    def reflection(geo: Geometry, mats: Materials, output: wp.array(dtype=wp.vec3)):
        index = wp.tid()
        cosine = wp.where(index == 0, 1.0, 0.2)
        origin = wp.vec3(wp.sqrt(1.0 - cosine * cosine), 0.0, cosine)
        direction = -origin
        hit = trace(geo, origin, direction, 10.0)
        output[index] = glossy_reflectance(shade_surface(geo, mats, hit, origin, direction), cosine)

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/Metal")
    mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    material = UsdShade.Material.Define(stage, "/Material")
    shader = UsdShade.Shader.Define(stage, "/Material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    albedo = np.array([0.62, 0.21, 0.07])
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*albedo.tolist()))
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.8)
    metallic = shader.CreateInput("metallic", Sdf.ValueTypeNames.Float)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    r0 = ((1 - 1.8) / (1 + 1.8)) ** 2
    grazing = (1 - np.array([1.0, 0.2]))[:, None] ** 5
    dielectric = r0 + (1 - r0) * grazing

    def check(expected):
        renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
        output = wp.empty(2, dtype=wp.vec3, device="cpu")
        wp.launch(reflection, dim=2, inputs=[renderer.geo, renderer.mats, output], device="cpu")
        np.testing.assert_allclose(output.numpy(), expected, atol=2e-6)

    for weight in (0.0, 0.5, 1.0):
        metallic.Set(weight)
        expected = weight * albedo + (1 - weight) * dielectric
        check(expected)

    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    check(np.broadcast_to(grazing, (2, 3)))
    f0 = np.array([0.10, 0.30, 0.54])
    specular = shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f)
    specular.Set(Gf.Vec3f(*f0.tolist()))
    check(f0 + (1 - f0) * grazing)

    pixels = (40, 130, 170)
    path = tmp_path / "specular.png"
    Image.new("RGB", (1, 1), pixels).save(path)
    texture = UsdShade.Shader.Define(stage, "/Material/SpecularTexture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
    color_space = texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token)
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    specular.ConnectToSource(texture.ConnectableAPI(), "rgb")
    raw = np.array(pixels) / 255.0
    srgb = ((raw + 0.055) / 1.055) ** 2.4
    for token, f0 in (("raw", raw), ("sRGB", srgb)):
        color_space.Set(token)
        check(f0 + (1 - f0) * grazing)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_wraps_bump_gradients_at_the_texture_seam():
    import warp as wp
    from pxr import Usd

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import (
        Materials,
        WarpRenderer,
        bump_height_gradient,
        sample_tex,
    )

    @wp.kernel(enable_backward=False)
    def evaluate(mats: Materials, gradients: wp.array(dtype=wp.vec2), color: wp.array(dtype=wp.vec4)):
        gradients[0] = bump_height_gradient(mats, 0, wp.vec2(0.0, 0.0))
        gradients[1] = bump_height_gradient(mats, 0, wp.vec2(-1.0e-20, -1.0e-20))
        gradients[2] = bump_height_gradient(mats, 0, wp.vec2(-1.0, 2.0))
        color[0] = sample_tex(mats, 0, wp.vec2(-0.7, 1.5), 1)

    texture = np.zeros((3, 5, 4), dtype=np.uint8)
    texture[:, 1, 0] = 255
    texture[1, :, 1] = 255
    texture[:, :, 3] = 255
    scene = extract_scene(Usd.Stage.CreateInMemory(), [])
    scene.textures = [texture]
    renderer = WarpRenderer(scene, device="cpu")
    gradients = wp.empty(3, dtype=wp.vec2, device="cpu")
    color = wp.empty(1, dtype=wp.vec4, device="cpu")
    wp.launch(evaluate, 1, inputs=[renderer.mats], outputs=[gradients, color], device="cpu")
    np.testing.assert_allclose(gradients.numpy(), np.full((3, 2), 1.0 / 3.0), atol=1e-6)
    np.testing.assert_allclose(color.numpy(), [[1.0, 1.0, 0.0, 1.0]], atol=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_ggx_keeps_sharp_peak_and_sample():
    import warp as wp

    from omnigibson.render_backends.warp_renderer.renderer import MIN_GGX_ALPHA, ggx_d, ggx_sample_h

    @wp.kernel(enable_backward=False)
    def evaluate(output: wp.array(dtype=float)):
        output[0] = ggx_d(1.0, MIN_GGX_ALPHA)
        output[1] = ggx_d(1.0, 1.0)
        output[2] = ggx_d(0.0, MIN_GGX_ALPHA)
        half_vector = ggx_sample_h(wp.vec3(0.0, 0.0, 1.0), MIN_GGX_ALPHA, 0.0, 0.5)
        output[3] = wp.length(wp.vec2(half_vector[0], half_vector[1]))

    output = wp.empty(4, dtype=float, device="cpu")
    wp.launch(evaluate, 1, outputs=[output], device="cpu")
    alpha = 0.00075
    expected = [1.0 / (np.pi * alpha**2), 1.0 / np.pi, alpha**2 / np.pi, alpha / np.sqrt(1.0 + alpha**2)]
    np.testing.assert_allclose(output.numpy(), expected, rtol=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_white_coat_is_reciprocal():
    import warp as wp

    from omnigibson.render_backends.warp_renderer.renderer import Surface, eval_brdf_cos, fresnel_dielectric

    @wp.kernel(enable_backward=False)
    def evaluate(output: wp.array(dtype=float)):
        index = wp.tid()
        surface = Surface()
        surface.n = wp.vec3(0.0, 0.0, 1.0)
        surface.ng = surface.n
        surface.coat_ior = 1.6
        view = wp.normalize(wp.vec3(1.0, 0.0, 0.1))
        light = wp.normalize(wp.vec3(-0.4, 0.0, 0.9))
        if index == 1:
            original_view = view
            view = light
            light = original_view
        surface.outer_coat = fresnel_dielectric(view[2], surface.coat_ior)
        output[index] = eval_brdf_cos(surface, view, light, 0)[0] / light[2]

    output = wp.zeros(2, dtype=float, device="cpu")
    wp.launch(evaluate, 2, outputs=[output], device="cpu")
    forward, reverse = output.numpy()
    assert forward > 0.0
    assert forward == pytest.approx(reverse, rel=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
@pytest.mark.parametrize("reflection_rgb", [(0, 0, 0), (255, 128, 0)])
def test_warp_vray_bitmap_alpha_offset_and_ambient(tmp_path, reflection_rgb):
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    diffuse, reflection = tmp_path / "gray.png", tmp_path / "reflection.png"
    Image.new("RGBA", (1, 1), (128, 128, 128, 128)).save(diffuse)
    Image.new("RGBA", (1, 1), (*reflection_rgb, 255)).save(reflection)
    stage = Usd.Stage.CreateInMemory()
    material = UsdShade.Material.Define(stage, "/Material")
    shader = UsdShade.Shader.Define(stage, "/Material/Shader")
    shader.SetSourceAssetSubIdentifier("OmniGibsonVRayMtl", "mdl")
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(str(diffuse))
    shader.CreateInput("reflection_texture", Sdf.ValueTypeNames.Asset).Set(str(reflection))
    shader.CreateInput("albedo_add", Sdf.ValueTypeNames.Float).Set(0.15)
    shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5))
    mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
    mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
    camera = dict(pos=[0, 0, 2], look_at=[0, 0, 0], up=[0, 1, 0], fov=30)
    options = dict(preset="pt4", spp=1, max_opaque_bounces=1, ambient_fill=250.0, denoise=0, return_aovs=True)
    _, guides = renderer.render([camera], 1, 1, **options)
    linear_gray = ((128 / 255 + 0.055) / 1.055) ** 2.4
    expected_albedo = (linear_gray + 0.15) * (128 / 255) * 0.5
    reflectivity = 0.2126 + 0.7152 * linear_gray if reflection_rgb[0] else 0.0
    expected_radiance = expected_albedo * 250.0 * 1.091 * (1.0 - reflectivity)
    np.testing.assert_allclose(guides["albedo"].numpy(), expected_albedo, rtol=1e-6)
    np.testing.assert_allclose(guides["radiance"].numpy(), expected_radiance, rtol=1e-6)
    _, capped = renderer.render([camera], 1, 1, clamp=1.0, **options)
    np.testing.assert_allclose(capped["radiance"].numpy(), 1.0, rtol=1e-6)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_ambient_visibility_reuses_diffuse_bounce():
    from pxr import Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    stage = Usd.Stage.CreateInMemory()

    def mesh(path, rectangles, height):
        result = UsdGeom.Mesh.Define(stage, path)
        points = []
        for x0, x1, y0, y1 in rectangles:
            points.extend([(x0, y0, height), (x1, y0, height), (x1, y1, height), (x0, y1, height)])
        result.CreatePointsAttr(points)
        result.CreateFaceVertexCountsAttr([4] * len(rectangles))
        result.CreateFaceVertexIndicesAttr(list(range(len(points))))
        return result

    mesh("/Floor", [(-3, 3, -3, 3)], 0.0)
    canopy = [(-3, -0.1, -3, 3), (0.1, 3, -3, 3), (-0.1, 0.1, -3, -0.1), (-0.1, 0.1, 0.1, 3)]
    camera = dict(pos=[0, 0, 1], look_at=[0, 0, 0], up=[0, 1, 0], fov=3)

    def ambient():
        renderer = WarpRenderer(extract_scene(stage, []), device="cpu")
        _, guides = renderer.render(
            [camera],
            6,
            6,
            preset="pt4",
            spp=8,
            max_opaque_bounces=2,
            ambient_fill=1.0,
            denoise=0,
            return_aovs=True,
            tonemap=False,
        )
        return guides["radiance"].numpy()

    clear = ambient()
    mesh("/Canopy", canopy, 0.85)
    np.testing.assert_allclose(ambient(), clear)
    stage.RemovePrim("/Canopy")
    near = mesh("/Canopy", canopy, 0.22)
    assert ambient().mean() < 0.8 * clear.mean()

    material = UsdShade.Material.Define(stage, "/Canopy/Glass")
    shader = UsdShade.Shader.Define(stage, "/Canopy/Glass/Shader")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    UsdShade.MaterialBindingAPI.Apply(near.GetPrim()).Bind(material)
    np.testing.assert_allclose(ambient(), clear)


@pytest.mark.skipif(gm.PHYSICS_BACKEND != "newton", reason="Requires standalone USD and Warp")
def test_warp_vray_outer_coat(tmp_path):
    from dataclasses import replace

    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

    from omnigibson.render_backends.warp_renderer.extract import extract_scene
    from omnigibson.render_backends.warp_renderer.renderer import WarpRenderer

    texture = tmp_path / "black.png"
    Image.new("RGB", (1, 1)).save(texture)
    stage = Usd.Stage.CreateInMemory()
    surface = UsdShade.Material.Define(stage, "/Black")
    shader = UsdShade.Shader.Define(stage, "/Black/Shader")
    shader.SetSourceAssetSubIdentifier("OmniGibsonVRayMtl", "mdl")
    for name in ("diffuse_texture", "reflection_texture"):
        shader.CreateInput(name, Sdf.ValueTypeNames.Asset).Set(str(texture))
    mesh = UsdGeom.Mesh.Define(stage, "/Mesh")
    mesh.CreatePointsAttr([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(surface)
    UsdLux.DomeLight.Define(stage, "/Dome").CreateIntensityAttr(1000.0)

    scene = extract_scene(stage, [])
    material_id = int(scene.s_mat[0])
    material = scene.materials[material_id]
    assert material.outer_coat_ior == pytest.approx(1.6)
    coated = WarpRenderer(scene, device="cpu", ambient=160.0)
    scene.materials[material_id] = replace(material, outer_coat_ior=0.0)
    bare = WarpRenderer(scene, device="cpu", ambient=160.0)
    camera = dict(pos=[0.0, -0.2, 2.0], look_at=[0.0, 0.0, 0.0], fov=25)
    for preset in ("direct", "pt4"):
        _, aovs = coated.render([camera], 32, 24, preset=preset, return_aovs=True, denoise=0)
        _, bare_aovs = bare.render([camera], 32, 24, preset=preset, return_aovs=True, denoise=0)
        assert np.all(bare_aovs["radiance"].numpy() == 0)
        assert np.mean(aovs["radiance"].numpy()) > 0.1


@pytest.mark.skipif(
    gm.PHYSICS_BACKEND != "newton" or gm.RENDER_BACKEND != "warp",
    reason="Requires Newton physics and Warp rendering",
)
def test_warp_rgb_rebuild_and_clear():
    import trimesh
    from pxr import Sdf, Usd, UsdGeom

    from omnigibson.render_backends.warp_renderer.extract import _rebuild_corner_normals, extract_scene

    # Geometry, not object category, determines planar faces, hard edges, and curved smoothing.
    box = trimesh.creation.box()
    order = np.random.default_rng(0).permutation(len(box.faces))
    triangles = box.vertices[box.faces[order]]
    bad_smoothing = triangles / np.linalg.norm(triangles, axis=-1, keepdims=True)
    rebuilt = _rebuild_corner_normals(triangles, bad_smoothing)
    np.testing.assert_allclose(rebuilt, np.repeat(box.face_normals[order, None, :], 3, axis=1), atol=1e-6)
    sphere = trimesh.creation.icosphere(subdivisions=2)
    triangles = sphere.vertices[sphere.faces]
    rebuilt = _rebuild_corner_normals(triangles, triangles)
    assert np.min(np.sum(rebuilt * triangles, axis=-1)) > 0.99
    # Authored hard edges remain split even below the geometric crease threshold.
    triangles = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, -1, 0.1], [1, 0, 0]]])
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    face_normals /= np.linalg.norm(face_normals, axis=-1, keepdims=True)
    authored = np.repeat(face_normals[:, None, :], 3, axis=1)
    np.testing.assert_allclose(_rebuild_corner_normals(triangles, authored), authored, atol=1e-6)

    # Mirrored transforms must reverse UV corners together with geometry.
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/World/mirrored/mesh")
    mesh.CreatePointsAttr([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    mesh.AddScaleOp().Set((-1, 1, 1))
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set([[0, 0], [1, 0], [0, 1]])
    extracted = extract_scene(stage, [])
    np.testing.assert_allclose(extracted.s_nrm[0], [[0, 0, 1]] * 3)
    np.testing.assert_allclose(extracted.s_uv[..., 0], -extracted.s_pos[..., 0])
    np.testing.assert_allclose(extracted.s_uv[..., 1], extracted.s_pos[..., 1])

    env = og.Environment(
        configs={
            "scene": {"type": "Scene"},
            "env": {"device": "cuda:0"},
            "render": {"viewer_width": 320, "viewer_height": 240},
            "objects": [
                {
                    "type": "PrimitiveObject",
                    "name": "box",
                    "primitive_type": "Cube",
                    "size": 0.5,
                    "position": [0, 0, 1],
                    "fixed_base": True,
                }
            ],
        }
    )
    camera = og.sim.viewer_camera
    camera.set_position_orientation(
        position=th.tensor([0.0, -3.0, 1.0]),
        orientation=th.tensor([0.70710678, 0.0, 0.0, 0.70710678]),
    )
    backend = og.sim.render_backend
    target = th.tensor([0.0, 0.0, 1.0])
    backend.focus_viewer_camera(target)
    parameters = backend._camera_parameters(camera.prim_path, 320, 240)
    assert parameters["fov"] == pytest.approx(60.0)
    np.testing.assert_allclose(
        parameters["pos"] + (parameters["look_at"] - parameters["pos"]) * backend._view_distance,
        target.numpy(),
        atol=1e-5,
    )
    env.step(th.empty(0, device=env.device))
    obs, _ = camera.get_obs()
    rgb = obs["rgb"].cpu().numpy()
    assert rgb.shape == (240, 320, 4) and rgb.dtype == np.uint8
    assert np.ptp(rgb[..., :3]) > 0

    # A user move must reach the renderer immediately and persist after physics advances.
    box = env.scene.object_registry("name", "box")
    assert box.kinematic_only
    moved_position = th.tensor([0.4, 0.0, 1.25], device=env.device)
    moved_orientation = th.tensor([0.0, 0.0, 0.38268343, 0.92387953], device=env.device)
    box.set_position_orientation(position=moved_position, orientation=moved_orientation)
    body = og.sim.physics_backend._path_body_map[box.root_link.prim_path]
    for _ in range(2):
        position, orientation = box.get_position_orientation()
        th.testing.assert_close(position, moved_position)
        th.testing.assert_close(th.abs(th.dot(orientation, moved_orientation)), th.ones((), device=env.device))
        assert backend._ensure_renderer()
        np.testing.assert_allclose(backend._body_q[body, :3], moved_position.cpu().numpy(), atol=1e-6)
        og.sim.step()

    # Smoothed normals on a visible floor must not remain back-facing after correction.
    import warp as wp

    from omnigibson.render_backends.warp_renderer import renderer as wr

    @wp.kernel
    def check_grazing_normal(geo: wr.Geometry, mats: wr.Materials, output: wp.array(dtype=wp.float32)):
        hit = wr.Hit()
        hit.geom = 0
        hit.face = 0
        hit.u = 0.25
        hit.v = 0.25
        direction = wp.vec3(-0.8, 0.0, -0.6)
        surface = wr.shade_surface(geo, mats, hit, wp.vec3(0.0), direction)
        output[0] = wp.dot(surface.n, -direction)

    device = backend._renderer.device
    geometry = wr.Geometry()
    geometry.s_pts = wp.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=wp.vec3, device=device)
    geometry.s_nrm = wp.array([[-0.70710678, 0, 0.70710678]] * 3, dtype=wp.vec3, device=device)
    geometry.s_uv = wp.zeros(3, dtype=wp.vec2, device=device)
    material = next(i for i, m in enumerate(backend._renderer.scene.materials) if m.tex_normal < 0)
    geometry.s_mat = wp.array([material], dtype=wp.int32, device=device)
    facing = wp.zeros(1, dtype=wp.float32, device=device)
    wp.launch(check_grazing_normal, dim=1, inputs=[geometry, backend._renderer.mats], outputs=[facing], device=device)
    assert facing.numpy()[0] > 0
    if gm.HEADLESS:
        assert backend._viewer is None
    with pytest.raises(NotImplementedError, match="only RGB"):
        backend.create_annotator("distance_to_camera")
    model = backend._model
    og.sim.stop()
    env.scene.add_object(
        PrimitiveObject(
            name="extra",
            primitive_type="Sphere",
            radius=0.2,
            position=[1, 0, 1],
            fixed_base=True,
        )
    )
    og.sim.play()
    env.step(th.empty(0, device=env.device))
    camera.get_obs()
    assert backend._model is not model
    og.clear()
    assert backend._renderer is None and backend._denoiser is None
