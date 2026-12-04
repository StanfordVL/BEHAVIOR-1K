"""Smoke tests for the Newton + Warp renderer on CUDA with OIDN."""

import numpy as np
import pytest
import torch as th

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.objects import PrimitiveObject

pytestmark = pytest.mark.skipif(
    gm.PHYSICS_BACKEND != "newton" or gm.RENDER_BACKEND != "warp",
    reason="Requires Newton physics and Warp rendering",
)


@pytest.fixture
def warp_env():
    env = og.Environment(
        configs={
            "scene": {"type": "Scene"},
            "env": {"device": "cuda:0", "physics_frequency": 120, "rendering_frequency": 60, "action_frequency": 60},
            "render": {"viewer_width": 128, "viewer_height": 96},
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
    sim = og.sim
    try:
        sim.viewer_camera.set_position_orientation(position=th.tensor([0.0, -3.0, 1.0], device=env.device))
        sim.render_backend.focus_viewer_camera([0, 0, 1])
        yield env
    finally:
        if og.sim is sim:
            og.clear()


def test_warp_rgb_rebuild_and_clear(warp_env):
    sim = og.sim
    camera = sim.viewer_camera
    backend = sim.render_backend
    obs, _ = camera.get_obs()
    rgb = obs["rgb"].cpu().numpy()
    assert rgb.shape == (96, 128, 4) and rgb.dtype == np.uint8
    assert np.ptp(rgb[..., :3]) > 0

    model = backend._model
    sim.stop()
    warp_env.scene.add_object(
        PrimitiveObject(name="extra", primitive_type="Sphere", radius=0.2, position=[1, 0, 1], fixed_base=True)
    )
    sim.play()
    camera.get_obs()
    assert backend._model is not model
    og.clear()
    assert backend._renderer is None and backend._denoiser is None


def test_warp_tracks_explicit_kinematic_moves(warp_env):
    sim = og.sim
    box = warp_env.scene.object_registry("name", "box")
    assert box.kinematic_only
    position = th.tensor([0.4, 0.0, 1.25], device=warp_env.device)
    orientation = th.tensor([0.0, 0.0, 0.38268343, 0.92387953], device=warp_env.device)
    box.set_position_orientation(position=position, orientation=orientation)
    body = sim.physics_backend._path_body_map[box.root_link.prim_path]

    with sim.render_on_step(False):
        for _ in range(2):
            actual_position, actual_orientation = box.get_position_orientation()
            th.testing.assert_close(actual_position, position)
            assert th.abs(th.dot(actual_orientation, orientation)).item() == pytest.approx(1.0)
            sim.viewer_camera.get_obs()
            np.testing.assert_allclose(sim.render_backend._body_q[body, :3], position.cpu().numpy(), atol=1e-6)
            sim.step()


def test_warp_captures_and_clears_live_water(warp_env):
    sim = og.sim
    water = warp_env.scene.get_system("water")
    axis = th.arange(-3, 4, dtype=th.float32, device=warp_env.device) * 0.024
    particles = th.cartesian_prod(axis, axis, axis) + axis.new_tensor([0, 0, 0.6])
    water.generate_particles(positions=particles)

    with sim.render_on_step(False):
        for _ in range(3):
            sim.step()
        sim.viewer_camera.get_obs()
        assert sim.render_backend._renderer.w_mesh is not None

        water.remove_all_particles()
        sim.step()
        sim.viewer_camera.get_obs()
        assert sim.render_backend._renderer.w_mesh is None


def test_warp_preserves_linear_omnipbr_diffuse_constant():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    from omnigibson.render_backends.warp_renderer.usd_scene_extraction import extract_scene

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

    assert extract_scene(stage, []).materials[0].base_color == pytest.approx(color)
