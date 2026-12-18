"""Smoke tests for the Newton + Warp renderer on CUDA with OIDN."""

from unittest.mock import patch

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


def test_warp_camera_geometry(warp_env):
    from omnigibson.render_backends.warp_renderer import camera_geometry
    from omnigibson.utils.vision_utils import add_semantic_label

    sim = og.sim
    camera = sim.viewer_camera
    backend = sim.render_backend
    box = warp_env.scene.object_registry("name", "box")
    camera.remove_modality("rgb")
    for modality in ("depth", "depth_linear", "normal", "seg_semantic", "seg_instance", "seg_instance_id"):
        camera.add_modality(modality)

    with patch.object(camera_geometry, "capture_geometry", wraps=camera_geometry.capture_geometry) as capture:
        obs, info = camera.get_obs()
    assert capture.call_count == 1
    assert backend._denoiser is None
    center = (48, 64)
    assert obs["depth"].shape == obs["depth_linear"].shape == (96, 128)
    assert obs["depth_linear"][center].item() == pytest.approx(2.75, abs=1e-4)
    assert obs["depth"][center] > obs["depth_linear"][center]
    assert th.isinf(obs["depth"][0, 0])
    assert obs["normal"].shape == (96, 128, 4)
    np.testing.assert_allclose(obs["normal"][center].cpu().numpy(), [0, -1, 0, 1], atol=1e-5)
    np.testing.assert_array_equal(obs["normal"][0, 0].cpu().numpy(), [0, 0, 0, 1])
    assert info["seg_semantic"][obs["seg_semantic"][center].item()] == box.category
    assert info["seg_instance"][obs["seg_instance"][center].item()] == box.name
    assert info["seg_instance_id"][obs["seg_instance_id"][center].item()].startswith(box.prim_path + "/")
    assert info["seg_semantic"][obs["seg_semantic"][0, 0].item()] == "background"

    mesh_path = info["seg_instance_id"][obs["seg_instance_id"][center].item()]
    add_semantic_label(sim.stage.GetPrimAtPath(mesh_path), "agent")
    obs, info = camera.get_obs()
    assert info["seg_semantic"][obs["seg_semantic"][center].item()] == "agent"
    assert info["seg_instance"][obs["seg_instance"][center].item()] == box.name

    camera.clipping_range = (0.001, 2.0)
    clipped, _ = camera.get_obs()
    assert th.isinf(clipped["depth_linear"][center])
    assert obs["depth_linear"][center].item() == pytest.approx(2.75, abs=1e-4)

    camera.clipping_range = (0.001, 100.0)
    camera.image_width = 80
    box.set_position_orientation(position=th.tensor([2.0, 0.0, 1.0], device=warp_env.device))
    moved, _ = camera.get_obs()
    camera.image_width = 128
    assert moved["depth_linear"].shape == (96, 80)
    assert th.isinf(moved["depth_linear"][48, 40])


def test_warp_captures_and_clears_live_water(warp_env):
    sim = og.sim
    water = warp_env.scene.get_system("water")
    axis = th.arange(-3, 4, dtype=th.float32, device=warp_env.device) * 0.024
    particles = th.cartesian_prod(axis, axis, axis) + axis.new_tensor([0, 0, 0.6])
    water.generate_particles(positions=particles)
    camera = sim.viewer_camera
    sim.render_backend.focus_viewer_camera([0, 0, 0.6])
    for modality in ("seg_semantic", "seg_instance", "seg_instance_id"):
        camera.add_modality(modality)

    with sim.render_on_step(False):
        for _ in range(3):
            sim.step()
        obs, info = camera.get_obs()
        assert sim.render_backend._renderer.w_mesh is not None
        for modality in ("seg_semantic", "seg_instance"):
            water_id = next(key for key, label in info[modality].items() if label == "water")
            assert (obs[modality] == water_id).any()
        water_mesh_id = next(key for key, path in info["seg_instance_id"].items() if "waterInstancer" in path)
        assert (obs["seg_instance_id"] == water_mesh_id).any()

        water.remove_all_particles()
        sim.step()
        _, info = camera.get_obs()
        assert sim.render_backend._renderer.w_mesh is None
        assert "water" not in info["seg_semantic"].values()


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


def test_warp_batched_cameras_keep_scene_order():
    camera = {
        "sensor_type": "VisionSensor",
        "name": "top",
        "modalities": ["rgb", "depth_linear", "normal", "seg_instance"],
        "position": [0, 0, 3],
        "orientation": [0, 0, 0, 1],
        "sensor_kwargs": {"image_width": 96, "image_height": 72},
    }
    env = og.Environment(
        configs={
            "scene": {"type": "Scene"},
            "env": {
                "device": "cuda:0",
                "num_envs": 2,
                "physics_frequency": 120,
                "rendering_frequency": 60,
                "action_frequency": 60,
                "external_sensors": [camera],
                "flatten_obs_space": False,
            },
            "render": {"viewer_width": 128, "viewer_height": 96},
            "objects": [
                {
                    "type": "PrimitiveObject",
                    "name": "box",
                    "primitive_type": "Cube",
                    "position": [0, 0, 1],
                    "size": 0.5,
                    "fixed_base": True,
                }
            ],
        }
    )
    try:
        env.external_sensors[1]["top"].set_position_orientation(
            position=th.tensor([0.0, 0.0, 3.5], device=env.device), frame="scene"
        )
        # Start both captures with empty reflection history.
        for sensors in env.external_sensors:
            sensors["top"]._render_product.history = None
        obs, info = env.get_obs(th.tensor([1, 0]))
        assert og.sim.render_backend._batch_denoiser is not None
        for i, scene in enumerate([1, 0]):
            image = obs[i]["external"]["top"]
            assert image["depth_linear"][36, 48].item() == pytest.approx(1.75 + 0.5 * scene, abs=1e-4)
            labels = info[i]["external"]["top"]["seg_instance"]
            assert labels[image["seg_instance"][36, 48].item()] == "box"
            env.external_sensors[scene]["top"]._render_product.history = None
            single, _ = env.external_sensors[scene]["top"].get_obs()
            for modality in image:
                th.testing.assert_close(image[modality], single[modality])

        # Move scene 0's camera directly above scene 1's box. The box must remain invisible to it.
        camera = env.external_sensors[0]["top"]
        camera.set_position_orientation(*env.external_sensors[1]["top"].get_position_orientation())
        isolated, _ = camera.get_obs()
        assert isolated["depth_linear"][36, 48].item() > 2.5
    finally:
        og.clear()
