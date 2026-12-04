"""Capture a common USD scene and matching native-resolution sequences for Kit, OVRTX, and Warp."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import math
import random
import traceback
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
from scipy.spatial.transform import Rotation

from suite import cloth_geometry

MESH = "/World/RenderBenchmarkSurface"
KIT_BOUNCE_SETTINGS = ("/rtx/rtpt/maxBounces", "/rtx/rtpt/maxSpecularAndTransmissionBounces")
KIT_MAIN_BOUNCES = (3, 3)
KIT_OPTIMIZED_BOUNCES = (16, 12)


def camera_matrix(camera):
    position = np.array(camera["pos"])
    back = position - camera["look_at"]
    back /= np.linalg.norm(back)
    right = np.cross(camera.get("up", [0, 0, 1]), back)
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[:3, :3] = [right, np.cross(back, right), back]
    matrix[3, :3] = position
    return matrix


def rotation_matrix(linear):
    """Recover the rigid rotation from a row-vector USD transform."""
    u, _, vh = np.linalg.svd(linear)
    u[..., :, -1] *= np.where(np.linalg.det(u @ vh) < 0, -1, 1)[..., None]
    return u @ vh


def live_transform(link, authored):
    position, orientation = link.get_position_orientation()
    result = authored.copy()
    authored_rotation = rotation_matrix(authored[:3, :3])
    stretch = authored[:3, :3] @ authored_rotation.T
    result[:3, :3] = stretch @ Rotation.from_quat(orientation.cpu().numpy()).as_matrix().T
    result[3, :3] = position.cpu().numpy()
    return result


def focal_length(camera, aperture, width, height):
    return aperture * height / width / (2 * math.tan(math.radians(camera["fov"]) / 2))


def load_frame(folder, index, scene):
    if not scene["motion"]:
        return {}
    with np.load(folder / "motion" / f"{index:03d}.npz") as data:
        return dict(data)


def scene_config(scene):
    if scene["name"] == "two-mirrors":
        return dict(type="Scene", use_floor_plane=False, use_skybox=False), [], []
    if scene["scene"] and scene["name"] != "furnished-water":
        design = dict(type="InteractiveTraversableScene", scene_model=scene["scene"])
        if scene.get("rooms"):
            design["load_room_instances"] = scene["rooms"]
        return design, [], []
    glasses = [
        dict(
            type="DatasetObject",
            name="tumbler",
            category="water_glass",
            model="bbpraa",
            position=[-0.32, -0.30, 0.93],
            fixed_base=True,
        ),
        dict(
            type="DatasetObject",
            name="stemware",
            category="wineglass",
            model="aakcyj",
            position=[-0.05, -0.30, 0.95],
            fixed_base=True,
        ),
    ]
    robot = dict(model="fetch", obs_modalities=[], position=[-1.13, 0.66, 0], fixed_base=True)
    if scene["name"] == "furnished-water":
        for i, obj in enumerate(glasses):
            obj.update(position=[1.18 + 0.32 * i, 0.14, 1.3], scale=2.0, fixed_base=False)
        robot["position"] = [0, 0, 0]
        return dict(type="InteractiveTraversableScene", scene_model="Rs_int"), glasses, [robot]
    objects = [
        dict(
            type="PrimitiveObject",
            name="backdrop",
            primitive_type="Cube",
            scale=[12.0, 12.0, 0.05],
            position=[0, 0, -0.025],
            rgba=[0.13, 0.18, 0.23, 1],
            fixed_base=True,
        ),
        dict(
            type="DatasetObject",
            name="table",
            category="breakfast_table",
            model="rjgmmy",
            bounding_box=[1.36, 1.08, 0.84],
            position=[0, 0, 0.42],
            fixed_base=True,
        ),
    ]
    if scene["name"] == "tabletop-water":
        objects.extend(glasses)
    return dict(type="Scene", use_floor_plane=False, use_skybox=False), objects, [robot]


def author_surface(stage, motion):
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Define(stage, MESH)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.SetNormalsInterpolation("vertex")
    material = UsdShade.Material.Define(stage, "/World/RenderBenchmarkMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/RenderBenchmarkMaterial/Shader")
    if motion == "water":
        shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
        shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.333)
        shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.12)
        shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1))
        shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    else:
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.16, 0.29, 0.54))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.73)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    def apply(frame):
        indices = np.ascontiguousarray(frame["indices"], dtype=np.int32).ravel()
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(frame["points"]))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(indices) // 3, 3, np.int32)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(frame["normals"]))

    return apply


def cloth_updater(renderer, mesh_path, stage):
    """Refit the extracted benchmark cloth mesh from its replayed vertices."""
    import warp as wp
    from pxr import Usd, UsdGeom

    from omnigibson.render_backends.warp_renderer.usd_scene_extraction import _matrix, _triangulate

    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(mesh_path))
    corners, _ = _triangulate(mesh.GetFaceVertexCountsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())[corners]
    world = _matrix(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    if np.linalg.det(world[:3, :3]) < 0:
        faces = faces[:, ::-1]
    offset = 0
    for path, body, count in renderer.scene.mesh_paths:
        if mesh_path == path:
            if body >= 0 or count != len(faces):
                raise RuntimeError("Unexpected Warp benchmark cloth mesh layout.")
            break
        if body < 0:
            offset += count
    else:
        raise RuntimeError("Warp did not extract the benchmark cloth mesh.")
    span = slice(3 * offset, 3 * (offset + count))

    def update(points):
        triangles = points[faces]
        face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals = np.zeros_like(points)
        for k in range(3):
            np.add.at(normals, faces[:, k], face_normals)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        for target, values in ((renderer.geo.s_pts, triangles), (renderer.geo.s_nrm, normals[faces])):
            wp.copy(target[span], wp.array(values.reshape(-1, 3), dtype=wp.vec3, device=renderer.device))
        renderer.s_mesh.refit()

    return update


def record(folder, scene, name, prepare, render, updates=1, tail=0):
    cameras = scene["cameras"]
    width, height = scene["resolution"]
    frame_count = len(cameras)
    samples = []
    warm_start = perf_counter()
    first = load_frame(folder, 0, scene)
    prepare(cameras[0], first, 0)
    for _ in range(16):
        render(cameras[0])
    warm_seconds = perf_counter() - warm_start
    path = folder / f"{name}.mp4"
    with imageio.get_writer(
        path,
        fps=scene["fps"],
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-crf", "13", "-preset", "fast", "-movflags", "+faststart", "-threads", "3"],
    ) as writer:
        for i in range(frame_count + tail):
            j = min(i, frame_count - 1)
            camera = cameras[j]
            frame = load_frame(folder, j, scene)
            start = perf_counter()
            prepare(camera, frame, j)
            prepared = perf_counter()
            times = []
            for _ in range(updates):
                start_update = perf_counter()
                image = render(camera)
                times.append((perf_counter() - start_update) * 1000)
            assert image.shape == (height, width, 3) and image.dtype == np.uint8
            if i < frame_count:
                samples.append(
                    dict(
                        prepare_ms=(prepared - start) * 1000,
                        render_ms=times[-1],
                        total_ms=(perf_counter() - start) * 1000,
                    )
                )
            writer.append_data(np.ascontiguousarray(image))
            if i % 24 == 0:
                print(f"{scene['name']} {name} frame {i}/{frame_count}", flush=True)
    timings = {
        key: dict(
            mean_ms=float(np.mean(values)), median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95))
        )
        for key, values in ((key, [sample[key] for sample in samples]) for key in samples[0])
    }
    result = dict(
        native_resolution=scene["resolution"],
        frames=frame_count,
        updates=updates,
        warm_seconds=warm_seconds,
        samples=samples,
        timings=timings,
    )
    print(name, timings, flush=True)
    return result


def capture_kit(folder, scene, rtx_bounces=None, *, compare_version=None):
    if compare_version:
        try:
            isaac_version = version("isaacsim")
        except PackageNotFoundError:
            isaac_version = "missing"
        if isaac_version != compare_version:
            raise RuntimeError(f"The comparison requires Isaac Sim {compare_version}, found {isaac_version}.")

    import torch

    import omnigibson as og
    import omnigibson.lazy as lazy
    from omnigibson.macros import gm
    from omnigibson.object_states.toggle import ToggledOn

    gm.HEADLESS, gm.USE_GPU_DYNAMICS = True, False
    gm.PHYSICS_BACKEND, gm.RENDER_BACKEND = "physx", "kit"
    random.seed(20261123)
    np.random.seed(20261123)
    torch.manual_seed(20261123)
    design, objects, robots = scene_config(scene)
    width, height = scene["resolution"]
    env = og.Environment(
        configs=dict(
            scene=design,
            objects=objects,
            robots=robots,
            env=dict(device="cuda:0"),
            render=dict(viewer_width=width, viewer_height=height),
        )
    )
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

        env.reset()
        sim = og.sim
        sensor = sim.viewer_camera
        sim.pause()
        fixed_step = sim.current_time_step_index
        stage = sim.stage
        glasses = []
        marker_paths = [
            marker.prim_path for row in (ToggledOn.visual_markers or ()) for marker in row if marker is not None
        ]
        settings = lazy.carb.settings.get_settings()
        with sim.editing_usd():
            if compare_version != "6.2.0.0":
                for key, value in (
                    ("/rtx-transient/dlssg/enabled", False),
                    ("/rtx/dlss/frameGeneration", False),
                    ("/app/asyncRendering", False),
                    ("/app/asyncRenderingLowLatency", False),
                    ("/app/hydraEngine/waitIdle", True),
                ):
                    settings.set_bool(key, value)
                for key in ("/rtx/post/aa/op", "/rtx/post/dlss/execMode"):
                    settings.set_int(key, 4)
                if rtx_bounces is not None:
                    for key, limit in zip(KIT_BOUNCE_SETTINGS, rtx_bounces, strict=True):
                        settings.set_int(key, limit)
                product = stage.GetPrimAtPath(sensor.render_product.path)
                for key in ("aa:op", "dlss:execMode"):
                    product.CreateAttribute(f"omni:rtx:post:{key}", Sdf.ValueTypeNames.Token).Set("rtxaa")
                product.CreateAttribute("omni:rtx:dlss:frameGeneration", Sdf.ValueTypeNames.Bool).Set(False)
            viewport = lazy.omni.kit.viewport.utility.get_active_viewport()
            if viewport is not None:
                viewport.updates_enabled = False
            if scene["name"] == "two-mirrors":
                from reflection_fixture import author_fixture

                author_fixture(stage)
            if scene["name"] in ("tabletop-water", "deforming-cloth"):
                UsdLux.DomeLight.Define(stage, "/World/MaterialsDemoFill").CreateIntensityAttr(450)
                lamp = UsdLux.RectLight.Define(stage, "/World/MaterialsDemoKey")
                lamp.AddTranslateOp().Set(Gf.Vec3d(0.5, -0.6, 2.8))
                lamp.CreateWidthAttr(1.0)
                lamp.CreateHeightAttr(0.7)
                lamp.CreateIntensityAttr(1200)
                table = env.scene.object_registry("name", "table")
                table_top = table.aabb[1][2].item()
                if scene["motion"] == "cloth":
                    (folder / "motion").mkdir(exist_ok=True)
                    for j in range(len(scene["cameras"])):
                        np.savez(folder / "motion" / f"{j:03d}.npz", **cloth_geometry(j, table_top))
            update_mesh = author_surface(stage, scene["motion"]) if scene["motion"] else None
        if scene["motion"] == "water" and scene["name"] != "restaurant-water":
            glasses = [env.scene.object_registry("name", name) for name in ("tumbler", "stemware")]
            if scene["name"] == "tabletop-water":
                for obj in glasses:
                    position, _ = obj.get_position_orientation()
                    position[2] += table_top - obj.aabb[0][2].item() + 0.002
                    obj.set_position_orientation(position=position)

        glass_paths = [obj.root_link.prim_path for obj in glasses]
        state = dict(
            glass_paths=glass_paths,
            marker_paths=marker_paths,
            physics_step=fixed_step,
            ambient_intensity=settings.get_as_float("/rtx/sceneDb/ambientLightIntensity"),
            kit_bounces=[settings.get_as_int(key) for key in KIT_BOUNCE_SETTINGS],
        )
        if compare_version and state["kit_bounces"] != list(KIT_MAIN_BOUNCES):
            raise RuntimeError(f"Expected stock {KIT_MAIN_BOUNCES} bounce limits, found {state['kit_bounces']}.")
        glass_world = {}
        glass_ops = []
        glass_authored = []
        active_fov = None
        if scene["name"] == "furnished-water":
            # Replay placements on the rendering stage while physics is paused.
            cache = UsdGeom.XformCache()
            glass_authored = [np.asarray(cache.GetLocalToWorldTransform(obj.root_link.prim)) for obj in glasses]
            with sim.editing_usd():
                for obj in glasses:
                    xf = UsdGeom.Xformable(obj.root_link.prim)
                    xf.ClearXformOpOrder()
                    xf.SetResetXformStack(True)
                    glass_ops.append(xf.AddTransformOp(opSuffix="benchmarkReplay"))

        def prepare(camera, frame, index):
            nonlocal active_fov

            matrix = camera_matrix(camera)
            sensor.set_position_orientation(
                position=torch.tensor(camera["pos"], dtype=torch.float32),
                orientation=torch.tensor(Rotation.from_matrix(matrix[:3, :3].T).as_quat(), dtype=torch.float32),
            )
            if camera["fov"] != active_fov:
                sensor.focal_length = focal_length(camera, sensor.horizontal_aperture, width, height)
                active_fov = camera["fov"]
            if frame:
                if "glass_poses" in frame:
                    for obj, pose in zip(glasses, frame["glass_poses"], strict=True):
                        obj.set_position_orientation(position=pose[:3], orientation=pose[3:])
                    worlds = np.stack(
                        [
                            live_transform(obj.root_link, authored)
                            for obj, authored in zip(glasses, glass_authored, strict=True)
                        ]
                    )
                    np.testing.assert_allclose(worlds[:, 3, :3], frame["glass_poses"][:, :3], atol=1.0e-5)
                elif glass_paths:
                    cache = UsdGeom.XformCache()
                    worlds = np.stack(
                        [
                            live_transform(
                                obj.root_link, np.asarray(cache.GetLocalToWorldTransform(obj.root_link.prim))
                            )
                            for obj in glasses
                        ]
                    )
                with sim.editing_usd():
                    if glass_ops:
                        for op, world in zip(glass_ops, worlds, strict=True):
                            op.Set(Gf.Matrix4d(*world.ravel().tolist()))
                    update_mesh(frame)
                if glass_paths:
                    glass_world[index] = worlds

        def render(_camera):
            sim.render()
            image = sensor.get_obs()[0]["rgb"][..., :3].cpu().numpy().copy()
            assert sim.current_time_step_index == fixed_step
            return image

        prepare(scene["cameras"][0], load_frame(folder, 0, scene), 0)
        snapshot = Usd.Stage.Open(stage.Flatten())
        cache = UsdGeom.XformCache()
        moved_links = 0
        for obj in env.scene.objects:
            for link in obj.links.values():
                prim = snapshot.GetPrimAtPath(link.prim_path)
                if not prim or not prim.IsA(UsdGeom.Xformable):
                    continue
                authored = np.asarray(cache.GetLocalToWorldTransform(link.prim))
                world = live_transform(link, authored)
                if np.allclose(authored, world, atol=1.0e-5):
                    continue
                xf = UsdGeom.Xformable(prim)
                xf.ClearXformOpOrder()
                xf.SetResetXformStack(True)
                xf.AddTransformOp(opSuffix="renderBenchmark").Set(Gf.Matrix4d(*world.ravel().tolist()))
                moved_links += 1
        state["snapshot_corrected_links"] = moved_links
        assert snapshot.GetRootLayer().Export(str(folder / "scene.usdc"))
        alignment = (
            dict(scene, cameras=scene["cameras"][: scene["alignment_frames"]])
            if compare_version and ("alignment_frames" in scene)
            else scene
        )
        state["kit-continuous"] = record(folder, scene, "kit-continuous", prepare, render, tail=8)
        state["kit-settled"] = record(folder, alignment, "kit-settled", prepare, render, updates=12)
        if compare_version:
            for key, limit in zip(KIT_BOUNCE_SETTINGS, KIT_OPTIMIZED_BOUNCES, strict=True):
                settings.set_int(key, limit)
            state["kit_optimized_bounces"] = [settings.get_as_int(key) for key in KIT_BOUNCE_SETTINGS]
            state["isaac_sim"] = isaac_version
            state["kit-optimized"] = record(folder, scene, "kit-optimized", prepare, render, tail=8)
            state["kit-optimized-settled"] = record(
                folder, alignment, "kit-optimized-settled", prepare, render, updates=12
            )
        if glass_paths:
            np.save(folder / "glass_world.npy", np.stack([glass_world[j] for j in range(len(scene["cameras"]))]))
        (folder / "kit.json").write_text(json.dumps(state, indent=2) + "\n")
        return state
    except Exception:
        traceback.print_exc()
        raise
    finally:
        og.shutdown()


def capture_warp(folder, scene):
    import warp as wp
    from pxr import Usd

    from omnigibson.macros import gm
    from omnigibson.render_backends.warp_backend import WarpRenderBackend, m as warp_macros
    from omnigibson.render_backends.warp_renderer.usd_scene_extraction import extract_scene
    from omnigibson.render_backends.warp_renderer.oidn_denoising import Denoiser
    from omnigibson.render_backends.warp_renderer.ray_tracer import WarpRenderer

    gm.PHYSICS_BACKEND = "newton"
    stage = Usd.Stage.Open(str(folder / "scene.usdc"))
    info = json.loads((folder / "kit.json").read_text())
    glass_paths = info["glass_paths"]
    glass_world = np.load(folder / "glass_world.npy") if glass_paths else None
    if scene["motion"] == "water":
        stage.RemovePrim(MESH)
    extracted = extract_scene(stage, glass_paths, marker_paths=info["marker_paths"])
    renderer = WarpRenderer(
        extracted,
        device="cuda:0",
        ambient=warp_macros.AMBIENT_FALLBACK,
        water_roughness=warp_macros.WATER_ROUGHNESS,
        approximate_pane_shadows=warp_macros.APPROXIMATE_PANE_SHADOWS,
    )
    update_cloth = cloth_updater(renderer, MESH, stage) if scene["motion"] == "cloth" else None
    backend = WarpRenderBackend()
    backend._ensure_renderer = lambda: True
    backend._renderer = renderer
    backend._body_q = np.empty((0, 7), dtype=np.float32)
    resource = SimpleNamespace(history=None)
    width, height = scene["resolution"]

    def prepare(_camera, frame, index):
        if glass_paths:
            transforms = glass_world[index]
            rotation = Rotation.from_matrix(rotation_matrix(transforms[:, :3, :3]).transpose(0, 2, 1)).as_quat()
            backend._body_q = np.column_stack((transforms[:, 3, :3], rotation)).astype(np.float32)
            renderer.set_body_q(backend._body_q)
        if scene["motion"] == "water":
            renderer.set_water(frame["points"], frame["indices"], frame["normals"])
        elif update_cloth:
            update_cloth(frame["points"])
        wp.synchronize_device(renderer.device)

    def render(camera):
        return backend._render_pixels(camera, width, height, resource=resource).numpy()[0]

    try:
        backend._denoiser = Denoiser(device=renderer.device, quality=warp_macros.OIDN_QUALITY)
        result = record(folder, scene, "warp", prepare, render)
        return {"warp": result, "triangles": extracted.triangle_count}
    finally:
        backend.close()


def capture_ovrtx(folder, scene, rtx_bounces=None):
    from pxr import Gf, Sdf, Usd, UsdGeom

    import ovrtx
    from newton.viewer import ViewerRTX

    width, height = scene["resolution"]
    viewer = ViewerRTX(width=width, height=height, headless=True, environment="none", async_rendering=False)
    viewer.stage = Usd.Stage.Open(str(folder / "scene.usdc"))
    stage = viewer.stage
    stage.RemovePrim("/Render")
    stage.SetTimeCodesPerSecond(viewer.fps)
    stage.SetFramesPerSecond(viewer.fps)
    material_dir = Path(__file__).resolve().parents[2] / "omnigibson/materials"
    for prim in stage.Traverse():
        module = prim.GetAttribute("info:mdl:sourceAsset")
        if module and (asset := module.Get()) and asset.path == "omnigibson_vray_mtl.mdl":
            module.Set(Sdf.AssetPath(str(material_dir / asset.path)))
    viewer._add_camera_lights_and_render_product()
    camera_path, product_path = viewer._camera_prim_path, viewer._render_product_path
    camera = UsdGeom.Camera.Get(stage, camera_path)
    matrix = Gf.Matrix4d(*camera_matrix(scene["cameras"][0]).ravel().tolist())
    camera.GetOrderedXformOps()[0].Set(matrix)
    aperture = camera.GetHorizontalApertureAttr().Get()
    camera.GetFocalLengthAttr().Set(focal_length(scene["cameras"][0], aperture, width, height))
    product = stage.GetPrimAtPath(product_path)
    product.GetAttribute("omni:rtx:dlss:frameGeneration").Set(False)
    for key in ("aa:op", "dlss:execMode"):
        product.CreateAttribute(f"omni:rtx:post:{key}", Sdf.ValueTypeNames.Token).Set("rtxaa")
    if rtx_bounces is not None:
        for key, limit in zip(("maxBounces", "extraSpecularAndTransmissiveBounces"), rtx_bounces, strict=True):
            product.CreateAttribute(f"omni:rtx:rtpt:{key}", Sdf.ValueTypeNames.UInt).Set(limit)
    info = json.loads((folder / "kit.json").read_text())
    # Match the ambient fill OmniGibson enables in its Kit render configuration.
    ambient_intensity = info.get("ambient_intensity", 1.0)
    product.CreateAttribute("omni:rtx:rt:ambientLight:intensity", Sdf.ValueTypeNames.Float).Set(ambient_intensity)
    glass_paths = info["glass_paths"]
    glass_local = None
    if glass_paths and scene["name"] == "furnished-water":
        glass_world = np.load(folder / "glass_world.npy")
        cache = UsdGeom.XformCache()
        parents = []
        for path in glass_paths:
            prim = stage.GetPrimAtPath(path)
            world = (
                np.eye(4)
                if UsdGeom.Xformable(prim).GetResetXformStack()
                else np.asarray(cache.GetLocalToWorldTransform(prim.GetParent()))
            )
            parents.append(np.linalg.inv(world))
        glass_local = glass_world @ np.stack(parents)
    assert stage.GetRootLayer().Export(str(folder / "ovrtx.usdc"))
    config = ovrtx.RendererConfig()
    config.log_level = "error"
    renderer = ovrtx.Renderer(config=config)
    renderer.open_usd(str(folder / "ovrtx.usdc"))

    def prepare(camera, frame, index):
        renderer.write_attribute(
            prim_paths=[camera_path],
            attribute_name="omni:xform",
            tensor=camera_matrix(camera)[None],
            semantic=ovrtx.Semantic.XFORM_MAT4x4,
        )
        if glass_local is not None:
            renderer.write_attribute(
                prim_paths=glass_paths,
                attribute_name="omni:xform",
                tensor=glass_local[index],
                semantic=ovrtx.Semantic.XFORM_MAT4x4,
            )
        if frame:
            indices = np.ascontiguousarray(frame["indices"], dtype=np.int32).ravel()
            array_updates = {
                "points": frame["points"].astype(np.float32, copy=False),
                "normals": frame["normals"].astype(np.float32, copy=False),
                "faceVertexIndices": indices,
                "faceVertexCounts": np.full(len(indices) // 3, 3, np.int32),
            }
            for key, value in array_updates.items():
                renderer.write_array_attribute([MESH], key, [np.ascontiguousarray(value)])

    def render(_camera):
        products = renderer.step({product_path}, 1 / viewer.fps)
        for product_output in products.values():
            for frame in product_output.frames:
                if "LdrColor" in frame.render_vars:
                    with frame.render_vars["LdrColor"].map(device=ovrtx.Device.CPU) as mapping:
                        return np.array(np.from_dlpack(mapping)[..., :3], copy=True)
        raise RuntimeError("OVRTX did not return an LdrColor image.")

    try:
        return {
            "ovrtx": record(folder, scene, "ovrtx", prepare, render),
            "version": ovrtx.__version__,
            "rtx_bounces": rtx_bounces,
            "ambient_intensity": ambient_intensity,
        }
    finally:
        renderer.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("renderer", choices=("kit", "ovrtx", "warp"))
    parser.add_argument(
        "--rtx-bounces",
        type=int,
        nargs=2,
        metavar=("TOTAL", "SPECULAR_TRANSMISSION"),
        help="Override RTX path limits. OVRTX treats the second value as an extra bounce budget.",
    )
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--compare-kit-main",
        dest="compare_version",
        action="store_const",
        const="6.2.0.0",
        help="Capture stock Isaac Sim 6.2 Kit plus continuous Kit with 16/12 bounces.",
    )
    comparison.add_argument(
        "--compare-kit-local",
        dest="compare_version",
        action="store_const",
        const="6.0.1.0",
        help="Capture both Kit bounce presets on local Isaac Sim 6.0.1 with RTXAA.",
    )
    args = parser.parse_args()
    folder = args.folder.resolve()
    scene = json.loads((folder / "scenario.json").read_text())
    width, height = scene["resolution"]
    assert (width, height) == (1920, 1080)
    implementation = {"kit": capture_kit, "ovrtx": capture_ovrtx, "warp": capture_warp}
    if args.compare_version:
        if args.renderer != "kit" or args.rtx_bounces is not None:
            parser.error("Comparison options require the Kit renderer with no bounce override.")
        result = capture_kit(folder, scene, compare_version=args.compare_version)
    elif args.rtx_bounces is not None:
        if args.renderer == "warp" or min(args.rtx_bounces) < 1:
            parser.error("Supply positive RTX bounce limits for Kit or OVRTX.")
        result = implementation[args.renderer](folder, scene, rtx_bounces=args.rtx_bounces)
    else:
        result = implementation[args.renderer](folder, scene)
    (folder / f"{args.renderer}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
