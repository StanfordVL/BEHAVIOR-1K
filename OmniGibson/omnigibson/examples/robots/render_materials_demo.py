"""Record a matched 1080p Newton scene with Fetch, drinking glasses, and water or cloth."""

import argparse
import json
import math
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch as th

import omnigibson as og
from omnigibson.macros import gm
from omnigibson.utils.constants import PrimType

WIDTH, HEIGHT = 1920, 1080
CAMERA = dict(pos=[1.8, -2.1, 1.95], look_at=[0.0, 0.0, 0.91], fov=40)


def _measure_capture(name, capture, output_dir, camera):
    for _ in range(20):
        capture()
    times = []
    for _ in range(60):
        start = time.perf_counter()
        frame = capture()
        times.append((time.perf_counter() - start) * 1000)
    if frame.shape != (HEIGHT, WIDTH, 3):
        raise RuntimeError(f"{name} returned unexpected image shape: {frame.shape}")
    result = dict(
        resolution=[WIDTH, HEIGHT],
        camera=camera,
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        mean_ms=float(np.mean(times)),
        frames=len(times),
    )
    imageio.imwrite(output_dir / f"{name}.png", frame)
    (output_dir / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(name, result, flush=True)


def _measure_water(captures, output_dir, camera, frames, next_frame):
    """Time completed frames after stepping or reading replay data."""
    samples = {name: [] for name in captures}
    warmup = 5
    for i in range(warmup + frames):
        meshes = next_frame(i)
        step_index = og.sim.current_time_step_index
        for name, capture in captures.items():
            render_start = time.perf_counter()
            frame = capture(meshes)
            th.cuda.synchronize()
            render_ms = (time.perf_counter() - render_start) * 1000
            if og.sim.current_time_step_index != step_index:
                raise RuntimeError(f"Physics advanced during {name} capture.")
            if frame.shape != (HEIGHT, WIDTH, 3):
                raise RuntimeError(f"{name} returned unexpected image shape: {frame.shape}")
            if i >= warmup:
                samples[name].append(render_ms)
            if i in (warmup, warmup + frames - 1):
                imageio.imwrite(output_dir / f"{name}-wet-{i - warmup:03d}.png", frame)

    for name, timings in samples.items():
        result = dict(
            resolution=[WIDTH, HEIGHT],
            camera=camera,
            frames=frames,
            median_render_readback_ms=float(np.median(timings)),
            p95_render_readback_ms=float(np.percentile(timings, 95)),
        )
        (output_dir / f"{name}-wet.json").write_text(json.dumps(result, indent=2))
        print(name, result, flush=True)


def _benchmark_isaac(camera, output_dir, water=None, frames=60, water_replay=None, glasses=()):
    import importlib.metadata

    import omnigibson.lazy as lazy
    from omnigibson.render_backends.warp_renderer.renderer import look_at_rotation
    from omnigibson.utils.transform_utils import mat2quat

    version = importlib.metadata.version("isaacsim")
    if not version.startswith("6.0."):
        raise RuntimeError(f"Benchmark requires Isaac Sim 6.0.x; found {version}.")
    sensor = og.sim.viewer_camera
    matrix = look_at_rotation(camera["pos"], camera["look_at"])
    sensor.set_position_orientation(
        position=th.tensor(camera["pos"], dtype=th.float32),
        orientation=mat2quat(th.tensor(matrix, dtype=th.float32)),
    )
    sensor.focal_length = sensor.horizontal_aperture * HEIGHT / WIDTH / (2 * math.tan(math.radians(camera["fov"] / 2)))
    settings = lazy.carb.settings.get_settings()
    settings.set_bool("/rtx/dlss/frameGeneration", False)
    settings.set_bool("/app/asyncRendering", False)
    settings.set_bool("/app/asyncRenderingLowLatency", False)
    settings.set_bool("/app/hydraEngine/waitIdle", True)
    # Read the Replicator render product only, not Kit's separate desktop viewport.
    viewport = lazy.omni.kit.viewport.utility.get_active_viewport()
    if viewport is not None:
        with og.sim.editing_usd():
            viewport.updates_enabled = False

    def capture():
        og.sim.render()
        return sensor.get_obs()[0]["rgb"][..., :3].cpu().numpy().copy()

    if water_replay is not None:
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

        with og.sim.editing_usd():
            mesh = UsdGeom.Mesh.Define(og.sim.stage, "/World/BenchmarkWater")
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.SetNormalsInterpolation("vertex")
            material = UsdShade.Material.Define(og.sim.stage, "/World/BenchmarkWaterMaterial")
            shader = UsdShade.Shader.Define(og.sim.stage, material.GetPath().AppendChild("Shader"))
            shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
            shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
            shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.333)
            shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0))
            material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        og.sim.pause()

        def next_frame(i):
            with np.load(water_replay / f"{i:03d}.npz") as data:
                for glass, pose in zip(glasses, data["glass_poses"]):
                    glass.set_position_orientation(position=pose[:3], orientation=pose[3:])
                return data["points"], data["indices"], data["normals"]

        def capture_replay(data):
            points, indices, normals = data
            indices = np.ascontiguousarray(indices.reshape(-1), dtype=np.int32)
            with og.sim.editing_usd():
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
                mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))
                mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(indices) // 3, 3, dtype=np.int32)))
                mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
            return capture()

        _measure_water({f"isaac-{version}-replay": capture_replay}, output_dir, camera, frames, next_frame)
        return

    if water is not None:
        from pxr import UsdGeom

        # Check the particle system's render-only Isosurface child.
        def surface_points():
            mesh = UsdGeom.Mesh.Get(og.sim.stage, f"{water.system_prim_path}/Isosurface")
            points = mesh.GetPointsAttr().Get() if mesh else None
            return np.array(points) if points is not None else np.empty((0, 3))

        # The first particle instancer needs a few full Kit updates to publish a surface.
        # These startup frames are not part of the sample.
        for _ in range(3):
            og.sim.step()
        before = surface_points()
        with og.sim.render_on_step(False):
            og.sim.step()
            th.cuda.synchronize()
        after_step = surface_points()
        capture()
        after_render = surface_points()
        print(
            "Kit water surface:",
            dict(
                vertices=len(after_render),
                updated_in_step=not np.array_equal(before, after_step),
                updated_in_render=not np.array_equal(after_step, after_render),
            ),
            flush=True,
        )
        if not len(after_render):
            raise RuntimeError("Could not verify a native Kit water isosurface in USD; wet timing was not collected.")

        def step_water(_):
            og.sim.step()
            th.cuda.synchronize()

        with og.sim.render_on_step(False):
            _measure_water({f"isaac-{version}": lambda _: capture()}, output_dir, camera, frames, step_water)
        return

    og.sim.pause()
    step = og.sim.current_time_step_index
    _measure_capture(f"isaac-{version}", capture, output_dir, camera)
    if og.sim.current_time_step_index != step:
        raise RuntimeError("Physics advanced during the Isaac Sim render benchmark.")


def _cloth_updater(renderer, mesh_path, stage):
    """Refit the demo's static towel mesh from the current cloth vertices."""
    import warp as wp
    from pxr import Usd, UsdGeom

    from omnigibson.render_backends.warp_renderer.extract import _matrix, _triangulate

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
                raise RuntimeError("Unexpected Warp towel mesh layout.")
            break
        if body < 0:
            offset += count
    else:
        raise RuntimeError("Warp did not extract the towel mesh.")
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


def main(case, renderer, output_dir, frames, benchmark=False, fill_glasses=False, wet=False, water_replay=None):
    from omnigibson.render_backends.warp_backend import WarpRenderBackend
    from omnigibson.utils.newton_viewer_recording import build_viewer, capture_frame, log_fluid_surfaces

    gm.PHYSICS_BACKEND = "physx" if renderer == "isaac" else "newton"
    # Keep the same Newton model (including RTX visual shapes) for both captures.
    gm.RENDER_BACKEND = "kit" if renderer == "isaac" else "none"
    gm.HEADLESS = True
    gm.USE_GPU_DYNAMICS = renderer == "isaac" and wet and water_replay is None
    gm.ENABLE_HQ_RENDERING = gm.USE_GPU_DYNAMICS
    if gm.USE_GPU_DYNAMICS:
        gm.USE_NUMPY_CONTROLLER_BACKEND = False  # GPU PhysX needs device-resident targets.
    th.manual_seed(0)
    combined = case == "combined"
    has_water = wet or (not benchmark and (combined or case == "water"))
    camera = dict(pos=[0.15, -2.24, 1.76], look_at=[1.17, 0.34, 0.91], fov=40) if combined else CAMERA
    objects = [
        dict(
            type="PrimitiveObject",
            name="backdrop",
            primitive_type="Cube",
            scale=[12.0, 12.0, 0.05],
            position=[0, 0, -0.025],
            rgba=[0.13, 0.18, 0.23, 1.0],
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
    if combined:
        objects = objects[2:]  # Use the existing Rs_int dining table and room lighting.
        for i, obj in enumerate(objects):
            obj["position"] = [1.18 + 0.32 * i, 0.14, 1.3]
            obj["scale"] = 2.0
            obj["fixed_base"] = False  # Apply the tabletop pose to a live body in both solvers.
    if case == "cloth":
        objects.append(
            dict(
                type="DatasetObject",
                name="towel",
                category="dishtowel",
                model="dtfspn",
                prim_type=PrimType.CLOTH,
                abilities={"cloth": {}},
                position=[0.58, -0.12, 1.18],
            )
        )

    renderers = ("warp", "rtx") if renderer == "both" else (renderer,)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with ExitStack() as stack:
            env = og.Environment(
                configs=dict(
                    scene=(
                        dict(type="InteractiveTraversableScene", scene_model="Rs_int")
                        if combined
                        else dict(type="Scene", use_floor_plane=False)
                    ),
                    env=dict(device="cuda:0", **({"rendering_frequency": 60, "action_frequency": 60} if wet else {})),
                    render=dict(viewer_width=WIDTH, viewer_height=HEIGHT),
                    robots=[
                        dict(
                            model="fetch",
                            obs_modalities=[],
                            position=[0, 0, 0] if combined else [-1.13, 0.66, 0.0],
                            fixed_base=True,
                        )
                    ],
                    objects=objects,
                )
            )
            env.reset()
            if not combined:
                from pxr import Gf, UsdLux

                with og.sim.editing_usd():
                    dome = UsdLux.DomeLight.Define(og.sim.stage, "/World/MaterialsDemoFill")
                    dome.CreateIntensityAttr(450.0)
                    light = UsdLux.RectLight.Define(og.sim.stage, "/World/MaterialsDemoKey")
                    light.AddTranslateOp().Set(Gf.Vec3d(0.5, -0.6, 2.8))
                    light.CreateWidthAttr(1.0)
                    light.CreateHeightAttr(0.7)
                    light.CreateIntensityAttr(1200.0)
            physics = og.sim.physics_backend
            action = th.zeros(env.scene.robots[0].action_dim, device=env.device)
            table = env.scene.object_registry("name", "breakfast_table_skczfi_0" if combined else "table")
            table_top = table.aabb[1][2].item()
            glasses = []
            for name in ("tumbler", "stemware"):
                glass = env.scene.object_registry("name", name)
                position, _ = glass.get_position_orientation()
                position[2] += table_top - glass.aabb[0][2].item() + 0.002
                glass.set_position_orientation(position=position)
                glasses.append(glass)
            if renderer == "isaac" and (not wet or water_replay is not None):
                _benchmark_isaac(camera, output_dir, frames=frames, water_replay=water_replay, glasses=glasses)
                return
            towel = None
            if has_water:
                water = env.scene.get_system("water")
                spacing = 2 * water.particle_radius
                axis = th.arange(9, dtype=th.float32, device=env.device) - 4
                positions = th.cartesian_prod(axis, axis, axis) * spacing
                positions += positions.new_tensor(
                    [1.64, 0.52, table_top + 0.25] if combined else [0.26, -0.12, table_top + 0.29]
                )
                if fill_glasses:
                    fills = []
                    for glass, (bottom, top, radius) in zip(glasses, [(0.18, 0.68, 0.33), (0.65, 0.84, 0.34)]):
                        lo, hi = glass.aabb
                        center = (lo + hi) / 2
                        size = hi - lo
                        xy = th.arange(-4, 5, dtype=positions.dtype, device=positions.device) * 0.02
                        xy = th.cartesian_prod(xy, xy)
                        xy = xy[th.linalg.vector_norm(xy, dim=1) < radius * size[:2].min()]
                        z = th.arange(lo[2] + bottom * size[2], lo[2] + top * size[2], 0.02, device=positions.device)
                        points = th.cat(
                            [(xy + center[:2]).repeat(len(z), 1), z.repeat_interleave(len(xy))[:, None]], dim=1
                        )
                        fills.append(points)
                    positions = th.cat([positions, *fills])
                water.generate_particles(positions=positions)
                if renderer == "isaac":
                    _benchmark_isaac(camera, output_dir, water=water, frames=frames)
                    return
                # Finalize the coupled rigid/fluid model before creating either renderer.
                with og.sim.render_on_step(False):
                    for _ in range(8):
                        og.sim.step()
                        if any(mesh is not None for mesh in physics.get_fluid_surface_meshes(system="water").values()):
                            break
                    else:
                        raise RuntimeError("Newton did not reconstruct the initial water surface.")
            elif case == "cloth":
                towel = env.scene.object_registry("name", "towel").root_link
                rest = physics._fallback_cloth_particle_positions(towel.prim_path)
                rest[:, 2] += table_top + 0.09 - rest[:, 2].min()
                x = rest[:, 0]
                u = (x - x.min()) / (x.max() - x.min()).clamp_min(1e-6)

            warp = WarpRenderBackend(og.sim) if "warp" in renderers else None
            update_cloth = None
            if warp is not None:
                stack.callback(warp.close)
                if towel is not None:
                    warp._ensure_renderer()
                    update_cloth = _cloth_updater(warp._renderer, towel.prim_path, og.sim.stage)
            viewer = None
            if "rtx" in renderers:
                viewer = build_viewer("rtx", physics._model, camera["pos"], camera["look_at"], WIDTH, HEIGHT)
                stack.callback(viewer.close)
                viewer.camera.fov = camera["fov"]
                viewer._async = False  # Read back the same simulation step as Warp.
                setup = viewer._add_camera_lights_and_render_product

                def setup_without_frame_generation():
                    setup()
                    product = viewer.stage.GetPrimAtPath(viewer._render_product_path)
                    product.GetAttribute("omni:rtx:dlss:frameGeneration").Set(False)

                viewer._add_camera_lights_and_render_product = setup_without_frame_generation
                # OVRTX 0.7 accepts (N, 3) NumPy arrays directly; older ViewerRTX
                # versions instead call the removed DLTensor.from_dlpack helper.
                from ovrtx._src.dlpack import DLTensor

                if not hasattr(DLTensor, "from_dlpack"):
                    viewer._make_point3f_dltensor = lambda points: np.ascontiguousarray(points, dtype=np.float32)
                viewer.show_triangles = case == "cloth"
                viewer.show_particles = False

            if wet:
                captures = {}
                if warp is not None:
                    warp._ensure_renderer()

                    def capture_warp(meshes):
                        return warp._capture(camera, WIDTH, HEIGHT, water_mesh=meshes["water"])

                    captures["warp"] = capture_warp
                if viewer is not None:

                    def capture_ovrtx(meshes):
                        viewer.begin_frame(og.sim.current_time)
                        viewer.log_state(physics._state_0)
                        log_fluid_surfaces(viewer, physics, meshes)
                        viewer.end_frame()
                        return capture_frame(viewer, "rtx")

                    captures["ovrtx"] = capture_ovrtx
                if water_replay is not None:
                    water_replay.mkdir(parents=True, exist_ok=True)

                def step_water(i):
                    og.sim.step()
                    # Like PhysX's particle post-solve processing, surface extraction is not timed.
                    meshes = physics.get_fluid_surface_meshes(system="water")
                    water_mesh = next((mesh for mesh in meshes.values() if mesh is not None), None)
                    if water_mesh is None:
                        raise RuntimeError(f"No Newton water surface at frame {i}.")
                    if water_replay is not None:
                        points, indices, normals = (array.numpy() for array in water_mesh)
                        glass_poses = np.array(
                            [th.cat(glass.get_position_orientation()).cpu().numpy() for glass in glasses]
                        )
                        np.savez(
                            water_replay / f"{i:03d}.npz",
                            points=points,
                            indices=indices,
                            normals=normals,
                            glass_poses=glass_poses,
                        )
                    th.cuda.synchronize()
                    return meshes

                with og.sim.render_on_step(False):
                    _measure_water(captures, output_dir, camera, frames, step_water)
                return

            if benchmark:
                if warp is not None:
                    _measure_capture("warp", lambda: warp._capture(camera, WIDTH, HEIGHT), output_dir, camera)
                if viewer is not None:

                    def capture_rtx():
                        viewer.begin_frame(0.0)
                        viewer.log_state(physics._state_0)
                        viewer.end_frame()
                        return capture_frame(viewer, "rtx")

                    _measure_capture("ovrtx", capture_rtx, output_dir, camera)
                return

            writers = {
                name: stack.enter_context(
                    imageio.get_writer(output_dir / f"{case}_{name}.mp4", fps=30, macro_block_size=1)
                )
                for name in renderers
            }
            saw_water = False
            for i in range(frames):
                if towel is not None:
                    # Drive identical vertices in both viewers. The current coupled
                    # cloth solver is unstable with this asset near the table.
                    points = rest.clone()
                    points[:, 2] += 0.065 * u * th.sin(7.0 * u - 0.18 * i)
                    towel.set_particle_positions(points)
                elif i:
                    env.step(action)
                if warp is not None:
                    if update_cloth is not None:
                        update_cloth(towel.compute_particle_positions().cpu().numpy())
                    writers["warp"].append_data(warp._capture(camera, WIDTH, HEIGHT))
                    if has_water and warp._renderer.w_mesh is not None:
                        saw_water = True
                if viewer is not None:
                    viewer.begin_frame(i / 30)
                    viewer.log_state(physics._state_0)
                    if has_water:
                        log_fluid_surfaces(viewer, physics)
                    viewer.end_frame()
                    writers["rtx"].append_data(capture_frame(viewer, "rtx"))
            if has_water and warp is not None and not saw_water:
                raise RuntimeError("Newton did not reconstruct a water surface in any captured frame.")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        og.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("glass", "water", "cloth", "combined"), default="combined")
    parser.add_argument("--renderer", choices=("warp", "rtx", "both", "isaac"), default="both")
    parser.add_argument("--benchmark", action="store_true", help="Time the frozen 1080p Rs_int scene without water.")
    parser.add_argument("--wet", action="store_true", help="Profile an animated water scene instead of the dry scene.")
    parser.add_argument("--water-replay", type=Path, help="Export Newton water frames, or replay them in Isaac Sim.")
    parser.add_argument("--fill-glasses", action="store_true", help="Experimentally seed water inside both glasses.")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/render-materials"))
    parser.add_argument("--frames", type=int, default=90)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if (args.benchmark and args.case != "combined") or (args.renderer == "isaac" and not args.benchmark):
        parser.error("Render benchmarking requires --case combined; --renderer isaac requires --benchmark.")
    if args.wet and not args.benchmark:
        parser.error("--wet requires --benchmark.")
    if args.water_replay is not None and not args.wet:
        parser.error("--water-replay requires --wet.")
    if args.fill_glasses and (args.case != "combined" or (args.benchmark and not args.wet)):
        parser.error("--fill-glasses requires a combined video recording or wet benchmark.")
    main(
        args.case,
        args.renderer,
        args.output_dir,
        args.frames,
        args.benchmark,
        args.fill_glasses,
        args.wet,
        args.water_replay,
    )
