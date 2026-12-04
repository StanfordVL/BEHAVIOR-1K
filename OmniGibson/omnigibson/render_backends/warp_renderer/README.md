# Experimental Warp render backend

Select physics and rendering independently before the simulator is created:

```bash
conda activate newton
OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=warp \
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 taskset -c 0-7 \
python -m omnigibson.examples.objects.visualize_object
```

These environment variables supply global defaults; explicit assignments to `gm.PHYSICS_BACKEND`
or `gm.RENDER_BACKEND` in an example still take precedence. Without overrides, defaults remain
PhysX + Kit. `OMNIGIBSON_DEVICE=cuda:0` optionally selects GPU physics for environments that do
not specify a device themselves; some examples still assume CPU tensors. Warp rendering uses CUDA
even with CPU physics. `OMNIGIBSON_HEADLESS=1` disables the window, not RGB camera capture.

Warp RGB sensors and the standalone viewer use reflected geometry guides and frame history by
default. History is tracked per camera and stabilizes lighting on stationary opaque surfaces.
Surfaces on moving rigid bodies are rejected. Water reuses a short history where reprojected surface
depth and normals agree. Set `OMNIGIBSON_WARP_REFLECTION_HISTORY=0` to disable history.

Set `OMNIGIBSON_WARP_SETTLED_ACCUMULATION=1` to average independent samples from successive RGB captures
when the camera and rigid-body poses are identical. The average resets on a camera, resolution, body pose,
or tracked material change. Active water meshes use the regular camera path. This option can be used with
or without reflection history.

Warp approximates Kit's sharp multi-reflections on layered materials by default. Warp uses dome-tinted ambient light beyond two sharp opaque reflections when
the second reflector has a broad coat. Uncoated mirrors retain the path to the lit receiver.
The option also attenuates lighting after a mirror ray reflects off glass, with weaker attenuation
at grazing angles. Transmission through glass and reflections from fluid meshes retain their usual
paths. Set `OMNIGIBSON_WARP_KIT_REFLECTION_BUDGET=0` to disable this independent option.

The standard one-sample RGB camera path averages two focused direct-light estimates at
camera-visible textured glossy surfaces. With spatial
light proposals, each estimate considers several positions before tracing its shadow ray. This can
reduce flicker and recover gloss texture on floors at native resolution. With reflection history
enabled, the camera also restores gloss-map detail that agrees with the denoised lighting.
Set `OMNIGIBSON_WARP_GLOSSY_DIRECT_RESAMPLING=0` to disable the extra glossy samples.

The robot-control example also retains its convenience option:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 taskset -c 0-7 \
python -m omnigibson.examples.robots.robot_control_example --quickstart --renderer warp
```

The global viewer appears as ordinary `env.step()`, `og.sim.step()`, or `og.sim.render()` calls
tick the renderer. Existing `og.sim.viewer_camera.set_position_orientation()` calls still work.
Left-drag orbits, right-drag looks around, middle-drag pans, and scrolling dollies. Resize the
window or double-click its title bar to maximize; the image scales without changing the camera's
render resolution. The robot-control example renders at 1920 x 1080, initially focuses on the robot,
and opens a window sized to fit the desktop. The navigation camera uses a 60-degree vertical FOV;
robot camera intrinsics are unchanged. Mouse drag sensitivity scales with the displayed image size.
The sidebar shows only viewer FPS and the active Newton model's world, body, shape, and joint counts.
The example's `rtx` and `gl` options use the same fixed starting camera position aimed at the robot,
1920 x 1080 resolution, and 60-degree vertical FOV. The robot is not relocated for viewing.
Escape / closing the window exits the process. No camera WASD bindings are added.
Robot keyboard control still needs an example's controller; choosing a renderer does not create one.

Area lights respect the authored USD diffuse and specular scales. Specular scaling also applies to light
sources seen in reflections.

## Requirements and limits

- The existing Newton-compatible environment, a CUDA GPU, `pyglet`, `OpenEXR`, and CUDA-enabled
  Open Image Denoise 2.5.1. Extract its official Linux archive under `$CONDA_PREFIX/opt`, or set
  `OIDN_LIBRARY` to `libOpenImageDenoise.so.2`. No Kit application or RT cores are needed.
- The camera backend uses one sample per pixel, up to three opaque bounces and eight total bounces,
  fast OIDN, a fixed seed during motion, ambient 160, and exposure 0.0007717915155850135.
  It samples the third opaque bounce less often and keeps more of those paths through clear or polished surfaces.
  Deterministic diffuse texture detail is separated before denoising and restored before temporal accumulation.
  Glass and water
  interactions count only toward the total limit. Camera renders with a water mesh allow up to 16 total bounces
  and track the first clear surface over time. Authored glass frosting can blend with a roughness texture to
  vary the microfacet roughness across the glass.
  For nested, watertight dielectric meshes, path tracing tracks up to four media per ray and determines
  the starting medium for each camera. Open surfaces and reconstructed
  fluid surfaces use their individual interfaces.
  Thin-walled glass transmits through a sheet, with roughness spreading the transmitted rays. Glass can use a
  separate authored reflection color or texture. An authored transmission color texture filters both the rays
  seen through the glass and the direct light transmitted by a pane.
  The camera backend matches the dataset's ClearWater
  color and roughness. At grazing angles, it uses the geometric normal if a rough reflection or
  refraction would land in the wrong hemisphere. The first camera-visible water interface evaluates
  both branches with their Fresnel weights. For rays transmitted through water,
  OIDN uses the color and normal of the first opaque surface reached by the ray.
- Lights are sampled, not all evaluated: 4 power-weighted picks at the first diffuse/glossy vertex and
  1 at later bounces (`light_samples`, `light_samples_bounce`; 0 = every light). Shadow rays use
  any-hit queries on an opaque/transmissive grouped BVH. The camera backend approximates shadow
  transmission through thin panes with opposing planar faces using their Fresnel transmission.
  It traces refracted light paths through other glass surfaces and water. The render kernel is capped at 80 registers
  (otherwise it takes all 255 and runs at ~16% occupancy) and built with `fast_math`. On an RTX 5090
  at 1080p, Rs_int renders in ~25 ms (was 129 ms), with SSIM against a 1024-spp reference within
  0.002 of evaluating every light; the full robot_control_example loop (physics + render) runs at
  ~22 fps, on par with `--renderer ovrtx` (~21 fps). Two samples per pixel (`spp=2`, ~46 ms) is higher
  quality than the old default.
- Currently supports Newton rigid geometry and RGB cameras (opaque RGBA observations). Other
  sensor modalities raise `NotImplementedError`; tiled rendering is not supported.
- Geometry is re-extracted when the physics model changes, including object additions/removals.
  Mesh normals are rebuilt from geometry with a 30-degree crease threshold and planar-facet separation,
  avoiding triangulation shading bands without category-specific overrides. Authored normal discontinuities
  are preserved, and UV seams alone do not split smooth shading.
  Registered toggle markers follow their owning body and read their display color on every capture.
  Camera-visible markers with a fallback material preserve sharp reflections from visible area lights
  through tone mapping, outside denoising and frame history.
  Water uses Newton's reconstructed surface and is updated on the first capture after particles or
  colliders move. Captures of the same state share the surface and its BVH. Other particle systems
  and live cloth are not supported in the regular backend.
- Examples that directly call Kit UI/input APIs, use Kit's camera-controller helpers, or request
  unsupported modalities need adaptation. This backend does not emulate the full Isaac Sim UI.

The simulator uses shared render-backend hooks for camera navigation and cleanup. Newton ticks
the selected renderer and consults `requires_physics_visual_shapes` to avoid building duplicate
visual meshes for renderers that extract directly from USD.

## Glass, water, and cloth comparison

With the `newton` environment active:

```bash
python -m omnigibson.examples.robots.render_materials_demo --case combined --renderer both
```

The default combined case uses the furnished `Rs_int` living room, with Fetch next to an existing
dining table holding two drinking glasses and a simulated water spill. It records separate 1080p Warp
and standalone OVRTX clips under `/tmp/render-materials` from the same camera and simulation steps.
Use `--case glass`, `--case water`, or `--case cloth` for the isolated studio takes.

The standalone cloth take uses scripted deformation; it is not included in the combined case.
The regular Warp backend reconstructs live water, and the demo supplies the scripted cloth mesh
explicitly. In benchmark mode the demo reconstructs the water before the capture timer starts.

Use Isaac Sim 6.0.x (Kit RTX) as the visual reference for the dry, frozen-scene
comparison. Run these separately on the same GPU with the `newton` environment:

```bash
python -m omnigibson.examples.robots.render_materials_demo --benchmark --renderer both
python -m omnigibson.examples.robots.render_materials_demo --benchmark --renderer isaac
```

Each renderer saves a PNG and timing JSON. Timings exclude startup, warm-up, and
physics steps and include RGB readback to CPU at 1920×1080 output. Warp and OVRTX
share a Newton scene. Isaac Sim loads the same authored scene and camera separately
with PhysX paused for capture. Internal rendering and material settings are not
necessarily identical across the three pipelines.

For a matched moving water comparison, export the Newton surfaces and replay them in Kit:

```bash
python -m omnigibson.examples.robots.render_materials_demo --benchmark --wet --fill-glasses --frames 20 --renderer both --water-replay /tmp/render-materials/water
python -m omnigibson.examples.robots.render_materials_demo --benchmark --wet --frames 20 --renderer isaac --water-replay /tmp/render-materials/water
```

All three use the same water geometry. Kit uses a water-IOR material instead of running
its own fluid solver. The timer includes updating geometry, drawing, and RGB readback.
Physics, surface extraction, and reading replay files happen outside the timer.

Warp's path tracer estimates light transmitted by the water mesh from refracted paths
that hit a light. Direct lighting uses a straight shadow ray for the remaining paths.
For camera pixels that first hit water, Warp limits unusually bright emitter hits
after an opaque bounce and refraction before denoising.

## Smoke test

From `OmniGibson/`, with the `newton` environment active:

```bash
OMNIGIBSON_HEADLESS=1 OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=warp \
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 taskset -c 0-7 \
pytest -q tests/test_warp_backend.py
```
