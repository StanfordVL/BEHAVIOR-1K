# Warp renderer

Warp renders OmniGibson RGB cameras with Newton physics on a CUDA GPU. It runs without Kit or RT cores and supports rigid objects, glass, and moving water.

## Run it

Use the `newton` environment with CUDA-enabled Open Image Denoise (OIDN) 2.5.1 and OpenEXR. Install the OIDN Linux archive under `$CONDA_PREFIX/opt`, or set `OIDN_LIBRARY` to the full path to `libOpenImageDenoise.so.2`. The desktop viewer also needs Pyglet.

```bash
conda activate newton
export OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=warp
python -m omnigibson.examples.objects.visualize_object
```

In the viewer, left-drag to orbit, right-drag to look around, middle-drag to pan, and scroll to zoom. Resizing the window scales the display and keeps the camera resolution. Set `OMNIGIBSON_HEADLESS=1` to capture camera images without opening a window.

Warp uses one sample per pixel for RGB and combines denoising with information from recent frames. The defaults for lighting, water, and sampling are grouped in [warp_backend.py](../warp_backend.py).

Vision sensors can request `rgb`, `depth`, `depth_linear`, `normal`, `seg_semantic`, `seg_instance`, and `seg_instance_id`. Depth is in meters. `depth` measures distance from the camera, and `depth_linear` measures distance along its forward axis. Pixels with no hit have infinite depth and the background label. Normals use world coordinates. The geometry maps use the first surface hit at each pixel center, including glass and reconstructed water. Tiled cameras and live cloth are outside the current scope.

Warp automatically batches camera observations in `env.step()` and `env.get_obs()`. You can use different resolutions or request a subset of environments. Each camera keeps its own reflection history. Calling `sensor.get_obs()` directly still captures one camera.

In vector environments, cameras under a scene see only that scene and shared stage geometry. This applies to reflections, shadows, depth, normals and segmentation too. The viewer and cameras outside the scenes see the full stage.

Each scene uses up to 64 area lights. Lights in that scene take priority over shared stage lights. The dome light is shared. The viewer uses the first 64 area lights on the stage.

For opaque rigid objects in vector environments, Warp can share a ray search tree across copies of the same mesh. Each copy keeps its own pose and material. Scenes with glass, water or separate static geometry use the standard mesh queries. Depth, normals and segmentation always use the standard queries.

With the default three bounces, the shared tree renderer traces one bounce per pass and queues only rays that continue. This works at any batch size. The two queues reuse GPU memory across batches and need about 441 MiB for 64 views at 224 × 224. A single launch that mixes resolutions still traces each path in one pass.

## Faster RGB rendering

Native resolution is the default. To use fewer rays, set this before creating the environment.

```python
from omnigibson.render_backends.warp_backend import m as warp_settings

warp_settings.ADAPTIVE_RGB = True
```

This traces RGB at 40% of each image dimension and reconstructs the requested size using surface color, depth and earlier frames. It applies to the viewer and all RGB cameras. Depth, normals and segmentation still use the requested resolution.

This mode uses its own frame history in place of reflection history and settled accumulation. Changing the camera group or resolution starts a new history. Thin objects can fade and moving objects can leave trails. Use native RGB when these details matter.

## Check it

Run the smoke test from `OmniGibson/` with the `newton` environment active.

```bash
OMNIGIBSON_HEADLESS=1 OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=warp \
pytest -q tests/test_warp_backend.py
```
