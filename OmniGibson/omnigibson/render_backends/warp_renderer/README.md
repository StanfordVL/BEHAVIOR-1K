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

Warp uses one sample per pixel and combines denoising with information from recent frames. The defaults for lighting, water, and sampling are grouped in [warp_backend.py](../warp_backend.py). Camera capture supports RGB. Depth, segmentation, tiled cameras, and live cloth are outside its current scope.

## Check it

Run the smoke test from `OmniGibson/` with the `newton` environment active.

```bash
OMNIGIBSON_HEADLESS=1 OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=warp \
pytest -q tests/test_warp_backend.py
```

The [eight-scene benchmark](../../../scripts/render_benchmark/README.md) compares Warp, Kit, and OVRTX with the same camera motion and scene inputs.
