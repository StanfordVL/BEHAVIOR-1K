# Renderer benchmark

This benchmark compares Kit, OVRTX, and Warp across eight scenes at 1920×1080. The scenes cover office floors, a hotel bathroom, falling water in a restaurant kitchen, Beechwood, moving water and glass, a fast house walkthrough, two mirrors, and deforming cloth.

Kit saves a scene snapshot for OVRTX and Warp to load. Each renderer uses the same camera and motion inputs. The videos show four views side by side. Kit appears twice, with bounce limits of 3/3 and 16/12, alongside OVRTX and Warp. The two numbers are the total bounce limit and the limit for reflection and transmission. The display scales each view to fit the grid.

## Run it

From the repository root, use the `newton` environment with Isaac Sim 6.2, OVRTX, OIDN, and FFmpeg. You also need the OmniGibson scene assets and a saved benchmark suite with the camera paths, water meshes, and Kit clips used for alignment. Keep that source folder in place while the benchmark runs.

The example below produces 12 seconds per scene. Set `source_suite` to your saved suite and `suite` to a new output folder.

```bash
conda activate newton
export OMNIGIBSON_HEADLESS=1
export PYTHONPATH="$PWD/OmniGibson"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

scripts=OmniGibson/scripts/render_benchmark
source_suite=outputs/render-verify/refined-eight-isaac601-final
suite=outputs/render-verify/new-render-benchmark
python "$scripts/suite.py" "$source_suite" "$suite" --extend-seconds 12 || exit 1

for scene in office-bike hotel-large restaurant-water beechwood furnished-water house-fast two-mirrors deforming-cloth; do
    run="$suite/$scene"
    OMNIGIBSON_PHYSICS_BACKEND=physx OMNIGIBSON_RENDER_BACKEND=kit \
        python "$scripts/capture.py" "$run" kit --compare-kit-main || exit 1
    python "$scripts/capture.py" "$run" ovrtx || exit 1
    OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=warp \
        python "$scripts/capture.py" "$run" warp || exit 1
done

python "$scripts/report.py" --compare-kit-main "$suite"
```

Open `results.md` and the `*-comparison.mp4` files in the output folder. Each video shows the mean and median time to render a frame and copy it back to the CPU. The report also gives the 95th percentile. Render time excludes physics, scene updates, warm-up, file reads, and video encoding.

Extra Kit captures hold each camera pose for 12 updates to align the videos. The timing comes from rendering every frame during the sweep.

## Build the source suite from recordings

If you have the original local recordings, run `python "$scripts/suite.py" outputs/render-verify "$source_suite"` to prepare the scene inputs. Then run `python "$scripts/record_water_drop.py" "$source_suite/restaurant-water"` to create the falling-water sequence. Set `suite="$source_suite"` for the capture loop to produce the Kit alignment clips for future runs.

The earlier Isaac Sim 6.0.1 run used a separate checkout. To reproduce it there, use `--compare-kit-local` for both capture and report.
