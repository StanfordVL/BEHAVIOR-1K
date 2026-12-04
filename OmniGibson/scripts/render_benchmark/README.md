# Kit, OVRTX, and Warp render benchmark

The suite uses eight camera sweeps at native 1920×1080. It covers Office Bike, the Hotel Suite Large bathroom, a water drop in the Restaurant Diner kitchen, Beechwood, a furnished room with moving water and glass, a fast camera pass through House Single Floor, an independent two-mirror fixture, and a deforming cloth fixture. Furnished water uses a Newton recording. The cloth follows a deterministic vertex deformation.

Kit captures each scene and writes a flattened USD snapshot. OVRTX and Warp open that snapshot. Glass transforms and deforming vertices come from the same frame inputs, and no renderer advances physics while capturing. Texture and material resolution still depend on each renderer's support for the authored assets.

The house pass loads the living room and adjacent spaces on the same stage for all four views. The diner drop uses a scripted fall and spread to isolate shading. Every renderer receives the same water mesh at each frame.

## Run the four-preset benchmark

Run from the repository root with Isaac Sim 6.2, the compatible Newton environment, OVRTX, OIDN, and FFmpeg. The configured OmniGibson dataset must contain the scene assets. This command also needs the verified source suite, including its water meshes and the settled Kit clips used for alignment. Keep the source suite available while replaying its files.

```bash
conda activate newton
export OMNIGIBSON_HEADLESS=1
export PYTHONPATH="$PWD/OmniGibson"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
scripts=OmniGibson/scripts/render_benchmark
source_suite=outputs/render-verify/refined-eight-isaac601-final
suite=outputs/render-verify/new-render-benchmark
python "$scripts/suite.py" "$source_suite" "$suite" --extend-seconds 12 || exit 1

for scenario in office-bike hotel-large restaurant-water beechwood furnished-water house-fast two-mirrors deforming-cloth; do
    run="$suite/$scenario"
    OMNIGIBSON_PHYSICS_BACKEND=physx OMNIGIBSON_RENDER_BACKEND=kit \
        python "$scripts/capture.py" "$run" kit --compare-kit-main || exit 1
    python "$scripts/capture.py" "$run" ovrtx || exit 1
    OMNIGIBSON_PHYSICS_BACKEND=newton OMNIGIBSON_RENDER_BACKEND=warp \
        python "$scripts/capture.py" "$run" warp || exit 1
done

python "$scripts/report.py" --compare-kit-main "$suite"
```

Keep GPU runs sequential. All three renderers return RGB to the CPU. The report records median, p95, and mean times for scene updates, one completed render and readback, and the combined time. Physics, file reads, video encoding, and warm-up are outside the measured intervals. The four-panel grids reduce each panel to 960×540 for display. All render sources remain native 1920×1080.

The Kit captures inherit this checkout's default antialiasing. OVRTX uses RTXAA with frame generation disabled. The four panels show continuous Kit with 3/3 bounce limits, continuous Kit with 16/12 bounce limits, OVRTX with default bounce limits, and the one-sample Warp camera backend with fast OIDN and temporal history. OVRTX uses the same ambient fill as OmniGibson's Kit configuration across the suite. Each panel reports mean and median for the full capture.

Kit readbacks are aligned against auxiliary captures that hold each pose for twelve render updates. The elapsed-time measurements come from the continuous captures.

## Prepare the source suite

The camera paths and furnished-water trajectory named by `SCENE_SPECS` and `load_recordings` in `suite.py` come from prior local captures under `outputs/render-verify`. They are external inputs to the repository. Given those inputs, run `suite.py outputs/render-verify SOURCE_SUITE`, then `record_water_drop.py SOURCE_SUITE/restaurant-water`. Run the same four-preset capture and report commands against `SOURCE_SUITE` to obtain the initial reference suite.

For a water or mirror control, recapture in a separate run directory with `--rtx-bounces 16 12` on the Kit or OVRTX command. The first value sets the total bounce limit. Kit uses the second value as its specular and transmission limit, and OVRTX uses it as additional specular and transmission bounces. Keep the default captures for timing comparisons and use the control to check which features depend on path depth.

## Compare with the published Isaac Sim 6.0.1 run

The published local run used the pre-rebase worktree and Isaac Sim 6.0.1 with RTXAA. Use that checkout with `--compare-kit-local` to reproduce it. A run from this checkout uses Isaac Sim 6.2 and should be reported separately.

To recapture a verified suite with a longer playback duration, run `suite.py SOURCE_SUITE NEW_SUITE --extend-seconds 12` and capture all four presets in `NEW_SUITE`. The paths keep their original playback rate. Dry camera paths sweep back and forth, while the water scenarios repeat their forward motion. The continuous captures render every frame. Kit readbacks are aligned using short settling captures for dry scenes and the source suite's full settling captures for each water pass. Each grid panel labels the mean and median render-plus-readback time across the full sequence.
