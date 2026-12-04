"""Validate and assemble native-resolution renderer captures into timed comparison grids."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess

import numpy as np

from suite import SCENARIOS

CLIPS = ("kit-continuous", "ovrtx", "warp", "kit-settled")
TITLES = {
    "kit-continuous": "Kit continuous",
    "ovrtx": "OVRTX continuous",
    "warp": "Warp continuous",
    "kit-settled": "Kit after 12 updates",
}
MAIN_CLIPS = ("kit-continuous", "kit-optimized", "ovrtx", "warp")
LEGACY_SCENARIOS = (
    "office-bike",
    "hotel-large",
    "hotel-small",
    "beechwood",
    "furnished-water",
    "tabletop-water",
    "two-mirrors",
    "deforming-cloth",
)


def stream_info(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    return json.loads(raw)["streams"][0]


def read_frames(path, width, height, count, *, skip=0, scale=None):
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads", "1", "-i", str(path)]
    filters = []
    if skip:
        filters.append(f"trim=start_frame={skip}")
    if scale:
        width, height = scale
        filters.append(f"scale={width}:{height}:flags=area")
    if filters:
        cmd.extend(["-vf", ",".join(filters)])
    cmd.extend(["-frames:v", str(count), "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as worker:
        for _ in range(count):
            data = worker.stdout.read(width * height * 3)
            if len(data) != width * height * 3:
                raise RuntimeError(f"Missing expected frame in {path}")
            yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
        if worker.wait():
            raise RuntimeError(f"Video decode failed for {path}")


def align_kit(folder, width, height, count, max_delay, moving="kit-continuous", settled="kit-settled", *, start=0):
    """Find Kit's continuous readback lag relative to its settled capture."""
    size = (320, 180)
    moving = np.array(
        list(read_frames(folder / f"{moving}.mp4", width, height, count + max_delay, skip=start, scale=size)),
        dtype=np.int16,
    )
    settled = np.array(list(read_frames(folder / f"{settled}.mp4", width, height, count, scale=size)), dtype=np.int16)
    scores = [float(np.abs(moving[i : i + count] - settled).mean()) for i in range(max_delay + 1)]
    return int(np.argmin(scores)), scores


def quality(folder, width, height, count, offsets):
    # Full-frame RGB error, spatial-detail error, and change in residual while the camera moves.
    mae = {name: [] for name in CLIPS[:-1]}
    edge = {name: [] for name in CLIPS[:-1]}
    motion = {name: [] for name in CLIPS[:-1]}
    previous = {}
    with ExitStack() as stack:
        streams = {}
        for name in CLIPS:
            reader = read_frames(folder / f"{name}.mp4", width, height, count, skip=offsets[name])
            streams[name] = reader
            stack.callback(reader.close)
        for kit_frame in streams["kit-settled"]:
            ref = kit_frame.astype(np.int16)
            for name in CLIPS[:-1]:
                residual = next(streams[name]).astype(np.int16) - ref
                mae[name].append(float(np.abs(residual).mean()))
                edge[name].append(
                    float(0.5 * (np.abs(np.diff(residual, axis=0)).mean() + np.abs(np.diff(residual, axis=1)).mean()))
                )
                if name in previous:
                    motion[name].append(float(np.abs(residual - previous[name]).mean()))
                previous[name] = residual
        for name in CLIPS[:-1]:
            assert next(streams[name], None) is None
    return {
        name: dict(
            rgb_error=float(np.mean(mae[name])),
            edge_error=float(np.mean(edge[name])),
            temporal_error=float(np.mean(motion[name])),
        )
        for name in CLIPS[:-1]
    }


def grid(folder, scene, results, offsets, clips=None, titles=None):
    count, width, height = len(scene["cameras"]), *scene["resolution"]
    clips = CLIPS if clips is None else clips
    titles = TITLES if titles is None else titles
    command = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-y", "-filter_complex_threads", "2"]
    filters = []
    for index, name in enumerate(clips):
        command.extend(["-i", str(folder / f"{name}.mp4")])
        timing = results[name]["timings"]["render_ms"]
        unit = "last update" if name == "kit-settled" else "frame"
        label = f"{titles[name]}   {timing['median_ms']:.1f} ms / {unit}"
        if "mean_ms" in timing:
            label = f"{titles[name]}   Mean {timing['mean_ms']:.1f} ms   Median {timing['median_ms']:.1f} ms / {unit}"
        offset = offsets[name]
        if isinstance(offset, list):
            cycle = scene["water_cycle_frames"]
            filters.append(
                f"[{index}:v]split={len(offset)}" + "".join(f"[in{index}_{part}]" for part in range(len(offset)))
            )
            for part, lag in enumerate(offset):
                start = part * cycle
                filters.append(
                    f"[in{index}_{part}]trim=start_frame={start + lag}:"
                    f"end_frame={min(start + cycle, count) + lag},setpts=PTS-STARTPTS[p{index}_{part}]"
                )
            filters.append(
                "".join(f"[p{index}_{part}]" for part in range(len(offset)))
                + f"concat=n={len(offset)}:v=1:a=0,fps={scene['fps']}[aligned{index}]"
            )
            source = f"[aligned{index}]"
        else:
            source = f"[{index}:v]trim=start_frame={offset}:end_frame={count + offset},setpts=PTS-STARTPTS,"
        filters.append(
            source
            + ("scale=960:540:flags=lanczos,setsar=1,")
            + f"drawtext=text='{label}':fontcolor=white:fontsize=25:x=14:y=14:"
            f"box=1:boxcolor=black@0.87:boxborderw=7[t{index}]"
        )
    filters.append("[t0][t1][t2][t3]xstack=inputs=4:layout=0_0|960_0|0_540|960_540[out]")
    path = folder.parent / f"{scene['name']}-comparison.mp4"
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-threads",
            "4",
            "-movflags",
            "+faststart",
            str(path),
        ]
    )
    subprocess.run(command, check=True)
    info = stream_info(path)
    assert (info["width"], info["height"], int(info["nb_frames"])) == (width, height, count)
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", str(path), "-f", "null", "-"], check=True)


def inspect_scenario(folder):
    scene = json.loads((folder / "scenario.json").read_text())
    sources = {key: json.loads((folder / f"{key}.json").read_text()) for key in ("kit", "ovrtx", "warp")}
    results = {key: sources[key.split("-")[0]][key] for key in CLIPS}
    count, width, height = len(scene["cameras"]), *scene["resolution"]
    video_frames = {}
    for name in CLIPS:
        metadata = stream_info(folder / f"{name}.mp4")
        assert (metadata["width"], metadata["height"], metadata["r_frame_rate"]) == (width, height, f"{scene['fps']}/1")
        assert results[name]["frames"] == count and results[name]["native_resolution"] == [width, height]
        video_frames[name] = int(metadata["nb_frames"])
        assert video_frames[name] >= count
    kit_offset, scores = align_kit(folder, width, height, count, video_frames["kit-continuous"] - count)
    offsets = dict.fromkeys(CLIPS, 0)
    offsets["kit-continuous"] = kit_offset
    scores_by_renderer = quality(folder, width, height, count, offsets)
    grid(folder, scene, results, offsets)
    timings = {
        name: {
            metric: {**values, "mean_ms": float(np.mean([sample[metric] for sample in result["samples"]]))}
            for metric, values in result["timings"].items()
        }
        for name, result in results.items()
    }
    summary = {
        "scene": scene["title"],
        "resolution": [width, height],
        "frames": count,
        "fps": scene["fps"],
        "readback_delay_updates": offsets,
        "kit_delay_scores": scores,
        "versions": {"kit_bounces": sources["kit"]["kit_bounces"], "ovrtx": sources["ovrtx"]["version"]},
        "render_timings": timings,
        "quality_vs_settled_kit": scores_by_renderer,
    }
    (folder / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(scene["name"], kit_offset, flush=True)
    return summary


def timing_table(results):
    lines = [
        "# Render benchmark",
        "",
        "Native 1920×1080 on one RTX PRO 6000. Median and 95th-percentile times are in milliseconds.",
        "Times include a completed RGB readback. Physics, warm-up, file reads, and video encoding are excluded.",
        "Geometry updates and their combined time with rendering are recorded separately in each scenario.",
        "",
        "| Scenario | Kit continuous | OVRTX | Warp | Warp vs Kit median |",
        "|---|---:|---:|---:|---:|",
    ]
    continuous = ("kit-continuous", "ovrtx", "warp")
    for result in results:
        times = [result["render_timings"][name]["render_ms"] for name in continuous]
        cells = [f"{t['median_ms']:.1f} / {t['p95_ms']:.1f}" for t in times]
        ratio = 100 * (times[2]["median_ms"] / times[0]["median_ms"] - 1)
        lines.append(f"| {result['scene']} | {' | '.join(cells)} | {ratio:+.0f}% |")
    lines.extend(
        [
            "",
            "## Average render and readback time",
            "",
            "The arithmetic mean reflects the total measured render and readback time divided by frame count.",
            "",
            "| Scenario | Kit continuous | OVRTX | Warp |",
            "|---|---:|---:|---:|",
        ]
    )
    for result in results:
        times = [result["render_timings"][name]["render_ms"]["mean_ms"] for name in continuous]
        cells = [f"{time:.1f}" for time in times]
        lines.append(f"| {result['scene']} | {' | '.join(cells)} |")
    lines.extend(
        [
            "",
            "## Scene updates and rendering",
            "",
            "These medians also include submitting camera and scene changes for each frame.",
            "",
            "| Scenario | Kit continuous | OVRTX | Warp |",
            "|---|---:|---:|---:|",
        ]
    )
    for result in results:
        times = [result["render_timings"][name]["total_ms"]["median_ms"] for name in continuous]
        cells = [f"{time:.1f}" for time in times]
        lines.append(f"| {result['scene']} | {' | '.join(cells)} |")
    lines.extend(
        [
            "",
            "## Image differences",
            "",
            "The columns report mean absolute RGB difference on a 0–255 scale over every aligned frame against Kit after 12 updates. They measure agreement with a reference. Inspect the clips for noise, ghosting, material detail, and reflections.",
            "",
            "| Scenario | Kit continuous | OVRTX | Warp |",
            "|---|---:|---:|---:|",
        ]
    )
    for result in results:
        scores = result["quality_vs_settled_kit"]
        cells = [f"{scores[name]['rgb_error']:.1f}" for name in ("kit-continuous", "ovrtx", "warp")]
        lines.append(f"| {result['scene']} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def report_main_comparison(suite, names, isaac_version="6.2.0.0"):
    from capture import KIT_MAIN_BOUNCES, KIT_OPTIMIZED_BOUNCES

    kit_version = isaac_version.removesuffix(".0")
    baseline = "Kit main" if isaac_version == "6.2.0.0" else "Kit baseline"
    titles = dict(
        zip(MAIN_CLIPS, (f"{baseline} {kit_version} (3/3)", f"Kit {kit_version} (16/12)", "OVRTX", "Warp"), strict=True)
    )
    summaries = {}
    lines = [
        "# Four-preset render benchmark",
        "",
        f"Both Kit presets use Isaac Sim {kit_version}. The bounce limits are fixed across scenes.",
        "",
        "Mean / median / p95 render-plus-readback times in milliseconds at 1920×1080. Physics is excluded.",
        "",
        "| Scene | Frames | Seconds | Kit 3/3 | Kit 16/12 | OVRTX | Warp | Warp vs Kit 3/3 median |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ovrtx_preset = None
    for name in names:
        folder = suite / name
        scene = json.loads((folder / "scenario.json").read_text())
        kit, ovrtx, warp = [json.loads((folder / f"{key}.json").read_text()) for key in ("kit", "ovrtx", "warp")]
        if (
            kit.get("isaac_sim") != isaac_version
            or kit["kit_bounces"] != list(KIT_MAIN_BOUNCES)
            or kit.get("kit_optimized_bounces") != list(KIT_OPTIMIZED_BOUNCES)
            or ovrtx.get("rtx_bounces") is not None
        ):
            raise ValueError(f"{name} was captured with different renderer presets.")
        current_ovrtx = (ovrtx.get("version"), ovrtx.get("ambient_intensity"))
        if ovrtx_preset is not None and current_ovrtx != ovrtx_preset:
            raise ValueError(f"{name} has a different OVRTX version or ambient setting.")
        ovrtx_preset = current_ovrtx
        count = len(scene["cameras"])
        width, height = scene["resolution"]
        results = kit | ovrtx | warp
        offsets = dict.fromkeys(MAIN_CLIPS, 0)
        times = {}
        for key in MAIN_CLIPS:
            result = results[key]
            meta = stream_info(folder / f"{key}.mp4")
            assert (meta["width"], meta["height"], meta["r_frame_rate"]) == (width, height, f"{scene['fps']}/1")
            assert result["frames"] == count and result["updates"] == 1
            assert result["native_resolution"] == [width, height] and len(result["samples"]) == count
            delay = int(meta["nb_frames"]) - count
            assert delay >= 0
            if key in ("kit-continuous", "kit-optimized"):
                reference = "kit-settled" if key == "kit-continuous" else "kit-optimized-settled"
                if cycle := scene.get("water_cycle_frames"):
                    offsets[key] = [
                        align_kit(
                            folder,
                            width,
                            height,
                            min(cycle, count - start),
                            delay,
                            key,
                            f"{reference}-cycle-reference",
                            start=start,
                        )[0]
                        for start in range(0, count, cycle)
                    ]
                else:
                    offsets[key], _ = align_kit(
                        folder, width, height, scene.get("alignment_frames", count), delay, key, reference
                    )
            times[key] = {
                metric: values | {"mean_ms": float(np.mean([sample[metric] for sample in result["samples"]]))}
                for metric, values in result["timings"].items()
            }
        grid_results = {key: {"timings": value} for key, value in times.items()}
        grid(folder, scene, grid_results, offsets, MAIN_CLIPS, titles)
        seconds = count / scene["fps"]
        summaries[name] = {
            "isaac_sim": isaac_version,
            "frames": count,
            "fps": scene["fps"],
            "duration_s": seconds,
            "render_timings": times,
            "offsets": offsets,
        }
        cells = [
            " / ".join(f"{t['render_ms'][stat]:.1f}" for stat in ("mean_ms", "median_ms", "p95_ms"))
            for t in times.values()
        ]
        baseline_ms = times["kit-continuous"]["render_ms"]["median_ms"]
        warp_ms = times["warp"]["render_ms"]["median_ms"]
        lines.append(
            f"| {scene['title']} | {count} | {seconds:g} | {' | '.join(cells)} |"
            f" {100 * (warp_ms / baseline_ms - 1):+.1f}% |"
        )
        print(name, offsets, flush=True)
    (suite / "results.json").write_text(json.dumps(summaries, indent=2) + "\n")
    (suite / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("scenarios", nargs="*")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--compare-kit-main",
        dest="compare_version",
        action="store_const",
        const="6.2.0.0",
        help="Build four continuous preset grids using the Kit 6.2 captures.",
    )
    comparison.add_argument(
        "--compare-kit-local",
        dest="compare_version",
        action="store_const",
        const="6.0.1.0",
        help="Build four continuous preset grids using the Kit 6.0.1 captures.",
    )
    args = parser.parse_args()
    default_scenes = LEGACY_SCENARIOS if (args.suite / "hotel-small").is_dir() else SCENARIOS
    names = tuple(args.scenarios) if args.scenarios else default_scenes
    if set(names) - set(SCENARIOS + LEGACY_SCENARIOS) or len(names) != len(set(names)):
        parser.error("Select distinct benchmark scenario names.")
    if args.compare_version:
        report_main_comparison(args.suite, names, args.compare_version)
        raise SystemExit(0)
    results = [inspect_scenario(args.suite / name) for name in names]
    if len(results) == len(SCENARIOS):
        (args.suite / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        (args.suite / "results.md").write_text(timing_table(results))
