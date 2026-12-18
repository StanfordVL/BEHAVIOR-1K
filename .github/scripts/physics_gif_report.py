"""Turn the physics suite's run outputs (tests/physics --physics-out) into GIFs plus a markdown report for a PR comment.

Layout read (see OmniGibson/tests/physics/README.md, "Outputs"):
    <out>/<case>/<case>/main_<backend>/<params>/r<repeat>/result.json, rgb.mp4, particles.mp4, ...

One row per configuration, from its first repeat that has a result. The GIF comes from rgb.mp4 (rendered video
configurations) or else particles.mp4 (particle plots), from the first repeat that has one. GIFs are written to
<dest>/<case>/<config>.gif and referenced in the report as <base-url>/<case>/<config>.gif.
"""

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

VERDICT_ICON = {
    "PASS": "✅",
    "XFAIL": "🟡",
    "CAUGHT": "✅",
    "NOT_INFORMATIVE": "🟡",
    "FAIL": "❌",
    "XPASS": "❌",
    "FLAKY": "❌",
    "INVALID": "⚠️",
    "ERROR": "💥",
    "NOT_MEASURED": "⚠️",
    "UNJUDGED": "⚠️",
}


def duration_s(mp4):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
        capture_output=True,
        check=False,
        text=True,
    )
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def to_gif(mp4, gif, width, fps, max_s):
    """Palette-optimised GIF, sped up so it lasts at most @max_s seconds."""
    dur = duration_s(mp4)
    speed = max(1.0, dur / max_s) if dur else 1.0
    vf = (
        f"setpts=PTS/{speed:.4f},fps={fps},scale={width}:-1:flags=lanczos,"
        "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    )
    gif.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, "-loop", "0", str(gif)],
        capture_output=True,
        check=False,
        text=True,
    )
    if r.returncode != 0:
        print(f"ffmpeg failed on {mp4}: {r.stderr.strip()[-500:]}")
        return None
    return speed


def collect(out):
    """{(case, config): {repeat index: run_dir}} for every run directory under @out."""
    configs = {}
    for f in list(out.rglob("result.json")) + list(out.rglob("*.mp4")):
        run_dir = f.parent
        m = re.fullmatch(r"r(\d+)", run_dir.name)
        if not m:
            continue
        # <case>/<case>/main_<backend>/<params>/r<k>: read from the run dir up, so the root of @out does not matter
        params_dir, backend_dir = run_dir.parent, run_dir.parent.parent
        case = backend_dir.parent.name
        config = f"{backend_dir.name.removeprefix('main_')}/{params_dir.name}"
        configs.setdefault((case, config), {})[int(m.group(1))] = run_dir
    return configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path, help="the suite's --physics-out directory")
    ap.add_argument("--dest", required=True, type=Path, help="where to write the GIFs")
    ap.add_argument("--base-url", required=True, help="URL the GIFs will be served under (dest's root)")
    ap.add_argument("--report", required=True, type=Path, help="markdown report to write")
    ap.add_argument("--header", default="", help="markdown inserted under the title")
    ap.add_argument("--width", type=int, default=360)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-seconds", type=float, default=12.0)
    args = ap.parse_args()

    rows, counts, n_gifs, errors = [], Counter(), 0, []
    for (case, config), repeats in sorted(collect(args.out).items()):
        verdict, wall = "NO_RESULT", None
        for k in sorted(repeats):
            res = repeats[k] / "result.json"
            if res.exists():
                data = json.loads(res.read_text())
                verdict = data.get("verdict", "NO_RESULT")
                wall = (data.get("perf") or {}).get("wall_s")
                err = [ln for ln in str(data.get("error") or "").splitlines() if ln.strip()]
                if err:
                    errors.append(f"- `{case}` `{config}`: `{err[-1].strip()[:300]}`")
                break
        counts[verdict] += 1
        gif_cell = ""
        for k in sorted(repeats):
            mp4 = next((repeats[k] / n for n in ("rgb.mp4", "particles.mp4") if (repeats[k] / n).exists()), None)
            if mp4 is None:
                continue
            name = re.sub(r"[^A-Za-z0-9._=+-]+", "_", config) + ".gif"
            speed = to_gif(mp4, args.dest / case / name, args.width, args.fps, args.max_seconds)
            if speed is not None:
                n_gifs += 1
                note = f"<br><sub>{mp4.stem}, r{k}{f', {speed:.1f}x speed' if speed > 1.01 else ''}</sub>"
                gif_cell = f'<img src="{args.base_url}/{case}/{name}" width="{args.width}">{note}'
            break
        wall_cell = f"{wall:.0f} s" if isinstance(wall, (int, float)) else ""
        rows.append(f"| `{case}` | `{config}` | {VERDICT_ICON.get(verdict, '❔')} {verdict} | {wall_cell} | {gif_cell} |")

    lines = ["## Physics suite results", ""]
    if args.header:
        lines += [args.header, ""]
    if rows:
        lines.append(" · ".join(f"{VERDICT_ICON.get(v, '❔')} {v}: {n}" for v, n in counts.most_common()))
        lines += ["", f"{len(rows)} configurations, {n_gifs} GIFs.", ""]
        lines += ["| case | configuration | verdict | wall | video |", "|---|---|---|---|---|", *rows]
        if errors:
            lines += ["", f"<details><summary>{len(errors)} run{'s' * (len(errors) != 1)} raised an error</summary>", "", *errors, "", "</details>"]
    else:
        lines.append("No run outputs were found: the suite crashed before running anything, or the selection was empty.")
    args.report.write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} configurations, {n_gifs} GIFs -> {args.dest}")


if __name__ == "__main__":
    main()
