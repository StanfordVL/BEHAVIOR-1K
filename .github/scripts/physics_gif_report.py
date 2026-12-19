"""Turn the physics suite's run outputs (tests/physics --physics-out) into GIFs plus a markdown report for a PR comment.

Layout read (see OmniGibson/tests/physics/README.md, "Outputs"):
    <out>/<case>/<case>/main_<backend>/<params>/r<repeat>/result.json, rgb.mp4, particles.mp4, ...

One row per configuration, judged over all its repeats exactly as the pytest test is: the configuration's expectation
(gate / negative control / info) comes from <plan>/summary.json, the judgement from the tested commit's
_lib/suite_policy.group_outcome (--suite-policy). The GIF comes from rgb.mp4 (rendered video configurations) or else
particles.mp4 (particle plots), from the first repeat that has one. GIFs are written to
<dest>/<case>/<config>.gif and referenced in the report as <base-url>/<case>/<config>.gif.
"""

import argparse
import importlib.util
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

COMMENT_LIMIT = 65000  # GitHub rejects comments above 65536 characters

# How pytest treats a configuration's outcome (tests/physics/physics_utils.check_outcome)
PYTEST_OUTCOME = {
    "PASS": "passed",
    "CAUGHT": "passed",
    "INFO": "passed",
    "XFAIL": "xfailed",
    "NOT_INFORMATIVE": "xfailed",
}
OUTCOME_ICON = {"passed": "✅", "xfailed": "🟡", "failed": "❌"}
EXPECT_LABEL = {"pass": "gate", "fail": "negative control", "info": "info"}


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


def load_policy(path):
    spec = importlib.util.spec_from_file_location("suite_policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect(out):
    """{(case, config): {"expect", "fail_rules", "runs": {repeat: run_dir}}} from every <plan>/summary.json under @out
    (run_suite layout: <plan>/<case>/main_<backend>/<params>/r<k>), so the root of @out does not matter."""
    configs = {}
    for summary in out.rglob("summary.json"):
        for row in json.loads(summary.read_text()):
            run_id = row["run_id"]  # <case>/main_<backend>/<params>/r<k>
            base, rep = run_id.rsplit("/", 1)
            case, backend, params = base.split("/", 2)
            c = configs.setdefault(
                (case, f"{backend.removeprefix('main_')}/{params}"),
                {"expect": row.get("expect", "pass"), "fail_rules": row.get("fail_rules") or [], "runs": {}},
            )
            c["runs"][int(rep.lstrip("r"))] = summary.parent / row["dir"]
    return configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path, help="the suite's --physics-out directory")
    ap.add_argument("--suite-policy", type=Path, help="tests/physics/_lib/suite_policy.py of the tested commit")
    ap.add_argument("--dest", required=True, type=Path, help="where to write the GIFs")
    ap.add_argument("--base-url", required=True, help="URL the GIFs will be served under (dest's root)")
    ap.add_argument("--report", required=True, type=Path, help="markdown report to write")
    ap.add_argument("--header", default="", help="markdown inserted under the title")
    ap.add_argument("--width", type=int, default=360)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-seconds", type=float, default=12.0)
    args = ap.parse_args()
    policy = load_policy(args.suite_policy) if args.suite_policy and args.suite_policy.exists() else None

    rows, counts, n_gifs, errors = [], Counter(), 0, []
    for (case, config), c in sorted(collect(args.out).items()):
        results, wall = [], 0.0
        for k in sorted(c["runs"]):
            res = c["runs"][k] / "result.json"
            data = json.loads(res.read_text()) if res.exists() else None
            results.append(data)
            if data:
                wall += (data.get("perf") or {}).get("wall_s") or 0.0
                err = [ln for ln in str(data.get("error") or "").splitlines() if ln.strip()]
                if err:
                    errors.append(f"- `{case}` `{config}` r{k}: `{err[-1].strip()[:300]}`")
        if policy:
            g = policy.group_outcome(c["expect"], c["fail_rules"], results)
            verdict, outcome = g["verdict"], PYTEST_OUTCOME.get(g["outcome"], "failed")
        else:  # no suite_policy: the first run's verdict, as for a gate
            verdict = next(((r or {}).get("verdict") for r in results if r), "NO_RESULT")
            outcome = PYTEST_OUTCOME.get(verdict, "failed")
        counts[outcome] += 1
        gif_cell = ""
        for k in sorted(c["runs"]):
            run_dir = c["runs"][k]
            mp4 = next((run_dir / n for n in ("rgb.mp4", "particles.mp4") if (run_dir / n).exists()), None)
            if mp4 is None:
                continue
            name = re.sub(r"[^A-Za-z0-9._=+-]+", "_", config) + ".gif"
            speed = to_gif(mp4, args.dest / case / name, args.width, args.fps, args.max_seconds)
            if speed is not None:
                n_gifs += 1
                note = f"<br><sub>{mp4.stem}, r{k}{f', {speed:.1f}x speed' if speed > 1.01 else ''}</sub>"
                gif_cell = f'<img src="{args.base_url}/{case}/{name}" width="{args.width}">{note}'
            break
        runs = f" ({len(results)} runs)" if len(results) > 1 else ""
        row = (
            f"| `{case}` | `{config}` | {EXPECT_LABEL.get(c['expect'], c['expect'])} | {'ℹ️' if c['expect'] == 'info' else OUTCOME_ICON[outcome]} "
            f"{verdict}{runs} | {f'{wall:.0f} s' if wall else ''} | {gif_cell} |"
        )
        rows.append((outcome != "failed", case, row))  # failures first

    lines = ["## Physics suite results", ""]
    if args.header:
        lines += [args.header, ""]
    if rows:
        lines.append(
            " · ".join(f"{OUTCOME_ICON[o]} {o}: {counts[o]}" for o in ("passed", "xfailed", "failed") if counts[o])
            + f" ({len(rows)} configurations, {n_gifs} GIFs; as pytest counts them: ℹ️ info configurations never fail)"
        )
        lines += ["", "| case | configuration | kind | verdict | wall | video |", "|---|---|---|---|---|---|"]
        lines += [r for *_, r in sorted(rows)]
        if errors:
            n = len(errors)
            lines += ["", f"<details><summary>{n} run{'s' * (n != 1)} raised an error</summary>", "", *errors]
            lines += ["", "</details>"]
    else:
        lines.append(
            "No run outputs were found: the suite crashed before running anything, or the selection was empty."
        )
    text = "\n".join(lines) + "\n"
    if len(text) > COMMENT_LIMIT:
        note = "\n\n**Truncated** (GitHub's comment size limit): the full report is in the run's summary.\n"
        text = text[: COMMENT_LIMIT - len(note)].rsplit("\n", 1)[0] + note
    args.report.write_text(text)
    print(f"{len(rows)} configurations, {n_gifs} GIFs -> {args.dest}")


if __name__ == "__main__":
    main()
