"""Resolve the physics suite workflow's settings from a workflow_dispatch or a `/physics-suite` PR comment.

Comment syntax (first line of the comment):
    /physics-suite [full|gates|videos] [newton|physx] [-k EXPR] [--jobs N] [--batch N] [--timeout MIN] [-- PYTEST ARGS]
e.g.
    /physics-suite                         # every configuration of the Newton backend
    /physics-suite gates physx -k "r1_rest or f3_pour"
    /physics-suite videos -- --physics-param duration=12

Writes pr, backend, selection, k, extra_args, jobs, batch, timeout_minutes to $GITHUB_OUTPUT, or `error` (a message
for the commenter) when the comment cannot be parsed.
"""

import argparse
import json
import os
import shlex
import sys

COMMAND = "/physics-suite"
DEFAULTS = {"backend": "newton", "selection": "full", "k": "", "extra_args": "", "jobs": "2", "batch": "4",
            "timeout_minutes": "720"}  # fmt: skip
USAGE = (
    "`/physics-suite [full|gates|videos] [newton|physx] [-k EXPR] [--jobs N] [--batch N] [--timeout MIN] "
    "[-- PYTEST ARGS]`"
)


class ParseError(Exception):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ParseError(message)


def parse_comment(body):
    line = body.strip().splitlines()[0].strip() if body.strip() else ""
    try:
        tokens = shlex.split(line)
    except ValueError as e:
        raise ParseError(str(e)) from e
    if not tokens or tokens[0] != COMMAND:
        raise ParseError(f"the comment must start with {COMMAND}")
    tokens = tokens[1:]
    extra = []
    if "--" in tokens:
        i = tokens.index("--")
        tokens, extra = tokens[:i], tokens[i + 1 :]
    if any(" " in t for t in extra):
        raise ParseError("pytest args after `--` cannot contain spaces")
    p = Parser(prog=COMMAND, add_help=False)
    p.add_argument("words", nargs="*")
    p.add_argument("-k", default="")
    p.add_argument("--jobs", type=int, default=int(DEFAULTS["jobs"]))
    p.add_argument("--batch", type=int, default=int(DEFAULTS["batch"]))
    p.add_argument("--timeout", type=int, default=int(DEFAULTS["timeout_minutes"]))
    a = p.parse_args(tokens)
    out = dict(DEFAULTS)
    for w in a.words:
        if w in ("videos", "gates", "full"):
            out["selection"] = w
        elif w in ("newton", "physx"):
            out["backend"] = w
        else:
            raise ParseError(f"unknown word `{w}`")
    if not (1 <= a.jobs <= 16 and 1 <= a.batch <= 64 and 1 <= a.timeout <= 1380):
        raise ParseError("--jobs must be 1-16, --batch 1-64, --timeout 1-1380")
    out.update(k=a.k, extra_args=" ".join(extra), jobs=str(a.jobs), batch=str(a.batch), timeout_minutes=str(a.timeout))
    return out


def write_outputs(values):
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        for key, v in values.items():
            # heredoc form: values come from a comment and may contain anything except this delimiter
            delim = "EOF_PHYSICS_SUITE"
            assert delim not in str(v) and "\n" not in str(v)
            f.write(f"{key}<<{delim}\n{v}\n{delim}\n")


def main():
    event = os.environ["GITHUB_EVENT_NAME"]
    if event == "workflow_dispatch":
        inputs = json.loads(os.environ["DISPATCH_INPUTS"])
        values = {key: str(inputs.get(key) or d) for key, d in DEFAULTS.items()}
        values["k"], values["extra_args"] = inputs.get("k", ""), inputs.get("extra_args", "")
        values["pr"] = str(int(inputs["pr"]))
    else:
        try:
            values = parse_comment(os.environ["COMMENT_BODY"])
        except ParseError as e:
            write_outputs({"error": f"Could not parse the command: {e}. Usage: {USAGE}"})
            return
        values["pr"] = os.environ["PR_NUMBER"]
    write_outputs(values)
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    sys.exit(main())
