"""Re-define a library function from its own source with exact, checked text substitutions.

Used where a change is a few lines inside a long upstream function (e.g. one atomic slot
allocation in a 300-line Warp kernel). Rules that keep this safe:
  * the original source must match a recorded sha256 (else we refuse: the library changed);
  * every substitution must match exactly once;
  * the new code is compiled under a fake filename registered in linecache, so Warp's codegen
    (which reads kernel source through inspect/linecache) can compile it.
"""

from __future__ import annotations

import __future__

import hashlib
import inspect
import linecache
import textwrap


class SourceMismatch(RuntimeError):
    pass


def source_of(obj) -> str:
    return textwrap.dedent(inspect.getsource(obj))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def check_source(obj, expected_sha: str, what: str) -> str:
    src = source_of(obj)
    got = sha256(src)
    if got != expected_sha:
        raise SourceMismatch(
            f"newton_det: source of {what} changed (sha256 {got[:16]}..., expected {expected_sha[:16]}...); refusing to patch"
        )
    return src


def redefine(
    obj,
    expected_sha: str,
    subs: list[tuple[str, str]],
    new_name: str,
    namespace: dict,
    what: str,
    future_annotations: bool = False,
):
    """Return a new function object compiled from `obj`'s source after `subs`.

    The function is executed in `namespace` (normally the defining module's __dict__, so all globals
    resolve exactly as in the original) under `new_name`; decorators are kept only if they are part of
    the substituted text (callers usually strip them with a substitution and decorate themselves).
    """
    src = check_source(obj, expected_sha, what)
    for old, new in subs:
        n = src.count(old)
        if n != 1:
            raise SourceMismatch(f"newton_det: substitution target found {n} times in {what}: {old[:60]!r}")
        src = src.replace(old, new)
    fname = f"<newton_det:{what}:{new_name}>"  # one name per variant: Warp reads the kernel body back through linecache
    lines = src.splitlines(True)
    linecache.cache[fname] = (len(src), None, lines, fname)
    flags = __future__.annotations.compiler_flag if future_annotations else 0
    code = compile(src, fname, "exec", flags=flags, dont_inherit=True)
    exec(code, namespace)
    return namespace[new_name]
