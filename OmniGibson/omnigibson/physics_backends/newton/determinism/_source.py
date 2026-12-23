"""Specialize two upstream Warp kernels without maintaining copies of their full implementations."""

import __future__
import inspect
import linecache
import textwrap


def redefine(original, substitutions, *, name=None, **bindings):
    """Apply each edit exactly once in a private namespace. Warp reads the result back via linecache."""
    function = inspect.unwrap(getattr(original, "func", original))
    source = textwrap.dedent(inspect.getsource(function))
    if name:
        source = source.replace(f"def {function.__name__}(", f"def {name}(", 1)
    for old, new in substitutions:
        if source.count(old) != 1:
            raise RuntimeError(f"Expected one occurrence of {old!r} in {function.__qualname__}")
        source = source.replace(old, new)
    name = name or function.__name__
    filename = f"<{function.__module__}.{name}>"
    flags = function.__code__.co_flags & __future__.annotations.compiler_flag
    code = compile(source, filename, "exec", flags=flags, dont_inherit=True)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {**function.__globals__, **bindings}
    exec(code, namespace)
    return namespace[name]
