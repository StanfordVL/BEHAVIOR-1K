"""Prepare independent asset inputs while composing and editing only on the scene thread."""

from __future__ import annotations

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
import stat
import tempfile
from typing import TYPE_CHECKING, NamedTuple, cast

if TYPE_CHECKING:
    from pxr import Sdf, Usd


class _FileStamp(NamedTuple):
    device: int
    inode: int
    modified_ns: int
    changed_ns: int
    size: int


LayerStamps = tuple[tuple[str, _FileStamp], ...]


# Smaller files fit in a single read by the synchronous loader.
_MIN_PREFETCH_BYTES = 64 * 1024
# Limit each queue independently. Encrypted source bytes and private layers can coexist.
PREFETCH_BUDGET_BYTES = 128 << 20


class _LayerRead(NamedTuple):
    stamp: _FileStamp
    future: Future[Sdf.Layer | None]


_pending: ContextVar[dict[str, _LayerRead] | None] = ContextVar("pending_asset_layer", default=None)
_digests: ContextVar[dict[str, Future[tuple[bytes, str] | None]] | None] = ContextVar("asset_digests", default=None)


def resolve_asset_paths(stage, directory):
    """Keep MDL's own search paths and resolve other references against the encrypted input."""
    from pxr import UsdUtils

    def update(path):
        return path if ".mdl" in path else os.path.join(directory, path)

    UsdUtils.ModifyAssetPaths(stage.GetRootLayer(), update)


def _stamp(path):
    try:
        info = os.stat(path)
    except (OSError, ValueError):
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return _FileStamp(info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)


def layer_stamp(path):
    """An edited layer cannot be identified by the file on disk."""
    from pxr import Sdf

    if path in Sdf.Layer.GetMutedLayers():
        return None
    layer = Sdf.Layer.Find(path)
    return None if layer and layer.dirty else _stamp(path)


def composition_inputs(stage) -> LayerStamps | None:
    """Record the files flattened into a reference in addition to its source."""
    root = stage.GetRootLayer()
    from pxr import Sdf

    if root.dirty or not stage.GetSessionLayer().empty or Sdf.Layer.GetMutedLayers():
        return None
    if not root.GetCompositionAssetDependencies():
        return ()
    if stage.GetCompositionErrors() or stage.GetMutedLayers():
        return None
    dependencies = []
    for layer in stage.GetUsedLayers():
        if layer == root or layer == stage.GetSessionLayer():
            continue
        stamp = _stamp(layer.realPath)
        if layer.dirty or stamp is None:
            return None
        dependencies.append((layer.realPath, stamp))
    return tuple(dependencies)


def attach_reference(stage, prim_path, usd_path):
    """Attach a private asset without leaving empty ancestors on a failed edit."""
    from pxr import Sdf

    if stage.GetPrimAtPath(prim_path):
        raise AssertionError(f"Prim path {prim_path} already exists in the stage!")
    # DefinePrim authors all missing ancestors in the current edit target,
    # even when a weaker layer already defines them in the composed stage.
    target = stage.GetEditTarget()
    path = Sdf.Path(prim_path)
    prefixes = cast(list[Sdf.Path], path.GetPrefixes())
    created = [prefix for prefix in prefixes if not target.GetPrimSpecForScenePath(prefix)]
    if not created:
        raise ValueError(f"Cannot replace an existing USD spec at {prim_path}")
    try:
        prim = stage.DefinePrim(path, "Xform")
        if not prim.GetReferences().AddReference(usd_path):
            raise RuntimeError(f"Could not attach {usd_path} at {prim_path}")
    except BaseException:
        for prefix in reversed(created):
            spec = target.GetPrimSpecForScenePath(prefix)
            if spec and (prefix == path or not spec.nameChildren):
                stage.RemovePrim(prefix)
        raise


def _digest(path, size):
    try:
        with open(path, "rb") as file:
            data = file.read(size)
    except OSError:
        return None
    return data, hashlib.md5(data).hexdigest()


@contextmanager
def prefetch_digests(paths, *, budget=PREFETCH_BUDGET_BYTES):
    """Overlap hashing encrypted assets with initial loading. Keep only bounded source bytes."""
    pending = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for path in paths:
            if path in pending:
                continue
            stamp = _stamp(path)
            if stamp is not None and _MIN_PREFETCH_BYTES <= stamp.size <= budget:
                try:
                    pending[path] = pool.submit(_digest, path, stamp.size)
                except RuntimeError:
                    # A process at its thread limit can still load the remaining files synchronously.
                    break
                budget -= stamp.size
        token = _digests.set(pending)
        try:
            yield
        finally:
            _digests.reset(token)
            for task in pending.values():
                task.cancel()


def checked_digest(path, file):
    """Reuse a worker's result only for an exact match with the file opened by the loader."""
    pending = _digests.get()
    if pending and path in pending:
        result = pending[path].result()
        if result is not None:
            data, digest = result
            if file.read(len(data) + 1) == data:
                return digest
            file.seek(0)
    return None


def _read(path: str) -> Sdf.Layer | None:
    from pxr import Sdf, Tf

    # Sdf keys layers by resolved path AND file format arguments. Holding the
    # ordinary layer here would keep unsaved edits from a closed preview alive.
    # A private key preserves the real path used to resolve relative textures.
    try:
        return Sdf.Layer.FindOrOpen(path, {"ogImport": os.urandom(16).hex()})
    except Tf.ErrorException:
        # A hint may be unused. Report errors only on the normal import path.
        return None


@contextmanager
def prefetch_layer(paths):
    """Bound speculative work to one file and release unused inputs on every exit."""
    from pxr import Sdf

    if _pending.get() is not None:
        yield
        return

    candidates = {}
    for path in paths:
        if path.endswith(".usda") and os.path.isabs(path):
            stamp = _stamp(path)
            if stamp is not None and Sdf.Layer.Find(path) is None:
                candidates[path] = stamp
    if not candidates:
        yield
        return

    path = max(candidates, key=lambda item: candidates[item].size)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            future = pool.submit(_read, path)
        except RuntimeError:
            # Thread creation is optional. The caller can still open the source.
            yield
            return
        pending = {path: _LayerRead(candidates[path], future)}
        token = _pending.set(pending)
        try:
            yield
        finally:
            _pending.reset(token)
            pending.clear()


def open_stage(path: str) -> Usd.Stage:
    """Use a private input once, only for an unchanged, self-contained, unowned layer."""
    from pxr import Sdf, Usd

    pending = _pending.get()
    if pending and path in pending:
        stamp, future = pending.pop(path)
        try:
            layer = future.result()
        except (CancelledError, OSError):
            layer = None
        if (
            layer
            and not layer.dirty
            and layer.realPath == path
            and cast(Sdf.FileFormat, layer.GetFileFormat()).formatId == "usda"
            and not layer.GetCompositionAssetDependencies()
            and not Sdf.Layer.GetMutedLayers()
            and _stamp(path) == stamp
            and Sdf.Layer.Find(path) is None
        ):
            # The private identifier must never enter an enclosing stage cache.
            with Usd.StageCacheContext(Usd.BlockStageCaches):
                return cast(Usd.Stage, Usd.Stage.Open(layer))
    return cast(Usd.Stage, Usd.Stage.Open(path))


def _same_flattened_values(original, reopened):
    """Compare two disposable layers without formatting dense mesh arrays as text."""
    import numpy as np
    from pxr import Sdf, Vt

    paths = []
    original.Traverse(Sdf.Path.absoluteRootPath, paths.append)
    with Sdf.ChangeBlock():
        for path in paths:
            attr = original.GetAttributeAtPath(path)
            if not attr or not attr.HasDefaultValue():
                continue
            value = attr.default
            if not isinstance(value, (Vt.Vec3fArray, Vt.Vec2fArray, Vt.IntArray)):
                continue
            other = reopened.GetAttributeAtPath(path)
            if not other or not other.HasDefaultValue():
                return False
            stored = other.default
            if type(stored) is not type(value) or np.asarray(value).tobytes() != np.asarray(stored).tobytes():
                return False
            # Only remove values we compared. The remaining text includes type
            # names, interpolation, time samples, metadata and relationships.
            attr.ClearDefaultValue()
            other.ClearDefaultValue()
    return original.ExportToString() == reopened.ExportToString()


def _export_verified_crate(stage, path):
    """Try a private binary copy. Crate compression can erase the sign of zero."""
    from pxr import Sdf, Tf

    layer = stage.Flatten()
    try:
        if not layer.Export(path, args={"format": "usdc"}):
            return False
        reopened = Sdf.Layer.OpenAsAnonymous(path)
        return reopened is not None and _same_flattened_values(layer, reopened)
    except Tf.ErrorException:
        # A feature unsupported by the crate writer can still work in USDA.
        return False


def export_reference(stage, target: str, *, binary_copy: bool) -> str:
    """Write a private reference, keeping the original encoding on a lossy round trip."""
    if binary_copy and target.endswith(".usda"):
        binary = os.path.splitext(target)[0] + ".usd"
        # Only publish a verified copy. A sibling with the same stem can belong to another author.
        if not os.path.lexists(binary):
            with tempfile.TemporaryDirectory(dir=os.path.dirname(target)) as folder:
                candidate = os.path.join(folder, os.path.basename(binary))
                if _export_verified_crate(stage, candidate):
                    os.replace(candidate, binary)
                    return binary
    if stage is None or not stage.Export(target):
        raise RuntimeError(f"Could not export USD reference {target}")
    return target


def can_reuse_binary_layer(stage):
    """Only reuse an independent binary layer within the same preparation call."""
    from pxr import Sdf

    layer = stage.GetRootLayer()
    binary = Sdf.FileFormat.FindById("usdc")
    return (
        stage.GetSessionLayer().empty
        and not stage.GetCompositionErrors()
        # Internal references have an empty asset path.
        and not any(layer.GetCompositionAssetDependencies())
        and binary is not None
        and binary.CanRead(layer.realPath)
    )


def flatten_file(source, target, directory):
    from pxr import Usd

    return _flatten(Usd.Stage.Open(source), target, directory)


def _flatten(stage, target, directory):
    from pxr import UsdPhysics

    if directory is not None:
        resolve_asset_paths(stage, directory)
        for prim in stage.Traverse():
            # Even an absent API must get the original explicit removal opinion.
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    return stage.Export(target)


def prepare_layer(source, target, directory, version, early):
    from pxr import Sdf, Usd
    from og_newton_runtime.assets import read_layout

    if Usd.GetVersion() != version:
        return False, None
    if early:
        # A provisional request must not resolve external composition arcs.
        binary = Sdf.FileFormat.FindById("usdc")
        if not binary or not binary.CanRead(source):
            return False, None
        layer = Sdf.Layer.FindOrOpen(source)
        if not layer or any(layer.GetCompositionAssetDependencies()):
            return False, None

    stage = Usd.Stage.Open(source)
    if not stage:
        return False, None
    layout = None
    if early and not stage.GetRootLayer().dirty and stage.GetSessionLayer().empty and not stage.GetCompositionErrors():
        root = stage.GetDefaultPrim()
        if root:
            layout = read_layout(root)
    return _flatten(stage, target, directory), layout
