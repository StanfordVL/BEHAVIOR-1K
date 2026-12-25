"""Publish private USD references in the order requested by the scene thread."""

from __future__ import annotations

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import os
import tempfile

from .layers import PREFETCH_BUDGET_BYTES, flatten_file
from .workers import AssetWorkers


@dataclass(frozen=True, slots=True)
class LayerJob:
    """Keep a worker result with the exact input used for synchronous recovery."""

    source: str
    directory: str | None
    partial: str
    future: Future | None

    def result(self):
        if self.future is not None:
            with suppress(CancelledError, EOFError, OSError, RuntimeError):
                return self.future.result()
        return False, None


class LayerExports:
    """The scene owns the workers and every pending layer until publication or cancellation."""

    def __init__(self):
        self.workers = AssetWorkers()
        # Objects in one ordered span may share an unpublished reference.
        self.pending_references = {}
        self._jobs: dict[str, LayerJob] = {}
        self._early = None
        self._finished = False

    def __bool__(self):
        return bool(self.workers) and not self._finished

    def __contains__(self, target):
        return target in self._jobs

    def _send(self, source, partial, directory, version, *, early=False):
        try:
            future = self.workers.submit_layer(source, partial, directory, version, early)
        except (OSError, RuntimeError):
            # A failed thread start leaves this layer for ordered export.
            future = None
        return LayerJob(source, directory, partial, future)

    @contextmanager
    def prepare(self, sources, decrypt, tempdir, *, budget=PREFETCH_BUDGET_BYTES):
        """Start private exports during background setup, before any scene edits to these assets."""
        from pxr import Usd

        version = Usd.GetVersion()
        with tempfile.TemporaryDirectory(dir=tempdir) as folder:

            def send(source, basename):
                # Only this single producer owns the byte budget and temporary inputs.
                nonlocal budget
                try:
                    size = os.path.getsize(source)
                    if size > budget or not os.path.isfile(source):
                        return None
                    path = os.path.join(tempfile.mkdtemp(dir=folder), basename)
                    decrypt(source, path)
                except Exception:
                    # The ordered loader owns input validation and reporting.
                    return None
                partial = path + ".partial.usd"
                budget -= size
                return self._send(path, partial, os.path.dirname(source), version, early=True)

            try:
                self._early = {}
                with ThreadPoolExecutor(max_workers=1) as pool:
                    for source, basename in sources:
                        try:
                            self._early[os.path.dirname(source), basename] = pool.submit(send, source, basename)
                        except RuntimeError:
                            break
                    yield
            finally:
                self._early = None
                self.close()

    def _prepared(self, source, directory, *, require_layout=False):
        """Consume one authenticated preview. Never wait just to avoid a stage open."""
        if self._early is None or directory is None:
            return None
        key = directory, os.path.basename(source)
        pending = self._early.get(key)
        if pending is None or (require_layout and not pending.done()):
            return None
        try:
            job = pending.result()
        except (CancelledError, OSError, RuntimeError):
            job = None
        if job is None:
            self._early.pop(key)
            return None

        layout = None
        if require_layout:
            if job.future is None or not job.future.done():
                return None
            success, layout = job.result()
            if not success or layout is None:
                return None

        # The foreground loader has independently authenticated the current
        # bytes, including any key change. A mismatch discards this preview.
        self._early.pop(key)
        with suppress(OSError), open(job.source, "rb") as first, open(source, "rb") as actual:
            if first.read() == actual.read():
                return layout, job
        return None

    def take_layout(self, source, directory):
        """Use a ready layout only for a byte-identical live input."""
        return self._prepared(source, directory, require_layout=True)

    def submit(self, stage, target: str, *, directory=None, prepared: LayerJob | None = None):
        from pxr import Usd

        if prepared is not None:
            self._jobs[target] = prepared
            return True

        layer = stage.GetRootLayer()
        if directory is None:
            stage.Save()
            if layer.dirty:
                return False
        elif layer.dirty:
            raise RuntimeError("Private source changed before layer preparation")

        preview = self._prepared(layer.realPath, directory)
        self._jobs[target] = (
            preview[1]
            if preview is not None
            else self._send(layer.realPath, target + ".partial.usd", directory, Usd.GetVersion())
        )
        return True

    def finish(self, *, final=True):
        """Publish the current span before a custom prebuild or the end of the scene."""
        for target, job in tuple(self._jobs.items()):
            success, _ = job.result()
            if success and os.path.isfile(job.partial):
                os.replace(job.partial, target)
            else:
                # Keep failed partial files private until a complete fallback is ready.
                with tempfile.TemporaryDirectory(dir=os.path.dirname(target)) as folder:
                    output = os.path.join(folder, os.path.basename(target))
                    if not flatten_file(job.source, output, job.directory):
                        raise RuntimeError(f"Failed to flatten private USD layer {job.source}")
                    os.replace(output, target)
            del self._jobs[target]
        self.pending_references.clear()
        self._finished = final

    def close(self):
        """Unblock in-flight calls before releasing private files, also on cancellation."""
        if self._early is not None:
            wait(future for future in self._early.values() if not future.done())
        self.workers.close()
        self.pending_references.clear()
        self._jobs.clear()
        self._finished = False
