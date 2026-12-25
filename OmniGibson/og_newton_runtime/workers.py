"""CPU processes for private USD, mesh and convex hull work within one scene load."""

from concurrent.futures import ThreadPoolExecutor
import os
from queue import SimpleQueue
import subprocess
import sys


# Process startup only pays off for larger scenes. Leave at least half the
# available CPUs for the scene thread, USD composition and the simulator.
_MIN_PARALLEL_ASSETS = 64
_MAX_WORKERS = 3


class AssetWorkers:
    """Share a bounded set of private CPU processes across asset preparation stages."""

    def __init__(self):
        self._processes = {}
        self._idle = SimpleQueue()
        self._executor = None

    def __bool__(self):
        return bool(self._processes)

    def start(self, count: int):
        if self._processes or count < _MIN_PARALLEL_ASSETS or not hasattr(os, "sched_getaffinity"):
            return
        workers = min(_MAX_WORKERS, len(os.sched_getaffinity(0)) // 2)
        if workers < 2:
            return
        from multiprocessing import Pipe

        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            PXR_WORK_THREAD_LIMIT="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        try:
            for _ in range(workers):
                # A private channel avoids inheriting the simulator's interpreter or
                # mixing binary results with diagnostics on stdout and stderr.
                parent, child = Pipe()
                with child:
                    fd = child.fileno()
                    try:
                        proc = subprocess.Popen([sys.executable, __file__, str(fd)], pass_fds=(fd,), env=env)
                    except OSError:
                        parent.close()
                        raise
                self._processes[proc] = parent
                self._idle.put(parent)
            self._executor = ThreadPoolExecutor(max_workers=len(self._processes))
        except OSError:
            self.close()

    def _exchange(self, kind, *args):
        pipe = self._idle.get()
        try:
            pipe.send((kind, args))
            result = pipe.recv()
            if result is None:
                raise RuntimeError(f"Worker could not prepare {kind}")
            return result
        finally:
            self._idle.put(pipe)

    def _submit(self, kind, *args):
        if self._executor is None:
            raise RuntimeError("Asset workers are not running")
        return self._executor.submit(self._exchange, kind, *args)

    def submit_hulls(self, keys):
        return self._submit("hulls", keys)

    def submit_geometry(self, sources):
        return self._submit("geometry", sources)

    def submit_layer(self, source, target, directory, version, early):
        return self._submit("layer", source, target, directory, version, early)

    def close(self):
        """Unblock outstanding calls before closing the local executor."""
        for proc in self._processes:
            if proc.poll() is None:
                proc.kill()
        if self._executor is not None:
            self._executor.shutdown(cancel_futures=True)
            self._executor = None
        for proc, pipe in self._processes.items():
            proc.wait()
            pipe.close()
        self._processes.clear()
        self._idle = SimpleQueue()


def _serve(fd):
    from multiprocessing.connection import Connection
    from og_newton_runtime.geometry import _prepare_object
    from og_newton_runtime.layers import prepare_layer
    from pxr import Usd  # noqa: F401  # Warm USD while the parent constructs scene objects.

    with Connection(fd) as pipe:
        while True:
            try:
                kind, args = pipe.recv()
            except EOFError:
                break
            try:
                if kind == "layer":
                    result = prepare_layer(*args)
                elif kind == "geometry":
                    result = _prepare_object(*args)
                elif kind == "hulls":
                    from newton import ModelBuilder

                    result = ModelBuilder.ImportCache.compute_hulls(*args)
                else:
                    raise ValueError(f"Unknown asset job {kind}")
            except Exception:
                # Failure is local to this speculative job. The ordered reader
                # reports invalid inputs only if the object is still needed.
                result = None
            pipe.send(result)


if __name__ == "__main__":
    _serve(int(sys.argv[1]))
