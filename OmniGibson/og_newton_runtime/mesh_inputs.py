"""Local mesh data owned by one environment load."""

from itertools import chain

# Cap host copies across the first two builds. Bound per-mesh metadata separately.
_BUFFER_BUDGET_BYTES = 64 << 20
_MAX_ENTRIES = 8192


class SceneMeshInputs:
    """Hand off local mesh buffers between the first two builds of one live stage.

    USD notices invalidate a mesh on direct edits, subtree edits (including
    new subsets), and ancestor resyncs. Inherited transforms and materials
    are read by the importer on both builds. No handles from a model survive.
    """

    def __init__(self, max_bytes=_BUFFER_BUDGET_BYTES, max_entries=_MAX_ENTRIES):
        self._remaining = max_bytes
        self._max_entries = max_entries
        self._records = {}
        self._stage = None
        self._listener = None
        self._builds = 0
        self._edited = set()
        self._resynced = set()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._close()

    def _close(self):
        if self._listener is not None:
            self._listener.Revoke()
        self._listener = None
        self._stage = None
        self._records.clear()
        self._edited.clear()
        self._resynced.clear()

    def begin_build(self, stage):
        from pxr import Usd

        self._builds += 1
        if self._builds == 1 and hasattr(Usd.Notice.ObjectsChanged, "GetResolvedAssetPathsResyncedPaths"):
            self._stage = stage
            notice = Usd.Notice.ObjectsChanged
            self._listener = notice.Register(notice, self._on_change, stage)
        if self._listener is None or self._stage != stage or self._builds > 2:
            self._close()
            return None
        return self

    def _on_change(self, notice, stage):
        for path in chain(
            notice.GetResyncedPaths(),
            notice.GetChangedInfoOnlyPaths(),
            notice.GetResolvedAssetPathsResyncedPaths(),
        ):
            if path.IsAbsoluteRootPath():
                self._records.clear()
                continue
            # A property on an ancestor can change its world transform, but
            # cannot replace a mesh's authored local points or topology.
            if path.IsPrimPath():
                self._resynced.add(path)
            owner = path.GetPrimPath()
            if owner not in self._edited:
                self._edited.update(owner.GetPrefixes())

    def remember(self, prim, variant, *arrays):
        """Keep private arrays without retaining the live mesh."""
        if self._builds != 1 or len(self._records) >= self._max_entries:
            return
        if prim.IsInstanceProxy() or prim.IsInstance() or prim.IsInPrototype() or prim.GetStage() != self._stage:
            return
        size = sum(a.nbytes for a in arrays if a is not None)
        key = (prim.GetPath(), variant)
        if size <= self._remaining and key not in self._records:
            saved = tuple(a.copy() if a is not None else None for a in arrays)
            self._records[key] = saved
            self._remaining -= size

    def take(self, prim, variant):
        """Consume a matching record at most once. Any doubt falls back to USD."""
        if self._builds != 2 or prim.GetStage() != self._stage:
            return None
        path = prim.GetPath()
        saved = self._records.pop((path, variant), None)
        if saved is None or path in self._edited or not self._resynced.isdisjoint(path.GetPrefixes()):
            return None
        return saved
