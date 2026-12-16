# Generated from physics_suite/framework/case.py by tools/sync_to_repo.py; edit the source.
# source sha256: 274f1be30e3fa504
"""Case registry and the Context a case works with.

A case is a function ``run(ctx) -> None`` registered with ``@case(...)``. It builds its scene through ``ctx``,
steps the sim, and fills ``ctx.metrics`` / ``ctx.invariants`` / ``ctx.predicates`` / ``ctx.validity`` / ``ctx.perf``.
It never decides pass/fail: _lib.judge does that from thresholds.yaml.

Phases (TEST_PLAN 4.6b): everything before ``ctx.begin_scoring()`` is setup; ``ctx.check()`` (validity: "the scene is
not what the test meant to build") is only allowed there. After it, physics outcomes are H/G metrics, and failures of
the test apparatus itself (a scripted drive that did not follow its trajectory) are recorded with ``ctx.apparatus()``:
the judge turns each into an H rule, so a broken apparatus is a loud FAIL, never an INVALID that hides the physics.

``NotMeasured(reason)``: the value of a metric that could not be measured (no samples, nothing left in the container).
Helpers return it instead of 0 / {} / None; the judge applies the rule's ``if_not_measured`` policy (default: fail).
Using it as a number raises (TypeError / NotMeasuredError), so a case cannot silently turn it into 0; ``nm["key"]`` and
``nm.get("key", default)`` return the NotMeasured itself (sub-values of something not measured are not measured).
"""

import importlib
import pkgutil
from dataclasses import dataclass, field
from pathlib import Path

CASES = {}


class NotMeasuredError(TypeError):
    """A NotMeasured value was used as a number / container: handle it explicitly (store it as the metric)."""


class NotMeasured:
    """Marker for a metric that could not be measured; serialised in result.json as {"not_measured": reason}."""

    __slots__ = ("reason",)

    def __init__(self, reason):
        object.__setattr__(self, "reason", str(reason))

    def to_json(self):
        return {"not_measured": self.reason}

    def __repr__(self):
        return f"NotMeasured({self.reason!r})"

    def __reduce__(self):  # copy / deepcopy / pickle
        return (NotMeasured, (self.reason,))

    def __eq__(self, other):
        return isinstance(other, NotMeasured) and other.reason == self.reason

    def __hash__(self):
        return hash(("NotMeasured", self.reason))

    def _refuse(self, *_a, **_k):
        raise NotMeasuredError(f"value not measured ({self.reason}); store it as is, or test is_not_measured() first")

    def get(self, _key, _default=None):
        """Sub-values of a not-measured dict-like result (water_level, window_stats) are not measured either."""
        return self

    def __getitem__(self, _key):
        return self

    __bool__ = __float__ = __int__ = __index__ = __len__ = __iter__ = _refuse
    __lt__ = __le__ = __gt__ = __ge__ = _refuse
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __neg__ = _refuse
    __abs__ = __round__ = __pow__ = _refuse

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        self._refuse()

    def __setattr__(self, name, value):
        raise AttributeError("NotMeasured is immutable")


def is_not_measured(v):
    """True for a NotMeasured value, live or as read back from result.json ({"not_measured": reason})."""
    return isinstance(v, NotMeasured) or (isinstance(v, dict) and len(v) == 1 and "not_measured" in v)


def not_measured_reason(v):
    return v.reason if isinstance(v, NotMeasured) else v["not_measured"]


def json_default(o):
    """json.dumps(default=...) for result.json: NotMeasured -> {"not_measured": reason}, anything else -> str."""
    if isinstance(o, NotMeasured):
        return o.to_json()
    return str(o)


def to_jsonable(x):
    """Recursively replace NotMeasured by its JSON form (json's `default` is not called for dict/list members that
    are already JSON types, so the replacement must happen before dumping for nested values)."""
    if isinstance(x, NotMeasured):
        return x.to_json()
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return x


class ScoringPhaseError(RuntimeError):
    """ctx.check() after ctx.begin_scoring(): a physics outcome recorded as validity (TEST_PLAN 4.6b)."""


@dataclass
class CaseSpec:
    id: str
    family: str  # F, C, R, G, M, X, S
    layer: str  # L0..L3
    priority: str  # P0..P2
    requirement: str  # what must hold and why (TEST_PLAN.md section 6)
    defaults: dict
    fn: object
    accepts: tuple = ()  # optional params beyond the defaults (e.g. cloth_<stiffness> overrides read by a helper)


def case(id, family, layer, priority, requirement, defaults=None, accepts=()):
    def deco(fn):
        CASES[id] = CaseSpec(id, family, layer, priority, requirement, dict(defaults or {}), fn, tuple(accepts))
        return fn

    return deco


def load_all_cases():
    import cases as pkg  # physics_suite/cases

    for m in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"cases.{m.name}")
    return CASES


@dataclass
class Context:
    params: dict
    out: Path
    env: object = None
    metrics: dict = field(default_factory=dict)  # G / I level quantities
    invariants: dict = field(default_factory=dict)  # H level quantities
    predicates: dict = field(default_factory=dict)  # BDDL predicate values / statistics
    validity: dict = field(default_factory=dict)  # name -> (ok: bool, detail)
    perf: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)  # geometry, counts, anything useful for debugging
    state_arrays: dict = field(default_factory=dict)  # final state for V1 (saved to state.npz, hashed)
    apparatus_checks: dict = field(default_factory=dict)  # name -> {ok, detail}; judged as H rules (A:<name>)
    scoring_started: bool = False

    def check(self, name, ok, detail=None):
        """Record a validity check (setup only). Any failed check makes the run INVALID (scene problem, not physics).
        Raises ScoringPhaseError after begin_scoring(): use an H/G metric, or apparatus() for the test's own
        machinery."""
        if self.scoring_started:
            raise ScoringPhaseError(
                f"ctx.check({name!r}) after ctx.begin_scoring(): a check computed from the scored physics must be an "
                "H/G metric (thresholds.yaml), or ctx.apparatus() if it checks the test apparatus (TEST_PLAN 4.6b)"
            )
        self.validity[name] = {"ok": bool(ok), "detail": detail}
        return bool(ok)

    def begin_scoring(self):
        """Mark the end of setup: from here on ctx.check() raises. Call it right before the first scored step."""
        self.scoring_started = True
        self.info["scoring_began_after_checks"] = sorted(self.validity)

    def apparatus(self, name, ok, detail=None):
        """Record a check of the test apparatus (scripted drive followed its trajectory, emitter ran, ...). Allowed in
        any phase. The judge adds an H rule `A:<name>` for it: a failure gives FAIL ("test apparatus failed"), so
        it can neither hide as INVALID nor pass silently."""
        self.apparatus_checks[name] = {"ok": bool(ok), "detail": detail}
        return bool(ok)

    @property
    def valid(self):
        return all(v["ok"] for v in self.validity.values())
