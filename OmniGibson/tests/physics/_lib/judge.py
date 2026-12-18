# Generated from physics_suite/framework/judge.py by tools/sync_to_repo.py; edit the source.
# source sha256: d1d9bfd9375de9a0
"""thresholds.yaml -> per-rule results -> verdict.

Rule: {id, level: H|G|I, metric: "<section>.<key>[.<subkey>]", op: <= >= == < > in, value, why}
  optional: `when: {param: value}` (only for runs with these params), `backend: newton|physx`,
            `if_not_measured: fail|info` (default fail; see NOT_MEASURED below).
A case entry may list `xfail: {rule_id: reason}` (strict: an xfail rule that passes makes the verdict XPASS).

Verdict precedence: FAIL(H) > ERROR > INVALID > FAIL > NOT_MEASURED > XPASS > XFAIL > PASS > UNJUDGED.
  - A failed H rule (NaN, explosion, count drift, test apparatus failed) is FAIL even if the case then crashed, a
    gating metric is missing or a validity check failed: a blow-up usually breaks everything after it, and must not
    hide as ERROR or INVALID. H rules cannot be xfailed.
  - A gating rule (H/G) whose metric is absent from the result (or None), or whose `when` names a param the run
    doesn't have, is a bug in the test: verdict ERROR (rule reported with `missing: true`), never XFAIL.
  - NOT_MEASURED: the case stored _lib.NotMeasured(reason) (in result.json {"not_measured": reason}) for a
    gating metric. `if_not_measured: fail` (default): the rule fails ("nothing left to measure" is itself the physics
    failure, e.g. all water left the pot; xfail applies as for any failure). `if_not_measured: info`: the rule is
    reported but does not gate; if nothing else decided the run, the verdict is NOT_MEASURED (not PASS / UNJUDGED).
  - `when` values compare numerically with a tolerance (0.3 == 0.30000001, 1 == 1.0).
  - A run with no applicable G rule is UNJUDGED (not PASS): only sanity (H) or informational metrics were checked.
  - Every ctx.apparatus(name, ok) record becomes an implicit H rule `A:<name>` (metric apparatus.<name>.ok == true).
"""

import operator
from pathlib import Path

import yaml

from _lib.case import is_not_measured, not_measured_reason

OPS = {"<=": operator.le, ">=": operator.ge, "==": operator.eq, "<": operator.lt, ">": operator.gt}
LEVELS = ("H", "G", "I")
BACKENDS = ("newton", "physx")
RULE_KEYS = {"id", "level", "metric", "op", "value", "why", "when", "backend", "if_not_measured", "note", "unit"}
_ABSENT = object()


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate mapping keys (PyYAML silently keeps the last one)."""


def _construct_mapping(loader, node, deep=False):
    keys = set()
    for k, _ in node.value:
        key = loader.construct_object(k, deep=deep)
        if key in keys:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", k.start_mark)
        keys.add(key)
    return loader.construct_mapping(node, deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def load(path):
    return yaml.load(Path(path).read_text(), Loader=_UniqueKeyLoader)


def validate(thresholds):
    """Schema problems of a thresholds dict (list of strings; empty = ok). Run by tools/check_plans.py."""
    out = []
    for case_id, entry in (thresholds.get("cases") or {}).items():
        ids = set()
        for r in entry.get("rules", []):
            rid = r.get("id")
            where = f"{case_id}/{rid}"
            if rid in ids:
                out.append(f"{where}: duplicate rule id")
            ids.add(rid)
            unknown = set(r) - RULE_KEYS
            if unknown:
                out.append(f"{where}: unknown rule keys {sorted(unknown)}")
            if r.get("level") not in LEVELS:
                out.append(f"{where}: level {r.get('level')!r} not in {LEVELS}")
            if "metric" not in r:
                out.append(f"{where}: no metric")
            if r.get("level") in ("H", "G"):
                if r.get("op") not in (*OPS, "in"):
                    out.append(f"{where}: gating rule with op {r.get('op')!r}")
                if r.get("op") == "in" and not (isinstance(r.get("value"), list) and len(r["value"]) == 2):
                    out.append(f"{where}: op 'in' needs value [lo, hi]")
            if r.get("backend") is not None and r["backend"] not in BACKENDS:
                out.append(f"{where}: backend {r['backend']!r} not in {BACKENDS}")
            if r.get("if_not_measured", "fail") not in ("fail", "info"):
                out.append(f"{where}: if_not_measured must be fail|info")
        for xid in entry.get("xfail") or {}:
            rules = [r for r in entry.get("rules", []) if r.get("id") == xid]
            if not rules:
                out.append(f"{case_id}: xfail {xid!r} names no rule")
            elif rules[0].get("level") != "G":
                out.append(
                    f"{case_id}: xfail {xid!r} is on a {rules[0].get('level')} rule (only G rules can be xfailed)"
                )
    return out


def _get(result, dotted):
    """Value at a dotted path; _ABSENT if a key is missing. A NotMeasured met on the way is returned as is (the whole
    subtree was not measured)."""
    cur = result
    for k in dotted.split("."):
        if is_not_measured(cur):
            return cur
        if not isinstance(cur, dict) or k not in cur:
            return _ABSENT
        cur = cur[k]
    return cur


def _same(a, b):
    """Equality for `when` filters, tolerant to float noise and int/float (0.3 vs 0.30000001, 1 vs 1.0)."""
    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(a)), abs(float(b)))
    return a == b


def applicable(rule, params, backend):
    """None if the rule applies to a run with @params on @backend, else why not ('backend', 'when', or
    'absent:<keys>' when `when` names params the run doesn't have)."""
    if rule.get("backend") and rule["backend"] != backend:
        return "backend"
    when = rule.get("when") or {}
    absent = [k for k in when if k not in params]
    if absent:
        return f"absent:{absent}"
    if any(not _same(params.get(k), v) for k, v in when.items()):
        return "when"
    return None


def _compare(op, val, ref):
    """NaN fails every op (Python's comparisons with NaN are False)."""
    if op == "in":
        return ref[0] <= val <= ref[1]
    return bool(OPS[op](val, ref))


def judge(case_id, result, thresholds):
    entry = (thresholds.get("cases") or {}).get(case_id) or {}
    xfail = entry.get("xfail") or {}
    params, backend = result.get("params", {}), result.get("backend")
    rules = list(entry.get("rules", []))
    for name in result.get("apparatus") or {}:
        rules.append(
            {
                "id": f"A:{name}",
                "level": "H",
                "metric": f"apparatus.{name}.ok",
                "op": "==",
                "value": True,
                "why": "test apparatus check (ctx.apparatus): the test's own machinery failed, not physics",
            }
        )
    rules_out = []
    for r in rules:
        why_not = applicable(r, params, backend)
        if why_not and why_not.startswith("absent:"):  # a typo or renamed param would silently skip the rule
            rules_out.append(
                {
                    **r,
                    "observed": None,
                    "passed": False,
                    "missing": True,
                    "xfail": None,
                    "problem": f"when-keys not in params: {why_not[7:]}",
                }
            )
            continue
        if why_not:
            continue
        val = _get(result, r["metric"])
        if r["level"] == "I":
            rules_out.append({**r, "observed": None if val is _ABSENT else val, "passed": None})
            continue
        if "op" not in r:
            rules_out.append(
                {
                    **r,
                    "observed": None,
                    "passed": False,
                    "missing": True,
                    "xfail": None,
                    "problem": "gating rule without op",
                }
            )
            continue
        if val is _ABSENT or val is None:
            rules_out.append(
                {
                    **r,
                    "observed": None,
                    "passed": False,
                    "missing": True,
                    "xfail": None,
                    "problem": "metric absent"
                    if val is _ABSENT
                    else "metric is None (store _lib.NotMeasured(reason) when there is nothing to measure)",
                }
            )
            continue
        if is_not_measured(val):
            obs = {"not_measured": not_measured_reason(val)}
            if r.get("if_not_measured", "fail") == "info":
                rules_out.append({**r, "observed": obs, "passed": None, "not_measured": True})
            else:
                rules_out.append(
                    {
                        **r,
                        "observed": obs,
                        "passed": False,
                        "not_measured": True,
                        "xfail": xfail.get(r["id"]) if r["level"] == "G" else None,
                    }
                )
            continue
        try:
            passed = _compare(r["op"], val, r["value"])
        except TypeError as e:
            rules_out.append(
                {
                    **r,
                    "observed": val,
                    "passed": False,
                    "missing": True,
                    "xfail": None,
                    "problem": f"cannot compare: {e}",
                }
            )
            continue
        rules_out.append(
            {**r, "observed": val, "passed": passed, "xfail": xfail.get(r["id"]) if r["level"] == "G" else None}
        )
    return _verdict(result, rules_out), rules_out, thresholds.get("version")


def _verdict(result, rules_out):
    hard = [x for x in rules_out if x["passed"] is not None]
    h_fail = [x for x in hard if x["level"] == "H" and not x["passed"] and not x.get("missing")]
    missing = [x for x in hard if x.get("missing")]
    if h_fail:
        return "FAIL"
    if result.get("error") or missing:  # a missing gating metric is a bug in the test, not a physics result
        return "ERROR"
    if not all(v["ok"] for v in (result.get("validity") or {}).values()):
        return "INVALID"
    gating = [x for x in hard if x["level"] == "G"]
    nm_info = [x for x in rules_out if x.get("not_measured") and x["passed"] is None and x["level"] in ("H", "G")]
    real_fail = [x for x in hard if not x["passed"] and not x.get("xfail")]
    if real_fail:
        return "FAIL"
    if not gating:
        if nm_info:
            return "NOT_MEASURED"  # the only requirement(s) could not be measured

        return "UNJUDGED"  # H rules only guard sanity (NaN, counts); PASS needs an applicable requirement (G) rule
    if [x for x in hard if x["passed"] and x.get("xfail")]:
        return "XPASS"
    if [x for x in hard if not x["passed"] and x.get("xfail")]:
        return "XFAIL"
    return "PASS"
