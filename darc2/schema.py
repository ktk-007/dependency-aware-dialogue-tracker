"""Schema parsing for model output.

Contract (P0 from the project record): every operation a model emits ends up
parsed, mapped through an alias, or explicitly rejected with a reason.
Nothing is ever dropped silently.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .types import Diagnostic, Kind, Op, Proposal, Stage, to_number

OP_ALIASES = {
    "ADD": Op.ADD, "ASSERT": Op.ADD, "CREATE": Op.ADD, "NEW": Op.ADD, "INSERT": Op.ADD, "SET": Op.ADD,
    "REVISE": Op.REVISE, "UPDATE": Op.REVISE, "CHANGE": Op.REVISE, "MODIFY": Op.REVISE, "OVERRIDE": Op.REVISE,
    "CORRECT": Op.CORRECT, "FIX": Op.CORRECT, "AMEND": Op.CORRECT, "CORRECTION": Op.CORRECT,
    "CONTRADICT": Op.CONTRADICT, "CONFLICT": Op.CONTRADICT, "CONTRADICTION": Op.CONTRADICT,
    "RETRACT": Op.RETRACT, "REMOVE": Op.RETRACT, "DELETE": Op.RETRACT, "WITHDRAW": Op.RETRACT,
    "CANCEL": Op.RETRACT, "DROP": Op.RETRACT, "REVOKE": Op.RETRACT,
    "CONFIRM": Op.CONFIRM, "AFFIRM": Op.CONFIRM, "ACKNOWLEDGE": Op.CONFIRM, "VERIFY": Op.CONFIRM, "ADOPT": Op.CONFIRM,
    "DECIDE": Op.DECIDE, "SELECT": Op.DECIDE, "CHOOSE": Op.DECIDE, "PICK": Op.DECIDE, "COMMIT": Op.DECIDE,
    "LINK": Op.LINK, "DEPEND": Op.LINK, "DEPENDS": Op.LINK, "DEPENDS_ON": Op.LINK, "CONNECT": Op.LINK,
    "HYPOTHESIZE": Op.HYPOTHESIZE, "HYPOTHETICAL": Op.HYPOTHESIZE, "HYPOTHESIS": Op.HYPOTHESIZE,
    "PREFER": Op.PREFER, "PREFERENCE": Op.PREFER, "LIKE": Op.PREFER, "DISLIKE": Op.PREFER, "AVOID": Op.PREFER,
    "PRIORITIZE": Op.PREFER, "PRIORITISE": Op.PREFER, "FAVOUR": Op.PREFER, "FAVOR": Op.PREFER,
    "WHAT_IF": Op.HYPOTHESIZE, "WHATIF": Op.HYPOTHESIZE, "SUPPOSE": Op.HYPOTHESIZE, "EXPLORE": Op.HYPOTHESIZE,
}

KIND_ALIASES = {
    "FACT": Kind.FACT, "ENTITY": Kind.FACT, "ATTRIBUTE": Kind.FACT, "CLAIM": Kind.FACT, "STATE": Kind.FACT,
    "ASSUMPTION": Kind.ASSUMPTION, "ASSUME": Kind.ASSUMPTION,
    "CONSTRAINT": Kind.CONSTRAINT, "LIMIT": Kind.CONSTRAINT, "REQUIREMENT": Kind.CONSTRAINT, "RULE": Kind.CONSTRAINT,
    "DECISION": Kind.DECISION, "CHOICE": Kind.DECISION, "OPTION": Kind.DECISION, "PLAN": Kind.DECISION,
}

STAGE_ALIASES = {s.value: s for s in Stage}
STAGE_ALIASES.update({"CONSIDER": Stage.CONSIDERED, "CHOSEN": Stage.SELECTED, "SELECT": Stage.SELECTED,
                      "FINAL": Stage.COMMITTED, "FINALIZED": Stage.COMMITTED, "REJECTED": Stage.WITHDRAWN,
                      "CANCELLED": Stage.WITHDRAWN, "OPTION": Stage.CONSIDERED})

COMPARATORS = {
    "<=": "<=", "≤": "<=", "=<": "<=", "max": "<=", "at most": "<=", "no more than": "<=", "up to": "<=",
    "within": "<=", "under": "<=", "below": "<", "<": "<", "less than": "<",
    ">=": ">=", "≥": ">=", "=>": ">=", "min": ">=", "at least": ">=", "no less than": ">=",
    ">": ">", "above": ">", "over": ">", "more than": ">", "greater than": ">",
    "==": "==", "=": "==", "exactly": "==", "equals": "==", "equal": "==",
}

SUBJECT_KEYS = ("subject", "entity", "owner")
ATTR_KEYS = ("attribute", "attr", "slot", "property", "name", "label", "key")


def _extract_json(text: str) -> Any:
    """Parse the first JSON value in free-form model output."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON value found")


def _first(d: dict, keys) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _split_number_unit(value: Any, unit: Any):
    """'5,000 dollars' -> (5000.0, 'dollars'); keeps non-numeric values as strings."""
    if isinstance(value, str):
        m = re.fullmatch(r"\s*[$€₹]?\s*(-?[\d,]+(?:\.\d+)?)\s*([A-Za-z%°/]+(?: [A-Za-z]+)?)?\s*", value)
        if m:
            num = float(m.group(1).replace(",", ""))
            return (int(num) if num.is_integer() else num), (unit or m.group(2))
    n = to_number(value)
    if n is not None:
        return (int(n) if float(n).is_integer() else n), unit
    return value, unit


def parse_operations(raw: Any) -> tuple[list[Proposal], list[Diagnostic]]:
    diags: list[Diagnostic] = []
    obj = raw
    if isinstance(raw, str):
        try:
            obj = _extract_json(raw)
        except ValueError:
            diags.append(Diagnostic("reject", "unparseable_output",
                                    "Model output contained no parseable JSON; nothing was applied.", raw[:500]))
            return [], diags
    if isinstance(obj, dict):
        for k in ("operations", "ops", "updates", "state_updates"):
            if k in obj and isinstance(obj[k], list):
                obj = obj[k]
                break
        else:
            obj = [obj] if ("op" in obj or "operation" in obj) else []
            if not obj:
                diags.append(Diagnostic("reject", "no_operations_key",
                                        "JSON object had no operations list.", raw if not isinstance(raw, str) else raw[:300]))
    if not isinstance(obj, list):
        if not diags:
            diags.append(Diagnostic("reject", "bad_shape", "Expected a list of operations.", str(obj)[:300]))
        return [], diags

    out: list[Proposal] = []
    for item in obj:
        if not isinstance(item, dict):
            diags.append(Diagnostic("reject", "operation_not_object", "Operation was not a JSON object.", item))
            continue
        op_raw = str(_first(item, ("op", "operation", "action", "type")) or "").strip()
        key = re.sub(r"[\s-]+", "_", op_raw.upper())
        if not key:
            diags.append(Diagnostic("reject", "missing_op", "Operation had no 'op' field.", item))
            continue
        op = OP_ALIASES.get(key)
        if op is None:
            diags.append(Diagnostic("reject", "unknown_op", f"Unsupported operation '{op_raw}'.", item))
            continue
        if key != op.value:
            diags.append(Diagnostic("info", "op_alias", f"Operation '{op_raw}' mapped to {op.value}.", item))

        kind_raw = str(_first(item, ("kind", "node_type", "category", "role")) or "").strip().upper()
        if kind_raw in ("PREFER", "PREFERENCE", "LIKE", "DISLIKE", "PREFERENCES") and op != Op.PREFER:
            diags.append(Diagnostic("info", "kind_is_preference", f"'{kind_raw}' is a preference; op set to PREFER.", item))
            op = Op.PREFER
            kind_raw = "FACT"
        kind = KIND_ALIASES.get(kind_raw)
        if kind is None:
            if kind_raw:
                diags.append(Diagnostic("warn", "unknown_kind", f"Unknown kind '{kind_raw}', using FACT.", item))
            kind = Kind.FACT

        subject = _first(item, SUBJECT_KEYS)
        attribute = _first(item, ATTR_KEYS)
        value, unit = _split_number_unit(item.get("value"), item.get("unit"))

        comp = item.get("comparator", item.get("operator", item.get("relation_op")))
        if comp is not None:
            c = COMPARATORS.get(str(comp).strip().lower())
            if c is None:
                diags.append(Diagnostic("warn", "unknown_comparator", f"Unknown comparator '{comp}'.", item))
            comp = c
        bound = item.get("bound", item.get("limit", item.get("threshold")))
        bnum = to_number(bound) if bound is not None else None
        if kind == Kind.CONSTRAINT and bnum is None and comp and value is not None:
            bnum, _u = _split_number_unit(value, unit)
            bnum = to_number(bnum)

        stage = None
        s_raw = item.get("stage", item.get("status"))
        if s_raw:
            stage = STAGE_ALIASES.get(re.sub(r"[\s-]+", "_", str(s_raw).upper()))
            if stage is None and kind == Kind.DECISION:
                diags.append(Diagnostic("warn", "unknown_stage", f"Unknown stage '{s_raw}'.", item))
        if op == Op.DECIDE and stage is None:
            stage = Stage.SELECTED

        if op == Op.LINK and str(item.get("relation", "")).lower() in ("conflicts_with", "conflict", "incompatible", "excludes"):
            item = {**item, "conflicts_with": item.get("conflicts_with") or item.get("with") or item.get("to") or item.get("depends_on")}
            item.pop("depends_on", None)
        deps = item.get("depends_on", item.get("dependencies", item.get("because_of", [])))
        if isinstance(deps, (str, int)):
            deps = [deps]
        if not isinstance(deps, list):
            deps = []

        conf = item.get("conflicts_with", item.get("incompatible_with", item.get("excludes", [])))
        if isinstance(conf, (str, int)):
            conf = [conf]
        if not isinstance(conf, list):
            conf = []
        scope = item.get("scope", item.get("valid_for", item.get("temporary_for", item.get("condition", item.get("applies_when")))))
        scope = str(scope).strip() if scope not in (None, "", False) else None

        pol = str(item.get("polarity", "") or "").lower()
        if pol in ("negative", "dislike", "avoid", "neg", "-", "against"):
            pol = "negative"
        elif pol in ("positive", "like", "prefer", "pos", "+", "favour", "favor"):
            pol = "positive"
        else:
            pol = "negative" if key in ("DISLIKE", "AVOID") else "positive"
        ptype = str(item.get("preference_type", item.get("pref_type", "")) or "explicit").lower()
        ptype = ptype if ptype in ("explicit", "inferred") else "explicit"
        prio = str(item.get("priority", item.get("strength", "")) or "medium").lower()
        prio = prio if prio in ("low", "medium", "high") else {"strong": "high", "weak": "low"}.get(prio, "medium")
        tw = item.get("tradeoff_with", item.get("trade_off_with", []))
        if isinstance(tw, (str, int)):
            tw = [tw]
        if not isinstance(tw, list):
            tw = []

        agg = str(item.get("aggregate", "none") or "none").lower()
        if agg not in ("none", "sum", "count"):
            diags.append(Diagnostic("warn", "unknown_aggregate", f"Unknown aggregate '{agg}'.", item))
            agg = "none"

        excl = item.get("exclusive")
        p = Proposal(
            op=op, kind=kind, subject=str(subject) if subject else "_",
            attribute=str(attribute) if attribute else "",
            value=value, unit=unit,
            target=str(item["target"]) if item.get("target") else None,
            depends_on=[str(d) for d in deps], group=(str(item["group"]) if item.get("group") else None),
            exclusive=excl if isinstance(excl, bool) else None,
            stage=stage, comparator=comp, bound=bnum, aggregate=agg,
            hypothetical=bool(item.get("hypothetical", False)) or op == Op.HYPOTHESIZE,
            evidence=str(item.get("evidence", item.get("quote", "")) or ""),
            certainty=(lambda c: float(c) if to_number(c) is not None else 1.0)(item.get("certainty", item.get("confidence", 1.0)) or 1.0),
            polarity=pol, ptype=ptype, priority=prio, tradeoff_with=[str(x) for x in tw],
            scope=scope, alias=(str(item["alias"]).strip() if item.get("alias") else None), conflicts_with=[str(c) for c in conf],
            raw=item,
        )
        out.append(p)
    return out, diags
