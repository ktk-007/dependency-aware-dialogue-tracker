"""Repair of predictable model slips, before validation.

Small language models usually understand the user but write the wrong shape: a missing comparator, a
preference filed under the wrong kind, a change written as 'retract the old one, add a new one'. The engine
repairs those slips from the user's own words and the current graph. Nothing here knows any domain, and every
repair is recorded as a diagnostic, never hidden.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Optional

from .types import Diagnostic, Kind, Op, Proposal, norm, to_number

_COMPARATORS = [("at most", "<="), ("no more than", "<="), ("not more than", "<="), ("up to", "<="),
                ("maximum of", "<="), ("max of", "<="), ("cannot exceed", "<="), ("not exceed", "<="), ("within", "<="),
                ("under", "<"), ("below", "<"), ("less than", "<"), ("fewer than", "<"),
                ("at least", ">="), ("no less than", ">="), ("minimum of", ">="), ("min of", ">="),
                ("over", ">"), ("above", ">"), ("more than", ">"), ("exactly", "==")]


def comparator_from_text(text: str) -> Optional[str]:
    low = (text or "").lower()
    for phrase, comp in sorted(_COMPARATORS, key=lambda x: -len(x[0])):
        if re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", low):
            return comp
    return None


def _words(text) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", str(text or "").lower()) if len(w) > 2}


def _related(a, b) -> bool:
    return bool(_words(a) & _words(b))


_FUNCTION_WORDS = {'and', 'or', 'but', 'for', 'to', 'in', 'is', 'im', 'i', 'the', 'a', 'an', 'with', 'so', 'on', 'at', 'it',
                   'if', 'then', 'we', 'my', 'of', 'as', 'by', 'that', 'this', 'which', 'when', 'please', 'ok', 'only', 'max',
                   'total', 'approx', 'not', 'no', 'yes', 'can', 'be', 'are', 'am', 'will', 'would', 'should', 'also'}


def _converted_value(p: Proposal, said: str) -> bool:
    """The user wrote 'N <unit>' but the proposal carries a different number with the same unit: the model
    converted the value (15 lakhs -> 1500000) and the unit no longer applies."""
    unit = str(p.unit).lower().strip(". ")
    x = to_number(p.bound if p.kind == Kind.CONSTRAINT else p.value)
    if x is None or not unit:
        return False
    seen = [to_number(m.replace(",", "")) for m in re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*" + re.escape(unit), said)]
    seen = [v for v in seen if v is not None]
    return bool(seen) and x not in seen


def _bare_number_without_unit(p: Proposal, said: str) -> bool:
    unit = str(p.unit).lower().strip(". ")
    if unit in said or unit[:4] in said:
        return False
    x = to_number(p.bound if p.kind == Kind.CONSTRAINT else p.value)
    if x is None:
        return False
    digits = f"{int(x):,}" if float(x).is_integer() else str(x)
    for form in {digits, digits.replace(",", ""), f"{int(x)}" if float(x).is_integer() else str(x)}:
        for m in re.finditer(re.escape(form) + r"(?![\d,.]*\d)\s*([a-z%]*)", said):
            if m.group(1) and m.group(1) not in _FUNCTION_WORDS:
                return False          # a word follows the number: the user did give some unit
            return True               # the number appears bare
    return False


_DROP_CUES = ("forget", "drop", "remove", "scrap", "cancel", "never mind", "nevermind", "not considering",
              "no longer", "rule out", "ruled out", "exclude", "withdraw", "retract", "don't want", "do not want", "skip")


def repair(props: list[Proposal], user_text: str, graph, diags: list[Diagnostic], history=()) -> list[Proposal]:
    said = " ".join(list(history) + [user_text]).lower()
    # choosing one option does not withdraw the others (the engine displaces the previous selection by itself):
    # a RETRACT of a decision beside a DECIDE is the model's slip unless the user actually asked to drop it
    if any(q.op == Op.DECIDE for q in props) and not any(c in user_text.lower() for c in _DROP_CUES):
        kept_props = []
        for q in props:
            n = graph.nodes.get(q.target) if q.target else None
            if q.op == Op.RETRACT and q.kind == Kind.DECISION and (n is None or n.kind == Kind.DECISION):
                diags.append(Diagnostic("info", "dropped_spurious_retract",
                                        "Choosing an option does not withdraw the alternatives; RETRACT ignored.", q.raw))
                continue
            kept_props.append(q)
        props = kept_props
    out: list[Proposal] = []
    for p in props:
        # a unit the user never mentioned is the model's guess (a currency, say); drop it when the user typed the
        # number bare ("120,000") and no such unit appears anywhere in what they said
        if p.unit and _converted_value(p, said):
            diags.append(Diagnostic("info", "dropped_converted_unit",
                                    f"The user said the amount in '{p.unit}' but the model converted the number; unit dropped.", p.raw))
            p = dataclasses.replace(p, unit=None)
        if p.unit and _bare_number_without_unit(p, said):
            known = {str(n.unit).lower() for n in graph.nodes.values() if n.unit}
            if str(p.unit).lower() not in known:
                diags.append(Diagnostic("info", "dropped_guessed_unit", f"Unit '{p.unit}' was never said by the user; dropped.", p.raw))
                p = dataclasses.replace(p, unit=None)
        # a constraint without its comparator: take it from what the user wrote
        if p.kind == Kind.CONSTRAINT and p.op in (Op.ADD, Op.REVISE, Op.CORRECT, Op.HYPOTHESIZE):
            comp, bound = p.comparator, p.bound
            if comp is None:
                comp = comparator_from_text(user_text)
            if bound is None and to_number(p.value) is not None:
                bound = to_number(p.value)
            if (comp, bound) != (p.comparator, p.bound):
                diags.append(Diagnostic("info", "repaired_constraint",
                                        f"Constraint completed from the user's words: {comp} {bound}.", p.raw))
                p = dataclasses.replace(p, comparator=comp, bound=bound)
        out.append(p)

    # restating what is already tracked (even as "CONTRADICT") is not news: drop it
    kept: list[Proposal] = []
    for p in out:
        dup = None
        if p.kind == Kind.CONSTRAINT and p.op in (Op.ADD, Op.CONTRADICT, Op.REVISE, Op.CORRECT) and p.bound is not None:
            for n in graph.nodes.values():
                if (n.kind == Kind.CONSTRAINT and n.status.value.upper() in ("ACTIVE",) and n.comparator == p.comparator
                        and n.bound == p.bound and norm(n.attribute) == norm(p.attribute)
                        and (not p.target or p.target == n.id) and norm(n.scope) == norm(p.scope)):
                    dup = n
                    break
        if dup is not None:
            diags.append(Diagnostic("info", "repaired_restatement", f"{p.op.value} restated {dup.id} unchanged; ignored.", p.raw))
            continue
        kept.append(p)
    out = kept

    # "retract the old value, add the new one" for the same thing is one revision
    merged: list[Proposal] = []
    used: set[int] = set()
    for i, p in enumerate(out):
        if i in used:
            continue
        if p.op == Op.RETRACT and p.target and p.target in graph.nodes:
            node = graph.nodes[p.target]
            for j in range(i + 1, len(out)):
                q = out[j]
                if j in used or q.op != Op.ADD or q.kind not in (Kind.FACT, Kind.CONSTRAINT, Kind.ASSUMPTION):
                    continue
                if not (_related(q.attribute, node.attribute) or _related(q.attribute, node.alias)):
                    continue
                new_val = q.bound if q.bound is not None else to_number(q.value)
                if new_val is None:
                    continue
                if node.kind == Kind.CONSTRAINT:
                    rev = dataclasses.replace(q, op=Op.REVISE, kind=Kind.CONSTRAINT, target=node.id,
                                              comparator=q.comparator or node.comparator, bound=new_val,
                                              unit=q.unit or node.unit, aggregate=node.aggregate,
                                              alias=node.alias or q.alias, subject=node.subject)
                else:
                    rev = dataclasses.replace(q, op=Op.REVISE, kind=node.kind, target=node.id)
                diags.append(Diagnostic("info", "repaired_revision",
                                        f"Retract + add of the same item became one revision of {node.id}.", q.raw))
                merged.append(rev)
                used.add(j)
                break
            else:
                merged.append(p)
            continue
        merged.append(p)
    return merged
