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


def repair(props: list[Proposal], user_text: str, graph, diags: list[Diagnostic]) -> list[Proposal]:
    out: list[Proposal] = []
    for p in props:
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
