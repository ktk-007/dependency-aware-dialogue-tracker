"""Core typed model for DARC V2. Domain-neutral: nothing here names a domain."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional


class Kind(str, Enum):
    FACT = "FACT"
    ASSUMPTION = "ASSUMPTION"
    CONSTRAINT = "CONSTRAINT"
    DECISION = "DECISION"


class Status(str, Enum):
    ACTIVE = "ACTIVE"
    DISPUTED = "DISPUTED"          # incompatible claims preserved side by side
    RETRACTED = "RETRACTED"
    HYPOTHETICAL = "HYPOTHETICAL"  # explored, never part of committed state


class Stage(str, Enum):
    MENTIONED = "MENTIONED"
    CONSIDERED = "CONSIDERED"
    PROPOSED = "PROPOSED"
    SELECTED = "SELECTED"
    CONFIRMED = "CONFIRMED"
    COMMITTED = "COMMITTED"
    WITHDRAWN = "WITHDRAWN"


STAGE_ORDER = [Stage.MENTIONED, Stage.CONSIDERED, Stage.PROPOSED,
               Stage.SELECTED, Stage.CONFIRMED, Stage.COMMITTED]
SELECTED_STAGES = {Stage.SELECTED, Stage.CONFIRMED, Stage.COMMITTED}


class Op(str, Enum):
    ADD = "ADD"
    REVISE = "REVISE"          # same claim, new current value (history kept)
    CORRECT = "CORRECT"        # previous value declared wrong
    CONTRADICT = "CONTRADICT"  # incompatible claims coexist, neither overwrites
    RETRACT = "RETRACT"
    CONFIRM = "CONFIRM"        # affirm / acknowledge upstream / adopt hypothetical
    DECIDE = "DECIDE"          # move a decision through its lifecycle
    LINK = "LINK"
    HYPOTHESIZE = "HYPOTHESIZE"
    PREFER = "PREFER"          # a like / dislike / priority: Preference State, never a fact or a constraint


_ARTICLES = {"the", "a", "an", "our", "my", "your", "their", "its"}


def norm(text: Any) -> str:
    """Canonical identity form: case, punctuation, articles, trivial plurals."""
    if text is None:
        return ""
    t = re.sub(r"[^a-z0-9 ._-]", " ", str(text).lower())
    all_toks = t.split()
    toks = [w for w in all_toks if w not in _ARTICLES] or all_toks   # keep "A" if that is all there is
    out = []
    for w in toks:
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return " ".join(out)


def fmt_num(x) -> str:
    """1500000 -> '1,500,000' (never '1.5e+06')."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return str(x)
    return f"{int(f):,}" if f.is_integer() else f"{f:,.6g}"


def same_entity(a: Any, b: Any) -> bool:
    """'Acme' and 'Acme widget' name the same thing; 'Acme' and 'Acme dock' might not, so only a leading
    match with at most two extra words counts."""
    na, nb = norm(a).split(), norm(b).split()
    if not na or not nb:
        return False
    if na == nb:
        return True
    short, long_ = (na, nb) if len(na) <= len(nb) else (nb, na)
    return long_[: len(short)] == short and len(long_) - len(short) <= 2 and len(short) >= 1


def to_number(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace(",", "").replace("$", "").replace("€", "").replace("₹", "")
        m = re.fullmatch(r"-?\d+(\.\d+)?", s)
        if m:
            return float(s)
    return None


def same_value(a: Any, b: Any) -> bool:
    na, nb = to_number(a), to_number(b)
    if na is not None and nb is not None:
        return abs(na - nb) < 1e-9
    return norm(a) == norm(b)


@dataclass
class Version:
    turn: int
    value: Any
    unit: Optional[str]
    op: str
    reason: str = ""
    wrong: bool = False  # True when later declared erroneous by CORRECT


@dataclass
class Node:
    id: str
    kind: Kind
    subject: str
    attribute: str
    value: Any = None
    unit: Optional[str] = None
    status: Status = Status.ACTIVE
    stage: Optional[Stage] = None          # decisions only
    group: Optional[str] = None            # alternatives group (decisions)
    exclusive: bool = True
    comparator: Optional[str] = None       # constraints only
    bound: Optional[float] = None
    aggregate: str = "none"                # none | sum | count
    version: int = 1
    created_turn: int = 0
    evidence: str = ""
    certainty: float = 1.0
    alias: Optional[str] = None            # human name for a combined limit, e.g. "budget"
    scope: Optional[str] = None            # "this weekend", "for now": a temporary value that coexists with the base one
    history: list = field(default_factory=list)

    @property
    def label(self) -> str:
        s = "" if self.subject in ("", "_") else f"{self.subject} · "
        sc = f" [{self.scope}]" if self.scope else ""
        if self.kind == Kind.CONSTRAINT:
            agg = {"sum": "total ", "count": "count of "}.get(self.aggregate, "")
            attr = (self.alias or "amounts") if self.attribute.strip() == "*" else self.attribute
            if self.attribute.strip() == "*" and self.alias:
                agg = ""
            return f"{s}{agg}{attr} {self.comparator} {fmt_num(self.bound)}{(' ' + self.unit) if self.unit else ''}{sc}"
        if self.kind == Kind.DECISION:
            return f"{self.attribute} → {self.value}"
        u = f" {self.unit}" if self.unit else ""
        return f"{s}{self.attribute} = {self.value}{u}{sc}"

    def key(self) -> tuple:
        base = (norm(self.subject) or "_", norm(self.attribute))
        if self.kind == Kind.DECISION:
            return base + (norm(self.value),)
        return base


@dataclass
class Edge:
    src: str                 # upstream
    dst: str                 # dependent
    relation: str = "depends_on"
    evidence: str = ""
    seen_version: int = 1    # upstream version the dependent last acknowledged
    ack_dead: bool = False   # dependent acknowledged upstream being retracted


@dataclass
class Proposal:
    """One operation as proposed by a language model, after schema parsing."""
    op: Op
    kind: Kind = Kind.FACT
    subject: str = "_"
    attribute: str = ""
    value: Any = None
    unit: Optional[str] = None
    target: Optional[str] = None
    depends_on: list = field(default_factory=list)
    group: Optional[str] = None
    exclusive: Optional[bool] = None
    stage: Optional[Stage] = None
    comparator: Optional[str] = None
    bound: Optional[float] = None
    aggregate: str = "none"
    hypothetical: bool = False
    evidence: str = ""
    certainty: float = 1.0
    scope: Optional[str] = None
    alias: Optional[str] = None
    polarity: str = "positive"            # preferences
    ptype: str = "explicit"
    priority: str = "medium"
    tradeoff_with: list = field(default_factory=list)
    conflicts_with: list = field(default_factory=list)   # ids / "subject.attribute" this item cannot coexist with
    raw: dict = field(default_factory=dict)


@dataclass
class Diagnostic:
    level: str   # info | warn | reject
    code: str
    message: str
    raw: Any = None


@dataclass
class Event:
    id: int
    turn: int
    op: str
    node_id: Optional[str]
    before: Any
    after: Any
    note: str = ""
    source: str = "model"   # model | classifier | engine


def jsonable(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "__dataclass_fields__"):
        return {k: jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    return obj
