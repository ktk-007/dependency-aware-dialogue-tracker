"""JSON schema for the operations the language model or extractor outputs."""
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field


class BudgetTotalSpec(BaseModel):
    type: Literal["budget_total"]
    budget_id: str


class AllowedValuesSpec(BaseModel):
    type: Literal["allowed_values"]
    source_id: str
    allowed: list[str | int | float]


class ExclusiveSpec(BaseModel):
    type: Literal["exclusive_with"]
    other_ids: list[str]


class MinValueSpec(BaseModel):
    type: Literal["min_value"]
    source_id: str


ConstraintSpec = Annotated[
    Union[BudgetTotalSpec, AllowedValuesSpec, ExclusiveSpec, MinValueSpec],
    Field(discriminator="type"),
]


class AddAssumption(BaseModel):
    op: Literal["ADD_ASSUMPTION"]
    id: str
    label: str
    value: Any = None
    status: str = "active"
    modality: str = "committed"
    event_type: str = "ADDITION"
    semantic_class: str = ""
    valid_time: str = "current"
    provenance: str = ""
    unit: str = ""


class AddDecision(BaseModel):
    op: Literal["ADD_DECISION"]
    id: str
    label: str
    value: Any = None
    depends_on: list[str] = Field(default_factory=list)
    constraints: list[ConstraintSpec] = Field(default_factory=list)
    provenance: str = ""
    unit: str = ""
    specs: dict[str, Any] = Field(default_factory=dict)


class Revise(BaseModel):
    op: Literal["REVISE"]
    id: str
    value: Any
    status: str = "active"
    modality: str = "committed"
    event_type: str = "EXPLICIT_REVISION"
    provenance: str = ""


class Conflict(BaseModel):
    op: Literal["CONFLICT"]
    id: str
    values: list[Any]
    reason: str = ""


class Clarify(BaseModel):
    op: Literal["CLARIFY"]
    slot: str
    question: str
    reason: str = ""


class Retract(BaseModel):
    op: Literal["RETRACT"]
    id: str


class Confirm(BaseModel):
    op: Literal["CONFIRM"]
    id: str


class Dispute(BaseModel):
    op: Literal["DISPUTE"]
    id: str
    disputed_value: Any = None
    reason: str = ""


Op = Annotated[
    Union[AddAssumption, AddDecision, Revise, Conflict, Clarify, Retract, Confirm, Dispute],
    Field(discriminator="op"),
]


class OpList(BaseModel):
    ops: list[Op] = Field(default_factory=list)  # empty = message changes nothing


def parse_ops(text: str) -> OpList:
    """Parse and validate model output. Raises pydantic.ValidationError if malformed."""
    return OpList.model_validate_json(text)
