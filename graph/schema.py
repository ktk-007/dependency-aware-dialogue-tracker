"""JSON schema for the operations the language model must output."""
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


class AddDecision(BaseModel):
    op: Literal["ADD_DECISION"]
    id: str
    label: str
    value: Any = None
    depends_on: list[str] = Field(default_factory=list)
    constraints: list[ConstraintSpec] = Field(default_factory=list)


class Revise(BaseModel):
    op: Literal["REVISE"]
    id: str
    value: Any


class Retract(BaseModel):
    op: Literal["RETRACT"]
    id: str


class Confirm(BaseModel):
    op: Literal["CONFIRM"]
    id: str


Op = Annotated[
    Union[AddAssumption, AddDecision, Revise, Retract, Confirm],
    Field(discriminator="op"),
]


class OpList(BaseModel):
    ops: list[Op] = Field(default_factory=list)  # empty = message changes nothing


def parse_ops(text: str) -> OpList:
    """Parse and validate model output. Raises pydantic.ValidationError if malformed."""
    return OpList.model_validate_json(text)
