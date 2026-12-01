"""Chapter 9, The Context Packet: Not a Prompt: typed contracts for C_t = (S_t, E_t, Q_t, M_t, U_t, V_t, A_t).

Shared by the chapter's examples so that the packet gated in ex01, rendered in ex05 and
governed by the control file in ex08 is one object. S_t and the policy inside A_t are the
spine's own PortfolioState and RiskPolicy.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from typing import Any, Literal, Union

from pydantic import BaseModel, Field, field_validator

from agentic_spine import PortfolioState, ProposedAction, RiskPolicy

Route = Literal["allow", "escalate", "reject", "request_information"]


def content_hash(obj: Any) -> str:
    """SHA-256 of canonical JSON, the recipe of experiments.execution_spine."""
    payload = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def estimated_tokens(text: str) -> int:
    """Token estimate at 4 characters per token; no tokenizer is installed, so it is only an estimate."""
    return math.ceil(len(text) / 4)


class Evidence(BaseModel):
    """One entry of E_t: a field value with its source and as-of time."""

    model_config = {"extra": "forbid"}
    field: str
    value: Union[float, str, list[str]]
    source_id: str = Field(min_length=1)
    as_of: datetime


class TaskIntent(BaseModel):
    """Q_t: the current task and query intent, in whole currency units."""

    model_config = {"extra": "forbid"}
    action_class: str
    symbol: str
    side: Literal["BUY", "SELL"]
    notional_value: float = Field(gt=0.0)

    @field_validator("notional_value")
    @classmethod
    def whole_units(cls, value: float) -> float:
        """A whole number of currency units, so the rendered task line restates it exactly."""
        if not float(value).is_integer():
            raise ValueError("notional_value must be a whole number of currency units")
        return value

    def as_action(self) -> ProposedAction:
        """The action the typed task stands for; every other field keeps the contract's default."""
        return ProposedAction(symbol=self.symbol, side=self.side, notional_value=self.notional_value,
                              rationale="typed task")


class FieldDefect(BaseModel):
    """One entry of U_t, the uncertainty and missing-field register."""

    model_config = {"extra": "forbid"}
    field: str
    defect: Literal["missing", "stale", "contradictory", "unauthorized"]
    detail: str


class AuthorityEnvelope(BaseModel):
    """A_t: who is acting, on which action classes, under which limits."""

    model_config = {"extra": "forbid"}
    desk_id: str
    action_classes: list[str]
    policy: RiskPolicy


class ContextPacket(BaseModel):
    """C_t = (S_t, E_t, Q_t, M_t, U_t, V_t, A_t), the governed object behind the prompt."""

    model_config = {"extra": "forbid"}
    state: PortfolioState  # S_t
    evidence: list[Evidence]  # E_t
    task: TaskIntent  # Q_t
    memory: list[str]  # M_t
    uncertainty: list[FieldDefect]  # U_t
    versions: dict[str, str]  # V_t
    authority: AuthorityEnvelope  # A_t
