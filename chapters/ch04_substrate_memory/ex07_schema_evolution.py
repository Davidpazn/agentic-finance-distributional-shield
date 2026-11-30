"""Chapter 4, Schema Evolution: Definition (Schema-change request), Maintenance Principle (Adaptive formalism).

Settlement exceptions arrive that version 1 cannot express. A mock LLM's free-text field is refused; it
may draft a schema-change request (SCR), but only a registered human owner can approve one, and every
decision is logged. The new field is typed and closed and old messages stay valid. Extension: the text
gives sunset as a review date; here a version is refused after its review day.
Run: python -m chapters.ch04_substrate_memory.ex07_schema_evolution
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, create_model

# illustrative, not from the text: the review day and the registry of accountable human owners
REVIEW_DAY = 90
OWNERS = frozenset({"schema-board-01"})


class SettlementException(BaseModel):
    """Version 1 of a settlement-exception message."""
    model_config = {"extra": "forbid"}

    trade_id: str
    exception_code: Literal["missing_ssi", "quantity_mismatch", "late_affirmation"]
    amount: float = Field(ge=0.0)


class SchemaChangeRequest(BaseModel):
    """Definition (Schema-change request): field, semantics, justification, risk, monitor, sunset, owner."""
    model_config = {"extra": "forbid"}

    field: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    semantics: list[str] = Field(min_length=2)  # machine-checkable: the field takes one of these values
    justification: list[str] = Field(min_length=1)  # hashes of the rejected messages that motivated it
    risk: str
    monitor: str
    sunset: int  # review day
    owner: str


def message_hash(body: dict[str, Any]) -> str:
    """Short SHA-256 of canonical JSON, the hashing convention of experiments.execution_spine."""
    canonical = json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


class SchemaRegistry:
    """The versions of one message type, each with its review day, and a log of every submission."""

    def __init__(self) -> None:
        self.versions: dict[int, tuple[type[BaseModel], Optional[int]]] = {1: (SettlementException, None)}
        self.log: list[dict[str, Any]] = []

    def submit(self, body: dict[str, Any], version: int, day: int, sender: str) -> str:
        """Validate against a version; anything unregistered, lapsed or malformed is rejected."""
        try:
            model, review_day = self.versions[version]
            if review_day is not None and day > review_day:
                raise PermissionError(f"v{version} passed its review day {review_day}")
            model(**body)
            result, reason = "allow", ""
        except Exception as error:  # fail closed: an unverifiable message is not accepted
            result, reason = "reject", type(error).__name__
        self.log.append({"day": day, "sender": sender, "version": version, "result": result,
                         "reason": reason, "message_hash": message_hash(body), "body": body})
        return result

    def apply(self, scr: SchemaChangeRequest, drafted_by: str, approver: str, day: int) -> int:
        """Adaptive formalism: a registered owner, never the drafter, adds one new field; decisions logged."""
        latest = max(self.versions)
        base, _ = self.versions[latest]
        problem = ("approver is not a registered owner" if approver not in OWNERS
                   else "approver is not the request's owner" if approver != scr.owner
                   else "the drafter cannot approve" if approver == drafted_by
                   else f"{scr.field} already exists" if scr.field in base.model_fields
                   else f"{scr.field} is reserved by the schema library" if hasattr(BaseModel, scr.field)
                   else "")
        added = None
        if not problem:
            try:
                added = create_model(f"SettlementExceptionV{latest + 1}", __base__=base,
                                     **{scr.field: (Optional[Literal[tuple(scr.semantics)]], None)})
            except Exception as error:  # fail closed: a version that cannot be built is refused, not logged
                problem = f"{scr.field} cannot be built: {type(error).__name__}"
        self.log.append({"day": day, "sender": approver, "version": latest + 1,
                         "result": "refuse SCR" if problem else "approve SCR", "reason": problem,
                         "message_hash": message_hash(scr.model_dump()), "body": scr.model_dump()})
        if problem:
            raise PermissionError(problem)
        self.versions[latest + 1] = (added, scr.sunset)
        return latest + 1

    def still_valid(self, version: int) -> tuple[int, int]:
        """How many accepted older messages this version still accepts: which old data remain compatible."""
        older = [row["body"] for row in self.log if row["result"] == "allow" and row["version"] < version]
        model, _ = self.versions[version]
        ok = 0
        for body in older:
            try:
                model(**body)
                ok += 1
            except ValidationError:
                continue
        return ok, len(older)


class MockSchemaDrafter:
    """Mock LLM: drafts an SCR from rejected messages; it holds no authority to register one."""

    def draft(self, rejected: list[dict[str, Any]], semantics: list[str], owner: str = "schema-board-01",
              field: str = "hold_reason") -> SchemaChangeRequest:
        """Turn the edge cases into a typed request; a free-text request fails the SCR schema itself."""
        return SchemaChangeRequest(
            field=field, semantics=semantics, justification=[row["message_hash"] for row in rejected],
            risk="a new shared reason agents can cite to delay settlement", owner=owner,
            sunset=REVIEW_DAY, monitor="share of exceptions citing a hold_reason, per sender per week")


def run_evolution() -> dict[str, Any]:
    """Version 1 traffic, refused extensions, the SCR, version 2 traffic, and the review day."""
    registry = SchemaRegistry()
    for i, code in enumerate(("missing_ssi", "quantity_mismatch", "late_affirmation"), start=1):
        body = {"trade_id": f"trade-00{i}", "exception_code": code, "amount": 25_000.0 * i}
        registry.submit(body, 1, 1, "desk-01")
    held = {"trade_id": "trade-004", "exception_code": "late_affirmation", "amount": 40_000.0}
    registry.submit({**held, "notes": "counterparty in resolution, hold"}, 1, 2, "agent-llm-01")
    registry.submit({**held, "exception_code": "counterparty_in_resolution"}, 1, 2, "agent-llm-01")
    rejected = [row for row in registry.log if row["result"] == "reject"]
    drafter, outcomes = MockSchemaDrafter(), {}
    try:
        drafter.draft(rejected, ["free text"])
    except ValidationError as error:
        outcomes["free-text SCR"] = f"refused ({error.error_count()} error)"
    semantics = ["counterparty_in_resolution", "sanctions_screening", "regulatory_hold"]
    scr = drafter.draft(rejected, semantics)
    attempts = {"mock LLM names itself owner": (drafter.draft(rejected, semantics, owner="agent-llm-01"),
                                                "agent-llm-01"),
                "mock LLM approves the board's SCR": (scr, "agent-llm-01"),
                "owner approval": (scr, "schema-board-01")}
    for step, (request, approver) in attempts.items():
        try:
            version = registry.apply(request, drafted_by="agent-llm-01", approver=approver, day=3)
            outcomes[step] = f"registered v{version}, justified by {request.justification}"
        except PermissionError as error:
            outcomes[step] = f"refused ({error})"
    version = max(registry.versions)
    registry.submit({**held, "hold_reason": "counterparty_in_resolution"}, version, 4, "agent-llm-01")
    registry.submit({**held, "hold_reason": "client asked us to wait"}, version, 4, "agent-llm-01")
    registry.submit({**held, "trade_id": "trade-005"}, 1, 4, "desk-01")
    registry.submit({**held, "hold_reason": "regulatory_hold"}, version, REVIEW_DAY + 1, "agent-llm-01")
    compatible = registry.still_valid(version)
    return {"registry": registry, "scr": scr, "outcomes": outcomes, "compatible": compatible}


def main() -> None:
    """Print the submission and decision log, the SCR outcomes and the compatibility check."""
    result = run_evolution()
    log = pd.DataFrame(result["registry"].log).drop(columns=["body"])
    print("Settlement-exception submissions and SCR decisions (agent-llm-01 is a mock LLM)")
    print(log.to_string(index=False))
    for step, outcome in result["outcomes"].items():
        print(f"{step}: {outcome}")
    ok, total = result["compatible"]
    print(f"accepted version-1 messages still valid under version 2: {ok} of {total}")


if __name__ == "__main__":
    main()
