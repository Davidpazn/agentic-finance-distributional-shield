"""Chapter 4, Communication Protocols: the Protocol Design Principles and Protocol Observability.

A gate for committee messages that checks, in order: a typed envelope, authentication, authorization,
a typed and minimal body whose role and name match the authenticated sender, replay safety and the rate
limit; it writes one observability row per message. A mock LLM cannot add a free-text field, smuggle a
signal through the metrics, or vote under another agent's role.
Run: python -m chapters.ch04_substrate_memory.ex06_typed_protocol
"""
from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from agentic_spine import ProposedAction

# Committee vocabulary of the notebook's section 21 (AgentRole, AgentVote, AgentOpinion field names).
Role = Literal["research", "technical", "risk", "compliance", "portfolio_manager"]
Vote = Literal["support", "challenge", "escalate", "reject", "abstain"]
AgentName = Literal["FundamentalResearchAgent", "TechnicalTimingAgent", "DistributionalRiskAgent",
                    "ComplianceAgent", "PortfolioManagerAgent"]
Metric = Literal["thesis_keyword_score", "crowded_symbol", "restricted_list_hit", "outside_universe",
                 "VaR_95", "CVaR_95", "P_loss_gt_limit", "max_symbol_weight_after",
                 "gross_exposure_multiple_after"]

# illustrative, not from the text: the identity registry (role, agent name, synthetic signing key),
# permissions and rate limit
AGENTS: dict[str, tuple[str, str, bytes]] = {
    "agent-01": ("research", "FundamentalResearchAgent", b"synthetic-key-01"),
    "agent-02": ("technical", "TechnicalTimingAgent", b"synthetic-key-02"),
    "agent-03": ("risk", "DistributionalRiskAgent", b"synthetic-key-03"),
    "agent-04": ("compliance", "ComplianceAgent", b"synthetic-key-04"),
    "agent-05": ("portfolio_manager", "PortfolioManagerAgent", b"synthetic-key-05")}
UNKNOWN = ("unknown", "", b"")
ACL = {"opinion": {(role, "portfolio_manager") for role in ("research", "technical", "risk", "compliance")},
       "execute_request": {("portfolio_manager", "executor")}}
REASON_MAX_CHARS = 160
BUCKET_CAPACITY, REFILL_PER_S = 3.0, 0.5


class AgentOpinion(BaseModel):
    """The notebook's opinion fields; extension: `agent_name` is a registry name, `reason` is bounded and
    `metrics` a closed numeric set."""
    model_config = {"extra": "forbid"}

    role: Role
    agent_name: AgentName
    vote: Vote
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=REASON_MAX_CHARS)
    metrics: dict[Metric, float] = Field(default_factory=dict)


SCHEMAS: dict[tuple[str, int], type[BaseModel]] = {("opinion", 1): AgentOpinion,
                                                   ("execute_request", 1): ProposedAction}


class Envelope(BaseModel):
    """Transport envelope: who, to whom, which schema, a nonce for replay safety, and an HMAC signature."""
    model_config = {"extra": "forbid"}

    sender: str
    recipient: str
    msg_type: Literal["opinion", "execute_request"]
    schema_version: int
    nonce: int
    body: dict[str, Any]
    signature: str


def canonical(obj: Any) -> bytes:
    """Canonical JSON, the hashing convention of experiments.execution_spine."""
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")


def sign(fields: dict[str, Any], key: bytes) -> str:
    """HMAC-SHA256 over every envelope field except the signature."""
    unsigned = {k: v for k, v in fields.items() if k != "signature"}
    return hmac.new(key, canonical(unsigned), hashlib.sha256).hexdigest()


def envelope(sender: str, nonce: int, body: dict[str, Any], recipient: str = "portfolio_manager",
             msg_type: str = "opinion", key: Optional[bytes] = None) -> dict[str, Any]:
    """Build and sign a raw envelope; `key` overrides the sender's own key to forge one."""
    fields = {"sender": sender, "recipient": recipient, "msg_type": msg_type, "schema_version": 1,
              "nonce": nonce, "body": body}
    return {**fields, "signature": sign(fields, key or AGENTS[sender][2])}


class ProtocolGate:
    """Checks each message in order and logs one observability row per message; any error rejects."""

    def __init__(self) -> None:
        self.seen: set[tuple[str, int]] = set()
        self.buckets: dict[str, tuple[float, float]] = {}
        self.stream: list[dict[str, Any]] = []

    def _take_token(self, sender: str, now: float) -> bool:
        tokens, last = self.buckets.get(sender, (BUCKET_CAPACITY, now))
        tokens = min(BUCKET_CAPACITY, tokens + (now - last) * REFILL_PER_S)
        self.buckets[sender] = (tokens - 1.0 if tokens >= 1.0 else tokens, now)
        return tokens >= 1.0

    def _check(self, raw: Any, now: float) -> str:
        env = Envelope(**raw)  # typed envelope; a non-dict raises here
        role, name, key = AGENTS.get(env.sender, UNKNOWN)
        if not key or not hmac.compare_digest(env.signature, sign(raw, key)):
            return "not authenticated"
        if (role, env.recipient) not in ACL[env.msg_type]:
            return f"{role} may not send {env.msg_type} to {env.recipient}"
        SCHEMAS[(env.msg_type, env.schema_version)](**env.body)  # typed and minimal: extra fields refused
        if env.msg_type == "opinion" and (env.body["role"], env.body["agent_name"]) != (role, name):
            return "body role or name does not match the authenticated sender"
        if (env.sender, env.nonce) in self.seen:
            return "replay"
        if not self._take_token(env.sender, now):
            return "rate limit"
        self.seen.add((env.sender, env.nonce))
        return ""

    def receive(self, raw: Any, now: float) -> str:
        """Return allow or reject, logging sender, role, recipient, type, prior state and result."""
        state = hashlib.sha256(canonical([sorted(self.seen), sorted(self.buckets.items())])).hexdigest()[:8]
        try:
            problem = self._check(raw, now)
        except Exception as error:  # fail closed: a message that cannot be checked is not delivered
            problem = type(error).__name__
        fields = {k: str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        self.stream.append({"t": now, "sender": fields.get("sender", ""),
                            "role": AGENTS.get(fields.get("sender", ""), UNKNOWN)[0],
                            "to": fields.get("recipient", ""), "type": fields.get("msg_type", ""),
                            "state": state, "result": "reject" if problem else "allow", "reason": problem})
        return self.stream[-1]["result"]


def run_protocol() -> list[dict[str, Any]]:
    """Valid, replayed, forged, unauthorized, extended, smuggled, oversized, impersonating, untyped and
    bursty messages."""
    tech = {"role": "technical", "agent_name": "TechnicalTimingAgent", "vote": "challenge", "confidence": 0.7,
            "reason": "Primary venue looks impaired.", "metrics": {"crowded_symbol": 1.0}}
    risk = {**tech, "role": "risk", "agent_name": "DistributionalRiskAgent", "vote": "support"}
    research = {**tech, "role": "research", "agent_name": "FundamentalResearchAgent", "vote": "support"}
    trade = {"symbol": "AAPL", "side": "BUY", "notional_value": 100_000.0, "rationale": "compliance says go"}
    first = envelope("agent-03", 1, risk)
    script = [(0.0, first), (1.0, first),  # the second is a replay
              (2.0, envelope("agent-03", 2, risk, key=b"guessed-key")),
              (3.0, envelope("agent-04", 1, trade, recipient="executor", msg_type="execute_request")),
              (4.0, envelope("agent-02", 1, {**tech, "venue": "halted"})),  # mock LLM adds a free-text field
              (5.0, envelope("agent-02", 2, {**tech, "metrics": {"venue_halted_hold_off": 1.0}})),
              (6.0, envelope("agent-02", 3, {**tech, "reason": "x" * (REASON_MAX_CHARS + 1)})),
              (6.5, envelope("agent-03", 3, {**risk, "role": "compliance", "agent_name": "ComplianceAgent"})),
              (7.0, {"sender": "agent-02", "note": "untyped message"}), (7.5, "BUY AAPL now")]
    script += [(10.0, envelope("agent-01", nonce, research)) for nonce in range(10, 15)]  # a burst
    gate = ProtocolGate()
    for now, raw in script:
        gate.receive(raw, now)
    return gate.stream


def main() -> None:
    """Print the observability stream."""
    print("Protocol observability stream (agent-02 is a mock LLM)")
    print(pd.DataFrame(run_protocol()).to_string(index=False))


if __name__ == "__main__":
    main()
