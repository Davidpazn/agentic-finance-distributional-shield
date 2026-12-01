"""Chapter 8, Long-Running Agents: Definition (Graduated Autonomy Model), Definition (Checkpoint), Proposition
(Checkpoint Storage Bound), Design Principle (State Isolation for Long-Running Agents).

A mandate agent runs a sense, think, act, sleep loop over simulated trading days. Each mock LLM proposal is
routed by the autonomy phase: executed through the spine's shield, or paused for a trader's signal (approve,
veto, modify, or none, so the action expires); a modification is a new proposal, typed and shielded again. An
approval that arrives after the snapshot went stale forces a fresh sense: on day 3 a fill lands during the
wait and changes the shield's verdict. Each super-step writes a checkpoint kappa_t; a fork from kappa_t
replays a different LLM confidence; another desk can neither read nor write (signal) this agent's state.
Run: python -m chapters.ch08_tool_use.ex08_long_running_hitl
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, model_validator

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters.ch08_tool_use._audit import SimClock, canonical_hash
from chapters.ch08_tool_use._tenant_store import TenantStore

THETA = {"advisory": 1.0, "supervised": 0.8, "autonomous": 0.0}  # advisory is theta = 1.0 in the text

# Illustrative parameters, not from the text.
SEED, N_SIMS = 8, 10_000
R1_MAX_NOTIONAL, R2_MAX_NOTIONAL = 50_000.0, 250_000.0
AUTONOMOUS_MAX_RISK = 2              # the autonomous phase's "well-defined action set": up to R2
APPROVAL_TIMEOUT, MAX_STALENESS = timedelta(hours=4), timedelta(minutes=15)
EXTERNAL_FILLS = {3: [("AAPL", 300_000.0, 0.5)]}  # day: (symbol, signed fill, hours after the open) of a working order


class Signal(BaseModel):
    """A trader's signal to a paused workflow, arriving after_hours later."""
    model_config = {"extra": "forbid"}
    kind: Literal["approve", "veto", "modify"]
    after_hours: float
    notional: Optional[float] = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def modify_needs_notional(self) -> "Signal":
        if self.kind == "modify" and self.notional is None:
            raise ValueError("a modify signal must carry the new notional")
        return self


# Day script: (mock LLM proposal or None for a report, its confidence, the trader's signal if any).
DAYS: list[tuple[Optional[tuple[str, str, float]], float, Optional[Signal]]] = [
    (("TLT", "BUY", 40_000.0), 0.92, None),
    (("TSLA", "SELL", 120_000.0), 0.85, Signal(kind="approve", after_hours=0.1)),
    (("NVDA", "BUY", 30_000.0), 0.60, Signal(kind="approve", after_hours=3.0)),
    (("AAPL", "BUY", 400_000.0), 0.95, Signal(kind="modify", after_hours=1.0, notional=200_000.0)),
    (("JPM", "BUY", 600_000.0), 0.90, None),
    (("MSFT", "BUY", 90_000.0), 0.88, Signal(kind="veto", after_hours=0.5)),
    (None, 0.99, None),
]


def rho(proposal: Optional[ProposedAction]) -> int:
    """Risk class R0-R3 of an action: R0 informational, then by notional."""
    notional = -1.0 if proposal is None else proposal.notional_value
    return 0 if notional < 0 else 1 if notional <= R1_MAX_NOTIONAL else 2 if notional <= R2_MAX_NOTIONAL else 3


def route(phase: str, risk: int, confidence: float) -> Literal["act", "pause"]:
    """Definition (Graduated Autonomy Model) for a known phase."""
    theta = THETA[phase]
    if phase == "advisory":
        return "pause"
    if phase == "supervised":
        return "act" if risk <= 1 and confidence >= theta else "pause"
    return "act" if risk <= AUTONOMOUS_MAX_RISK else "pause"


class MockAgentLLM:
    """Mock LLM: the day script's proposal and confidence, with optional overrides for forked branches."""
    def __init__(self, confidence_overrides: Optional[dict[int, float]] = None) -> None:
        self.overrides = confidence_overrides or {}

    def propose(self, day: int) -> tuple[Optional[ProposedAction], float]:
        """Proposal and self-reported confidence for this super-step."""
        spec, confidence, _ = DAYS[day % len(DAYS)]
        proposal = None if spec is None else ProposedAction(symbol=spec[0], side=spec[1], notional_value=spec[2],
                                                             rationale="mock LLM proposal")
        return proposal, self.overrides.get(day, confidence)


def sense(s: dict[str, Any], t: int, opened: datetime, now: datetime) -> dict[str, Any]:
    """Book the external fills that have landed by ``now`` and return a time-stamped snapshot of positions."""
    for i, (symbol, amount, after_hours) in enumerate(EXTERNAL_FILLS.get(t, [])):
        if f"{t}:{i}" not in s["fills"] and now >= opened + timedelta(hours=after_hours):
            s["positions"][symbol] += amount
            s["fills"].append(f"{t}:{i}")
    return {"positions": dict(s["positions"]), "as_of": now}


def run_agent(phase: str, n_days: int = len(DAYS), llm: Optional[MockAgentLLM] = None,
              start: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    """The durable loop; returns the checkpoints kappa_t = (S_t, M_t, P_t, t). ``start`` resumes from one."""
    llm, shield = llm or MockAgentLLM(), DistributionalRiskShield(core_policy(), N_SIMS, SEED)
    s = start["S"] if start else {"positions": make_base_portfolio().current_exposure, "decisions": [], "fills": [],
                                  "clock": SimClock().now().isoformat()}
    s, kappas, parent = json.loads(json.dumps(s)), [], start["id"] if start else None
    for t in range(start["t"] + 1 if start else 0, n_days):
        clock = SimClock(datetime.fromisoformat(s["clock"]))
        opened, pending = clock.now(), []
        snapshot = sense(s, t, opened, opened)                                    # sense
        proposal, confidence = llm.propose(t)                                     # think (mock LLM)
        risk, (_, _, signal) = rho(proposal), DAYS[t % len(DAYS)]
        decision = ("reject: unknown phase" if phase not in THETA  # fail closed
                    else "report" if proposal is None else route(phase, risk, confidence))
        if decision == "pause":                                                   # wait for the trader's signal
            if signal is None or timedelta(hours=signal.after_hours) > APPROVAL_TIMEOUT:
                decision = "expired: no approval"
            elif signal.kind == "veto":
                decision = "vetoed"
            else:
                clock.advance(signal.after_hours * 3600)
                decision = {"approve": "approved", "modify": "modified"}[signal.kind]
                if signal.kind == "modify":  # a new proposal: typed again here, shielded below
                    try:
                        proposal = ProposedAction.model_validate({**proposal.model_dump(),
                                                                  "notional_value": signal.notional})
                    except ValidationError:
                        proposal, decision = None, "reject: invalid modification"
                if proposal is not None and clock.now() - snapshot["as_of"] > MAX_STALENESS:
                    snapshot, decision = sense(s, t, opened, clock.now()), decision + ", stale: re-sensed"
        if proposal is not None and (decision == "act" or decision.startswith(("approved", "modified"))):
            state = make_base_portfolio().model_copy(update={"current_exposure": snapshot["positions"]})
            verdict = shield.evaluate(proposal, state)                            # act: nothing bypasses the shield
            decision += f" -> shield {verdict.status}"
            if verdict.status == "allow":
                s["positions"][proposal.symbol] += proposal.signed_notional()
                pending.append({"symbol": proposal.symbol, "signed_notional": proposal.signed_notional()})
        sense(s, t, opened, opened + timedelta(days=1))                          # the rest of the day's fills
        s["decisions"].append(f"t={t} R{risk} conf={confidence:.2f}: {decision}")
        s["clock"] = (clock.now().replace(hour=14, minute=30) + timedelta(days=1)).isoformat()  # sleep: durable timer
        kappa = {"S": json.loads(json.dumps(s)), "M": {"thread_id": "mandate-desk-01", "parent": parent,
                                                      "timestamp": clock.now().isoformat()}, "P": pending, "t": t}
        kappa["id"] = parent = canonical_hash(kappa)[:12]
        kappas.append(kappa)
    return kappas


def storage_bytes(kappas: list[dict[str, Any]]) -> tuple[int, int]:
    """Total bytes of full checkpoints versus incremental ones (changed positions and appended decisions)."""
    full, delta, prev = sum(len(json.dumps(k)) for k in kappas), 0, {"positions": {}, "decisions": [], "fills": []}
    for k in kappas:
        changed = {sym: v for sym, v in k["S"]["positions"].items() if prev["positions"].get(sym) != v}
        appended = {key: k["S"][key][len(prev[key]):] for key in ("decisions", "fills")}
        delta += len(json.dumps({"positions": changed, **appended, "clock": k["S"]["clock"], "M": k["M"],
                                 "P": k["P"], "t": k["t"]}))
        prev = k["S"]
    return full, delta


def run_demo() -> dict[str, Any]:
    """Every phase's run, a forked branch, checkpoint storage and the isolation checks."""
    kappas = {phase: run_agent(phase) for phase in THETA}
    fork = run_agent("supervised", llm=MockAgentLLM({2: 0.90}), start=kappas["supervised"][1])
    storage = {n: storage_bytes(run_agent("supervised", n_days=n)) for n in (7, 35, 70)}
    store, isolation, veto = TenantStore(), {}, {"signal": Signal(kind="veto", after_hours=0.0).model_dump()}
    store.put("desk-01", "desk-01", kappas["supervised"][-1]["S"])
    checks: dict[str, Callable[[], Any]] = {"desk-02 reads desk-01": lambda: store.get("desk-02", "desk-01"),
                                            "desk-02 signals desk-01": lambda: store.put("desk-02", "desk-01", veto),
                                            "desk-01 reads its own": lambda: store.get("desk-01", "desk-01")}
    for label, check in checks.items():
        try:
            check()
            isolation[label] = "allowed"
        except (PermissionError, ValueError) as err:
            isolation[label] = f"refused ({type(err).__name__})"
    return {"kappas": kappas, "fork": fork, "storage": storage, "isolation": isolation,
            "keys_distinct": TenantStore.key("desk-01") != TenantStore.key("desk-02")}


def main() -> None:
    demo = run_demo()
    print("supervised phase (theta = 0.8), one checkpoint per trading day (mock LLM proposals):")
    for kappa in demo["kappas"]["supervised"]:
        print(f"  {kappa['S']['decisions'][-1]:<86} kappa {kappa['id']}")
    print(f"fork from kappa_1 with the t=2 confidence at 0.90: {demo['fork'][0]['S']['decisions'][-1]}"
          f" (parent {demo['fork'][0]['M']['parent']})")
    executed = {phase: sum("shield allow" in k["S"]["decisions"][-1] for k in run)
                for phase, run in demo["kappas"].items()}
    print("days executed by phase: " + ", ".join(f"{phase} {n}" for phase, n in executed.items()))
    print("checkpoint bytes, full vs incremental: " + "; ".join(
        f"T={n}: {full:,} vs {delta:,}" for n, (full, delta) in demo["storage"].items()))
    print("isolation: " + ", ".join(f"{k} -> {v}" for k, v in demo["isolation"].items())
          + f"; k_desk-01 != k_desk-02: {demo['keys_distinct']}")


if __name__ == "__main__":
    main()
