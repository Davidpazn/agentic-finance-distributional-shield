# Chapter 10 integration notes

Requests for changes outside `chapters/ch10_interpretability_safety/`. Nothing here has been
changed; the examples report the spine's behaviour as it is.

## Spine gaps hit

1. **A soft escalation can mask a later hard reject** (`agentic_spine/shields.py`,
   `DistributionalRiskShield.evaluate`). The shield returns at the first failing gate, and
   `LIQUIDITY_ADV_CHECK` (escalate when the ADV estimate is missing or exceeded) runs before
   `TAIL_PROBABILITY_CHECK` (hard reject). With the ADV estimate removed, BUY TSLA 800k under
   `core_policy()` escalates although its tail-loss probability (8.9% at seed 20260131,
   20,000 simulations) breaches the hard 5% limit, so a PM approving the escalation would
   approve a hard-limit breach. Evidence: `ex02_intervention_path`, row `source:adv` of the
   TSLA scenario. Suggested change: evaluate every hard-reject gate before returning an
   escalation, or record the verdicts of the gates not reached.

2. **No session or aggregate notional limit** (`agentic_spine/contracts.py`, `RiskPolicy`).
   `desk_risk_limit` applies per proposal, so splitting a $3M TSLA order into eight child orders
   passes every per-proposal check when the children are evaluated against a stale snapshot.
   Evidence: `ex07_specification_gaming`, which implements the session budget in its own gate
   (`SessionGate`). Suggested change: an optional `max_session_notional` (or per-parent-order
   budget) in `RiskPolicy`, checked against a caller-supplied ledger of committed notional and
   failing closed when the ledger is unavailable.
