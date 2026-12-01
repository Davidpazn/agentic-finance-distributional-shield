# Chapter 10 integration notes

Requests for changes outside `chapters/ch10_interpretability_safety/`. Item 1 has been resolved in
`agentic_spine`; the others are open, and the examples report the spine's behaviour as it is.

## Spine gaps hit

1. **A soft escalation could mask a later hard reject (resolved).** The shield used to return
   at `LIQUIDITY_ADV_CHECK` (escalate) before `TAIL_PROBABILITY_CHECK` (hard reject), so with the
   ADV estimate removed BUY TSLA 800k escalated although its tail-loss probability breached the
   hard 5% limit. The shield now holds a liquidity escalation back until the distributional
   checks have run (`tests/test_shield_gate_order.py`); in `ex02_intervention_path` the ADV source
   accordingly no longer appears in the TSLA scenario's intervention path.

2. **No session or aggregate notional limit** (`agentic_spine/contracts.py`, `RiskPolicy`).
   `desk_risk_limit` applies per proposal, so splitting a $3M TSLA order into eight child orders
   passes every per-proposal check when the children are evaluated against a stale snapshot.
   Evidence: `ex07_specification_gaming`, which implements the session budget in its own gate
   (`SessionGate`). Suggested change: an optional `max_session_notional` (or per-parent-order
   budget) in `RiskPolicy`, checked against a caller-supplied ledger of committed notional and
   failing closed when the ledger is unavailable.
