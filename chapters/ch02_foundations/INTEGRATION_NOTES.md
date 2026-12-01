# Integration notes: Chapter 2

No change outside `chapters/ch02_foundations/` is required: no new dependency, no
Makefile target, no edit to `agentic_spine/` or `experiments/`. The gaps below are
the ones these examples actually hit, with the local workaround used.

| Gap in the spine | Where it bites | Local workaround | Possible spine change |
|---|---|---|---|
| `DistributionalRiskShield.evaluate` stops at the first failing rule | ex11 needs a verdict per constraint (R_j) for shield calibration | Each constraint is evaluated alone, with every other `RiskPolicy` limit relaxed (`_status`) | An `evaluate_all(...)` that returns every rule's verdict |
| The shield keeps no history: no cumulative budgets, no refusal counts | ex09's Definition (Shield) needs Phi(s, H_t, a) with trajectory constraints | `TrajectoryShield` wraps `evaluate()` and keeps its own `ShieldHistory` | An optional history-aware wrapper, if other chapters need cumulative limits |
| `SYMBOLS` is not exported from `agentic_spine` | ex03 and `_mock_proposer.py` (ex09, ex11) need the risk universe | `from agentic_spine.market import SYMBOLS` | Export `SYMBOLS` in `agentic_spine/__init__.py` |
| The companion hash recipe is private (`experiments.execution_spine._sha`, truncated to 12 hex digits) | ex01, ex03 and ex04 need full 64-hex hashes for `prev_hash` / `row_hash` chains | `audit_chain.digest` implements the same recipe at full length | A public `digest(obj)` (and chain helpers) in the spine |
| `audit_id` is a random `uuid4` | ex01's interface-equivalence check compares audit trails byte for byte | Audit rows never include `audit_id`; their hashes cover content only | A content-derived `audit_id`, if replayable ids are wanted spine-wide |
