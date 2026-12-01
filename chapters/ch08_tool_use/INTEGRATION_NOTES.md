# Chapter 8 integration notes

Requests for changes outside `chapters/ch08_tool_use/`. None blocks the chapter: each gap is handled
locally as described, and the local code can switch to the shared API once it exists.

## Gaps hit in the shared spine

1. **No public risk report for the current book.** `DistributionalRiskShield` computes VaR, CVaR and
   tail probability only inside `evaluate()`, for a proposal. ex02's `compute_var` tool passes a
   zero-notional `ProposedAction` to `simulate_losses_for_plot` to get the book's loss distribution.
   Suggested: a public `DistributionalRiskShield.book_risk(portfolio)` returning a `DistributionalRiskReport`.
2. **No public state transition.** Nothing in `agentic_spine` applies a committed `ProposedAction` to a
   `PortfolioState`. The review found that a local transition booking the full notional drifts from the
   shield, which books options at delta-equivalent exposure: an allowed option trade then left the safe
   set. ex04's `transition(x, a)` therefore calls the private
   `DistributionalRiskShield._proposal_to_exposure_vector`; ex08 books equities only and updates exposures
   directly. Suggested: a public `PortfolioState.apply(action) -> PortfolioState` built on that same
   arithmetic, so the gate and the executor cannot drift apart.
3. **The house hash is private.** `experiments.execution_spine._sha` defines the canonical SHA-256 but is
   private. `_audit.canonical_hash` reimplements it at full length, and
   `tests/test_ch08_typed_tool_call.py` pins equality with `_sha(obj, 64)`. Suggested: expose it publicly
   (for example `sha256_json`) next to `policy_version` and `state_hash`.

## Dependencies

None added. The examples use numpy, scipy (ex04's closed-form normal risk), pydantic, the standard library
and `agentic_spine` / `experiments.execution_spine` (which pulls in pandas).
