# Chapter 7: integration notes

Requests for changes outside `chapters/ch07_multi_agent/`, limited to the gaps the chapter's
examples actually hit. Nothing here blocks the examples, which work around each gap locally.

## `agentic_spine`

1. **Committee contracts exist only in the notebook.** `AgentRole`, `AgentVote`, `AgentOpinion`
   and `MultiAgentDecision` (notebook sections 21-23) cannot be imported. ex06 defines minimal local
   versions with the same field names. Suggestion: move them to `agentic_spine/committee.py`.
   `MultiAgentDecision.shield_decision` would then carry the random `audit_id` (see 2); ex06 stores
   `shield_status` and `shield_reason` instead, matching the decision-log CSV columns.
2. **`DistributionalRiskShield.evaluate` draws `audit_id` from `uuid4`.** Decisions cannot be
   compared or hashed byte for byte across runs, so ex02 and ex03 derive their own row ids from
   content. Suggestion: an optional `audit_id_factory` argument (default unchanged), or an id
   derived from the proposal and state hashes.
3. **No projection or largest-admissible-size API.** ex04's risk agent finds K_t by bisection over
   `evaluate()`. Suggestion: `DistributionalRiskShield.largest_admissible_notional(symbol, side,
   portfolio, steps)`; the negotiator notebook (sections 24-25) has the same need.
4. **No way to evaluate one family of rules.** ex04 splits the policy between a risk agent and a
   compliance agent by copying `RiskPolicy` with limits set to `1e18` so they never bind.
   Suggestion: a `rules` argument to `evaluate()` (for example `{"regulatory", "distributional"}`)
   that records which families ran.
5. **`BasketAction` is never evaluated.** ex05 produces a ten-symbol rebalance and checks it leg by
   leg, sells first, on the running book; the legs' joint risk is never simulated at once.
   Suggestion: an `evaluate_basket()` that applies the legs to the resulting portfolio in one
   simulation.

## `experiments.execution_spine`

6. **The hashing helper is private and truncated.** `_sha` returns 12 hex characters by default,
   so the chapter carries its own full-length `sha256_json` and hash-chain helpers in the private
   module `_hashing.py`. Suggestion: export a public `sha256_json(obj)` next to `policy_version`
   and `state_hash`.

## Environment

7. **Spurious floating-point warnings under the minimum versions.** With Python 3.9.6 and numpy
   2.0.2, three spine lines emit "divide by zero / overflow / invalid value encountered in matmul"
   RuntimeWarnings: `market.py:26` (`nearest_psd`), `shields.py:133` (`multivariate_normal`) and
   `shields.py:164` (`simulated_returns @ exposure_after_trade`). Results are unaffected, and the
   repository's own `tests/test_execution_spine.py` warns at the same three lines. The chapter's
   tests pass with them; under `-W error` they would fail. Suggestion: wrap that product in
   `np.errstate(divide="ignore", over="ignore", invalid="ignore")` or raise the numpy floor.
