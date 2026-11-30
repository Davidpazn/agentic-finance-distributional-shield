# Integration notes: Chapter 5

Changes outside `chapters/ch05_stochastic_control/` that this chapter would use. None is required for the
chapter to run; each is a gap in the shared code that Chapter 5 worked around locally.

## 1. A projection (largest admissible size) API on the shield

- **Gap.** `DistributionalRiskShield` answers allow / escalate / reject for one proposal but cannot return
  the nearest admissible action. The chapter's Remark (Shields, MPC, and the deterministic core) reads
  the shield as "the post-optimization projection onto the admissible set".
- **Workaround here.** Bisection over `evaluate()` along the proposal's notional, assuming admissibility is
  monotone in size: `ex02_five_obstructions.largest_admissible_buy`, `ex08_receding_horizon_shield.project`;
  `ex07_entropy_gibbs_policy.admissible_reference` enumerates a grid. Each treats an erroring check as
  inadmissible, and the rewritten proposal goes back through `evaluate()` before it executes.
- **Request.** `agentic_spine.shields`: a public
  `largest_admissible_notional(proposal, portfolio_state, tol=100.0) -> float`, documented as a search over
  `evaluate()` that fails closed, so chapters share one implementation.

## 2. A public content-hash helper

- **Gap.** The SHA-256 recipe used for audit ids lives in `experiments.execution_spine._sha`, which is
  private and truncates to 12 characters by default.
- **Workaround here.** `_audit.content_hash`, used by `ex01_predictor_vs_controller.py` and
  `ex08_receding_horizon_shield.py`, repeats the recipe
  (`json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))`, full 64-hex digest).
- **Request.** Export `content_hash(obj) -> str` (full digest) from `experiments.execution_spine` or
  `agentic_spine`, next to `policy_version` and `state_hash`.

## 3. Root README pointer (optional)

Add one line under the repository layout: `chapters/ch05_stochastic_control/`, the Chapter 5 examples
(prediction vs control, value-loss bounds, receding-horizon control with the shield).

## 4. Spurious numpy warnings at the minimum version (for information)

Under Python 3.9.6 with numpy 2.0.2 (the `requirements.txt` floor) on macOS arm64, an ordinary `@` on
finite float64 arrays emits `RuntimeWarning: divide by zero / overflow / invalid value encountered in
matmul`. Results are unaffected (`ex05` prints byte-identical output under numpy 2.0.2 and 2.4.6), and
`tests/test_execution_spine.py` shows the same warnings. Consider a higher numpy floor or a pytest
`filterwarnings` entry; which numpy release stops emitting them was not checked here.
