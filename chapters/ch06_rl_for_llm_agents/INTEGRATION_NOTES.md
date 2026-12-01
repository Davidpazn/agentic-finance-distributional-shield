# Chapter 6 integration notes

Requests for changes outside `chapters/ch06_rl_for_llm_agents/`. Nothing here blocks the
chapter: each gap is worked around locally on top of the spine's public API.

## Gaps in `agentic_spine` that Chapter 6 hit

1. **No execution-level admissibility.** The shields check one proposal against a portfolio; they
   have no notion of a child-order schedule (terminal inventory `q_T = 0`, no direction reversal,
   participation per interval). `ex05_shield_bounded_grpo.py` builds the schedule layer locally
   (`sample_schedules`) and sends every child order through `DeterministicRiskShield.evaluate` at the
   arrival price (`admissible`). If other chapters (11, 12) need the same layer, a small
   `ExecutionAdmissibility` contract in the spine would let them share it.
2. **No projection API.** The shields allow, escalate or reject; they cannot return the nearest
   admissible action `Pi_K(a)`. `ex04_benchmark_recovery_gate.py` and `ex06_primal_dual_cmdp.py`
   therefore project locally (clipping the trading rate or the position and turnover box) without
   calling `evaluate()`, and `ex05` projects inventory locally while checking each child's size
   through `evaluate()`.
3. **VaR/CVaR estimator is private.** The shield computes VaR and CVaR inside
   `DistributionalRiskShield._simulate_loss_distribution`, so it cannot be applied to other loss
   samples. `ex06_primal_dual_cmdp.py` re-states the same definition in `cvar()` (95% quantile, mean
   of losses at or above it) for RL episode losses. Suggested: a public
   `agentic_spine.var_cvar(losses, alpha)` that the shield itself calls.

## Repository wiring

4. **`make test` runs only `tests/test_execution_spine.py`.** Chapter tests are collected by
   `.venv/bin/python -m pytest chapters/ch06_rl_for_llm_agents -q` but not by the Makefile. Suggested:
   a target that runs `pytest tests chapters -q`.

No new dependencies: the chapter uses numpy, scipy, pydantic and the standard library only.
