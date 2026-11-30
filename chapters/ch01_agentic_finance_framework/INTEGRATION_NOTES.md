# Chapter 1: integration notes

Gaps in shared code that Chapter 1 hit, and how the chapter works around them. No
change outside `chapters/ch01_agentic_finance_framework/` is required for these
examples to run.

## agentic_spine

- **The shield stops at the first failing rule.** `DistributionalRiskShield.evaluate`
  returns at `CONCENTRATION_CHECK` for the NVDA order, so the decision carries no
  `distributional_report`, while the chapter's audit packet records VaR and CVaR for
  that rejection. `ex03` computes them from the public `simulate_losses_for_plot`.
  Suggested change: an `evaluate(..., all_metrics=True)` mode that still decides at the
  first failing rule but attaches the risk report.

- **`DistributionalShieldDecision.audit_id` is a random `uuid4`.** Two evaluations of
  the same proposal on the same state differ in that field, so it cannot be part of a
  replayable d_t. `ex05` maps the spine decision into the chapter's `ShieldDecision`
  without it, and `ex07` derives its own row ids from content. Suggested change: derive
  `audit_id` from a hash of the proposal, the state and the policy version, or accept an
  injected id factory.

- **Committee and negotiator contracts exist only in the notebook** (sections 21 and 24).
  `ex08` defines minimal local `AgentOpinion` and `NegotiationOffer` models with the
  notebook's field names. Suggested change: move `AgentRole`, `AgentVote`,
  `AgentOpinion`, `NegotiationOffer` and `NegotiationOutcome` into
  `agentic_spine.contracts` so the chapters can import one definition.

- **A fail-closed reject looks like any other reject.** When `evaluate` catches an
  exception it returns `status="reject"` with no flag; only the reason text ("Shield failed
  closed on ...") tells it apart from a rule that fired. `ex02` reads that prefix so that a
  failure is never rewritten or escalated. Suggested change: a `failed_closed: bool` field
  (or the exception type) on `DistributionalShieldDecision`.
