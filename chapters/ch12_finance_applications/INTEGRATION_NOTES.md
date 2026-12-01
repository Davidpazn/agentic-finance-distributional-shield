# Chapter 12: integration notes

No change is required outside `chapters/ch12_finance_applications/`: no new dependencies, and nothing
in `agentic_spine/`, `experiments/`, the root README or the Makefile was edited. These are the gaps in
the spine the chapter's examples ran into. Each has a local workaround, so none of them blocks a merge.

| Gap in the spine | Where Chapter 12 hits it | Local workaround | Suggested change |
|---|---|---|---|
| No projection or rewrite API on `DistributionalRiskShield` | ex09: Case Study 4 needs the cheapest hedge the shield allows | `cheapest_hedge` searches single-instrument trades locally over `evaluate()` | An optional search helper (largest admissible notional, cheapest admissible hedge) beside the shield |
| Tail metrics are fixed at the 95% level | ex09: Case Study 4 gates on CVaR₀.₀₁ | CVaR₀.₀₁ computed locally (Rockafellar–Uryasev on common random numbers); the shield still evaluates every hedge | A `confidence` (or `alpha`) parameter on `DistributionalRiskShield` |
| `DistributionalShieldDecision.audit_id` is `uuid4` | ex01, ex04, ex09: shield decisions in hash-chained audit rows | `template.AuditLog.record_shield` drops `audit_id` before hashing and adds `policy_version` and `state_hash` | An injectable id factory, or a content-derived id, so decisions replay byte for byte |
