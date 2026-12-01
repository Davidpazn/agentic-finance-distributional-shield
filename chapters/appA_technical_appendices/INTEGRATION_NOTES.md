# Appendix A: integration notes

Changes outside `chapters/appA_technical_appendices/` that this chapter needs or exposed.
Nothing here was applied; each item is a request for the integrator.

## 1. Spine gaps hit by Appendix A (worked around locally)

| Gap in `agentic_spine` | Where it bit | Local workaround |
|---|---|---|
| `DistributionalRiskShield.evaluate()` stops at the first failing rule, so a concentration reject carries no VaR/CVaR | ex03, step 4 of the toy trace prints VaR next to the concentration breach | `negotiation.post_action_metrics` reads them from `simulate_losses_for_plot` with the shield's own formulas (a test checks equality with the shield's report) |
| No rewrite API | ex03, step 5 (negotiator rewrite) | `negotiation.largest_admissible_notional`: bisection over `evaluate()` |
| No escalate branch for missing authority: the book's shield (Π_t) escalates when "human judgment or missing authority is required"; the spine's shield returns allow for the rewritten order | ex03, step 6 of the toy trace | A mandate gate after the shield driven by policy data, `audit_contracts.MandateRules` (every counteroffer needs a named human approver); the spine's verdict is kept as `AuditPacket.shield_recheck` |
| Negotiator contracts exist only in the notebook (section 24) | ex03, the rewrite recorded in the audit packet | `negotiation.NegotiationOffer`, a minimal subset with the notebook's field names |
| Committee contracts exist only in the notebook (section 21) | ex09, the specialists' proposals | `ex09_feasible_set_committee.SpecialistProposal`, reusing `AgentOpinion`'s `role`, `agent_name`, `confidence`, `reason` and adding the proposed signed notional |
| No projection API onto the shield's deterministic limits | ex09, the protocol rule | `ex09_feasible_set_committee.feasible_interval` rebuilds Gamma for one symbol from `RiskPolicy` (a test checks no projected action fails an encoded gate) |

## 2. Shared NVDA scenario

`nvda_scenario.py` mirrors Chapter 1's scenario module constant for constant (only `main()`
differs). Reconcile the two copies at integration if they move into a shared module.

## 3. Committed audit log versus the appendix's minimal audit row

`data/execution_spine_audit_log.csv` does not carry the appendix's minimal audit row
(`audit_contracts.AuditRow`). Mapping from the printed fields to the CSV columns:

| Printed field | CSV column | Gap |
|---|---|---|
| `timestamp` | none | missing (the spine writes no time; a simulated or recorded clock would do) |
| `case_id` | `case_id` | present |
| `agent_role` | none | missing |
| `action_type` | none | missing (every packet case is implicitly `execute_trade`) |
| `symbol` | `symbol` | present |
| `side`, `notional` | `side`, `notional_value` | renamed |
| `pre_state_hash` | `state_hash` (+ `policy_version`) | portfolio only; the printed field covers portfolio and policy |
| `VaR95`, `CVaR95`, `tail_prob` | `VaR_95`, `CVaR_95`, `P_loss_gt_limit` | renamed |
| `rules_fired` | `rules` | renamed |
| `verdict` | `status` | the spine has no `rewrite` verdict |
| `post_state_hash` | none | missing |

Request: either add `timestamp`, `agent_role`, `action_type` and `post_state_hash` to the
execution-spine audit log (and document the renames), or state in `experiments/README.md` that
the CSV is the replay-hash log of the B0-B3 ablation, not the appendix's minimal audit row.

## 4. Lock file and hash manifest (ex04)

ex04 detects these by name and reports the run non-evidentiary while either is missing:

- `requirements.lock` at the repository root: `name==version` lines (for example `pip freeze`
  output). ex04 checks every pin against the running environment.
- `data/MANIFEST.sha256` in `sha256sum` format, with paths relative to the repository root, for
  example `sha256sum data/*.csv > data/MANIFEST.sha256` run from the root. It must list the three
  `data/execution_spine_*.csv` files.
