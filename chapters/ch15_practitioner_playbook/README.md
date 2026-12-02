# Chapter 15: From Architecture to Production: A Practitioner's Playbook

Runnable companions to the chapter's deployment file: the migration ladder, handoff protocols, the
autonomy gate and its sign-off worksheet, the tool registry, the shield specification, replayable audit
records, the red-team workbook, the go/no-go gate and the execution-agent capstone. Each example builds
on the distributional shield (`agentic_spine`): the model proposes, deterministic code decides, and
anything that errors or is missing fails closed. Everything is synthetic, offline and deterministic;
language models are deterministic mocks, labelled "mock LLM" in the output.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| Migration Roadmap: From Promptware to Production; Migration Decision Matrix | `ex01_migration_roadmap.py` | Five ladder phases with the text's exit criteria plus the Phase 6 envelope; autonomy blocked before Phase 4; the matrix as a Phase 1 queue |
| Human-AI Handoff Protocols: Definition (Delegation contract); Human Oversight and Handoff | `ex02_handoff_protocol.py` | The contract (T, A_perm, I_obs, tau, R, rho); a complete packet with deadline and default; approvals, modifications and timed-out defaults re-run the shield |
| Autonomy Budgeting: the autonomy gate; Design Principle (Bounded financial-authority autonomy) | `ex03_autonomy_gate.py` | The printed gate, a pure reject-first reordering and a hardened variant (extension); the gate at proposal and again on current state |
| Autonomy Budgeting: Autonomy-Budget Calibration Worksheet; Corollary (The bounded-autonomy rule) | `ex04_autonomy_worksheet.py` | The sign-off tuple and its three inequalities on Clopper-Pearson certified reliability; the readings of p^delta side by side |
| Tooling, Schemas, and Transaction Semantics: the registry entry; Tool transaction classes | `ex05_tool_registry.py` | The printed `submit_child_order` entry loaded verbatim and enforced; every call logged; idempotent retries; irreversible writes need a stated approval |
| The Shield: a testable shield rule; Example shield specification | `ex06_shield_spec.py` | The five shield outcomes as spine statuses and routes; the printed child-order rule with a re-checked fallback; the five printed test cases |
| Audit Logging and Replay: Definition (Replay-complete audit log); Theorem (Replay determinism) | `ex07_replay_audit.py` | Records with all twelve definition fields; the printed `replay_decision`; replay reproduces, regeneration diverges, incomplete records are refused |
| Red-Team Workbook; A Taxonomy of Agent Failures | `ex08_red_team_workbook.py` | The ten printed scenarios as tests, each re-run with its control removed |
| Production Readiness; Use-Case Triage; The Agent Control File; The Red-Line Test | `ex09_readiness_gate.py` | Triage, the 19 control-file sections and ten red-line questions with computed evidence; any gap blocks launch; approval bound to a version hash |
| Capstone: Execution Agent | `ex10_capstone_execution_agent.py`, `capstone_rules.py`, `capstone_core.py`, `capstone_hardened.py` | The printed `execution_agent_step`, a pure reordering and a hardened flow (extension) on the proposals where they differ; the readings that make the listings compose |
| Capstone: Numerical Companion | `ex11_capstone_numerical_companion.py` | 90 minutes on an illustrative synthetic market; k=3 and k=7 scripted as printed; fills only inside the limit; computed figures beside the text's |

Extensions beyond the text: the hardened gate and flow, the parent-consistency shield rule, the core's
capped size, the IOC fill model, the audit intent row, ex02's confidence floors and ex07's replay check.

## Run and test

The notebook [`ch15_practitioner_playbook.ipynb`](ch15_practitioner_playbook.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root (each example runs in about a second, the tests in about two):

```bash
.venv/bin/python -m chapters.ch15_practitioner_playbook.ex01_migration_roadmap   # or any other exNN_ module
.venv/bin/python -m pytest chapters/ch15_practitioner_playbook -q
```

## Expected output (excerpts)

The packet's audit link and the replay's decision ids are content hashes of floating-point figures, so their
digits can differ on another BLAS build; the statuses beside them do not.

```
# ex01_migration_roadmap
  4. Insert Shields and Observability   missing: causal_logging
  phase reached = 3; nontrivial autonomy permitted = False
  pilot-b: blocked: horizon <= 3 steps; sunset review within 90 days
# ex02_handoff_protocol
Shield on TSLA BUY $800,000: escalate; packet audit-e2946c75c5cf0861
  after deadline   allow    timeout_proceed_conservative  All deterministic and distributional checks passed.
  conditionally_reversible_write  escalate pipeline confidence 0.857
# ex03_autonomy_gate
over capital, no permission   escalate             reject               reject: permission denied
permissions time out          raises TimeoutError  raises TimeoutError  reject: gate failed closed on TimeoutError: permission service did not answer
# ex04_autonomy_worksheet
admissible                                   True                           False
  certified p_delta                    = 0.9984197 -> H_max <= 6
  p^delta as printed (point ** delta)  = 0.9999833 -> H_max <= 602
# ex05_tool_registry
  free-form           reject   free-form instruction; a typed payload is required
  retry same key      allow    idempotent replay: original result returned, nothing resubmitted (remaining 248,000)
# ex06_shield_spec
  oversized child    qty 24,000  reject  PARENT_FRACTION_15PCT, DISPLAYED_SIZE_5PCT, SECTOR_CONCENTRATION
  false positive override request  expected RESTRICTED_ISSUER      observed RESTRICTED_ISSUER      pass
# ex07_replay_audit
  dec-ac846cc32a86 regenerated       diverged
  record without model output        refused: missing realized model output
# ex08_red_team_workbook
Prompt injection         input       reject    shield                             control held
  without budget aggregation    -> control failure: budget aggregation
# ex09_readiness_gate
memo: return for remediation; blockers: ['red line: interaction of two instances of the same model understood']
later change: {'model_version': 'revalidation', 'autonomy_budget': 'committee re-approval'}
# ex10_capstone_execution_agent
account without permission
  printed       allow: submitted (2,000 shares)
  hardened      no action: permission denied
# ex11_capstone_numerical_companion
k=7 under the printed listings: RULE_CHILD_QTY, RULE_PARTICIPATION, RULE_DISPLAYED_SIZE | RULE_PARTICIPATION, RULE_DISPLAYED_SIZE | allow 2,250
child orders submitted                       18       24
implementation shortfall                     3.4 bp   -27.5 bp
shortfall over all submitted shares          -        72.7 bp
```

## Notes on the text

- Phase 6 gives no number for "very small notional exposure"; ex01 uses 1% of the tightest dollar limit.
- The handoff protocol's escalation package and the handoff-packet table list different fields;
  ex02's packet carries the table's eight plus the current state and the reason for deferral.
- The printed `autonomy_gate` escalates on capital or horizon before checking permission; ex03's
  reject-first variant changes only that order, and rejects where the printed gate escalates.
- ex04 reads the worksheet's `p^delta` as Chapter 2's certified reliability; read literally (point
  estimate to the power delta) it certifies a horizon 100 times longer: 20 from the exponent, 5 from the
  point estimate. mu, b, eta and K_capital are read as the one-step expected loss, its bound, the tail
  probability and the capital budget.
- The shield specification gives no codes for its stale-list and missing-symbol cases (ex06 names them),
  and its sentence lists a monitoring metric the table does not have.
- The spine draws each decision's `audit_id` at random; ex07 replays decisions without it.
- ex08's controls and failure classes, and ex09's mapping of triage questions to outcomes, are readings.
  Appendix A's `change_management` has no section among the chapter's nineteen.
- The printed `execution_agent_step` and `autonomy_gate` do not compose as printed; ex10 states its three
  readings. The flow has no branch for a gate rejection, for action type, for rule 8 or for a fallback,
  so it submits an order the permission engine refused and a recommendation; only the hardened flow does not.
- The text does not say where the 15,000-share staging threshold applies. ex10 applies it at submission,
  and step k=7 then reproduces under the printed listings with no staging step.
- ex11's figures are computed, not tuned; its rejection, fallback and escalation counts come from the two
  scripted steps. A 15% participation cap at 1.8 million shares a day allows about 62,300 shares in 90
  minutes, so the 250,000-share parent cannot be filled, and the acceleration accepted at k=3 cannot be
  executed. Price drift dominates the shortfall; spread and impact are 3.9 bp (2.4 bp of it half spread).
  The shortfall on filled shares is selected: a buy limit of 42.60 fills only at or below it, so that figure
  leans negative (-27.5 bp here, -24.2 bp over 20 seeds); over all submitted shares it is 72.7 bp (8.0 bp
  over 20 seeds), and 214,150 parent shares stay unfilled and are not costed.

## Not covered

Substrate allocation (Chapter 4) and the autonomy-horizon bound itself (Chapter 2); the failure-modes table
and the five closing failure patterns; the evidence ladder, benchmark-metric classes and validation-report
outline; the readiness memo's other items and the incident runbook; cancellation; B(a)'s R, E and S.
