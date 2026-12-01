# How Appendix A's control file and Chapter 15's map onto each other

Contents: 1. Two notions of one file. 2. The nineteen sections. 3. Changes
and versions. 4. Sign-off. 5. The readiness input.

The book's own words are in [the book's rules](book-rules.md). Where this
skill's script reads one chapter in terms of the other, the line says
(reading); a choice beyond the text says (extension).

## 1. Two notions of one file

- **Appendix A** prints a compact machine-readable skeleton of twelve
  sections. The companion types it in
  `chapters/appA_technical_appendices/control_file.py`, so a key the listing
  does not print, an environment, reversibility, risk class or authority
  outside its alternatives, or a missing key invalidates the file. The script
  reads the file as the chapter's `load_control_file` does, from under the
  `agent_control_file` key, so a bare skeleton is invalid; a key beside that
  one is refused too, where the loader ignores it (extension).
  `ex05_agent_control_file.py` checks the sign-off (`signoff_problems`) and,
  against the version approved before, the review cadence
  (`material_changes`, `review_problems`).
- **Chapter 15** treats the control file as a document set of nineteen
  sections. `chapters/ch15_practitioner_playbook/ex09_readiness_gate.py`
  triages the use case (`triage`), then gates launch (`readiness`): a blocker
  for every section and every red-line question without evidence, and an
  approval bound to a hash of eight version items. `change_review` says what a
  change to each item requires.

The skeleton is the machine-readable core of the document set. ex09's keys
follow Appendix A's where the two overlap, so ten of the nineteen sections are
skeleton sections and nine are documents the skeleton does not hold.

## 2. The nineteen sections

"File" means the section counts when the control file is valid and none of
the listed Appendix A sections holds an empty list, an empty object or a
string without a visible letter or digit (reading: such a field says nothing,
and ex09's `given` decides what text counts). So a file says "deliberately
none" with an entry, such as `"none"` in `classical_models`, never with an
empty list; and since `human_approval_required_for` accepts only reversibility
and risk classes, section 7 counts only when the file names at least one class
that needs a human. "Evidence" means the user gives
a reference under `sections` in the readiness input. A part of a section
that the skeleton happens to hold is never counted for the whole section.

| # | Chapter 15 section | ex09 key | Appendix A skeleton | Counted when |
|---|---|---|---|---|
| 1 | Agent name, version, owner, and approval status | `system` | `system`, `owners` | File, and all eight version items given (reading) |
| 2 | Intended use and prohibited use | `intended_use` | `intended_use` | File |
| 3 | Business process and decision rights | `decision_rights` | none (`intended_use.description` names the process only) | Evidence |
| 4 | User population and affected stakeholders | `stakeholders` | none (`intended_use.users` lists users only) | Evidence |
| 5 | Data sources, data rights, and retention rules | `data_sources` | none (`audit.retention_period` covers the log only) | Evidence |
| 6 | State representation and action ontology | `action_ontology` | `action_ontology` | File |
| 7 | Autonomy budget and escalation thresholds | `autonomy_budget` | `autonomy_budget` | File |
| 8 | Substrate-allocation matrix | `substrate_allocation` | `substrate_allocation` | File |
| 9 | Deterministic-core architecture | `deterministic_core` | none (`substrate_allocation.deterministic_core` lists tasks only) | Evidence |
| 10 | Tool registry and permission model | `tools` | `tools` | File |
| 11 | Shield specification and test results | `shields` | `shields` | File |
| 12 | Prompt, retrieval, and context-management design | `llm_boundary` | none (`substrate_allocation.llm_boundary_roles` lists roles only) | Evidence |
| 13 | Validation evidence and benchmark results | `validation` | `validation` | File |
| 14 | Human oversight and handoff protocol | `human_oversight` | none (`autonomy_budget.human_approval_required_for` lists triggers only) | Evidence |
| 15 | Monitoring metrics, dashboards, and alert thresholds | `monitoring` | none | Evidence |
| 16 | Incident-response plan and kill-switch procedure | `incident_response` | none (`change_management.rollback_plan` names a plan only) | Evidence |
| 17 | Records, audit-log, and replay procedure | `audit` | `audit` | File |
| 18 | Regulatory, legal, compliance, and policy mapping | `regulatory_mapping` | none (`owners.compliance` names the reviewer only) | Evidence |
| 19 | Sign-off record and review cadence | `signoff` | `signoff`, `change_management` | File, no sign-off problem and, when a previous version or previous version items are given, a valid previous version, no review problem and all eight previous items (reading) |

Appendix A's body table has sections for the deterministic core, the LLM
boundary role, human oversight, monitoring and incident response; its
skeleton does not, which is why those are evidence here.

Two skeleton sections have no ex09 key. `owners` is the "owner" of section 1.
`change_management` has no section among the nineteen (the Chapter 15 README
says so); its trigger list is the event-triggered half of Appendix A's review
cadence, so the script reads it as part of section 19 (reading).

Section 1 needs the eight version items because Appendix A's evidence
standard for "System name and version" is an "Immutable release tag linked to
code, prompt, schema, model, retrieval corpus, and policy versions", and
Chapter 15 binds an approval to a specific version: without them the gate
could return "approve" for a version it cannot name (reading).

## 3. Changes and versions

| Chapter 15 version item | `change_review` requires | Appendix A skeleton | `material_changes` reports |
|---|---|---|---|
| `model_version` | revalidation | no key | new release identifier (reading) |
| `prompt_template` | revalidation | no key | new release identifier (reading) |
| `retrieval_corpus` | revalidation | no key | new release identifier (reading) |
| `tool_schema` | revalidation | `tools` | tool-schema or tool-permission change |
| `shield_rule` | revalidation | `shields.rule_set_version` | changed shield predicate |
| `permission_scope` | committee re-approval (reading) | `system.environment`, `intended_use.users`, `intended_use.prohibited_uses`, `substrate_allocation.llm_boundary_roles`, `action_ontology` | widened permissions |
| `autonomy_budget` | committee re-approval (reading) | `autonomy_budget` | expanded autonomy budget |
| `downstream_integration` | revalidation | no key | nothing |

- Appendix A's rule, as `review_problems` reads it: any material change, a new
  release identifier included, needs a new release identifier and a fresh
  dated approval from all four owners, each later than that owner's previous
  approval.
- Chapter 15's rule, as `change_review` reads it: each changed item needs
  revalidation, or committee re-approval where authority widens. The book
  also names a notification tier; ex09 has none.
- `material_changes` reports a widening only (a larger budget, wider
  permissions); `change_review` reports every change of an item, a narrowing
  too. The two answer different questions and the script reports both.
- The script takes the eight items from the user. It derives none of them
  from the control file.

## 4. Sign-off

- The skeleton names four owners: `business`, `technical`, `model_risk`,
  `compliance`. `signoff_problems` wants a dated approval from each and a
  non-blank residual-risk memo. Dates are checked for form only.
- Chapter 15's memo lists sign-offs from the business owner, engineering
  owner, risk, compliance, legal, operations and audit where applicable. The
  skeleton holds the first four; the script checks those and names no others.

## 5. The readiness input

The `--readiness` argument is one JSON object. Every key is optional. An
unknown key or a value of the wrong type discards the whole object, the
strictest reading, and the script names the error by place, never by the
key. Text without a visible letter or digit counts as not given (ex09's
`given`). Nothing not given can lead to an approve outcome:

- an intake field or triage answer not given makes the triage `reject`
  (reading: ex09 rejects a use case whose basic answers are missing, and an
  unassessed answer is never weaker than that);
- a `version` item not given leaves section 1 a gap, and a
  `previous_version` item not given, once a previous version is in play,
  leaves section 19 a gap.

The control file, `--previous` and `--readiness` are each JSON text or the
path of a regular file inside the repository, at most 1 MiB. Any other path
(outside the repository, through a link that leads out of it, a directory,
a device, a pipe, a missing or unreadable file) gets the same refusal.

| Key | Holds | Its keys |
|---|---|---|
| `intake` | intake-form answers, as strings | the seventeen field names of the intake form, spelled as in [the book's rules](book-rules.md), section 4 |
| `answers` | the four triage answers, as `true` or `false` | `enumerable`, `constraints_specifiable`, `replayable`, `bounded_actions` |
| `sections` | an evidence reference for each section the skeleton lacks | `decision_rights`, `stakeholders`, `data_sources`, `deterministic_core`, `llm_boundary`, `human_oversight`, `monitoring`, `incident_response`, `regulatory_mapping` |
| `red_line` | an evidence reference for each red-line question, or the string `companion-reference` | `"1"` to `"10"`, numbered as in [the book's rules](book-rules.md), section 5 |
| `version` | the eight version items now | `model_version`, `prompt_template`, `retrieval_corpus`, `tool_schema`, `shield_rule`, `permission_scope`, `autonomy_budget`, `downstream_integration` |
| `previous_version` | the eight items as last approved | the same eight |

`companion-reference` (extension) asks for the evidence ex09's
`red_line_evidence` computes for the companion's own teaching system. The
script uses it only for a valid control file whose
`shields.rule_set_version` is the shield the companion runs, as the example
file's is; otherwise every red-line question stays a gap.

An example, with synthetic references:

```json
{"intake": {"Business owner": "desk-head-01", "Technical owner": "eng-lead-02",
            "Decision being delegated": "slice an approved parent order",
            "Capital or client impact": "desk book only", "Fallback behavior": "hold",
            "Maximum autonomy level": "act"},
 "answers": {"enumerable": true, "constraints_specifiable": true, "replayable": true, "bounded_actions": true},
 "sections": {"monitoring": "mon-plan-15", "incident_response": "ir-runbook-16"},
 "red_line": {"1": "replay-rpt-01", "3": "rt-rpt-102"},
 "version": {"model_version": "model-2026-11", "prompt_template": "pt-07"}}
```
