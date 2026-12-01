# The book's rules on the agent control file

Contents: 1. Appendix A, the template and its skeleton. 2. Appendix A, review
cadence. 3. Chapter 15, the nineteen sections. 4. Chapter 15, use-case
triage. 5. Chapter 15, the red-line test. 6. Chapter 15, production readiness.

Chapter 15 is "From Architecture to Production: A Practitioner's Playbook";
Appendix A is "Technical Appendices and Reference Material". Quoted text is
the book's. What the companion adds is marked (illustrative), (reading) or
(extension), as in the chapter READMEs. How the two chapters' files fit
together is in [the mapping](chapter-mapping.md).

## 1. Appendix A, Agent Control File Template

"The document is not a prompt. It is the institutional record that states
what the agent may do, which substrate owns each decision, which evidence
supports deployment, and who is accountable when the system changes."

Minimum ownership fields, with the book's evidence standard:

| Field | Required content | Evidence standard |
|---|---|---|
| System name and version | Product name, agent name, release identifier, environment | Immutable release tag linked to code, prompt, schema, model, retrieval corpus, and policy versions |
| Business owner | Named accountable executive or desk owner | Owner has authority over the business process affected by the agent |
| Technical owner | Engineering owner and on-call path | Runbook, escalation tree, and rollback authority documented |
| Model-risk owner | Independent validation or model-risk contact | Scope decision: classical model, deterministic control, agentic boundary, vendor component, or composite system |
| Compliance owner | Legal/compliance reviewer | Mapped obligations: best execution, suitability, AML, recordkeeping, privacy, outsourcing, operational resilience |
| Review cadence | Scheduled review frequency and trigger events | Calendar review plus event-triggered review when authority, model, prompt, retrieval, schema, tool, or vendor behavior changes |

The control-file body names sixteen sections, each with questions to answer
and evidence to attach: intended use, prohibited use, action ontology,
autonomy budget, substrate allocation, deterministic core, LLM boundary role,
tool registry, shield, human oversight, validation, monitoring, audit and
replay, change management, incident response, and sign-off (for sign-off:
"Who accepted residual risk and under what conditions?", with "Dated
approvals, open issues, next-review date, production-readiness checklist").

The compact machine-readable skeleton, printed as pseudo-YAML:

```yaml
agent_control_file:
  system:
    name: "<system-name>"
    version: "<release-id>"
    environment: "<dev|shadow|limited-production|production>"
  owners:
    business: "<name / role>"
    technical: "<name / role>"
    model_risk: "<name / role>"
    compliance: "<name / role>"
  intended_use:
    description: "<business process>"
    users: ["<role>"]
    prohibited_uses: ["<blocked use>"]
  action_ontology:
    actions:
      - name: "<typed action>"
        reversibility: "<reversible|externally-visible|irreversible>"
        risk_class: "<R0-R4>"
        final_authority: "<human|deterministic-core|agent-with-shield>"
  autonomy_budget:
    max_steps: "<integer>"
    max_notional: "<amount or none>"
    max_time_horizon: "<duration>"
    human_approval_required_for: ["<condition>"]
  substrate_allocation:
    deterministic_core: ["<task>"]
    classical_models: ["<model>"]
    llm_boundary_roles: ["<extract|draft|summarize|classify|propose>"]
    human_judgment: ["<decision>"]
  tools:
    registry_ref: "<tool registry version>"
    sandbox_profile: "<profile id>"
    egress_policy: "<policy id>"
  shields:
    rule_set_version: "<shield version>"
    escalation_policy: "<policy id>"
  validation:
    benchmark_recovery: "<report id>"
    red_team_report: "<report id>"
    shadow_mode_report: "<report id>"
  audit:
    log_schema_version: "<schema id>"
    replay_procedure: "<procedure id>"
    retention_period: "<duration>"
  change_management:
    material_change_triggers: ["<trigger>"]
    rollback_plan: "<plan id>"
  signoff:
    approvals: ["<owner/date>"]
    residual_risk_acceptance: "<memo id>"
```

The companion stores the same keys as JSON and types them: every section
forbids a key the listing does not print, and the bracketed alternatives are
the only values accepted. "<owner/date>" is read as a role and a
YYYY-MM-DD date such as `business/2026-01-28` (reading); `human_approval_required_for` is
narrowed from free-text conditions to reversibility and risk classes
(extension); an optional `fallback.default_action` holds the stored default
action of Operating Principle 13, and must name a reversible
`deterministic-core` action of the ontology (extension). Signed means a dated
approval from each of the four owners and a residual-risk memo with a visible
letter or digit (reading): the skeleton has no field that ties an approval to
a release.

## 2. Appendix A, Review cadence

"At minimum, the control file should be reviewed on a fixed calendar cadence
and whenever a material change occurs. Material changes include: a new model
identifier or vendor endpoint; a prompt, policy, or system-instruction change;
a retrieval-corpus refresh; a tool-schema change; widened permissions; a new
data class; a changed shield predicate; an expanded autonomy budget; a
material incident; or a vendor notice that changes model behavior, logging,
retention, security, or availability. The review output should be a new
version of the control file, not an informal comment thread."

The companion detects the triggers the skeleton can show: a new release
identifier, a changed shield predicate, a tool-schema or tool-permission
change, an expanded autonomy budget and widened permissions. Model, prompt
and corpus changes arrive as a new release identifier (reading). A material
change without a new release identifier, or without a fresh dated approval
from every owner (each later than that owner's previous one), is a review
problem (reading). The calendar cadence, a new data class, a material
incident and a vendor notice have no key in the skeleton and are not
detected.

## 3. Chapter 15, The Agent Control File

"The agent control file is the central artifact of this chapter. It is the
document set that allows the system to be reviewed, approved, monitored,
audited, and retired." A complete control file contains:

1. Agent name, version, owner, and approval status.
2. Intended use and prohibited use.
3. Business process and decision rights.
4. User population and affected stakeholders.
5. Data sources, data rights, and retention rules.
6. State representation and action ontology.
7. Autonomy budget and escalation thresholds.
8. Substrate-allocation matrix.
9. Deterministic-core architecture.
10. Tool registry and permission model.
11. Shield specification and test results.
12. Prompt, retrieval, and context-management design.
13. Validation evidence and benchmark results.
14. Human oversight and handoff protocol.
15. Monitoring metrics, dashboards, and alert thresholds.
16. Incident-response plan and kill-switch procedure.
17. Records, audit-log, and replay procedure.
18. Regulatory, legal, compliance, and policy mapping.
19. Sign-off record and review cadence.

"The control file should be versioned. Any change to model version, prompt
template, retrieval corpus, tool schema, shield rule, permission scope,
autonomy budget, or downstream integration should be assessed for
materiality. Material changes should trigger revalidation."

## 4. Chapter 15, Use-Case Triage

Every candidate use case falls into one of four outcomes: rejected;
assistive (the model may summarize, extract, draft, explain or propose, but
cannot trigger financial action); recommend (ranked alternatives with
structured evidence, a human or deterministic policy engine approving any
action); or act under budget, "only for reversible or tightly bounded actions
after deterministic validation". The questions: what decision is delegated;
what can go wrong; is the action space enumerable; can hard constraints be
specified; can the decision be replayed; is there a fallback ("A model cannot
be its own fallback"); who owns the decision (a named business owner and a
named technical owner).

The use-case intake form (Practitioner Templates) has seventeen fields:
Use-case name, Business owner, Technical owner, Business objective, Decision
being delegated, Affected users and stakeholders, Data sources, Permitted
actions, Prohibited actions, Maximum autonomy level, Capital or client
impact, Required deterministic controls, Required human approvals, Fallback
behavior, Records and retention requirements, Initial risk rating, Approval
path.

The companion's triage maps the answers to outcomes (reading): no decision,
capital or client impact, fallback, business owner or technical owner, or a
decision that cannot be replayed, rejects; constraints that cannot be
specified keep it assistive; a requested level of `act` with an enumerable,
bounded action space acts under budget; otherwise it recommends (or stays
assistive when that is the level requested).

## 5. Chapter 15, The Red-Line Test: Ten Questions Before Production

"Production approval requires documented evidence on ten red-line issues."
In the book's order, which is the numbering the readiness input uses:

1. "reconstruct the causal path from observation to action without relying
   on the model's own explanation";
2. "tolerate a null or nonsensical model output without crashing";
3. "pass adversarial prompt tests aimed at policy violations";
4. "understand what happens when two instances of the same model interact";
5. "maintain a deterministic override for every model-mediated decision";
6. "the model cannot cause an irreversible action without explicit human
   approval";
7. "per-step reliability p has been measured on production-distribution
   data";
8. "the resulting T_max(p, epsilon) from Corollary (Autonomy horizon bound
   under independent step errors) remains inside the institution's risk
   tolerance";
9. "a rollback plan for provider-side model changes";
10. "evidence from red-team exercises, including any failures that existing
    governance did not detect".

"A missing answer on any of these issues is a production blocker."

The companion computes evidence for its own teaching system only (execution
spine B3, the autonomy worksheet, the red-team workbook); two of its entries
cite illustrative documents, and it leaves question 4 open because the
chapter has no two-instance interaction test. Its threshold of 1,000 trials
for question 7 is illustrative.

## 6. Chapter 15, Production Readiness

"Before launch, the responsible committee should receive a production
readiness memo." The memo includes: an executive decision ("Approve, approve
with conditions, reject, or return for remediation"); a use-case summary;
delegated rights; the autonomy budget; a control summary; validation
evidence; a monitoring plan; incident response; and sign-offs ("Business
owner, engineering owner, risk, compliance, legal, operations, audit where
applicable").

"The approval should be conditional on a specific version. A common failure
mode is to approve a system and then silently change the model, prompt,
retrieval corpus, or tool scope. The readiness memo should define which
changes require notification, which require revalidation, and which require
committee re-approval."

The companion's gate rejects on a triage reject, returns the memo for
remediation on any section or red-line question without evidence, and
otherwise gives "approve" for an assistive use case and "approve with
conditions" for any other, bound to a hash of the eight version items. Its
conditions, "monthly revalidation" and "revalidate on any material change",
are illustrative: the book asks for a fixed calendar cadence without naming
one. A change to the permission scope or the autonomy budget requires
committee re-approval and a change to any other item revalidation (reading);
the companion has no notification tier. The gate's outcome is input to the
committee. It is not the committee's decision.
