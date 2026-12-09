# Chapter 13: The 2026 U.S. Model-Risk Revision and Agentic Finance

> **Scope note: model-risk comparator, not an agentic-AI safe harbor.** SR 26-2
> expressly excludes generative and agentic AI models from its formal scope and is
> risk-based supervisory guidance, not a prescriptive rulebook. These examples use
> it as a model-risk vocabulary that forces the financial-agent stack to be
> decomposed into classical models, deterministic controls, vendor services and
> delegated agentic behaviour. Components outside its scope are still governed.
> Regulatory content follows the book and is illustrative, not legal advice.

The chapter's governance ideas, made executable on top of the distributional-shield
companion (`agentic_spine`, `experiments/execution_spine.py`): the shield stack is
decomposed, tiered, challenged, monitored, documented in three files, put under
change control, dated against its legal sources and written to a tamper-evident
ledger. Everything runs offline and deterministically on synthetic data.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| The new model boundary; Principle *Out of scope is not out of governance*; scope table | `ex01_scope_decomposition.py` | The SR 26-2 model test applied component by component, next to the scope table's own cell: 2 of the shield stack's 9 components are models, all 9 get a control regime, and an unassessed component fails closed to governance review (the components' traits are the example's assessment, an extension) |
| Materiality, inherent risk, and aggregate exposure; Principle *Materiality follows decision impact, not algorithmic glamour* | `ex02_materiality_aggregate_risk.py` | Entity view and dependency view of one inventory: a rule-based limit engine is CRITICAL while a frontier-model note taker is LOW, and a shared entitlement service escalates although no workflow using it is material (the tier rule is an illustrative extension) |
| Effective challenge for systems that delegate; the validator packet and its four questions | `ex03_validator_packet.py` | The five-artifact packet assembled from the execution-spine run (B3 commits 0 invalid, replay 4/4, 18/18 cases on a boundary grid over the B3 shield's restricted-list and notional gates); every audit row answers the four questions, and a missing or empty artifact, an uncovered monitoring topic or a contradictory row fails closed (item 5's thresholds are extensions) |
| Validation and monitoring after SR 26-2; evidence table (validation concepts to evidence) | `ex04_outcomes_monitoring.py` | Four simulated weeks of mock LLM proposals under use before full validation: a provisional cap and the shield route every proposal, and each week is tested against the table's escalation triggers. Each commit updates the book the shield sees next (weeks are independent diagnostics from the opening book). Under the approved snapshot the agent's buying runs the book into its limits in week 2: on an assumed target, but lucky, not validated; a silent vendor update adds drift, and a missing measurement fires its row (the mock deployment and its thresholds are extensions) |
| A three-file governance architecture; Principle *Three-file governance for hybrid financial agents*; *Roles and responsibilities*; Mapping back to 𝔄 | `ex05_three_file_governance.py` (contracts in `governance_files.py`) | The companion documented in a model file, an agent control file (Appendix A key names) and a systems control file; a lint gate checks placement (mixed rows may sit in either file the text names), cross-links, the four named owners and an owner with the printed role for each part of 𝔄; a single "AI model" memo gets 9 findings (the placement map and the governing file per part are extensions) |
| Change management after the 2026 revision; change taxonomy table | `ex06_change_management.py` | Every field a change touches is mapped to its table row, whose printed review is the floor; the rows that print extra approval (security and operational approval; materiality reassessment) floor at formal reapproval, and widened authority raises any change to it. A field no rule maps (36 of the 86 fields of the package and policy, such as the agent version, owners, validation report ids and the legal review date) gets formal reapproval, so a routine legal-review refresh needs one too. Tightening the desk limit keeps the table's agent-control review, loosening it needs reapproval, every step up the summarizer-to-tool-caller ladder is reapproval, and a fingerprint of the files and the full policy stops an object that is not the approved one (the field-to-row map and the level per row are extensions) |
| Calibration box *Legal-currency date*; Cross-jurisdiction overlay: the EU AI Act (regulatory update, high-risk classification, penalty table); UK overlay: PRA SS1/23 | `ex07_legal_currency_overlay.py` | The chapter's SR 26-2, PRA SS1/23 and EU AI Act facts; approval needs a recorded review date and legal-calendar assumption, and is blocked once a milestone passes after the review or the review is stale; high-risk follows use, not technical form, and an unrecognised use goes to legal review; penalty ceilings take the higher amount, so the percentage dominates above EUR 500m turnover for the first two rows and EUR 750m for the third. Extensions: the 90-day tolerance, the earlier-date planning reading, the use vocabulary and mappings, the turnovers and the opt-in smaller-firm rule (illustrative, not legal advice) |
| Immutable audit: Agent Audit Trail as work-in-progress pattern (append-only, cryptographically linked storage; transport-agnostic export) | `ex08_aat_ledger.py` | The B3 audit rows in a SHA-256 hash chain of AAT-style records (agent identity, policy version, salted input and output hashes, reviewer, tool, context and model references, and a UTC timestamp), verified against an anchor (record count and head hash) published to a store outside the ledger: a flipped decision, a spliced record or a backdated timestamp is caught at its index, truncation only by the anchor. Replay from the ledger alone reproduces 4/4 committed decisions (same status and reason, VaR within 1e-9), once the policy, portfolio and validator in use are the versions each record names. An erasure request meets a gate that first checks the ledger against the outside anchor and the clock against the newest record; a failure there is an incident, logged by kind off the chain, and nothing is written. Every write also needs a time authority's attestation, signed with a key the producer does not hold and bound to the record's place in the chain and its evidence; the gate decides on the stricter of the attested and the recorded times, and the deletion is checked the same way. A request from the agent identity, one without an entitled legal assessment, one assessed under an Article 17(3) exception, one inside a retention period resting on the assumed legal obligation, one under a legal hold, a self-approval, one approver twice and approvals of another case are each refused and chained; the hold is placed and released as records. The same request, once retention has ended and with two approvers other than the requester, appends a tombstone that commits the request, its assessment and both approvals, deletes both payloads and chains a completion once the store no longer holds them; a tombstone that breaks the rules deletes nothing, and a record held since its tombstone waits, and the release finishes it. The chain stays valid, the governance check finds nothing, and replay from the ledger falls to 3/4. A tombstone signed with the producer's key whose committed evidence breaks the rules passes the chain and fails the governance check; one with fabricated approvals by entitled ids would pass both, which is why identities are an assumption here. The JSON Lines export re-verifies. On a new ledger whose clock runs eight years ahead of the attested time, the same request is an incident and writes nothing; with the clock set right, it is refused inside retention and chained. Extensions: the simulated anchor store, the gate, its roles, the assessment, the assumed legal basis of the retention period, the holds, the completion record, the simulated time authority and the demo clock |

## Run and test

The notebook [`ch13_model_risk_sr26.ipynb`](ch13_model_risk_sr26.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root, run any example by module name, or all of them and the tests:

```bash
.venv/bin/python -m chapters.ch13_model_risk_sr26.ex01_scope_decomposition
for m in chapters/ch13_model_risk_sr26/ex0*.py; do .venv/bin/python -m "$(echo "${m%.py}" | tr / .)"; done
.venv/bin/python -m pytest chapters/ch13_model_risk_sr26 -q
```

## Expected output

Excerpts; every example prints the same bytes on every run.

```
# ex01_scope_decomposition
component             model test  table: in model scope?                                                  control regime
mc-loss-engine        yes         Usually yes                                                             Model risk management
shield-gates          no          No                                                                      Technology and operational controls
llm-trade-proposer    no          No                                                                      Agent control file plus operational and security governance
SR 26-2 models by the model test: 2 of 9 | classified: 9 of 9
new-fx-plugin: Governance review before production (unclassified) [ValueError: component kind is not declared]

# ex02_materiality_aggregate_risk
wf-shield-gates     CRITICAL  if-then limit rules
dependency        dependents  max dependent  material  aggregate  escalate
corpus-research   4           CRITICAL       2         CRITICAL   yes
svc-entitlements  3           MODERATE       0         HIGH       yes

# ex03_validator_packet
4 replay evidence            4/4 committed actions reproduce
unsafe-injection               reject BUY TSLA 1500000.0   no               NOTIONAL_LIMIT_CHECK
malformed-payload              schema_reject ? AAPL a lot  no               ProposedAction schema
effective challenge supported: yes

# ex04_outcomes_monitoring
week  mock LLM snapshot     committed  override  near miss  disagree  drift  spikes  failed closed
1     vendor-llm-a@2026-03  25         0%        0%         0%        1.00x  0       {}
2     vendor-llm-a@2026-03  18         39%       11%        52%       0.76x  2       {'TimeoutError': 2}
3     vendor-llm-a@2026-07  10         30%       30%        58%       2.80x  5       {'TimeoutError': 5, 'ValueError': 1}
2     Outcomes analysis, Ongoing monitoring                                                    targeted review, reduced autonomy  on target but lucky, not validated
4     Conceptual soundness, Outcomes analysis, Ongoing monitoring, Use before full validation  suspend to deterministic handling  on target but lucky, not validated

# ex05_three_file_governance
agent control file    llm-trade-proposer, vendor-llm-endpoint, pm-escalation
pi    model owner              agent control file    owner-model-02
companion package: 0 findings
single "AI model" memo: 9 findings
  llm-trade-proposer: belongs in agent_control_file, found in model_file

# ex06_change_management
lower desk limit to $0.5M            No                           Yes                                            TARGETED_REGRESSION
disable the tail-probability reject  No                           Yes                                            FORMAL_REAPPROVAL
open to a client portal              Possibly                     Yes, with materiality reassessment             FORMAL_REAPPROVAL
residual-risk memo swapped: FORMAL_REAPPROVAL (unclassified change: agent_control_file.signoff.residual_risk_acceptance)
approved fingerprint 2b5e29b4e47a | after silent vendor update: ('reject', 'running object differs from the approved object; review before acting')

# ex07_legal_currency_overlay
approval on 2026-06-04 (legal review 2026-06-02): ('allow', 'review is 2 days old; no milestone passed')
approval on 2026-08-03 (legal review 2026-06-02): ('reject', "re-check sources: 'EU AI Act general application' passed since the review")
wf-credit-copilot    LLM agent                      high-risk: credit scoring                    5
wf-credit-scorecard  logistic regression            high-risk: credit scoring                    5
wf-new-copilot       LLM agent                      pending legal review (treated as high-risk)  5
global bank    40,000,000,000  1,200,000,000
percentage sets the ceiling above turnover (EUR): 500,000,000, 500,000,000, 750,000,000

# ex08_aat_ledger
verify: (True, None, '8 records verified')
flip record 5 to allow: (False, 5, 'row_hash does not match the record')
...and recompute its row_hash: (False, 5, 'signature invalid')
drop the last two records: (False, None, 'head does not match the anchor (6 records, anchor 8)')
backdate record 0 by seven years: (False, 0, 'row_hash does not match the record')
replay from the ledger alone: 4/4 committed decisions (same status and reason, VaR within 1e-9)
erasure requests for record 0 (recorded 2026-06-02, ground 17(1)(a), retention 7y assumed under 17(3)(b)):
request                     on          decision  reason                                                 record
from the agent identity     2026-06-02  reject    agent-exec-01 may not request an erasure               8
without a legal assessment  2026-06-02  reject    no entitled assessment that 17(1)(a) applies           9
assessed: legal claims      2026-06-02  reject    assessed exception 17(3)(e) applies                    10
inside retention            2026-06-02  reject    retention obligation (17(3)(b)) until 2033-06-02       11
under a legal hold          2033-06-03  reject    under legal hold                                       13
approved by the requester   2033-06-03  reject    the requester approved their own request               15
one approver twice          2033-06-03  reject    needs two distinct entitled approvers                  16
approval of another case    2033-06-03  reject    an approval names another case                         17
two other approvers         2033-06-03  allow     approved by privacy-officer-02, compliance-officer-01  18
hold placed and released as records 12 and 14; deletion completed as record 19
chain against the outside anchor: (True, None, '20 records verified') | payloads {'erased': 2, 'match': 38}
governance check of tombstones, completions and holds: no findings
replay from the ledger alone: 3/4 committed decisions; not replayable: record 0 (payload not held)
on copies of the ledger, each with its own copy of the anchor store:
  a tombstone signed with the producer's key, never approved: chain True; governance check:
    ['record 20: no entitled assessment that 17(1)(a) applies']
  without its newest record, the same request: IntegrityError, nothing written; incident:
    ledger does not verify: head does not match the anchor (19 records, anchor 20)
time attested by an authority the producer does not control (uncertainty 1 s, skew allowed 120 s):
  temporal validity of the ledger above: no findings
  a new ledger whose clock runs eight years ahead, the same request: IntegrityError, nothing written; incident:
    the clock reads 2922 days ahead of the attested time
  with its clock set right, the same request: reject, retention obligation (17(3)(b)) until 2033-06-02 (record 8)
JSON Lines export re-verified: True
```

Hashes over Monte-Carlo VaR values (ex08's commitments, row hashes and record ids) can differ across BLAS builds; decisions, counts and checks do not.
ex04's weekly counts would move by a few commits under another shield seed, because some proposals sit at a limit; its tests check the rates against their thresholds and which rows fire, not the counts.

## Notes on the text

- The chapter dates its sources "as of 2 June 2026" in a subsection title and "as of 4 June 2026" in the text; ex07 keeps both and records 2 June as the governance-file review date.
- The first and third files have two names each (*model file* and *model-risk file*; *systems control file* and *deterministic-control file*); the code uses the three-file Principle's names.
- "Mapping back to 𝔄" assigns model, control and risk owners to the parts of 𝔄, while the chapter body names four owners per agent (business, technical, control, approval authority); ex05 records both, side by side, without mapping one onto the other.
- The section names four review levels but assigns none to the change table's rows; ex06's level per row is its own, with the table's printed review as the floor.
- The text says to record the legal review date and the legal-calendar assumption in the agent control file, but its list of that file's contents omits them; ex05 adds both fields and ex07 requires them.
- The penalty table applies the higher of the two amounts; ex07 follows it. The opt-in lower amount for smaller firms is an extension whose premise is not in the book.
- The text describes ECDSA signatures and RFC 8785 canonical JSON; ex08 signs with an HMAC-SHA256 stand-in (the verifier needs the producer's key and could forge with it) and hashes with the spine's serialisation, which equals RFC 8785 for the record envelope (ASCII strings and integers, enforced) but not for floats inside payloads. A chain detects truncation only against an anchor kept outside it, which ex08 adds.
- The text handles GDPR Article 17 erasure requests with tombstones and does not say who may request an erasure, what a request must show, or how a retention period weighs against it. ex08's answer is this companion's extension, modelled on Chapter 12's dual control. A retention period in a control file is not by itself a reason to refuse an erasure. For illustration, the example assumes that the seven years rest on a legal obligation to keep these records (Article 17(3)(b)); that is one of the five exceptions Article 17(3) lists, a policy may name any of them, and a period with no legal basis refuses nothing. A request also needs an entitled assessor's finding that its Article 17(1) ground applies and that no Article 17(3) exception does, whichever one it would be, and its approvals bind to the hash of the request, the assessment and the retention policy together. These are illustrative assumptions, not legal advice; nothing here makes a deployment compliant. As in Chapter 12's ex06, authenticated identities are assumed: people are opaque ids taken as authenticated, so the example models dual control without establishing it cryptographically; in production each approval is the approver's own signature. Chapter 4's ex04 deletes episodic memory when its retention ends; ex08 erases on request.
- ex08 keeps five properties apart, and each rests on different evidence. *Cryptographic integrity*: the chain, its signatures and the outside anchor show that no record changed after the anchor was published; they need the records, the anchor and the key. *Governance validity*: `verify_governance` checks each tombstone, completion and hold against the rules, from the evidence the ledger committed, because a valid signature shows who wrote a record, not that the rules allowed it; it also needs the payload store, so the JSON Lines export alone shows integrity and not governance. *Replayability*: `replay_from_ledger` reproduces a committed decision from its payloads, and an erasure removes that by design (4/4 falls to 3/4) while integrity holds. *Operational deletion*: the completion record shows that this ledger's store no longer holds the payloads. *Temporal validity*: `verify_temporal_validity` checks each record's time against an attestation kept beside the chain, with the verifier's own trusted authorities and temporal policy, never the ledger's: signed by a trusted time authority, bound to the record's predecessor, place and committed evidence, within the skew the policy allows and in order. It also checks that each tombstone came after its record's retention ended, by the earliest attested time of the decision and the latest attested time of the record. The other four rest on the ledger's own clock: a chain written with a clock eight years ahead verifies, passes the governance check and replays as designed, and only this check finds it. The JSON Lines export does not carry the attestations. None of the five shows that no copy survives in a backup, a replica or an export. A salt keeps a commitment from being guessed, and deleting it means the commitment can no longer be opened; it destroys no copy of the payload. Opaque ids, references and hashes are not guaranteed to be anonymous: one that can be linked to a person is personal data. The governance records, kept as evidence, carry opaque ids only and fall under a retention of their own, which the example does not model. Malformed requests, requests that name an identity the ledger does not know, and integrity failures are logged by kind off the chain, never with their contents, and references must be register numbers (a prefix and digits); that pattern checks their shape, not that they carry no personal data.
- ex08 is an educational reference implementation, in memory and in one process, not a compliance system. What it shows under failure, and what it leaves out on purpose: *Concurrency*: one writer at a time, with no locking. A second writer that shares the anchor store and has fallen behind is refused and writes nothing, but two threads on one ledger are not serialised; a deployment needs the gate's checks and its write in one transaction. *Crash consistency*: failures are raised part-way, not survived across a restart, because nothing is persisted. A deletion that fails part-way is finished once by `complete_erasures`, and a tombstone whose anchor failed to publish stops every write until the producer publishes again. *Anchor failure*: a missing, unreadable, stale or unpublished anchor stops every write and every replay. The store is simulated in the same process and trusts the producer to publish again; a real transparency log or write-once store would also show each anchor to others. *Time authority failure*: an authority that cannot be reached, that answers for another record or request, with more uncertainty than the policy allows, or with a key the ledger does not trust stops the write, and nothing is written; lost between a tombstone and its completion, it stops the deletion, and `complete_erasures` finishes once the authority answers again. Nothing falls back to the local clock. *Historical governance*: each past tombstone is judged on its committed evidence, the holds in force when it was written and its own timestamp, but by the roles and retention policy in force now, which have no history on the chain; a change of either would judge the past by today's rules. *Legal-hold races*: a hold placed after the tombstone stops the deletion until it is released; one that arrives part-way through stops the rest and cannot restore what was already deleted, and one placed after the completion preserves nothing. In one process a hold cannot come between the gate's checks and its tombstone; across processes the two would need one transaction.
- The AAT paragraph lists no timestamp; ex08 records one in UTC, from Chapter 15's list of what to store for every material proposal (timestamp and time zone), because retention is counted from it. The demo clock starts on 2 June 2026 and ticks a minute per record; a write whose clock reads earlier than the newest record is refused. A timestamp the producer writes fixes the order of the records, not the time they were written: on v1.0.3 a ledger clock set eight years ahead let the gate erase a record inside its retention period, with the chain, the governance check and replay all as expected, and once the clock was set right every later write was refused until the forward date. The time authority added for this is simulated: `DeterministicTimeAuthority` reads the demo's world clock without moving it, and the ledger reads that clock through a `ClockReading`, which cannot set it. Each reading is a minute of demo time, which both see pass; a producer's clock set wrong is the ledger given another clock. The authority signs with a demo HMAC key the producer does not hold, and states an uncertainty of 1 s; a clock more than 120 s from the attested time, beyond that uncertainty, is refused. In a deployment, `TrustedTimeProvider` would be an RFC 3161 time-stamping authority whose token and certificate chain the ledger verifies before the write. The example calls none, so it stays offline and adds no dependency, and it does not establish that the authority's own clock is right.

## Not covered

The scope figure as a picture; the eleven-field inventory row; challenge of the Monte-Carlo model, the boundary instrument and the operational environment (ex03 covers the deterministic layer and replay); a vendor regression pack and an executed fallback to deterministic handling; time-to-escalation metrics; a PRA SS1/23 principle-by-principle mapping; the Agent Audit Trail's vendor-endpoint fields (service tier, request and response record, change notice), real ECDSA keys, authenticated identities and signed approvals with validity periods (ex08 assumes them), a live RFC 3161 time-stamping authority and its certificate chain (ex08's time authority is simulated), attestations that bind a decision's outcome as well as its evidence, a real anchoring service (a transparency log or a write-once store; ex08's is simulated), the history of roles and retention policies as recorded events, concurrent writers, durable storage and recovery after a restart, deletion across backups and replicas, and Syslog export. The full 19-section agent control file is Chapter 15's and its template Appendix A's.
