# Chapter 4: Substrate Allocation, Memory, and Coordination

Runnable companions to Chapter 4. Each example takes one section or formal statement and makes it
concrete on the distributional-shield reference system: language models propose, typed and
deterministic components decide, and every check fails closed. The examples run offline and
deterministically. Mock LLMs are labelled in the output, and parameters the text does not give are
named constants marked "illustrative, not from the text"; anything beyond the text is labelled an extension.

## Book to code

| Section, statement | Example | What it shows |
|---|---|---|
| The Verification Gap: Proposition (Verification gap), its Corollary, Remark (Scope) | `ex01_verification_gap.py` | For any test budget n, a policy with an open-ended scratchpad passes n tests and breaches at step n + 1; the run-time shield rejects it. A bounded scratchpad is checked exhaustively. An illustration, not a proof of undecidability. |
| The test is decidable: Definition (Acceptance predicate) and its three regimes | `ex02_acceptance_predicate.py` | V exhibited for a bank statement (a parser satisfies it), 10-K risk factors (a mock LLM proposes, V disposes) and a redesigned analyst note; "senior-analyst style" has no V and stops. Wrong outputs a printed predicate accepts are flagged. The shield as V accepts the execution-spine packet's four safe cases. |
| The Gray-Zone Test: Diagnostic (Substrate assignment in the gray zone), its worked table; Definition (Autonomy levels) | `ex03_gray_zone_assignment.py` | The diagnostic as a total, fail-closed function. Read as score bands with thresholds at 0.5, the band reading is consistent with all six rows of the worked table; read as one score per level, at most four rows match. Extension: each assignment caps the autonomy level. |
| Memory, Identity, and Tool Use: Memory is a Systems Problem | `ex04_memory_classes.py` | One position question answered from model prior, working, episodic and institutional memory. The shield reads the book of record, so wrong sizes that breach a limit are rejected; the episodic store is entitled, hash-chained and erases at retention without breaking the chain. |
| Tool Call as Transaction: Definitions (Tool-call transaction properties, Compensation action), Proposition (Idempotency requirement), LLM-managed retries; Identity and Authorization | `ex05_tool_call_transaction.py` | A sqlite ledger keyed on the idempotency key. With lost acknowledgements, a mock LLM's own retries (the unshielded baseline) file three orders; the engine, behind authorization and the shield, files one. Compensations pass the same gates, and a refused one goes to a human. Dual control needs two credentialed approvals, whatever the rationale claims. |
| Communication Protocols: Protocol Design Principles, Protocol Observability | `ex06_typed_protocol.py` | A gate that checks a typed envelope, authentication, authorization, a typed and minimal body bound to the sender's identity, replay safety and the rate limit, in that order, with one observability row per message. |
| Schema Evolution: Definition (Schema-change request), Maintenance Principle (Adaptive formalism) | `ex07_schema_evolution.py` | The governance path for a schema table like ex06's. A mock LLM's free-text field is refused; its SCR cites the rejected messages; only a registered human owner who did not draft it can approve; decisions are logged; old messages stay valid. Extension: the version is refused after its review day. |
| Shared Priors as Correlation: Proposition (LLM recommendation kernels and conditional correlated equilibrium), Theorem (Existence…), Definition (Obedience gap), Example: two execution agents | `ex08_obedience_gap.py` | The fast/slow stag hunt: agents sharing weights z play a kernel with obedience gap 0; mock agents with separate weights give 0.4966 (the analytic independent kernel, 0.48). Linear programming finds a welfare-maximal and a welfare-minimal correlated equilibrium. |
| Empirical Test for the Shared-Prior Hypothesis: Empirical Protocol, Protocol Rule (Correlation deployment gate); Collusion Risk Assessment Matrix | `ex09_correlation_gate.py` | rho_hat, Delta_FM and Delta_lang over four matched synthetic deployments, with one-sided bounds from a block bootstrap stratified by regime. The gate blocks on either bound, even when the point estimate is inside tolerance, and fails closed without a stressed regime. |
| Classical Pathologies: Information cascades; Example: excluding information cascades | `ex10_information_cascade.py` | An exact Bayesian simulation (coin flip on a tie) reproduces the Bikhchandani-Hirshleifer-Welch cascade probability, shown beside the printed expression. Sealed submissions remove every cascade, meeting both conditions of the removal Proposition. |
| The Three-Game Decomposition: Proposition (Cheap talk…); When a Protocol Forbids a Class of Equilibria: Proposition (Removal-based protocol exclusion), market-maker example | `ex11_protocol_exclusion.py` | Over every pure-strategy equilibrium on a five-point grid, free messages add one in which a client's order direction leaks into a quote (\|b\| <= 1/2); removing the message class excludes it. Grim trigger sustains a collusive spread only with read_tape and delta >= 1/2. |

## Run and test

The notebook [`ch04_substrate_memory.ipynb`](ch04_substrate_memory.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root (each example runs in a second or two):

```bash
.venv/bin/python -m chapters.ch04_substrate_memory.ex01_verification_gap
for f in chapters/ch04_substrate_memory/ex*.py; do .venv/bin/python -m chapters.ch04_substrate_memory.$(basename "$f" .py); done
.venv/bin/python -m pytest chapters/ch04_substrate_memory -q
```

## Expected output (excerpts)

```
# ex01
 n_tests  passed_all_tests  first_breach_step  breaches_without_shield  breaches_with_shield shield_status_at_breach
   10000              True              10001                        1                     0                  reject
# ex02
two amounts transposed             1  0
10-K risk factors             mock LLM: empty extraction  1    False                 wrong output accepted
# ex03
       Extract covenants from a loan agreement M/M/H/M          LLM boundary role (0.35, 0.35, 0.8, 0.35)        True
Single-score reading {'Low': 0.2, 'Medium': 0.5, 'High': 0.8}: best over all 256 threshold choices is 4 of 6 rows
(D, V, U, R) = (0.2, 0.0, 0.8, 0.2), no verifiability at all: LLM boundary role
# ex04
 working memory     750000.0      250000.0               0.48 reject
 book of record     950000.0       50000.0               0.40  allow
# ex05
mock LLM, no shield: 3 order(s) committed [('AAPL', 'BUY', 100000.0), ('AAPL', 'BUY', 120000.0), ('AAPL', 'BUY', 100000.0)]; caller saw fill-llm-call-2
   engine, shielded: 1 order(s) committed [('AAPL', 'BUY', 100000.0)]; caller saw fill-e4fe071efb2a
# ex06
 6.5 agent-03       risk portfolio_manager         opinion 921cffd9 reject body role or name does not match the authenticated sender
10.0 agent-01   research portfolio_manager         opinion 0d31b133 reject                                                rate limit
# ex07
mock LLM names itself owner: refused (approver is not a registered owner)
owner approval: registered v2, justified by ['6c755d9223db', 'fb7839e7172e']
# ex08
independent, P(slow) = 0.71        0.5041        0.0841            0.4118   3.9574 0.0213            0.05-CE
 mock LLM, separate weights        0.3630        0.1556            0.4815   3.0443 0.4966 not an equilibrium
# ex09
       shared weights, chatty free text     0.515 0.531       0.094   0.121 remediate                       0.149
   point estimate inside, bound outside     0.093 0.105       0.036   0.054 remediate                       0.021
# ex10
  p  k  simulated    BHW  text_as_printed
0.7  1     0.0000 0.0000           0.2100
0.7  2     0.7895 0.7900           0.3759
# ex11
0.6 [(0.5, 0.5)]             [(0.5, 0.5)]    True               False    True     True               False
  0.50                      True                        False
```

## Notes on the text

- ex02: both worked predicates check necessary conditions only. The bank statement's reconciliation
  accepts two transposed amounts (`V_as_printed` beside a `V` that meets the Definition); the 10-K
  predicate accepts a quote filed under the wrong category and an empty extraction.
- ex03: if each level is a band of scores and a threshold may sit inside the Medium band, the band
  reading is consistent with all six rows of the worked table; with one score per level at most four
  rows match. Some profiles match no line (ex03
  sends them to "Stop. Redesign.") and rule 1 overlaps rules 2 and 3 (applied first). Lines 2 to 4
  never read V, so a workflow with no verifiability can get "LLM boundary role", where the
  acceptance-predicate test (ex02) stops a task with no V.
- ex08: the example's ψ_μ is read as the joint action law, the kernel Q_s of the Proposition.
- ex09: the risk matrix does not say how the six levels combine; ex09 reads two or more High factors
  as High (read from the text), one High or any Medium as Medium, and Low otherwise. The protocol's
  fourth deployment (hetero/free) enters neither premium; ex09 reports its rho_hat only.
- ex10: the text bounds the cascade probability by 1 - (1 - p(1-p))^k. The simulation matches
  1 - (p(1-p))^floor(k/2) instead; the printed expression is positive at k = 1 and moves in the
  opposite direction in p.
- ex11: the Proposition holds for sets of Nash profiles; counted in equilibrium outcomes, cheap talk
  enlarges the set only while an informative equilibrium exists (\|b\| <= 1/2 in this game).

Not covered: the No-LLM Catalog (a table); "approximate determinism" at 0.995 per step (Chapter 2 owns
the autonomy-horizon table); isolation and durability of tool calls (ex05 shows atomicity and idempotency);
the case where no removal can exclude a bad equilibrium; routing actions by autonomy level; the
mean-field formulations (Chapter 7); the common-signal covariance identity (Chapter 2); sagas (Chapter 8).
