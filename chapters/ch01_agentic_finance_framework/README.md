# Chapter 1: The Agentic Finance Framework

Runnable companions to Chapter 1. Each example takes one section or formal statement of the
chapter and runs it on the distributional-shield reference system in `agentic_spine/`: the
language model proposes, typed contracts and the shield decide, and every decision leaves
replayable evidence. Everything is synthetic, offline and deterministic; two runs print the
same bytes.

## Book to code

| Book section or statement | File | What it shows |
|---|---|---|
| Why finance technically needs agents: Design Principle (Technical necessity test for financial agents) | `ex01_technical_necessity_test.py` | The principle's eight closed-loop requirements and six deterministic substrates, as printed, applied to five workflows the chapter names. Dropping any one requirement removes the justification; routing the workflow to a fallback substrate is the example's rule (extension). |
| Admissibility as a set-valued control problem: Design Principle (Separation of proposal and authority) | `ex02_admissible_set_shield.py` | K_t as an intersection of layers. Pi_t's four branches on the spine's book: allow, rewrite to argmin D_t (checked again before execution), escalate, reject. Model confidence and rationale never change the route; a failing permission service rejects. |
| Distributional shielding: Example (Post-action rejection under a distributional shield) | `scenario.py` | The book-scale NVDA book: USD 1.23B NAV, 8.1% NVDA, 10% single-name cap, VaR95 budget 2.5% of NAV. Shared with Appendix A's replay trace. |
| Distributional shielding: Example (Post-action rejection under a distributional shield) | `ex03_nvda_distributional_shield.py` | The USD 75M NVDA buy judged on the post-action book, `text` beside `computed`. The USD 18M counteroffer commits only if the same shield allows it and the robust CVaR gate holds at the worst law of the ambiguity set (extension: the set is the notebook's section 17 regimes). Also the audit packet. |
| Belief formation as evidence engineering | `ex04_belief_evidence_graph.py` | rho_t on the chapter's wealth-management instruction: an evidence graph, facts with provenance, and the four diagnostics. A missing tax residence escalates, a missing report colour is ignored, and a source dated after the belief is a gap. |
| Formal model (the architecture A) and Runtime sequence | `ex05_runtime_sequence.py` | rho, pi (a mock LLM behind a typed interface, in `_mock_llm.py`), Pi (belief, schema and the spine shield, with step 4's idempotency check first), E (a narrow adapter that executes only an allow the shield confirms), M (the chapter's contract as the record) and J, over seven requests. Every stage fails closed; injected, unmappable and malformed requests never reach the book; a repeated key re-evaluates nothing, and a key reused for another payload is rejected. |
| The minimal production contract | `contract.py` | The listing field for field, plus `Strict*` subclasses that reject unknown fields, non-UTC timestamps, malformed hashes, out-of-range metrics, blank idempotency keys, and an execution without an allow. |
| The minimal production contract: the five validities | `ex06_production_contract.py` | Syntactic, semantic, financial, authority and replay validity (decision and execution result), checked separately on recorded contracts. Each defective record fails exactly one. |
| Audit invariants | `ex07_audit_invariants.py` | l_t as a plain SHA-256 hash chain (h(H_t) is the chain head `prev_hash`), anchored by a head and length kept apart from the ledger (extension). Causal ordering (every execution follows an allow), version completeness, idempotency, and replayability of both d_t and y_t, plus chain integrity, against tampering and faulty writers. |
| Multi-agent committees and bounded negotiation | `ex08_committee_negotiation.py` | A unanimous mock committee forwards the USD 75M buy and the shield still rejects it. Negotiation accepts only steps with R_t(a^{k+1}) <= R_t(a^k) for every hard risk functional, and ends at the USD 18M staged VWAP order, which the same shield allows. |
| What must never be delegated to the language model; The deterministic core is not magic: Protocol Rule (Validation obligations of the deterministic core) | `ex09_control_files.py` | A deployment review of ex05's components. No language-model component may own a non-delegable function. Each deterministic control needs the five artifacts (versioned dependencies with a tolerance and a fallback, a named owner and a different reviewer), and its test vectors run against the real shield and adapter, so a bad reference feed fails a test. Only the stale-rule monitor has a detector (extension); the other three are declared. |

`hashing.py` holds the content-address function h(.), with the same serialization as
`experiments.execution_spine`.

## Run and test

The notebook [`ch01_agentic_finance_framework.ipynb`](ch01_agentic_finance_framework.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root, with any module in the table:

```bash
.venv/bin/python -m chapters.ch01_agentic_finance_framework.ex03_nvda_distributional_shield
.venv/bin/python -m pytest chapters/ch01_agentic_finance_framework -q
```

Each example runs in about a second; the tests take a few seconds.

## Expected output (excerpts)

```
# ex01_technical_necessity_test
Execution desk child-order recommendation              0  agentic architecture
    fallback convex program; the text: "an optimizer can produce an execution schedule if all parameters are known"
Vanilla swap pricing                                   8  pricing formula
Treasury hedge exception, any one of the 8 requirements dropped: not justified as agentic; fallback approval table
# ex02_admissible_set_shield
oversized         risk        reject      rewrite     BUY AAPL 420,000
soft-risk-breach  risk        escalate    rewrite     BUY TSLA 360,000
permission-down   permission  reject      reject      -
# ex03_nvda_distributional_shield
NVDA weight              10.0%   14.2%     14.2%
VaR95 (1d, % NAV)        2.50%    3.4%     1.42%
  order: normal 1.78%  crisis_4x_covariance 3.57%  student_t_df4 1.92% -> fail
counteroffer USD 18M: shield allow, robust gate pass -> committed: BUY NVDA 18,000,000
# ex04_belief_evidence_graph
first retrieval: escalate | G_t: 5 nodes, 5 edges
  action relevance      blocking: tax_residence, risk_profile | ignored: report_colour
after request: sufficient | G_t: 7 nodes, 8 edges
# ex05_runtime_sequence
4  req-005  BUY TSLA 1,500,000      reject  -
6  req-001  BUY AAPL 100,000        allow   ord-0001 (repeated key: original outcome)
J: requests 7, fills 3, duplicates_suppressed 1, rejected 3, executed_without_allow 0, var_budget_used 0.70
# ex06_production_contract
record                      syntactic  semantic   financial  authority  replay
restricted symbol GME       pass       pass       FAIL       pass       pass
VaR edited after the fact   pass       pass       pass       pass       FAIL
# ex07_audit_invariants
ledger                            chain        causal       version      idempotency  replayability
last row deleted                  FAIL         pass         pass         pass         pass
adapter executes a rejected trade pass         FAIL         pass         pass         FAIL
idempotency keys ignored          pass         pass         pass         FAIL         FAIL
# ex08_committee_negotiation
C_t: forward True | Pi_t: reject (Single-symbol exposure 14.20% exceeds limit 10.00%.)
2            45.0M   1.30%   1.63%  11.76%  refused: raises VaR95, CVaR95, P(L>l_max), weight, gross, ADV  -
4            18.0M   1.20%   1.50%   9.56%  monotone                                                       allow
# ex09_control_files
as built: go
reference feed drops GME: no-go
  risk-shield        failing test vector: restricted symbol
```

## Notes on the text

- `ex01` reads the chapter's "an optimizer" (execution desk) as a convex program and its "simple
  rule engine" (treasury exception) as an approval table; the principle's list has neither name.
- Pi_t's four cases can hold at once (rewritable yet lacking authority; or lacking authority with
  no admissible action); `ex02` reads them in the printed order.
- NVDA example: the text prints VaR95 3.4% and CVaR95 5.9% after the trade; `ex03` computes 1.42%
  and 1.78% under the scenario's normal law (closed form 1.42% and 1.79%). Under a normal law at
  the scenario's 3.4% daily NVDA volatility, adding 6.1% of NAV raises VaR95 by at most 0.34% of
  NAV, so 3.4% afterwards means the book was over its 2.5% budget before the trade.
- The figure caption says the trade violates the CVaR budget, but the example gives none; the
  3.17% that `ex03` prints is illustrative.
- In the spine the concentration breach rejects the NVDA order. Without it, a VaR95 above the
  scenario's loss limit (2.67% of NAV) would also reject, on the tail-probability rule; only a
  VaR95 between 2.5% and 2.67% would escalate.
- The text says the USD 75M order "may fail concentration and liquidity". In the scenario it
  fails concentration only: it is 0.6% of NVDA's ADV against a 15% limit.
- The contract listing writes `X | None`, which needs Python 3.10; `contract.py` writes
  `Optional[X]`. The listing also accepts unknown fields and any timestamp string, so the
  fail-closed checks live in the separately named `Strict*` variants.
- The belief section lists eight node attributes; the contract's `EvidenceRef` has six of
  them. `ex04`'s `EvidenceNode` adds owner and retention policy.
- Runtime-sequence step 4 lists idempotency among the shield's checks; `ex05` looks the key up
  first, so a repeated key returns its original outcome.

Parameters the text does not give are named constants marked illustrative. Regulatory and
governance details (suitability, entitlements, review intervals) are illustrative, not legal
advice. Related material elsewhere: the acceptance predicate in Chapter 4, multi-role
committee debate in Chapter 7, the Agent Audit Trail ledger in Chapter 13, and the replay of
the same USD 75M order in Appendix A.

Not covered: the engineering-bridge table, the abstract control problem, the collateral,
credit and compliance traces, reflexivity, Wasserstein or extreme-value ambiguity sets, the
step-4 "delay" outcome, cumulative budgets, a contract with `status="rewrite"` (`ex02` rewrites
through its own decision type), an escalation that ends in a recorded human approval, attribution
of each step to an accountable actor, and the bounded-loss caveat shown failing under a heavy tail.
