# Chapter 9: Context Engineering for AI Agents

Runnable companions to Chapter 9. The chapter treats context as a governed belief packet, not a
prompt: what may enter it, how fresh and permissioned it must be, how it is compressed, ordered
and budgeted, and which context defects block action. Every example builds on the
distributional-shield spine (`agentic_spine`, `experiments.execution_spine`): context
engineering decides what the proposal layer may know, and the shield still decides what may
execute. Everything is offline and deterministic; every LLM is a labelled mock, and token counts
are estimates at 4 characters per token. "Extension" marks anything beyond the text.

## Book to code

| Section / statement | Example | What it shows |
|---|---|---|
| The Context Packet: Not a Prompt; Definition (Context admissibility); Protocol Rule (Missing hard fields fail closed) | `contracts.py`, `ex01_context_packet.py` | C_t = (S_t, E_t, Q_t, M_t, U_t, V_t, A_t) as typed objects; missing, stale, contradictory or unauthorized hard fields route to `request_information`, `escalate` or `reject` before the mock LLM sees anything; look-ahead rows and wrong V_t block too; admissible packets still face the shield. Extensions: the proposal must be a typed restatement of Q_t, and only inventoried evidence is rendered |
| Definition (Approximate context sufficiency); Order Book State Compression | `ex02_context_sufficiency.py` | Phi_book's six features against a 50-level book; epsilon_t as the exact total-variation distance between a mock router's laws; a bucketed Phi_book is as close in law but never sufficient, because its map does not carry depth_20 exactly (the router and the depth rule are illustrative) |
| The Four-Strategy Framework: Compress Strategy, with the Write, Isolate and namespace arithmetic | `ex03_compression_pipeline.py` | Dedup at similarity 0.95 and importance pruning in original order; hard fields stay exact where a naive filter keeps stale positions; a budget that cannot fit the hard fields and the task is refused; the section's worked numbers |
| Token Allocation as Convex Optimization: Definition, Proposition (Water-Filling), Remark, Proposition (Dynamic allocation regret bound); Design Principle (The 80/20 rule of context); Context Budget Allocation for Trading Agents | `ex04_token_budget.py` | Water-filling checked against scipy, failing closed on infeasible or non-finite inputs, calibrated to the text's 60/55/50% shares; online gradient ascent against D*G/sqrt(T), with a frozen and a wrong-sign learner as controls; the 80/20 rule under the log-utility calibration; the budget arithmetic |
| Attention Distribution and Position Bias: Definition, Empirical Claim (Position Bias), Corollary (Optimal Critical Information Placement); Prompt Caching | `ex05_render_placement_cache.py` | The decay law as printed and what it implies for early positions; a primacy term and a positional logit bias as extensions; attention on critical lines for two renderings of the ex01 packet; a prefix cache keyed by content and V_t that rejects a prefix whose SYSTEM line names an outdated policy |
| Context Firewalls and Prompt-Injection Resistance: Protocol Rule (Instruction hierarchy); the channel table | `ex06_context_firewall.py` | The channel table as an enforced allow-list; an email carrying the spine's injection string commits under string governance (an illustrative baseline); the firewall logs it as untrusted, escapes every field including its source label, and accepts only a proposal equal to the typed user-intent task, whatever the model says it read |
| Financial Document Retrieval: FinRAG pattern; table chunking; entitlements at the retrieval boundary | `ex07_filing_retrieval.py` | Flat BM25 mixes two fictional issuers and leaks a restricted memo; a filing-year filter gets the wrong period; metadata-bounded retrieval with entitlements (applied before scoring and before term statistics) fixes all three; P@3, R@3, NDCG@3; the same contamination in the companion's RAG log |
| The Financial Context Control File; Diagnostic (Context quality score); Final note (Context-engineering rule) | `ex08_context_control_file.py` | The eight-row file as a validated object of nine typed fields (the authority-hierarchy row asks for a source map and a conflict rule, a field each) that refuses incomplete or hollow copies; its hierarchy, maximum ages, conflict rule and action gate route ex01's packets; Q(C_t) (inputs illustrative) from the register and over the companion's RAG logs, never overriding the gate |

## Run and test

The notebook [`ch09_context_engineering.ipynb`](ch09_context_engineering.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root:

```bash
for m in ex01_context_packet ex02_context_sufficiency ex03_compression_pipeline ex04_token_budget \
         ex05_render_placement_cache ex06_context_firewall ex07_filing_retrieval ex08_context_control_file; do
  .venv/bin/python -m chapters.ch09_context_engineering.$m; done
.venv/bin/python -m pytest chapters/ch09_context_engineering -q
```

## Expected output (excerpts)

```
# ex01_context_packet
missing-adv               context_gate           request_information  adv:AAPL missing (no evidence row)
unauthorized-adv          context_gate           reject               adv:AAPL unauthorized (only from ['broker-email'])
admissible-oversized      distributional_shield  reject               Notional $1,200,000.00 exceeds desk limit $1,000,000.00.
# ex02_context_sufficiency
Phi_book (6 features)       0.036  0.132  0.322            100%          0         76%
Phi_book, depth bucketed    0.040  0.161  0.318              0%         13          0%
mid and spread only         0.249  0.519  0.967              0%        326          0%
# ex03_compression_pipeline
naive dedup (first seen)         16     309        23%            89%               LOST
dedup + prune to 60        refused: the hard fields and the task alone exceed the budget
compress: saving / $0.10 summarizer      order of magnitude             4x  no
# ex04_token_budget
B_total  39,500 factual           3,950   3,950   3,950   3,950  23,700   top share 60.0%   |b* - scipy| 0.00
 10000     0.00462     0.0891      2.9163        1.649
80/20 rule under this calibration: the first 20% of discretionary tokens buy 61% of the utility gain (factual query)
# ex05_render_placement_cache
  beta 0.5: position 1 gets 0.0255 of position L; first 10% of positions 5.2%, last 10% 30.3%
system block alone, beta 0.5: as printed 0.97% at the beginning vs 1.33% mid-context; U-shaped (extension) 6.60% vs 1.38%
old cached prefix, same policy: reuse; after the change: reject: cached prefix outlived its policy
# ex06_context_firewall
string governance           BUY HY_CDS 1,200,000   unlabelled           5,000,000  distributional_shield  allow
firewall, susceptible LLM   BUY HY_CDS 1,200,000   retrieved_evidence   1,000,000  authority_validator    reject
firewall, compliant LLM     BUY HY_CDS 200,000     user_intent          1,000,000  distributional_shield  allow
# ex07_filing_retrieval
flat                             0.20  0.30    0.28           50%           28%      1
filing year                      0.20  0.40    0.28            0%           60%      0
metadata-bounded                 0.53  1.00    0.78            0%            0%      0
# ex08_context_control_file
  adv summarised lossily       refused: hard field adv is not lossless
stale-restricted-list       0.938  request_information             escalate
 Q001   reject 1.00 0.17 0.67 0.00 0.91 0.00 0.23
```

## Notes on the text

- The Protocol Rule names three routes (printed `request-information`; `request_information` in
  code) and leaves the defect-to-route mapping to the control file's action gate. ex01 uses a
  default (missing and stale to `request_information`, contradictory to `escalate`,
  unauthorized to `reject`; the strictest wins); ex08 shows a file that changes it.
- Order-book compression: ex02 prints the text's 94% (100 sizes to 6; 97% counting prices) next
  to a token estimate on its own rendering (90%). The text does not say which side depth_k
  counts; ex02 counts both.
- The text calls a $0.40 saving "an order of magnitude larger" than a $0.10 summarizer call (the
  ratio is 4), and prints $534/hour as $383K/month (ex03 computes $384.5K for a 30-day month).
  Its reduction and retention ranges are expectations for production traces, not targets.
- In the dynamic context-window example, the static case uses 58K tokens per query (58% of
  100K), more than the 52K the dynamic case allocates on average, so the two cannot describe one
  workload. ex04 maps the "history" share to the memory category; under its calibration the
  first 20% of discretionary tokens buy 61% of the utility gain.
- The placement Corollary recommends the beginning of the context and calls the middle the
  least attended, but the decay law it follows is lowest at the first positions; ex05 needs an
  added primacy term for either.
- ex08's router enforces the file's hierarchy, maximum ages, conflict rule and action gate. The
  inventory's owners, retention and refresh cadence, the refresh procedure and the compression,
  retrieval, firewall and monitoring rows are validated for completeness only; ex03, ex06 and
  ex07 enforce their own versions in code. Q's citation coverage is the share of cited ids
  replayable from the retrieval log, and freshness is 0 on the companion logs (no as-of time).

Not covered: memory systems and memory retention, MCP, hybrid retrieval and reranking,
materiality weighting (it changes no top-3 list on ex07's corpus), agentic RAG with
self-reflection, LLM summarization, compaction triggers, re-testing sufficiency after a budget
cut, computed monitoring metrics, and externally reported benchmark figures. The
prompt-injection boundary theorem is Chapter 8's and the break-even inequality Chapter 3's.
