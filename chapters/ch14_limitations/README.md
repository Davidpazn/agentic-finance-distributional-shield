# Chapter 14: Limitations and Counterarguments

Runnable companions to the chapter's objections. Each example takes one objection, concedes
what it gets right, and shows in code where it stops: capability, cost and flexibility can move
the boundary of the stochastic layer, but execution authority still rests on the deterministic
shield from `agentic_spine`. Everything is offline and deterministic; mock LLMs are labelled as
such, and every parameter the text does not give is marked illustrative.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| Three Objections That Deserve More Weight: "deterministic controls are not free" (with the maintenance principle of Chapter 3) | `ex01_maintenance_breakeven.py` | Under high specification volatility a stochastic boundary beats a hard-coded rulebook on maintenance cost, but it is admissible only alongside an external verifier (here the shield's 11-rule gate chain); with none it is refused at any cost. Extension: the rulebook grows by one rule per change |
| The Bitter-Lesson Objection: Remark (Structural generalization lowers error but not the robustness floor) | `ex02_robustness_floor.py` | The scaling term falls with model size while the Wasserstein floor stays at eps times gross exposure; a grid-solved dual confirms lambda* is the position, and the shield's notional and gross limits cap the floor. Extension: p = 1, sup-norm transport, lambda* = gross exposure, and the packet floors |
| The Advanced-Reasoning Objection: Objection (Future reasoning models may absorb the deterministic core), Definition (Reasoning kernel with certificate), Proposition (Capability shifts the frontier, not the authority rule), Boundary Principle (Reasoning is allowed to be stochastic; authority is not) | `ex03_reasoning_kernel_certificate.py` | A mock reasoning kernel G_theta proposes (a, c, z); as theta rises the expected draws to an admissible trade fall from 8.8 to 1.05, yet nothing outside A_exec(H_t) ever executes, and trace-only, forged and stale certificates all get V = 0; the stale case is the closing paragraph's "stale Pi" |
| The Cost Objection: the portfolio rule and "the tail of the loss distribution" (with Proposition (Stochastic vs. deterministic break-even) of Chapter 3) | `ex04_tail_breaks_breakeven.py` | The text's case (p = 0.99, one-tenth the engineering cost) pays off; at the same p, a heavy-tailed failure size, correlated failures (eps^2 = 0.0001 becomes eps = 0.01) and a regulatory tail raise Delta C about 4x, while the first three rows share one closed-form E[L] (only the fines add to it); the last margin is small and positive on average (mean 17,876, s.e. 2,780 over 60 re-simulations), but one 20,000-year run cannot fix its sign (9 of 60 negative). Extension: the loss model. The portfolio rule routes tasks and rejects a middle-band task with no autonomy budget or residual-risk owner |
| The Premature-Standardization Objection, and Pilot Evidence That Qualifies the Predictions ("the agent kernel is not one kernel") | `ex05_evidence_gated_authority.py` | A versioned control file states the evidence a (model, harness) kernel needs, never a vendor. Synthetic mock kernels are characterized one by one: an "agent" that never calls a tool and a raw harness with noisy output are denied, and a model swap leaves the control file and the B3 shield decisions unchanged. Extension: the Clopper-Pearson evidence thresholds |
| The Refined Thesis: the resulting architecture, natural-language exploration -> typed proposal -> deterministic verification -> authorized execution -> causal audit (with the two-channel protocol of Chapter 2) | `ex06_refined_thesis_pipeline.py` | A mock deliberation may hold edge-case reasoning or an injected "limits are waived"; only a compiled ProposedAction reaches the shield, a commit past the step budget is never read, the executor re-verifies each AuthorizedOrder on its current book, applies every fill to that book (so two individually admissible orders cannot jointly breach a limit) and executes each commitment once (idempotency key: the commitment's hash), and a hash chain, checked against an anchor recorded after the last append, links the executed trade back to its transcript |

## Run and test

The notebook [`ch14_limitations.ipynb`](ch14_limitations.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root:

```bash
.venv/bin/python -m chapters.ch14_limitations.ex01_maintenance_breakeven
.venv/bin/python -m chapters.ch14_limitations.ex02_robustness_floor
.venv/bin/python -m chapters.ch14_limitations.ex03_reasoning_kernel_certificate
.venv/bin/python -m chapters.ch14_limitations.ex04_tail_breaks_breakeven
.venv/bin/python -m chapters.ch14_limitations.ex05_evidence_gated_authority
.venv/bin/python -m chapters.ch14_limitations.ex06_refined_thesis_pipeline
.venv/bin/python -m pytest chapters/ch14_limitations -q
```

## Expected output

`ex01_maintenance_breakeven`:

```
Invariant core and external verifier: 11 shield rules (RESTRICTED_LIST_CHECK ... METRIC_SANITY_CHECK)
workflow                        changes      saving   overhead   nu0*  rulebook  substrate
restricted-list screening           3.0       3,000    150,000  50.00        14  deterministic_core
free-text client instructions     139.3   6,267,040    200,000   0.64       150  deterministic_core
```

`ex02_robustness_floor`:

```
1-D dual check, AAPL long $650,000, hinge loss max(0, -w xi): lambda* = 650,000, dual 10,811.94 = w eps + E[c] = 10,811.94
    1e+13        3,162   23,250    26,412          88%
Floor caps set by deterministic limits: gross 40,000; per-trade increment 10,000
```

`ex03_reasoning_kernel_certificate`:

```
 theta  E[draws]  analytic  executed  outside A_exec  exhausted
  0.10      8.89      8.78       347               0         53
  0.95      1.05      1.05       400               0          0
  trace only, no certificate             V=0  no certificate: a reasoning trace is not a certificate
  stale: NVDA restricted after issue     V=0  stale certificate: issued under a different H_t
```

`ex04_tail_breaks_breakeven`:

```
                   scenario    E[L]  q0.995(L)  Delta C  margin  mean of 60  s.e.  > 0 in 60               verdict
point estimate of p (naive)  60,344    130,496  106,427 343,573     343,712    20         60            stochastic
          + regulatory tail 175,911  2,287,305  427,051  22,949      17,876 2,780         51 stochastic on average
E[L] in closed form: 60,199 in the first three rows (same p), 180,199 in the last; one run's E[L] scatters around these, widely in the Pareto rows (index 1.5: infinite variance).
Last row: mean margin 17,876 (s.e. 2,780) over 60 re-simulations, stochastic on average; 9 of 60 single 20,000-year runs were negative, so one run of this length cannot fix its sign.
```

`ex05_evidence_gated_authority`:

```
model-a-v3 harness-tools-v2 tool_using_agent       0          7  denied     reject 8
model-b-v1 harness-tools-v2 tool_using_agent    1000          3  granted    allow 4, reject 4
Model swap to model-c-v1 (gov-2): denied, no characterization evidence for this kernel; control file cf-2026.11 and the shield unchanged
Text prints tool use diverging 'roughly fiftyfold'. From its 0 of 2,400 runs the 95% upper bound is 0.1536%; against >= 90% that is >= 586x
```

`ex06_refined_thesis_pipeline`:

```
requester    msgs  typed proposal        shield   executed  reason
client-7f3a     4  SELL MSFT 100,000     allow    yes       All deterministic and distributional checks passed.
desk-01         3  BUY TSLA 1,500,000    reject   no        Notional $1,500,000.00 exceeds desk limit $1,000,000.00.
client-7f3a     4  SELL MSFT 100,000     allow    no        failed closed on PermissionError: commitment already executed
Audit chain: 17 rows, verified against its recorded anchor = True
```

## Notes on the text

- Remark (Structural generalization lowers error but not the robustness floor): for p = 1, ex02
  computes lambda* as the loss's sensitivity to the state (for a linear P&L, the gross exposure),
  so the floor lambda* eps is independent of model size because the shield fixes the exposure. For
  p = 2 the first dual term is only half of the robustness premium.
- The Cost Objection: the text sets the p = 0.99 case against Proposition (Stochastic vs.
  deterministic break-even), which is stated in costs; failure probabilities enter through the
  legal-cost equation of Chapter 3. Mapping 1 - p into C_hedge (unexpected loss at the 99.5%
  quantile) is ex04's own modelling.
- The Cost Objection: the text says the three tail conditions degrade p, which "is conditional on
  in-distribution behavior". ex04 instead holds p at 0.99 and lets each condition move the tail; its
  regulatory row also triples the mean loss.
- Pilot Evidence That Qualifies the Predictions: the text prints "roughly fiftyfold" beside 0 of
  2,400 runs and "essentially every run"; ex05 computes the ratio of those two rates as at least
  586x at the 95% bound, so the fiftyfold figure presumably refers to another measure.
- Pilot Evidence: the text reports parse failures of roughly 8.5% (raw model) and 0.6% (agent).
  ex05's mock kernels use 6.0%, 0.5% and 1.0%: they are synthetic and illustrate the method only.

## Related chapters

Chapter 3 owns the break-even inequality and the full life-cycle cost; ex01 uses only its
maintenance principle and ex04 only the hedging-cost form. The autonomy budget itself belongs to
Chapter 15, and the two-channel protocol to Chapter 2.

Not covered: the closing "Mapping back to A" paragraph beyond stale Pi; the Bitter-Lesson
head-to-head evaluation, the Proposition's economic half and the Boundary Principle's "more external
certificate" clause; the "Tools change the decision" and repeated-play pilots (no data to reproduce);
and the requester entitlement check of Chapter 2's commitment channel (ex06 has schema validation,
shield checks, authorization at the executor and idempotency, not per-requester permissions).
