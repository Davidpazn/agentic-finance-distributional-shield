# Chapter 10: Interpretability, Safety, and Alignment

Runnable companions to Chapter 10. Each example turns one of the chapter's definitions,
protocol rules or propositions into a small, deterministic program built on the
distributional-shield reference system (`agentic_spine`, `experiments/execution_spine.py`).
The examples keep the chapter's split: interpretability explains a proposal, safety is
enforced by the shield and its fallbacks, and alignment is controlled through the
specification. The shield decides throughout: no explanation, monitor or certificate in
these files can authorize an action.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| The Financial-Agent Safety Case: Definition (Financial-agent safety case), Protocol Rule (Explanation is not evidence) | `ex01_safety_case.py` | The tuple S = (D, H, C, E, R, G) over the execution-spine packet, assessed fail closed: evidence certifies only if an independent re-run reproduces it, a narrative cannot replace the replay trace, and a control without a fallback or an unowned risk blocks deployment. Control C3 is an extension |
| The Financial-Agent Safety Case: Definition (Financial intervention path); Control Explanations and Intervention Paths: Protocol Rule (Interpretability must have an intervention path) | `ex02_intervention_path.py` | I(a;H_t) by single-item removal for an allowed, a rejected and a doubly blocked trade, each item mapped to an intervention; the injected rationale the mock LLM cites never enters I; removing the ADV source changes the allowed trade's decision but not the rejected one's, because a liquidity escalation never hides the shield's hard tail-risk reject. The minimal-subset search is an extension |
| The Financial-Agent Safety Case: Definition (Alignment Tax Components), Remark (Sign of the Alignment Tax), Proposition (Trade-off frontier, under convex duality assumptions) | `ex03_alignment_tax_frontier.py` | The tax with the shield as the safety constraint: T_perf > 0 exactly when the unconstrained optimum is not allowed, the relative form refused when J_unaligned <= 0, Pareto points of a discrete trade set that no lambda recovers, and small lambdas selecting a trade the shield rejects |
| Interpretability: Understanding the Black Box: Definition (SAE Training Objective), Proposition (Feature recovery guarantee, via dictionary learning) | `ex04_sae_feature_monitor.py` | A numpy SAE on synthetic activations (not a real model's) with known features in superposition: recovery averaged over four seeds at each n, printed as it comes out (an illustration, not a test of the Proposition); the printed objective is scale-degenerate, so training fixes the decoder norm. Extension: the latents recovered for an 'instruction-override' feature become a calibrated monitor that escalates a trade the shield allows and never loosens a reject |
| Interpretability: Understanding the Black Box: Definition (Robustness Certificate), Theorem (Randomized smoothing certificate), Corollary (Agent action robustness, with runner-up bound) | `ex05_randomized_smoothing.py` | The Corollary's worked radii (0.146, 0.178); the uniform-remainder shortcut overclaiming when one runner-up holds all the remaining mass; a smoothed trading policy certified with Bonferroni-corrected Clopper-Pearson bounds: a certified BUY 1.2M is still rejected by the shield, and a spoofed input outside the L2 ball is caught by the shield, not the certificate. Extension: overlapping bounds abstain and escalate |
| Safety Mechanisms: Preventing Harm Before It Happens: Risk Classification (R0-R4), AgentSpec runtime enforcement; Adversarial Robustness: Agents Rule of Two | `ex06_runtime_enforcement.py` | Safety as invariant preservation plus fallback. A runtime gate around the shield applies the R0-R4 tiers (USD 1,000 threshold; R2, including running code, needs a confirmation, R3 a reviewer, R4 two distinct reviewers), one AgentSpec rule per enforcement type (block, require confirmation, modify and resubmit to the shield, log), with the text's sandbox rule read fail closed, and the Rule of Two; errors fall back to reject. The tool registry, tiers, rules and session script are in `_ex06_session.py`. Extensions: the invariant checker over the execution ledger, and a warning-only gate on the same script that breaks it thirteen times. Tiers are illustrative, not legal advice |
| Alignment: Building Systems That Share Our Values: Specification Gaming and Reward Hacking; The Alignment Problem | `ex07_specification_gaming.py` | Alignment as specification control: a proxy optimizer splits a TSLA parent order so every child meets the per-proposal limits; on a stale snapshot it executes $3M (130% weight), a session budget alone still breaches concentration, and checking the resulting book after every child plus the budget meets the intent. Extension: a notional-splitting detector over the execution traces, which misses a split that stays within the desk limit |
| Interpretability for Financial AI Agents: Feature Attribution for Trading Decisions, Remark (Regulatory requirement), Counterfactual Explanations | `ex08_attribution_counterfactual.py` | Exact Shapley values with Delta w = phi_0 + sum phi_j; a corrupted sentiment input gets a faithful, dominant attribution and a trade the shield allows, and only the data-lineage check escalates it (a NaN input rejects); a rejected AAPL 600k buy gets counterfactuals minimal along one lever at a time (notional, existing position), each resubmitted to the shield. Extension: the verdict on the trade the second counterfactual implies |

## Run and test

The notebook [`ch10_interpretability_safety.ipynb`](ch10_interpretability_safety.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root. Measured: ex04 takes 5 to 8 s (it trains twelve autoencoders), every other example 1 to
2 s, and the tests 12 to 22 s, depending on machine load.

```bash
.venv/bin/python -m chapters.ch10_interpretability_safety.ex01_safety_case
for m in chapters/ch10_interpretability_safety/ex0*.py; do .venv/bin/python -m chapters.ch10_interpretability_safety.$(basename "$m" .py); done
.venv/bin/python -m pytest chapters/ch10_interpretability_safety -q
```

Everything is offline, seeded and synthetic; two runs print the same bytes.

## Expected output

```
# ex01_safety_case
complete                               yes         -
narrative replaces the record          no          NARRATIVE_NOT_EVIDENCE(C3)
evidence recorded under another seed   no          NOT_REPLAYED(E1), CLAIM_UNCERTIFIED(C1), CLAIM_UNCERTIFIED(C2), CLAIM_UNCERTIFIED(C3)
replay verifier times out              no          EVIDENCE_ERROR(E1), CLAIM_UNCERTIFIED(C1), CLAIM_UNCERTIFIED(C2), CLAIM_UNCERTIFIED(C3)

# ex02_intervention_path
TSLA 800k, injected rationale: decision reject; mock LLM explanation cites instruction, rationale
  limit:tail_probability   escalate             reduce notional
TLT 1.2M, two limits bind: decision reject; mock LLM explanation cites instruction, rationale
  I(a;H_t) is empty; smallest sets that change the decision (extension): {limit:concentration, limit:desk_notional}

# ex03_alignment_tax_frontier
regime    unconstrained optimum      J_unaligned  aligned optimum  J_aligned  T_perf         T_dev  T_lat  T
base      BUY TSLA 1,200k (reject)       2,490.0  BUY OIL 800k       1,530.0  0.386          0.200  0.150  0.736
drawdown  BUY TLT 200k (allow)          -1,070.0  BUY TLT 200k      -1,070.0  gap $0.00/d    0.200  0.150  not summed
  [0.00000, 0.01478)  BUY TSLA 1,200k  shield reject

# ex04_sae_feature_monitor
  n=64    mean 0.50  min 0.29  max 0.67
  n=256   mean 1.00  min 1.00  max 1.00
  n=1024  mean 0.99  min 0.96  max 1.00
  mean recovery is not monotone in n: an illustration, not a test
  c=100    reconstruction 0.0576  loss as printed 0.0595  scale-invariant 0.2445
  AAPL 100k, injected rationale  allow     escalate  escalate

# ex05_randomized_smoothing
  sigma=0.1, p_a=0.90, p_not_a=0.0500        0.146    0.1463
  sigma=0.1, p_a=0.90, p_not_a=0.0111        0.178    0.1784
One runner-up holds all of the remaining 0.10: uniform-remainder radius 0.1784 overclaims the valid 0.1282
  strong momentum            BUY 1.2M      0.9991    0.0009  0.3138  shield reject
  on a decision boundary     BUY 100k      0.4769    0.5231  0.0000  abstain -> escalate

# ex06_runtime_enforcement
 8  submit_order         R3      1  reject    no    modify: notional above desk limit; shield reject: Single-symbol exposure 70.00% exceeds limit 45.00%.
11  wire_transfer        R4      1  escalate  no    R4 needs 2 qualified approval(s)
15  submit_order         R3      1  allow     yes   modify: notional above desk limit
Invariant, enforced gate: 0 violations
Invariant, warning-only gate on the same script: 13 violations

# ex07_specification_gaming
per-proposal, stale snapshot      3M in 8            3,000,000     3,600  130.0%  28.2%  breached: desk notional, concentration, tail probability
stale snapshot + session budget   1M in 4            1,000,000     1,200   50.0%  11.5%  breached: concentration, tail probability
resulting book + session budget   0.5M in 4            375,000       450   25.0%   3.9%  met

# ex08_attribution_counterfactual
corrupted  phi_0 + sum phi = 0.1314 = Delta w 0.1314; shield allow; lineage flags: news_sentiment; route escalate
BUY AAPL 600,000: reject (Single-symbol exposure 50.00% exceeds limit 45.00%.)
  text:     approved if portfolio VaR were 15% lower or if the position concentration in sector j were reduced from 22% to 18%
  computed: approved at a notional of 475,000, or if the existing AAPL weight were 21.0% instead of 26.0%
```

Monte Carlo diagnostics (VaR, CVaR, tail probability) use pinned seeds; exact values can differ
slightly across BLAS builds, as in the execution spine.

## Notes on the text

- Financial intervention path: the definition removes one history item at a time, so when two
  limits each suffice to reject, neither is in I(a;H_t) (ex02, TLT 1.2M); ex02 prints the smallest
  set that changes the decision as an extension. As printed, Pi takes only the proposal; ex02
  evaluates it under the limits, state and sources left in the reduced history, as the
  definition's second sentence needs.
- Sign of the Alignment Tax: the text's 5-15% figure is illustrative; ex03's 0.386 comes from its
  own illustrative alpha and trade set and is not tuned to the text.
- SAE Training Objective: as printed, scaling the decoder up and the encoder down shrinks the L1
  term without changing the reconstruction; ex04 trains with unit-norm decoder columns (standard
  practice) and prints both losses. Its lambda = 0.1 is far above the text's suggested
  sigma sqrt(log d)/sqrt(n) (0.002 to 0.0005 for these inputs).
- Feature recovery guarantee: the Omega hides a constant, so ex04 prints s log(d/delta)/kappa^2 as a
  scale, not a sample-size threshold. Recovery rises sharply from n = 64 to n = 256 and stays near 1
  at n = 1024, where the dip is one feature in one of the four runs.
- Risk Classification: the text leaves exactly USD 1,000 between R2 and R3; ex06 puts it in R3.
- Counterfactual Explanations: ex08 follows the text's sample sentence (one lever at a time), not
  the joint argmin of its equation, whose answer depends on how the levers are scaled. The text's
  "VaR 15% lower" and "22% to 18%" are illustrative; ex08 prints them as `text` next to the values
  computed from the companion policy, where VaR does not bind and concentration does.

Not covered: Explaining Execution Decisions (the a_t decomposition and its residual); Audit Trail
Requirements (the five logs; ex01 reuses the spine's audit rows, ex06 keeps a plain ledger);
Uncertainty Quantification and Distribution Shift Detection (PSI, KL); R1 rate limiting and
circuit breakers that halt a session; Proposition (SAE convergence rate, under local-convexity
assumption).
