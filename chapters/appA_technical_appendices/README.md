# Appendix A: Technical Appendices and Reference Material

Runnable companions to the appendix's mathematical refresher, its self-contained
empirical spine, the agent control file, the reproducibility packet and the further
mathematical extensions. Each file is one self-contained example built on the
distributional-shield reference system (`agentic_spine`, `experiments/execution_spine.py`):
synthetic data, fixed seeds, no network, and fail-closed gates.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| Change of Measure: Definition (Radon-Nikodym derivative), Theorem (Girsanov theorem, scalar form) | `ex01_change_of_measure.py` | Reweighting real-world terminal values by Z_T prices a call at its Black-Scholes value (9.41); the unweighted real-world expectation, the forecasting object, is 12.73; Girsanov is checked through the mean and variance of the shifted Brownian motion at maturity |
| Convex Analysis: Definition (Convex function and subgradient), Theorem (Fenchel duality); Benchmark formulas reference, CVaR row | `ex02_cvar_convex_duality.py` | On the shield's losses for the spine's `safe-aapl-buy` case, the Rockafellar-Uryasev minimum is the shield's CVaR95 and its minimiser the VaR95; the subdifferential is an interval at a kink and contains zero at VaR; extension: the dual LP of the formula, with zero gap, VaR as multiplier and a density Z* (a change of measure) as solution |
| Self-Contained Empirical Spine: the minimal audit row and the toy replay trace | `ex03_audit_row_replay_trace.py` (with `audit_contracts.py`, `negotiation.py`, `nvda_scenario.py`) | The seven printed steps run on Chapter 1's NVDA book: USD 75M buy rejected on concentration (Chapter 1's printed VaR and CVaR shown beside the computed ones), rewritten to the largest admissible staged size (USD 23.37M), allowed by the shield and escalated by a stated mandate rule, persisted with the printed audit-row fields, and replayed row for row; extension: the negotiator and the mandate gate |
| Self-Contained Empirical Spine: the snapshot fields; Reproducibility Packet for the Execution Agent: the environment record and the final note | `ex04_reproducibility_snapshot.py` | The seven snapshot fields and the environment record built from a checkout; the spine is regenerated and its decisions compared with the committed audit CSV; the run counts as evidence only with a clean, non-empty commit, a `requirements.lock` that pins and matches numpy, pandas, pydantic and scipy, and a verified `data/MANIFEST.sha256` |
| Agent Control File Template: Compact machine-readable skeleton, Review cadence; Fourteen Operating Principles (OP4, OP12, OP13) | `ex05_agent_control_file.py` (with `control_file.py`, `control_files/execution_agent.json`) | The printed skeleton as typed models loaded from a JSON record; a gate before the shield (environment, sign-off, pinned shield version, action ontology, autonomy budget) on the spine packet; the material-change rules of the review cadence, a new release included; extensions: the stored default action OP13 requires, and approval conditions narrowed to reversibility and risk classes |
| Prompt optimization as bilevel financial model selection: Proposition (Prompt-selection optimism), Operational implication | `ex06_prompt_selection_optimism.py` | Exact sigma E[max Z_K] by quadrature against Monte Carlo and the printed sigma sqrt(2 log K); the validation winner's untouched test score carries no optimism; a prompt-search log that rejects overlapping windows and test-set peeking |
| Tool use as a semi-Markov decision process: Definition (Latency-adjusted value of information), Proposition (Fallback dominance condition), Financial reading | `ex07_tool_option_fallback.py` | A fresh-quote tool valued by E[beta^tau sup Q] under random latency and edge decay; the break-even failure probability per fallback, so an informative tool (LVoI > 0) is skipped when its fallback is poor; extension: a tool-card gate built from the registry fields the text lists, which fails closed without a pre-approved fallback, above the failure budget, or above its authority while pending, and never replaces the shield |
| Offline evaluation, support, and causal deployment value: Distributionally robust stress testing and reverse stress (`eq:wasserstein_stress_dual`) | `ex08_robust_reverse_stress.py` | The shield's tail-probability check made robust over a Wasserstein ball around its own scenarios, with the printed dual equal to the worst-case value (a supremum); the radius that breaks the 5% budget; the nearest breaching scenario (optimizer and closed form) with a templated narrative; extension: the smallest covariance multiplier that flips the shield |
| Human-agent committees and convex aggregation: Proposition (Convex committee existence), `eq:committee_aggregator`; Axioms for agentic financial rationality: Protocol Rule (Projection into an encoded feasible set) | `ex09_feasible_set_committee.py` | Gamma for one NVDA trade from the shield's deterministic reject gates (extension); projection of each specialist's proposal; the unique committee aggregate (closed form against brute force); the shield after aggregation, which still rejects actions inside Gamma because tail risk is not encoded there |

Support modules: `nvda_scenario.py` (Chapter 1's book-scale NVDA scenario, mirrored),
`audit_contracts.py` (the audit row and the replay packet), `negotiation.py` (search over the
shield's `evaluate()` for the largest admissible size) and `control_file.py` (the printed skeleton).

## Run and test

The notebook [`appA_technical_appendices.ipynb`](appA_technical_appendices.ipynb) guides through the appendix: a map of its parts, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root:

```bash
.venv/bin/python -m chapters.appA_technical_appendices.ex03_audit_row_replay_trace   # any module above
.venv/bin/python -m pytest chapters/appA_technical_appendices -q                      # a few seconds
```

## Expected output

```
# ex01_change_of_measure
E_P[Z_T]                                                1.0000    1.0001   0.0006    0.25
call, pricing object e^{-rT} E_P[Z_T (S_T-K)^+]         9.4134    9.3930   0.0235   -0.87
call, forecasting object e^{-rT} E_P[(S_T-K)^+]        12.7265   12.7099   0.0367   -0.45
# ex02_cvar_convex_duality
  shield VaR95            57,010.10
  argmin F_alpha       [57,009.56, 57,020.37]
  shield CVaR95           71,312.49
  min F_alpha             71,312.49
  kink: argmin lower end 57,010     -0.0004      0.0000
# ex03_audit_row_replay_trace
4  Distributional shield Reject    Single-symbol exposure 14.20% exceeds limit 10.00%. VaR95 1.42% of NAV (budget 2.5%)
5  Negotiator            Rewrite   USD 23.37M, staged VWAP, 5 child orders, participation <= 10%
6  Shield re-check       Escalate  shield allow (VaR95 1.22% of NAV); counteroffer needs a named approver
  VaR95 / NAV              3.40%     1.42%
Verdicts ['reject', 'rewrite', 'escalate'] | may execute: False | replay: 3/3 rows reproduced
# ex04_reproducibility_snapshot (clean checkout of this repository)
Verdict: EVIDENTIARY
# ex05_agent_control_file
safe-tlt-buy                   reject   allow    reject   notional 150,000 above the autonomy budget 125,000
Graduated autonomy, safe-aapl-buy: dev reject, shadow reject, limited-production escalate, production allow
Default action after a reject: printed skeleton -> None, fallback extension -> hold
# ex06_prompt_selection_optimism
   10          1.5388       1.5433              2.1460        1.39
 1000          3.2414       3.2451              3.7169        1.15
Winner of K=100: validation 1.126 (J + 0.626), untouched test 0.498 (J -0.002)
# ex07_tool_option_fallback
  V no tool 1.000 | E[beta^tau sup Q] 4.039 | LVoI 2.839
hold                      0.000           0.703      call      call      call
act-on-stale-quote       -8.000           0.236      call      call      skip
# ex08_robust_reverse_stress
Tail budget breaks at a Wasserstein radius of 0.0159 standard deviations
Reverse stress: nearest failure 2.293 sd (closed form 2.293)
Regime reverse stress (extension): shield stops allowing at covariance x1.731 (volatility x1.316; escalate: VaR 95% $75,009.79 exceeds limit $75,000.00.)
# ex09_feasible_set_committee
research-01        0.9   1,500,000      925,000  reject: Tail-loss probability 9.08% exceeds limit 5.00%.
risk-03            0.8     200,000      200,000  allow: All deterministic and distributional checks passed.
committee                               582,312  reject: Tail-loss probability 5.25% exceeds limit 5.00%.
```

## Notes on the text

- CVaR: the Rockafellar-Uryasev minimum equals the shield's CVaR95 (a tail mean) exactly when
  n(1 - alpha) is an integer and no loss ties the quantile, as with the spine's 50,000 scenarios.
- Toy replay trace, step 4: Chapter 1 prints VaR95 3.4% and CVaR95 5.9% of NAV for this order. The
  companion's illustrative holdings and normal covariance model give 1.42% and 1.78%; ex03 prints
  both and, like the spine, rejects on the first failing rule (concentration, 14.20% against 10%).
- Toy replay trace, step 6: in the book the shield itself escalates when authority is missing; the
  companion's shield has no such rule, so ex03 escalates through a stated mandate rule after it
  (every counteroffer needs a named human approver who neither proposed nor negotiated it).
- Audit row: the calibration box names three decisions (allow, reject, escalate); the row's verdict
  has four. `rewrite` is a route of ex03's gate, never a shield status.
- Reproducibility packet: the final note says the repository holds a dependency lock file and a hash
  manifest; both were added at integration, so a clean checkout is evidentiary, and without
  either file (or with a modified working tree) ex04 reports the run as non-evidentiary, as the
  calibration box requires. The minimum environment record lists a container
  digest; the companion publishes no container image, so ex04 records none and the verdict does not
  depend on it. The snapshot table also lists a model-card summary and a figure
  list; the companion ships neither as a file, so ex04 records them as absent, and the verdict
  follows the calibration box's freeze list, which does not include them.
- Agent control file: the skeleton is printed as pseudo-YAML; ex05 stores the same keys as JSON.
  The skeleton has no key for a delegation contract or a default action (OP13), so ex05 adds
  `fallback.default_action` as a separately named extension. It also has no field that ties an
  approval to a release: ex05 checks that every owner's approval is dated and asks for a fresh
  sign-off whenever the release identifier changes.
- Prompt-selection optimism: σ√(2 log K) is the large-K form and an upper bound. For K between 10
  and 100 it overstates the exact optimism by 20 to 40%, so ex06 prints both.
- Reverse stress: the text writes the breach as g > 0. The nearest breaching scenario lies on
  g = 0 (an infimum), so ex08 solves with g >= 0; for the same reason the robust tail probability is
  a supremum that no law in the ball attains.
- Projection: Gamma encodes the limits as the shield applies them. When the book already breaches
  one (a short under a long-only policy), Gamma excludes 0 and projection forces a trade.

Not covered: rough volatility and the MDP remark, the operating principles other than OP4, OP12 and
OP13, the theses, the deployment readiness checklist (Chapter 15 owns the executable gate), the
glossaries and notation, the other benchmark formulas, the bilevel program's validation
constraints, the LLM-call fields of the environment record, benchmark recovery and the statistical
reporting standard, off-policy evaluation (Chapter 6), market interference, agentic universal
portfolios, capacity and price formation, and the diagrams.
