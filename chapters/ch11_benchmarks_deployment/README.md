# Chapter 11: Benchmarks, Worked Execution Agent, and Deployment Validation

Runnable companions to the chapter that ties the book's theory to testable artifacts:
closed-form benchmarks the agent must recover, the execution-spine evidence (headline
table and replay packet), the worked execution agent and its health checks, stress
tests, the orbit-dispersion falsification test, and the statistics that gate an upgrade.
Everything is synthetic, offline and seeded; the shield comes from `agentic_spine` and
`experiments.execution_spine`. Parameters the text does not give are marked illustrative,
and anything beyond the text is labelled an extension.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| Four Canonical Priors in Closed Form | `ex01_classical_priors.py` | The four closed forms, each checked on what the text says it is right about (and, for Markowitz, wrong about) |
| Lemma (Structural-prior sample-complexity advantage) | `ex02_structural_prior.py` | Extension: a 4-parameter residual around AC against a 77-parameter schedule learned from scratch; the hybrid wins up to n = 250, the unrestricted learner by n = 1,000 |
| Verification Protocol: Algorithm (Benchmark Recovery Verification); Phase 1 | `ex03_benchmark_recovery.py` | Five candidate agents through the algorithm in Regime 1; the printed cost ratio across 16 seeds beside the corrected one; Phase 1 at both stated tolerances |
| Reproducible Empirical Spine; Example (Why schema validity is not enough); Empirical Registry and Claim Boundaries; Ablation Ladder | `ex04_execution_spine.py` | Regenerates the headline table from `experiments.execution_spine`, checks it against the text, prints B3's exact binomial intervals, shows which layer blocks each case; extension: maps each registry row to the code that regenerates it |
| Replay Packet, Statistical Standard, and Cost Accounting | `ex05_replay_packet.py` | The six packet files from the B3 run; a validator recomputes from the files each decision, the run id, the k, n, rate and interval of each spine metric and the committed post-states, and grades the claim (helpers in `_replay_support.py`). Extension: the manifest hash is anchored outside the packet, so an edit with a re-hashed manifest is rejected; a self-consistent packet with a replaced anchor would pass |
| Environment Specification; Three Regimes | `execution_env.py` | Shared helper: liquidation environment, Regimes 1–3, AC policy, PPO stand-in, projection onto A_safe, analytic expected shortfall of an open-loop schedule |
| State Estimation via Extended Kalman Filter; F3; Uncertainty Gating and Fallbacks | `ex06_ekf_health_gate.py` | EKF on (α, log V) with NEES, NIS, Ljung–Box and posterior-predictive KS; which diagnostic catches which misspecification; the gated fallback to AC, also taken when the agent errs. Extension: NIS as the live gate |
| Phase 4: Stress Tests (S1–S4); F2; regime table | `ex07_stress_tests.py` | The converged agent under S1–S4, 10,000 episodes each, paired with AC: shortfall and NIS move while 0 ≤ v ≤ v̄ and q_T = 0 hold with zero violations; the regime table text beside computed, with standard errors. Extensions: the F2 participation cap and a directional alpha |
| Validation, Stress Testing, and Deployment: Stress-Test Matrix | `ex08_stress_matrix.py` | The ten printed rows as typed data with executable minimum outcomes where this environment can express them; a gate that rejects on a failed row and escalates on an unevaluated one |
| Mechanism-Invariance Falsification: Orbit Dispersion | `ex09_orbit_dispersion.py` | Reproduces `tab:worked-orbit-falsification-book` with a mock LLM extractor (L̄, V̂_G, 3/8, the 11.1% bound, ~3,000 samples to certify); extension: a ticket validator plus the shield stops the three flips in this packet, while within-limit misreads would execute |
| From Model Cards to Action Cards (`tab:from-model-cards-to-action-cards`) | `ex10_action_card.py` | Extension: an action card that pins the policy version recorded in the committed audit log and is checked against the running system (proposed actions, shield rules, ex05 replay, ex09 orbit bound, review clock); a drifted card is rejected |
| Statistical Validation Framework: Definition (Policy Comparison Test), Proposition (Sample Size for A/B Testing), Remark (deployment cadence), Algorithm (Block Bootstrap), multiple testing | `ex11_promotion_statistics.py` | Extension: a promotion gate (shadow mode until n ≥ 393; Welch–Satterthwaite p-value at a Bonferroni level); Benjamini–Hochberg; block vs i.i.d. bootstrap coverage on autocorrelated shortfall |

`ex06` precedes `ex07` although the chapter presents Phase 4 first, because `ex07` runs the `ex06` filter.

## Run and test

The notebook [`ch11_benchmarks_deployment.ipynb`](ch11_benchmarks_deployment.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root (each example runs in under 10 s; the tests in under 30 s):

```bash
.venv/bin/python -m chapters.ch11_benchmarks_deployment.ex01_classical_priors   # likewise every exNN and execution_env
.venv/bin/python -m pytest chapters/ch11_benchmarks_deployment -q
```

## Expected output (excerpts)

```
# ex01_classical_priors
         Markowitz  median rank correlation of noisy w* with w*                                 0.90
Avellaneda-Stoikov                text: (delta+, delta-) at t=0                      (1.045, -0.245)
Avellaneda-Stoikov       AS 2008: (delta_ask, delta_bid) at t=0                       (0.845, 0.845)
# ex02_structural_prior
epsilon_mis = 0.2751 bps; parameters: hybrid 4, from scratch 77
1000          0.0013           0.0009               0.0500
# ex03_benchmark_recovery
over-urgent (4 kappa)           2.448      2.540      -49.410        4.260            0.812
  converged at Phase 1 tolerance 0.001: False
# ex04_execution_spine
B3 typed shield         0.875          4                  0              0.000           1.000          True
false_accept_invalid  0  4 0.000     0.000      0.602
# ex05_replay_packet
    metrics edited, manifest re-hashed   reject         none          0         0             manifest does not match its anchored hash
metrics edited, re-hashed, re-anchored   reject         none          8         8            metrics.csv does not match a recomputation
# execution_env
Regime 1: baseline                       AC IS: expected   3.03 bps, simulated   3.57 +/- 0.62, sd  87.44
# ex06_ekf_health_gate
F3: posterior-variance drift 25.524 2.076 0.052 0.051 0.057 0.003  1.019   361.289
          R understated x0.2  3.501 5.872 0.052 0.052 0.063 0.183  4.851    88.832
# ex07_stress_tests
              nominal Regime 3                agent    93.30 1.15 114.91  285.86     -10.94      0.25
                F2 early agent    cap in projection                   0        0.32                 0.32                 0.73 ...
Which urgency does the table assume? Its R1 IS s.d. of 15.3 bps needs AC with kappa T = 42.3 (42% of X0 in ...
# ex08_stress_matrix
gate for stand-in agent: reject
gate for recalibrated AC (oracle): escalate
# ex09_orbit_dispersion
L_bar 0.05625 (text 0.05625) | V_G 0.005898 (text 0.005898) | e_crit 3/8 = 37.5% (text 37.5%)
remedy boundary, within-limit misreads: quantity read as 2,500 -> allow; side read as SELL -> allow; collar read as 150 -> allow
# ex10_action_card
card-exec01: allow
card-exec02: reject
# ex11_promotion_statistics
sample size: two-sided 392.44 -> n >= 393 (text 392); one-sided 309.13 -> 310 (text about 309); with z rounded ...
block bootstrap (l = 10)     0.915           3.876
```

## Notes on the text

- Avellaneda–Stoikov: the text prints the offsets γσ²(T−t) ± (1/γ)log(1+γ/k); the 2008 paper, and
  the book's Chapters 6 and 12 and appendix, place each quote ½γσ²(T−t) + (1/γ)log(1+γ/k) from r.
- η names three coefficients (AC per-share, temporary per unit participation, Regime 3 permanent).
  `ETA_AC = ETA / V0` enters κ; with one η the permanent term (96 bps for AC) is about 32 times
  AC's temporary cost (3.03 bps).
- Benchmark Recovery Verification does not define J. Per-episode shortfall is ≤ 0 about half the
  time, so the printed ratio has no stable value; `ex03` shows its 16-seed range and decides on a
  positive mean–variance cost. Phase 1 states ε_conv = 10⁻³, Training Diagnostics 0.01; both run.
- The text's α-innovation variance σ_α²(1−ρ²) + HPHᵀ omits R; `ex06` uses S_t = HPHᵀ + R.
  F3 gates on NEES, which needs the true state: `ex06` evaluates it in simulation and gates live on
  NIS. With the illustrative ρ = 0.98, S4's +20% gives ρ > 1, an invalid filter that fails closed.
- The regime table is not reproduced (the text omits η, V₀, v̄ and λ) and leaves open which urgency
  it assumes: its 15.3 bps IS s.d. needs κT ≈ 42 (42% of the order in the first five minutes),
  while κT = 0–8 give 45–108 bps.
- S3 inverts a zero-mean Gaussian alpha, which leaves its distribution unchanged; `ex07` shows that
  and adds a directional alpha under which S3 separates the policies.
- Zero violations in `ex07` refers to 0 ≤ v_k ≤ v̄ and q_T = 0. The participation cap added for F2
  uses forecast volume, because V_k is not known when v_k is chosen, and ranks below q_T = 0: the
  projection keeps q_T = 0 reachable under v̄ only, so late trades can be forced above the cap
  although capacity is about ten times the order. Against forecast volume the only breaches are
  those forced trades (0.32% of intervals for the F2 agent); against realized volume the cap lowers
  breaches from 0.80% to 0.73% of intervals, 35% of them forced trades and the rest forecast error.
  The text's zero violations in Regime 3 holds for v̄ and q_T only.
- The stress-test matrix states qualitative outcomes; `ex08` reads "bounded" as at most 1.25× and
  "falls"/"shrinks" as at most 0.95× the nominal metric (illustrative thresholds).
- The text says the execution-spine experiment provides the orbit tickets; it holds none, so `ex09`
  uses its own illustrative ticket.
- The replay packet's `metrics.csv` has no tail-diagnostic rows and an NA latency (no wall clock);
  its source and environment digests stand in for the code commit and container digest.
- Sample size: z rounded to 1.96 and 0.84 gives the text's 392; exact quantiles give 392.44, so
  `ex11` requires n ≥ 393. At one trajectory a trading day that is about 1.6 years, not two months.
  The text takes ν = n − 1 for Welch's test; `ex11` decides on the Welch–Satterthwaite ν.

Not covered: PPO training (a deterministic stand-in sits behind `ExecutionPolicy`; Chapter 6 trains
a policy-gradient agent), the doubly robust estimator (Chapter 6), the deployment checklist and
litmus test (Chapter 15, Appendix A), SR 26-2 (Chapter 13), 99% tail diagnostics, the stale-snapshot
row of the failure-mode table, the Regime 2 monotonicity check of E[v | V], a gameable terminal
penalty for F1, the fallback trigger rate under S1–S4, and the committee, negotiator and RAG rows.
