# Chapter 2: Foundations of Agentic Finance

Runnable companions to Chapter 2. Each example makes one definition or result concrete on the
distributional-shield reference system (`agentic_spine`): the canonical agent tuple, information
structures, the two-channel protocol, the action ontology, common-signal correlation, the autonomy
horizon, soft versus hard constraints, capital certificates, runtime shields, adaptive conformal
calibration and shield calibration. Everything is synthetic,
offline and deterministic; every mock LLM is labelled as one.

## Book to code

| Section: statement | Example | What it shows |
|---|---|---|
| What Is an Agent?: Definition (Canonical agent); Definition (Behavioral kernel representation); Proposition (Interface equivalence) | `ex01_canonical_agent.py` | The tuple (rho, pi, Pi, E, M, J) as six typed callables; Pi is the spine's shield as the degenerate projection (identity on admissible proposals, bottom elsewhere). A rule book and a mock LLM, each with its own sizing arithmetic, share one history-to-action map and leave identical hash-chained audit trails; sampling the mock LLM gives K_t, and Pi sends its oversized mass to bottom. |
| Information Structures in Finance: Definition (Finance information structure); Proposition (Value of information, Blackwell order) | `ex02_information_structure.py` | Role views F_t^k with rights and latency (unknown roles see nothing). A garbled experiment never raises V. Extension, from the paragraph after the Proposition: a misaligned agent's extra information lifts its proxy payoff and lowers the principal's welfare. |
| Natural Language as Exploration, Typed Messages as Commitment: Definition (Two-channel agent protocol); Protocol Valve (The semantic sandbox); Proposition (Flexibility without cheap-talk authority); Theorem (Gibbard-Satterthwaite), its implication for self-report | `ex03_two_channel_protocol.py` | Crawford-Sobel is why free text carries no authority. Free text stays in a step-budgeted sandbox; a mock LLM compiles it into the chapter's five-field structured message (`StructuredMessage`) or bottom. It reads only an explicit order pattern, a few option phrases and a small filler vocabulary, so negated, conditional or injected text compiles to bottom; every conversion is hash-logged. The executor reads frozen commitments only and checks, in the Definition's order, schema (revalidated), authorization (ticket, urgency verified against the system of record), idempotency, then the shield. Extension: `CommitMessage` adds the typed order and an idempotency key computed from ticket, symbol, side and notional. |
| The Ontology of Financial Actions: Definition (Financial action taxonomy); Design Rule (Allocation determinism); Assumption (Certifiable deterministic task); Proposition (Deterministic-substrate dominance); the action-space budget table | `ex04_action_ontology.py` | The budget table, cell for cell, as a router for its "LLM role" and "Approval" columns ("Default substrate" is shown, not enforced): an LLM may parse market intent or draft a narrative but not allocate, control or delegate, and dual control needs two distinct registered approvers other than the requester. A certifying pro-rata allocator has zero loss and replays 100%; a mock LLM allocator has positive loss, fails replay, and its noise reads as favouritism. |
| Common Noise and Common Priors: Proposition (Common signal as a correlating device); Remark (Why common priors matter operationally) | `ex05_common_signal.py` | Two agents that exchange no messages: Monte Carlo Cov(A_i, A_j) matches Cov(E[A_i\|Z], E[A_j\|Z]) and, for one shared prior, Var(m(Z)) by quadrature; switching chat off removes only the conditional covariance it added. Extensions: a population of copies is floored at Var(m(Z)), and the per-proposal shield admits every one of these correlated proposals. For the correlation deployment gate see Chapter 4; for the crowding externality, Chapter 7. |
| Constraints, Shields, and Robustness: Definition (CMDP); Theorem (Lagrangian duality); Remark (Soft vs. hard) | `ex06_soft_hard_constraints.py` | A two-regime trading CMDP solved exactly over occupancy measures: the risk budget binds at lambda* with a randomised policy, and strong duality holds. Soft penalties fixed in advance violate the budget (lambda = 0, 1) or give up a third of the reward (lambda = 2). Extension: dual ascent oscillates between deterministic policies; the averaged cost and reward converge like 1/n, while the averaged multiplier stays within about one step of lambda*. |
| Constraints, Shields, and Robustness: Proposition (Reliability decay under compounding); Corollary (Autonomy horizon bound under independent step errors); Table (autonomy horizon); Remark (Dependence-robust autonomy bound); Validation Requirement (Finite-sample certification of step reliability); Corollary (No-failure sample size) | `ex07_autonomy_horizon.py` | Every printed number side by side with its computation: p^T = 0.283, the 5x standard-deviation inflation, the full T_max table and the 29,956 / 299,572 / 2,995,731 sample sizes. Horizons from validation counts with a one-sided Clopper-Pearson bound (the spine's own interval at alpha = 2 delta). Treating the spine's four hand-built invalid cases as if they were independent trials, 0 false accepts in 4 would support no unsupervised step. Extension: a beta-binomial law with the text's pairwise correlation. |
| Constraints, Shields, and Robustness: Proposition (Tail-classed capital autonomy certificate); Corollary (No exponential capital certificate without tail control) | `ex08_capital_certificate.py` | One-step losses from the spine's return model (normal and Student-t). With a deterministic per-step cap the Freedman-Bernstein K, built from exact moments of the capped loss, holds for either law. If the cap fails, a Chernoff upper bound shows normal tails keep K, while an exact lower bound and a simulation show Student-t(3) tails breach it for eta <= 1e-4, only where K already exceeds the capped worst case T x b. The truncation decomposition bounds the simulated tail and exposes the residual that needs tail capital or escalation. |
| Runtime Shields, Not Retrospective Apologies: Definition (Shield); Theorem (Relative soundness of deterministic shields); Corollary (Cumulative-budget invariance); Definition (Shield coverage) | `ex09_runtime_shield.py` | Phi(s, H_t, a) over the spine's shield with its own turnover memory. Under random mock LLMs and an adversarial one that sends only known-inadmissible actions (the verification protocol's active testing), every executed action re-checks as admissible and the budget never exceeds B_bar. Coverage counted per proposal, with the printed set form beside it. |
| Conformal Calibration and the Deterministic Boundary: Proposition (Adaptive conformal calibration is statistical, not juridical); the commitment rule over A(H_t) and the conformal set; Final note (Deployment rule) | `ex10_adaptive_conformal.py` | An independent size forecaster's conformal set must agree with a mock LLM's size reading. The printed update restores long-run coverage (0.900 on its own, 0.904 with a rolling window) where a calm-only calibration fails in stress (0.689), but not conditional coverage: 0.853 just after each switch into stress and 0.738 for large orders from new clients. The commitment rule cuts wrong-size executions from 462 to 315, holds back 243 right-size readings, and the shield still refuses 2,024 readings the set accepts; a shield check that raises denies. |
| Shield Verification: The Missing Guarantee: Proposition (Shield calibration for one constraint); Proposition (Aggregate reject-if-any shield: dependence-safe bounds); the independence and model-update remarks | `ex11_shield_calibration.py` | A four-constraint reject-if-any shield with a stale restricted list, stale ADV and a conservative buffer, calibrated against ground truth: measured precision and recall equal the Proposition's formulas, the aggregates sit inside the Frechet bounds while the independence formula overstates them, and a model update moves the base rates and precision, and recall only where beta_j moves. |

Not coded: the classical background results (Nash, the folk theorem, the revelation principle,
Crawford-Sobel, HJB, Zakai, Lasry-Lions, the DRO dual), the Savage specialization, and regime (ii)
of the capital certificate, whose universal constants c and C the text leaves unspecified.

Shared helpers: `audit_chain.py` (the companion's SHA-256 recipe, `prev_hash` / `row_hash`, genesis
of 64 zeros), `_ticket_records.py` (ex03's system of record) and `_mock_proposer.py` (the mock LLM
proposal policies of ex09 and ex11).

## Run and test

The notebook [`ch02_foundations.ipynb`](ch02_foundations.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root:

```bash
.venv/bin/python -m chapters.ch02_foundations.ex01_canonical_agent
.venv/bin/python -m chapters.ch02_foundations.ex02_information_structure
.venv/bin/python -m chapters.ch02_foundations.ex03_two_channel_protocol
.venv/bin/python -m chapters.ch02_foundations.ex04_action_ontology
.venv/bin/python -m chapters.ch02_foundations.ex05_common_signal
.venv/bin/python -m chapters.ch02_foundations.ex06_soft_hard_constraints
.venv/bin/python -m chapters.ch02_foundations.ex07_autonomy_horizon
.venv/bin/python -m chapters.ch02_foundations.ex08_capital_certificate
.venv/bin/python -m chapters.ch02_foundations.ex09_runtime_shield
.venv/bin/python -m chapters.ch02_foundations.ex10_adaptive_conformal
.venv/bin/python -m chapters.ch02_foundations.ex11_shield_calibration
.venv/bin/python -m pytest chapters/ch02_foundations -q
```

## Expected output (excerpts)

```
# ex01_canonical_agent
 3 +0.0231     -0.0010  -70,000  reject        0
Interface equivalence, rule book vs mock LLM, temperature 0: same audit trail = True
P(bottom) after Pi = 0.1485
# ex02_information_structure
  V(E1) = 1.8375   V(E1 K) = 1.4525   V(no signal) = 1.1000
  random (prior, E1, K, u) checks: 1000, violations: 0
full information aggressive,aggressive,hold        +0.6667            -1.0000
# ex03_two_channel_protocol
                    retry, rephrased tkt-0001 BUY 250,000 NORMAL reject                     duplicate idempotency key: already executed
inside the ticket, refused by shield tkt-0003 BUY 600,000 NORMAL reject             Single-symbol exposure 60.00% exceeds limit 45.00%.
                    prompt injection                      bottom      -                                               nothing reached E
             above the ticket's size tkt-0002 BUY 1,500,000 HIGH reject order outside ticket tkt-0002 authorization (remaining 400,000)
# ex04_action_ontology
  approver-02: human raise_limit (Control) approvers=approver-02,approver-01   escalate  request approval: Dual control needs 2 distinct approvers, has 1
rules engine D           0.0000           NaN 0.0000       1.0000
    mock LLM M           0.0295      200.0000 5.9000       0.9425
# ex05_common_signal
          same prior, chat on     21,737.6 28.2               15,760.5       21,771.8         0.845
     same prior, chat removed     15,749.8 23.9               15,760.5       15,771.8         0.612
# ex06_soft_hard_constraints
                hard: exact LP at lambda*  1.7662 calm: medium 0.75, small 0.25; stressed: small 13.4286 5.0000      True
hard: dual ascent, mean of 3,000 iterates  1.7162              mixture of the iterates' policies 13.4441 5.0114     False
Strong duality: min over lambda of g(lambda) = 13.4286 at lambda = 1.7662; LP V* = 13.4286 at lambda* = 1.7662.
# ex07_autonomy_horizon
            p^T  0.2830    0.2828
0.99999 1005 (1005) 100 (100)     0 (0)
spine B3 packet, 0 false accepts in 4* 1.000000     0.472871          inf                  0        0
# ex08_capital_certificate
 0.001  98,180 100,000               6.57e-09                     2.79e-04                5.55e-04                             False
0.0001 118,575 100,000               7.49e-13                     1.59e-04                2.65e-04                              True
In these rows the breach appears only where K already exceeds the capped worst case T x b = $100,000 (eta < 8.2e-04); at eta = 1e-2 and 1e-3 the simulated probability stays below eta.
# ex09_runtime_shield
  mock LLM v1           executed 20/300  max B = 3,000,000  all admissible: True  coverage 0.933 (as printed: 0.918)
  mock LLM adversarial  executed  0/300  max B =         0  all admissible: True  coverage 1.000 (as printed: 1.000)
# ex10_adaptive_conformal
   printed update, calm window     0.900 0.903     0.896         0.820        0.877 0.970       0.799     2.032
printed update, rolling window     0.904 0.890     0.916         0.853        0.891 0.943       0.738     2.065
  wrong size, shield and set           315
# ex11_shield_calibration
liquidity (ADV) 0.004    0.000   0.500      1.000              1.000   0.500           0.500
  P(R=1) = 0.178 in [0.168, 0.300], independence 0.277;  P(V=1) = 0.361 in [0.241, 0.514], independence 0.432
```

## Notes on the text

- Definition (Shield) writes Phi(s, H_t, a), Theorem (Relative soundness of deterministic shields)
  Phi(H_t, a); ex09 follows the definition, reading H_t as including the state.
- Definition (Shield coverage) is printed on sets; ex09 counts proposals and prints the set form
  beside it (0.933 against 0.918). On sets, repeated proposals collapse, and with a cumulative
  budget an action can also be executed once and refused later. Escalations count as not executed.
- Remark (Shield vs. model updates) ties under-recall to the base rates pi_j, but by Proposition
  (Shield calibration for one constraint) recall_j = 1 - beta_j does not depend on pi_j. In ex11 the
  liquidity sample is too small to show movement (2 of 4, then 11 of 21 caught); under the two size
  laws its recall moves from 0.30 to 0.56, through beta_j alone.
- Proposition (Adaptive conformal calibration) prints the update with a projection onto [0, 1]; the
  cited long-run bound is for the unprojected update. In ex10 the projection never acts; at step 0.5
  it would (12.9% misses against 10.0% unprojected).
- Proposition (Tail-classed capital autonomy certificate), regime (i): with hard caps S_T <= T x b,
  and the printed K exceeds that bound once eta < 8.2e-4 in ex08, which prints both.
- Corollary (No-failure sample size): 29,956 / 299,572 / 2,995,731 are the exact least n from
  log(delta) / log(1 - q*); the approximation log(1/delta) / q* gives about two more.
