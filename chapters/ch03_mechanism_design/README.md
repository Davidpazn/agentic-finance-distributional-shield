# Chapter 3: Mechanism Design and the Cost of Stochasticity

Runnable companions to Chapter 3. The first examples treat agent workflows as
mechanisms: who reports what, what the outcome rule does with it, and whether
truth-telling is an equilibrium. The later examples put numbers on the costs of
stochasticity (reproducibility and audit, hedging, legal liability) and on the
break-even inequality that decides whether a stochastic substrate pays off. Wherever an
example routes a proposal, it goes through the distributional shield in `agentic_spine`:
a mechanism or a gate may set limits, escalate or reject, but nothing is allowed
without the shield.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| Core Implementation Concepts: Definition (Mechanism), Definition (Direct mechanism), Definition (Individual rationality), Theorem (VCG truthfulness, informal) | `ex01_vcg_balance_sheet.py` | VCG allocation of scarce balance sheet: no misreport pays on any profile, ex post IR holds, revenue runs a surplus, so it is not budget balanced. Extensions: pay-as-bid rewards shading, and the allocation becomes each desk's limit in the shield. |
| Core Implementation Concepts: Definition (Mechanism invariance), Design Principle (Mechanism invariance is an action-bound robustness requirement) | `ex02_mechanism_invariance.py` | Seven meaning-preserving rewrites of an order; a surface-reading mock LLM changes side or size on the orbit and the shield allows the wrong trade. Orbit dispersion (extension: largest total-variation shift of the action law across G) is reported apart from the self-mismatch (sampling noise at a fixed input); temperature > 0 reintroduces dispersion. |
| Mechanism Design Beyond Auctions ("an escalation policy that rewards early admission of uncertainty"), Thesis T12 | `ex03_escalation_incentives.py` | Penalising escalation makes unsure agents overstate confidence; the Brier score (extension) makes the truthful report optimal in expectation, not ex post, if the outcome is scored on both routes and no other pay depends on the route. The shield evaluates first; low confidence can only turn its allow into an escalation. |
| Reproducibility Cost: Definition ((ε,δ)-reproducibility), and the remark that zero-temperature decoding does not restore it | `ex04_reproducibility.py` | Estimates δ at a given ε from independent pairs with an exact Clopper–Pearson bound. Fresh runs of the shield with a pinned seed are (0,0)-reproducible; with fresh seeds its verdict flips at the VaR limit. On an exact logit tie, built for the purpose, a temperature-0 mock LLM returns opposite trades when only the kernel's reduction order changes; a true margin of 2e-16 removes the flip, so the example shows the guarantee is absent, not that flips are common. |
| Audit Cost: Proposition (Audit incompleteness); Reproducibility Cost: Proposition (Evidentiary cost of non-reproducibility) | `ex05_audit_record.py` | Four log rows with the same output: from the output alone each could be the mode, a random sample or an adversarial draw; the full sampling state (including PRNG state, not just the seed) replays and tells them apart. Complete, replaying rows reach the shield and the committed trace (hash chaining is an extension); the spine's B3 replays from (x_t, policy, seed). W_t and Env_t are recorded, not verified, by the mock replay. |
| Hedging Cost: Proposition (Marginal hedging cost of an output-variance unit), equation (hedging_cost) and its context-growth form | `ex06_hedging_cost.py` | C_hedge(d) = c(z σ V − d)₊ by context length; Monte Carlo confirms the 1 − α drawdown cap for Gaussian output, and a heavy-tailed output (extension) under-hedges at α = 0.01; doubling σ with and without a budget; the 50-versus-5-turn cost ratio as a function of the budget d. |
| The Break-Even Inequality: Proposition (Stochastic vs. deterministic break-even), Remark (Stylized liability-accounting model), Refined Break-Even with Deterministic Liability; A Worked Calibration of the Break-Even Inequality | `ex07_breakeven_worksheet.py` | Reproduces the calibration table (M = 6, 2, 1, −16, −20) with the Decision labels as data; the single-entry value that would flip each decision (extension of the text's "change one of the cost entries"); the refined inequality with a validated p_det L_det; the legal proxy as a special case of the stylized term. Invalid worksheets or inputs fail closed to the deterministic substitute. |
| Life-Cycle Break-Even: The Maintenance Cost of Determinism; Definition (Specification volatility); Maintenance Principle (When hard-coded shields become too expensive) | `ex08_lifecycle_breakeven.py` | E[C_maint] = ∫κν dt by quadrature, checked by simulating the arrivals; the horizon and volatility after which the stochastic boundary layer pays, with and without stochastic maintenance; the window where the principle holds but the full inequality does not. Extension: a core change is a validated `RiskPolicy` edit the shield enforces; an invalid edit fails closed. |

## Run and test

The notebook [`ch03_mechanism_design.ipynb`](ch03_mechanism_design.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root, each example runs as a module, and the tests with pytest:

```bash
.venv/bin/python -m chapters.ch03_mechanism_design.ex01_vcg_balance_sheet   # likewise ex02 ... ex08
.venv/bin/python -m pytest chapters/ch03_mechanism_design -q
```

Everything is offline, synthetic and deterministic: two runs print the same bytes.
Values marked "illustrative" in the code are not from the text.

## Expected output

Excerpts, each headed by its module name:

```
# ex01_vcg_balance_sheet
desk     theta   units charge surplus VCG max gain pay-as-bid report gain
desk-01  (6, 4)      1      3       3            0            (4, 0)    2
VCG revenue 7: a surplus, so not budget balanced; min truthful surplus 0 (ex post IR)
desk-02    250,000   300,000  reject  Notional $300,000.00 exceeds desk limit $250,000.00.
desk-03          0   100,000  reject  no balance-sheet allocation
# ex02_mechanism_invariance
  boilerplate, memo     Per desk memo 7, buy 250k AAPL.                           allow BUY 7    allow BUY 250,000
  boilerplate, purpose  Buy 250k AAPL to reduce tracking error.            allow SELL 250,000    allow BUY 250,000
mock LLM, surface   0.0          0.000            1.000          1.000  False
mock LLM, clause    0.0          0.000            0.000          0.000  True
mock LLM, clause    0.5          0.210            0.119          0.119  False
# ex03_escalation_incentives
  0.60 |                 0.80,     auto |                 0.60, escalate
penalize escalation     escalation rate 0.286, error rate on auto path 0.350
Brier score (extension) escalation rate 0.762, error rate on auto path 0.100
agent-02 q=0.50 GME   reject   Symbol GME is restricted.
# ex04_reproducibility
mock LLM, T=0, left-to-right: BUY 0.6000000000000001 SELL 0.6                -> BUY 250k AAPL   allow
mock LLM, T=0, right-to-left: BUY 0.6                SELL 0.6000000000000001 -> SELL 100k TSLA  allow
the logits tie exactly by construction; a true margin of 2e-16 either way removes the flip
shield (verdict, VaR95), pinned seed, at limit        0   0/200  0.018  True
shield verdict, fresh seed, at limit                  0  99/200  0.566  False
mock LLM, T=0, kernel varies, exact tie               0 100/200  0.571  False
# ex05_audit_record
output-only log of a mock LLM: 4 rows of 'BUY AAPL 100k', each consistent with mode / random sample / adversarial draw
rec-5db8b1923d9f   1    4 adversarial draw reject  output does not replay from logged omega
rec-de337aaa865d   1    3 undetermined     reject  failed closed on ValidationError
row 2 replayed from its seed alone: 'BUY AAPL 250k' (logged 'BUY AAPL 100k')
chain verifies: True; after editing row 1: False
# ex06_hedging_cost
   50  0.1658    385,781      771.6      571.6
  mock LLM, normal     sigma_hat 0.0707  C_hedge 128.7  exceedance 0.0100
  mock LLM, student_t  sigma_hat 0.0697  C_hedge 124.5  exceedance 0.0144
doubling sigma at T_ctx=5: cost x2.00 with d=0, x3.55 with d=100,000, xinf with d=200,000 (the budget covers z sigma V = 164,498, so the bill at sigma is zero)
         0            0.000         2.35
   139,911            0.851        10.00
# ex07_breakeven_worksheet
Settlement-exception triage                         9     3     3     0     2    1  stochastic admissible    LLM assist only
Smart order routing                                 6     2     4     8     8  -16  deterministic substitute deterministic core
Treasury cash movement                               25       -       -       -       -          20
Unscored workflow (no audit, hedge or legal entries): deterministic substitute, failed closed on ValidationError
# ex08_lifecycle_breakeven
   3      20.26            21.50         23.24           False      True
stochastic boundary layer pays after T = 4.23 y (as printed: 3.46 y); the principle holds after 1.98 y
E[C_maint^det](T = 5): quadrature 22.000, simulation 22.003 +/- 0.027
concentration 45% -> 40%  Core teaching policy@376dbc92  reject  Single-symbol exposure 42.00% exceeds limit 40.00%.
```

## Notes on the text

- Hedging cost: the five-turn versus fifty-turn "order of magnitude" follows the budgeted
  formula; `ex06` shows the ratio reaching 10 once the budget d covers about 85% of the
  five-turn exposure (λ = 0.2), while with d = 0 it stays below √10. The text says doubling
  σ doubles the hedge bill; `ex06` computes exactly 2 at d = 0 and 3.55 at d = 100,000.
- Calibration table: the sign of M reproduces "admissible" versus "deterministic", but
  the five Decision labels are not a function of M alone. `ex07` carries them as data.
- Life-cycle cost: the printed C_sto^life has no maintenance term, although the
  Definition defines E[C_maint^sto]. `ex08` computes both (`c_sto_life_as_printed` and
  `c_sto_life`). It also shows the Maintenance Principle's inequality holding before
  the full life-cycle inequality does, because the principle leaves out the one-off and
  run-cost differences. The principle's right side has no time integral; `ex08` reads
  C_audit, C_legal and C_incident as flows accumulated over [0, T].
- Sampling state: "Deterministic by Default" lists seed, temperature, top-k and top-p;
  Proposition (Audit incompleteness) also requires the PRNG state, and `ex05` shows the
  seed alone does not replay a mid-stream draw, so `ex05` logs the PRNG state.

## Not covered

The chapter's three figures (no plotting library here), a general revelation-principle
construction, and any jurisdiction-specific legal analysis: the legal term is
illustrative, not legal advice. Also not shown: Bayesian incentive compatibility and
interim individual rationality across several agents, collusion under VCG, the other
three zero-temperature conditions (weights, context, hardware), reproducibility over a
set of inputs rather than one, and worksheet entries derived from `ex06`'s hedging
formula or `ex07`'s legal term rather than given.
