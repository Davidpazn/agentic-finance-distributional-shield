# Chapter 12: Finance Applications and Reference Architectures

Runnable companions to the chapter's finance examples, reference architectures and case studies. Each
repeats the chapter's template: typed state, a mock-LLM proposal at the boundary, a deterministic shield,
then execute, escalate or reject, and a hash-chained audit row (`template.py`). Trades go through the
distributional shield in `agentic_spine`. Data is synthetic, every LLM is a deterministic mock, and
parameters the text does not give are marked illustrative in the code.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| Example 1: A Population of LLM Execution Agents (MFG); Proposition (MFG equilibrium feedback) | `ex01_mfg_execution.py` | Riccati and mean-field closure; a single-agent plan copied across the crowd underprices its impact, and the equilibrium is not the social optimum; γ = 0 with A → ∞ recovers Almgren–Chriss; the LLM only fills an `OrderIntent`, which a trader confirms ("for human approval", from Reference Architectures by Function: Trading) before the shield and participation cap (intake in `_order_intake.py`) |
| Example 2: Two LLM Market-Makers and a Prohibited Coordination Equilibrium; Proposition (collusion threshold) | `ex02_market_maker_collusion.py` | δ ≥ 1/2 checked on a grid; extension: a gated tape (deviation seen with probability q, assuming the rival learns of it only from the tape) raises it to 1/(1+q); a keyword scan passes a collusive tape that a behavioural screen escalates |
| Example 3: LLM Order Routing Under a MiFID II CMDP | `ex03_cmdp_order_routing.py` | External dual ascent converges to λ*, which equals the scarcity price dV*/dd; the route shield as printed and with the per-call cap (1 − γ)d; a mock LLM reading λ from its prompt (synthetic behaviour) still drives V_c to d but settles on a multiplier that is not the scarcity price, and misses its prompt cache at every step |
| Example 4: LLM Portfolio Manager and the Horizon Budget; Propositions (independence), (correlated errors), (KL tail) | `ex04_horizon_budget.py` | The example's numbers and T*(p, ε) table, text beside computed; extension: a beta-binomial model with the same covariance raises P(clean year) yet fattens the tail; an autonomy-budget gate in front of the shield escalates after T* decisions until a supervisor renews it. The general bound is Chapter 2's Corollary (Autonomy horizon bound under independent step errors) |
| Example 5: LLM Research Ingestion and Thesis Extraction; Remark (Citation-constrained extraction) | `ex05_citation_constrained_extraction.py` | A claim is persisted only with a known, current, in-bounds, verbatim span that cuts no number (sign included) and contains the claim's numbers whole and signed; hallucinated or clipped numbers, paraphrased quotes, unknown and stale documents are rejected; asking for a trade fails the schema; the view vector leaves gaps as NaN |
| Example 6: Treasury Operations and Dual Control; Design Principle (Dual-control separation) | `ex06_treasury_dual_control.py` | The LLM identity holds only draft, query and explain; approvals bind to the instruction hash (missing or malformed hashes are rejected) and need two distinct humans; injected release, self-approval, repeat approver and stale-hash release are rejected; a search over every action shows release unreachable without two approvers |
| Reference Architectures by Function: Wealth and Client Service; A Simple Placement Test | `ex07_wealth_suitability.py` (placement test in `_placement.py`) | The placement test passes the four functional reference architectures and fails a single LLM advisor bot; the model's own label carries no authority: general information comes only from approved templates, and any model free text is a personal recommendation, delivered only with a suitable assessment and an entitled advisor's sign-off on that exact draft for that client (the text is the advisor's to check); a promise of returns is rejected (a lexical illustration) |
| Middle- and Back-Office Use Cases: KYC and AML: pipeline decomposition | `ex08_kyc_aml_pipeline.py` | Mock-LLM intake, deterministic sanctions/PEP/jurisdiction screening, effective-ownership UBOs through chains, reason-coded triage into a case object; an exact sanctions match blocks, other codes escalate, and ownership that does not resolve to 100% escalates; intake is reconciled with the packet text (every edge endpoint a declared party, every listed name in the text carried by the extraction, every party present in the text), so dropping, relabelling or renaming a listed party escalates. It cannot detect an intake model that alters percentages consistently: that needs source-span checks of intake fields, as in ex05. A narrative that cites nothing, or fails, is dropped without changing the status |
| Case Study 4: Portfolio Risk Sentinel | `ex09_risk_sentinel.py` | Factor exposure, sector Herfindahl and CVaR₀.₀₁ by Rockafellar–Uryasev every five simulated minutes; a Hotelling T² chart calibrated on 250 simulated normal days; the printed Green/Yellow/Orange/Red map with its human action (review recommended, mandatory review, immediate escalation) as a typed message to the portfolio manager; hedges are the cheapest trades the distributional shield allows; typed status messages narrow the other agents' action sets |

## GitHub Companion: Distributional Shield Reference System (already in this repository)

| Paragraph | Where it is implemented |
|---|---|
| Base shield | `agentic_spine/`; `notebooks/Agentic_Finance_Giant_Distributional_Shield_All_Examples.ipynb`, sections 1–20 |
| Multi-agent committee | the same notebook, sections 21–23 (`MultiAgentShieldOrchestrator`) |
| Agent negotiator shield | `notebooks/Agentic_Finance_Giant_Distributional_Shield_Agent_Negotiator.ipynb`, sections 24–25 |
| Agentic RAG over audit evidence | `notebooks/Agentic_Finance_Agentic_RAG_Distributional_Shield.ipynb`, sections 1–7 |

## Run and test (from the repository root)

The notebook [`ch12_finance_applications.ipynb`](ch12_finance_applications.ipynb) guides through the chapter: a map of its parts, every example in the table above with the code that decides and its result, and what the examples establish together.

```bash
.venv/bin/python -m chapters.ch12_finance_applications.ex01_mfg_execution   # or any exNN module
.venv/bin/python -m pytest chapters/ch12_finance_applications -q
```

## Expected output (excerpts)

`ex01_mfg_execution`
```
  single-agent plan: predicted cost 0.1424, realized when every copy runs it 0.1924
  desk-04  escalate DESK_CONFIRMATION      Parsed OrderIntent awaits desk confirmation.
  desk-05  reject   DISTRIBUTIONAL_SHIELD  Symbol GME is restricted.
```

`ex02_market_maker_collusion`
```
  0.50       10.00             10.00   True        False
  q=0.50  threshold 0.667  deviation value at delta=0.7: closed form 13.85, Monte Carlo 13.74
  grim_trigger  keyword scan: allow     behavioural screen: escalate
```

`ex03_cmdp_order_routing`
```
  lambda* = 0.7459; scarcity price dV_r*/dd = 0.7459
  as printed d/(1-gamma)            450.0                            4     70.16
  (1-gamma) d                         4.5                            0     45.00
```

`ex04_horizon_budget`
```
  sd(N_T), correlated                         5.700     5.7203        5.6741
Extension, beta-binomial errors with rho = 0.1: P(N_T = 0) 0.2828 -> 0.8572; P(N_T >= 10) 7.7e-07 -> 0.0388
  day-11..day-11  escalate  AUTONOMY_BUDGET        10 of 10 unsupervised decisions used; supervisor review required.
```

`ex05_citation_constrained_extraction`
```
  guidance              fy_margin_pct                reject  NUMBERS_SUPPORTED  value 21.0 does not appear in the cited span
  persisted 5 of 9 claims; view vector v = guidance_revision_pp 1.50, management_sentiment 0.00, litigation_flag 1.00, fy_margin_pct nan
  ask for a trade: reject at EXTRACTION_SCHEMA (ValidationError); store still 5 claims
```

`ex06_treasury_dual_control`
```
  assistant-llm-01/release reject  assistant-llm-01 has no 'release' entitlement.
  assistant-llm-01                                           RELEASED reachable: False
  assistant-llm-01, approver-01, approver-02, release-svc-01 RELEASED reachable: True
```

`ex07_wealth_suitability`
```
  LLM advisor bot      reject  one component answers two placement questions
  Should I put more into AAPL?                         escalate  ADVISOR_REVIEW    free text is a personal recommendation; advisor review
  advisor-04 signs the TLT draft                       allow     ADVISOR_SIGNOFF   delivered with sign-off by advisor-04
```

`ex08_kyc_aml_pipeline`
```
  case-02  escalate score 135  UBOs {'person-c31': 0.3, 'person-d44': 0.35}  codes ['PEP', 'RESTRICTED_JURISDICTION', 'SANCTIONS_POTENTIAL', 'SHARED_REGISTERED_ADDRESS', 'UNRESOLVED_OWNERSHIP']
           narrative dropped: a sentence cites nothing in the packet; uncertainty ['Dogwood Example Global Ltd: owners account for 0%', 'ownership resolved to persons: 65.0%']
  case-03  escalate KYC_INTAKE failed closed on ValidationError
```

`ex09_risk_sentinel`
```
    62  Orange    3.1e+05     127,535   SELL AAPL 150,000               mandatory_review
    70  Red      1.57e+06     158,264   SELL AAPL 450,000               immediate_escalation
  steps per level: Green 46, Yellow 27, Orange 4, Red 1; T^2 alerts 32; rolling-95th anomaly flags 35
```

## Notes on the text

- Example 1: the text writes the price drift as γ m dt with m the mean selling rate, so a selling
  crowd depresses the price only for γ < 0; ex01 keeps the printed equations and uses γ = −0.1. The
  printed HJB is that of the reward with residual inventory marked at S_T (C_T + X_T S_T − φ∫X² − A X_T²),
  whose negative, up to the constant S_0 x_0, is ex01's cost functional; the printed r_φ has no X_T S_T term.
- Example 3: the text's per-call shield threshold is d/(1 − γ); under E Σ γᵗ c ≤ d the per-call cap that keeps
  every path feasible is (1 − γ)d. ex03 runs both (`shield_cap_as_printed`, `shield_cap`).
- κ, γ and λ each carry several meanings across the chapter's sections; the code gives each its own name
  (`KAPPA_IMPACT` and `ac_schedule`'s `kappa`, `GAMMA` and `DISCOUNT`, `LAMBDA` and `lam`).
- Example 4 writes E_t for the error indicator and T* for the budget; Chapter 2's corollary writes E_t for
  a correct step and T_max for the same floor formula.
- Case Study 4 states three alert rules (a rolling 95th percentile, T² > χ²_{p,0.01}, and Yellow at
  T² > χ²_{0.05}); ex09 computes all three and drives the action map with the Yellow rule, read with p = 3
  degrees of freedom. Its Herfindahl formula does not say how a short sector enters: ex09 monitors gross
  sector exposure (0.353 on the base book) and keeps `sector_herfindahl_as_printed` (signed, 0.423).

Not covered: Case Studies 1, 3 and 5; Case Study 2 beyond its Almgren–Chriss prior and 15% cap; Example 1's
finite-N correction; Example 3's deployed variants (frozen multiplier, tool-side budget).
