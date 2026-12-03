# Chapter 5: From Prediction to Stochastic Control for Financial Agents

Runnable companions to Chapter 5. The chapter argues that forecasts are inputs, not agents: financial
authority needs a controller, constraints, continuation value and a replayable record. Each example
takes one definition, proposition or theorem, computes it from the stated assumptions on synthetic
data, and, where the chapter touches the execution path, routes the result through the distributional
shield in `agentic_spine` (status `allow`, `escalate` or `reject`). Parameters the text does not give
are named constants marked illustrative; anything beyond the text is labelled an extension.

## Book to code

| Section, statement | Example | What it shows |
|---|---|---|
| Predictors, Controllers, and Financial Agents: Definition (Predictor), Definition (Controller) | `ex01_predictor_vs_controller.py` | A forecast law becomes a sized, typed proposal only through a controller; same mean, different variance gives a different size; a bare "BUY AAPL" is not an action; malformed beliefs fail closed (extension: the feasibility clip) |
| Why Prediction Alone Fails: the five obstruction Propositions and their Examples | `ex02_five_obstructions.py` | A forecast fitted while trading at u_bar is biased by eta (u - u_bar) dt; equal means give different a*; a trade allowed at t is rejected at t+1; greedy liquidation costs 63.0 against Bellman's 30.4; Sharpe falls as deployed capital grows (extension: the admissible edge by bisection over the shield) |
| Self-Financing Dynamics With Frictions: the cash and wealth recursions, four cost forms | `ex03_self_financing_frictions.py` | The book's ledger under proportional, quadratic, power-law and transient impact; the strategy's expected edge before costs ($5.2M, closed form) is gone after them: averaged over 100 further paths, no cost form leaves 5% of it, while one 1,000-day path can still end ahead, because its edge (s.d. about $2.0M) and its quadratic, power-law and transient costs vary from path to path (extension: a reconciliation gate rejects a ledger that breaks the wealth identity) |
| Belief State and Filtering: Proposition (Belief-state Markov property), Kalman and particle filters | `ex04_belief_filtering.py` | The Kalman recursion equals the batch posterior on the whole history; on heavy-tailed prints the particle filter cuts the Kalman error by roughly 40% (extension: an innovation (NIS) gate escalates an unreliable belief) |
| A Linear-Quadratic Instance: Explicit Constants: Proposition (Lipschitz constants in LQG), Theorems (Separation bound) and (Value loss under approximate beliefs), Proposition (Value loss with endogenous closed-loop dynamics) | `ex05_lqg_value_loss.py` | Every constant on a 2-D LQG toy; the simulated loss of belief, controller and projection errors one channel at a time; the separation bound at every step; the bound as printed, with the printed constants, beside the endogenous correction; at the error sizes used the licensed bound is vacuous in all four channels (extensions: the closed-loop modulus and the LQ loss identity) |
| Reflexivity Correction: Proposition (Finite-horizon reflexive amplification bound), Risk interpretation | `ex06_reflexivity_gate.py` | The double sum, weighted sum, closed form and the proof's recursion agree; an estimated rho sets notional authority, so one BUY is allowed when calm, rejected when crowded, escalated in a squeeze (extension: the estimator, its upper bound and the authority rule) |
| Main Theoretical Results: Theorem (Entropy-regularized verification), one-step discrete version (extension) | `ex07_entropy_gibbs_policy.py` | tau log Z is the best entropy-regularized value; tau -> 0 picks the best admissible size, not the unconstrained optimum; with m on the shield-admissible sizes, pi << m never proposes an inadmissible trade |
| Receding-Horizon Control and the Deployment Idiom: Definition (Receding-horizon policy), Remark (Shields, MPC, and the deterministic core), Definition (Agentic financial system) | `ex08_receding_horizon_shield.py` | A typed environment M; a mock LLM proposes schedules, the core takes the argmax and executes only the first step through the shield, re-evaluating a projected step and recording both verdicts; phi = 0 leaves a blocked deadline dump, an Almgren-Chriss phi trades smoothly; the hash-chained log replays (extensions: the planner, the projection search, the shrinking window) |

## Run and test

The notebook [`ch05_stochastic_control.ipynb`](ch05_stochastic_control.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root (each example runs in a second or two):

```bash
.venv/bin/python -m chapters.ch05_stochastic_control.ex01_predictor_vs_controller   # ... through ex08_receding_horizon_shield
.venv/bin/python -m pytest chapters/ch05_stochastic_control -q
```

Everything is offline and deterministic: synthetic data, fixed seeds, no network, nothing written to disk.
The planner in `ex08` is a mock LLM behind a typed interface.

## Expected output (excerpts)

The ledger residuals, of order 1e-16, are rounding and can differ in their digits on another BLAS build.

```
# ex01_predictor_vs_controller
Predictor output 'BUY AAPL' as an order -> not an action; missing fields: notional_value, rationale
calm: E[X]=10bp, sd=1%                333,333   BUY AAPL 333,333    allow  All deterministic and distributional checks passed.
spread: E[X]=10bp, sd=3%               90,909    BUY AAPL 90,909    allow  All deterministic and distributional checks passed.
confident: E[X]=20bp, sd=1%           666,667   BUY AAPL 475,000    allow  All deterministic and distributional checks passed.
vol under-forecast: TSLA sd=2%        666,667   BUY TSLA 666,667   reject  Tail-loss probability 7.11% exceeds limit 5.00%.
malformed belief: variance=nan              -                  -   reject  failed closed on ValidationError: invalid variance
# ex02_five_obstructions
   u=  50.0  E[dS] mc=+1.002  forecast=-0.000  bias=+1.002  eta(u-u_bar)dt=+1.000
   N(m, 3%^2)         a*=   90,910  closed form=   90,909  regret of the other law's a*= 323.2 $
   t=1  AAPL=  950,000  admissible BUY up to   174,988  -> reject Single-symbol exposure 50.00% exceeds limit 45.00%
   greedy  [1, 1, 1, 1, 6]  value= -63.00
   Bellman [3, 2, 2, 2, 1]  value= -30.40  (V_0=-30.40)
   own $3.0bn  Sharpe predicted=1.00  realised=0.39  theory=0.40  drift bias=-0.060
# ex03_self_financing_frictions
cost model       sum q dS       sum C  after costs  sum r_f B          dW  gate   max residual
frictionless    6,468,011           0    6,468,011  2,341,455   8,809,466  allow  3.6e-16
proportional    6,468,011   5,026,034    1,441,977  1,919,842   3,361,819  allow  3.2e-16
expected edge before costs (closed form) 5,220,918; over 100 further paths: mean 5,126,311, s.d. of one path 1,956,058
left after costs, as a share of it, mean of 100 paths (s.e.): proportional +3.1% (0.2%), quadratic -443.7% (168.8%), power_law -63.3% (21.0%), transient -277.8% (116.5%)
tampered ledger (+$10,000 to cash at t=100) -> reject: self-financing identity broken at t=100
# ex04_belief_filtering
prints        Kalman RMSE  particle RMSE  rms(PF-KF)
Gaussian           0.1290         0.1295      0.0053
heavy-tailed       0.2581         0.1361      0.2362
Belief-state Markov property at t=30: |recursive - batch| mean 1.6e-15, covariance 1.4e-15
Belief-health gate, state noise x25 from t=150 (unannounced): escalate 0/130 windows before, 141/151 after, first at t=155
# ex05_lqg_value_loss
channel                   loss identity  eps_b eps_Pi  eps_k exo printed exo corr. g*alpha endo bound  separation violations
belief only        0.117+-0.001    0.116  0.256  0.000  0.000       18.21     18.14   0.760       73.0  0 of 595,944
controller only    0.018+-0.000    0.019  0.000  0.000  0.198        4.70      4.70   0.760       61.7  0 of 599,976
all three          0.183+-0.002    0.181  0.256  0.887  0.198       43.98     44.81   0.995    16887.5  0 of 595,935
On this toy model, at the error sizes used, the bound the hypotheses license is vacuous in all four channels (bound / loss of doing nothing (19.5): 3.16x to 864x).
# ex06_reflexivity_gate
  rho=1.1  T=10:       75.3  T=20:      430.0  T=40:    4,468.5  forms agree: True
  calm     rho_hat=0.657 ucb=0.770 authority=$  689,070 horizon for this trade= 41 -> allow    All deterministic and distributional checks passed.
  crowded  rho_hat=1.022 ucb=1.026 authority=$  201,282 horizon for this trade= 16 -> reject   Notional $300,000.00 exceeds desk limit $201,281.98.
  squeeze  rho_hat=1.150 ucb=1.150 authority=$   76,677 horizon for this trade= 12 -> escalate rho_ucb 1.150 >= 1.1: human approval
  no data  -> reject   failed closed on ValueError: need 30 finite observations, got 6
# ex07_entropy_gibbs_policy
supp(m): 20 of 41 sizes, BUY AAPL 0..475,000; unconstrained argmax of h: 666,667
     tau  E_pi[h]  KL(pi|m)  tau log Z  identity vs best random   E_pi[a] P(inadm.)  TV(pi,m)
       1    611.6    2.9957     608.57   9.7e-12       136.6512   475,000       0.0     0.950
      50    577.3    1.1462     520.02   1.1e-13        71.4842   428,023       0.0     0.639
   10000    362.7    0.0002     360.98   5.1e-13       970.9205   240,169       0.0     0.008
A policy with 1% mass on 500,000 (outside supp m): KL = inf, regularised value = -inf
# ex08_receding_horizon_shield
phi = phi_zero: sell 600,000 AAPL in 8 steps, H=3, child limit 150,000, planner: mock LLM
  t=5 best=ac-x1    proposed=  206,555 reject project  executed=  149,974 allow    left=  450,026  Notional $206,555.32 exceeds desk limit $150,000.00.
  t=7 best=ac-x0.01 proposed=  300,064 reject project  executed=  149,959 allow    left=  150,105  Notional $300,064.25 exceeds desk limit $150,000.00.
  t=8 best=None     proposed=        0        escalate executed=        0 escalate left=  150,105  $150,105 left at the deadline
  cost=2,204  chain verifies: True  replay identical: True
phi = phi_almgren_chriss: sell 600,000 AAPL in 8 steps, H=3, child limit 150,000, planner: mock LLM
  cost=1,186  chain verifies: True  replay identical: True
```

## Notes on the text

- The LQ instance substitutes its constants into the exogenous value-loss bound, but with B != 0 the state depends on the action. `ex05` prints that bound as printed and, beside it, the correction of the endogenous-dynamics Proposition.
- On this toy model, at the error sizes used (20% gain error, 4x noise misspecification, trade limit 0.3), the bound the hypotheses license is vacuous in all four channels: it exceeds the loss of doing nothing. No parameter was tuned. The structural point is the ratio to the true loss: the exact LQ loss is second order in the action gap, the bound first order, so bound / loss grows as errors shrink.
- The text uses a barred projection distortion without defining it; `ex05` takes the supremum over beliefs, which is what the proof sketch needs.
- The printed LQR gain solves the undiscounted Riccati equation; the value-loss theorems are discounted, so `ex05` uses the discounted gain and prints both.
- The "exo printed" column uses only printed constants (L_kappa from the printed gain); "exo corr." uses the agent's gain, as Assumption (A3) does. Either constant is admissible in the formula.
- The text gives no closed-loop modulus for the LQ instance; with the printed L_Q the endogenous bound has no certificate, so `ex05` computes the modulus of the closed loop itself.
- States are not confined to a ball under Gaussian noise; `ex05` takes X_max as a 99.9% quantile and checks the separation bound inside it.
- In `ex08` the terminal cost phi is added inside an argmax of rewards, so it acts as a terminal value (phi <= 0). The window shrinks to min(H, T - t) near the deadline, where the Definition keeps H fixed, and the size of the phi = 0 deadline dump comes from the mock planner's candidate set.
- Several symbols carry more than one meaning in the chapter; the code uses `Q_w`, `R_v`, `Q_cost`, `R_cost`, `K_kalman`, `K_lqr`, `P_dare`, `rho_amp`, `GAMMA_MV`, `H_obs` and `H_WINDOW`.

## Not covered

Neural state-space filters (a deep-learning dependency), a numerical HJB solve for the entropy-regularized theorem, the mean-field equilibrium of Obstruction 5 (see Chapter 7), parameter uncertainty in the classical solutions (the specification problem), the H = 1 autonomy gate, the terminal-distortion form of the reflexive bound, the finite-horizon stress diagnostic when gamma alpha >= 1, and a sweep over error sizes in `ex05`. Chapter 11 owns the extended Kalman filter for the execution agent.
