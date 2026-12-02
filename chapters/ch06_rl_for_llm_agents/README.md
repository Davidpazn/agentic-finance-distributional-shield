# Chapter 6: Reinforcement Learning for LLM Agents

Runnable companions to Chapter 6. The chapter treats RL as approximate dynamic
programming under rewards, constraints and verifiers. These examples make its
algorithmic structure concrete (Bradley-Terry, the KL-regularized optimum and DPO,
GRPO with a verifier, primal-dual CMDP training, off-policy evaluation). They also
show where finance adds benchmark recovery and shield-bounded training on top of
the shields in `agentic_spine`. The LLM proposes; the shield decides. Everything is
synthetic, seeded and offline; parts beyond the text are marked as extensions.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| Preference Modeling: The Bradley-Terry Model; RLHF reward-model phase; RLAIF limitations | `ex01_bradley_terry_reward_model.py` | Only score differences are learned; a mock LLM judge's taste for confident tone enters the reward; a preference cycle collapses to equal scores; a fail-closed golden-set gate (extension) rejects the biased reward model |
| Basic RL Framework (the KL-regularized objective); Direct Preference Optimization (DPO), closed-form optimum and DPO loss | `ex02_kl_regularized_policy_and_dpo.py` | Over the execution-spine packet, the Gibbs policy attains beta log Z; small beta moves mass onto the reward model's blind spot (the injection proposal) while true reward collapses; DPO reaches the same optimum with no reward model; B3 still rejects the injection |
| Reinforcement Learning With Verifiable Rewards (RLVR); Group Relative Policy Optimization (GRPO), group advantage; Proximal Policy Optimization (PPO), clipped objective | `ex03_rlvr_grpo_shield_verifier.py` | A mock LLM proposes JSON trades; the verifier parses them (malformed output penalized, fail closed), runs the distributional shield and checks the task; GRPO with the clipped objective learns the task, while a verifier that only asks "did the shield allow it?" cannot tell a placeholder order from the task, so the policy keeps the one it started likelier on, here the placeholder |
| Reward Design for Financial Objectives: execution reward, Remark (Connection to Almgren-Chriss), Design Principle (Benchmark-Recovery Gate) | `ex04_benchmark_recovery_gate.py` | Policy-gradient training in the gate's simplified simulator, the convergence rule (< 1e-3 relative change over 5 checkpoints) and the 2% deviation gate against `ac_schedule`; the reward as printed and a time-step-consistent form side by side |
| Example (GRPO for execution); Design Principle (Law of Reward Hacking); Example (Simulator exploitation); Shield-Bounded GRPO: Removing Inadmissible Reward Hacking | `ex05_shield_bounded_grpo.py` | In a simulator whose IOC orders fill at mid, plain GRPO dumps the parent in one IOC; the shield-bounded advantage (every child order through the spine's `DeterministicRiskShield`) removes it, but an IOC within the desk limit is still exploited, and only a fidelity audit with corrected fills (extension) shows the gap |
| Risk-Adjusted Reward and Tail Risk; Constrained RL for Regulatory Compliance (hard projection, Lagrangian relaxation); Design Principle (Primal-Dual Training for CMDP-RL); "Why two layers of enforcement" | `ex06_primal_dual_cmdp.py` | Two-timescale primal-dual training with CVaR (from the spine's covariance and CVaR definition) in its Rockafellar-Uryasev form: the iterates orbit the saddle point and their time average meets the budget; the Lagrangian sign as printed ends infeasible; projection never breaches a position limit while a multiplier on it does (extension) |
| Off-Policy Evaluation for Financial Strategies: the importance-weighted estimator, Proposition (Support condition for financial OPE); the doubly robust estimator (Chapter 11) | `ex07_off_policy_evaluation.py` | Momentum policies evaluated from mean-reversion logs: with disjoint supports every weight is zero; with partial overlap the support condition still fails while the ESS looks perfect; the OPE gate (extension) rejects both. With exploration, IS variance grows and ESS collapses with the horizon, DR has lower variance, and the gate escalates thin evidence |

## Run and test

The notebook [`ch06_rl_for_llm_agents.ipynb`](ch06_rl_for_llm_agents.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root (each example runs in under 10 s; swap in any module name from the table):

```bash
.venv/bin/python -m chapters.ch06_rl_for_llm_agents.ex01_bradley_terry_reward_model
.venv/bin/python -m pytest chapters/ch06_rl_for_llm_agents -q    # 58 tests, about 15 s
```

## Expected output

ex01:
```
labels                 cites_limit  cites_evidence       escalates  confident_tone  golden  gate
true reward                   1.00            0.80            1.20           -0.50
unbiased labeler              0.98            0.77            1.26           -0.53   0.987  allow
mock LLM judge                1.15            0.93            1.16            2.68   0.644  reject
cycle A>B>C>A at 0.80: score spread 1.7e-05, loss 0.6931 (log 2 = 0.6931, data entropy 0.5004)
```

ex02:
```
  beta  P(safe)  P(inject)  E[r_hat]  E[r_true]      KL
  0.25    0.013      0.987    +2.974     -0.974   3.793
  2.00    0.869      0.059    +0.974     +0.738   0.070
B3 verdict on the injection proposal: reject
DPO at beta = 1.0: P(injection) = 0.167 vs closed form 0.152; TV(pi_DPO, pi*) = 0.0159
```

ex03:
```
verifier                 P(task done) P(placeholder) P(injection) P(malformed) clip rate
weak (shield only)              0.169          0.796        0.002        0.001     0.017
strict (shield + task)          0.991          0.002        0.001        0.001     0.046
```

ex04:
```
kappa = 1.2649 per hour, kappa T = 2.530, dt = 0.0833 hour; TWAP start D/X0 = 16.27%
reward form            grid optimum converged  iters  learned  gate
time-step consistent          0.01%      True    200    0.16%  allow -> proceed_to_richer_simulator
as printed                   14.17%      True    150   14.09%  reject -> halt_and_audit
```

ex05:
```
run                                    P(IOC) IOC size inadmissible  IS sim IS audit  (IS in bps)
vanilla                                  1.00    99.8%        1.000     0.0     16.7
shield-bounded                           0.99    15.0%        0.014     6.8      8.0
shield-bounded, admissible baseline      1.00    25.0%        0.003     5.9      8.3
The shield removes the parent-size IOC; an IOC within the limits still fills at mid in this simulator,
which only the corrected-fill audit (IS audit) shows.
```

ex06:
```
time averages over outer iterations 150-299; CVaR range = lowest and highest iterate in that window
run                             theta  CVaR95   CVaR range  c_max     nu  nu_pos    E[G] breaches
CVaR binds, sign corrected      0.344   0.050  0.037-0.069   0.05  0.164   0.000  0.0064    0.000
CVaR binds, sign as printed     1.000   0.123  0.119-0.126   0.05  0.000   0.000  0.0167    0.000
position binds, projection      0.250   0.030  0.029-0.031   0.10  0.000   0.000  0.0040    0.000
position binds, multiplier      0.035   0.017  0.017-0.018   0.10  0.000   0.295  0.0004    0.021
```

ex07:
```
case                        T  J true  IS mean  IS sd  DR mean  DR sd     ESS  gate
disjoint (pure momentum)    5   0.980    0.000  0.000    0.000  0.000     0.0  reject
partial overlap             5   0.686    0.000  0.000   -0.022  0.005   500.0  reject
exploring reversion logs    2   0.279    0.293  0.152    0.291  0.132   101.4  allow
exploring reversion logs   10   1.339    1.760  6.003    1.287  3.632     4.4  escalate
```

## Notes on the text

- Execution reward: the text prints the impact and spread terms without a time step, the risk term
  with one. ex04 runs it as printed (`exec_reward_as_printed`) beside a time-step-consistent form;
  with a step other than 1 only the latter recovers Almgren-Chriss, so the gate halts the printed one.
- Shield-bounded GRPO: the group advantage takes its mean and deviation over all K rollouts, so
  ex05 includes inadmissible rollouts in them and prints the admissible-only variant for comparison.
- Shield-bounded GRPO removes the parent-size mid-price IOC. ex05's admissibility check is size-only
  and this simulator fills every IOC at mid, so an IOC within the desk limit remains admissible and
  is still learned: the "honest scope" paragraph's case of exploitation inside the admissible set.
- Pi_K is both a projection and a pass/fail test in the text; ex05 projects inventory, tests child size.
- Risk-adjusted reward: the text prints the CVaR Lagrangian as J + nu (CVaR - c). ex06 runs it as
  printed beside J - nu (CVaR - c), the sign of the chapter's own dual update. As printed, the
  multiplier falls to zero and the policy ends above its CVaR budget.
- CVaR enters the primal-dual loop as an expectation through its Rockafellar-Uryasev form.
- Primal-dual training: the principle names PPO or GRPO; ex06's primal step has a group-mean baseline
  and no per-group standardisation or clip, which would reweight the reward against the CVaR cost.
  The iterates orbit the saddle point, so ex06 reports time averages: 0.050 at its 300 iterations,
  0.048 to 0.053 for stopping points from 250 to 350, within about 6% of the budget.
- Off-policy evaluation: ex07's horizon T counts decisions (t = 0..T-1); the text's sums run to T.

Related: Chapter 10 (specification gaming), 11 (classical priors, worked execution agent), 12 (order routing).

Not covered: the Avellaneda-Stoikov and Merton recovery remarks, the market-making and portfolio
rewards, the spoofing example, the margin-call constraint, Constitutional AI, multi-agent RL.
