# Chapter 7: Multi-Agent Architectures

Runnable companions to Chapter 7. Each example takes one coordination idea from the chapter
(topology, message, permission, role, mean-field coupling, feedback) and runs it on the
distributional-shield reference system in `agentic_spine`. The common thread is the book's
boundary: agents propose, debate and coordinate, but only the shield decides what can execute
(`allow`), what goes to a human (`escalate`) and what is refused (`reject`). Everything is
offline, synthetic and deterministic; parameters the text does not give are marked
illustrative in the code.

## Book to code

| Section or statement | Example | What it shows |
|---|---|---|
| Coordination Patterns; Table (Control topologies); Principle (Minimum-autonomy selection); Shared Memory and the Blackboard Pattern | `ex01_control_topologies.py` | The execution-spine packet through a single agent, a pipeline, an orchestrator and a blackboard mesh under all six orderings: the same verdicts as the shield, different messages, channels and path diversity; a fail-open mesh commits unsafe trades in 2 of 6 orderings (extension: the selection rule) |
| Event-Driven Architectures and Message Streaming; Design for Observability; Plan for State Management and Persistence | `ex02_event_sourced_handoffs.py` | Typed envelopes with one trace id per flow; a hash-chained log from which positions and each risk decision's state replay; forged, replayed or stale decisions are refused and the executor re-checks the shield before every fill (extension: authenticated publishers, one sender per topic) |
| Operational Challenges: Security, Authorization, and Access Control; Figure (Zero-Trust Security Architecture) | `ex03_zero_trust_authorization.py` | Per-agent, scoped, revocable tokens on behalf of a user; a policy engine checks every call against current entitlements and context, trades also pass the shield, timeouts reject (extension: expiry, and delegation that only narrows and whose revocation cascades) |
| The Trading Desk as a Multi-Agent System: Definition (Multi-agent trading desk), Principle (Separation of concerns) | `ex04_trading_desk_separation.py` | Four agents on a bus where each key has one writer (extension); a single-fault matrix for disjoint guards (one reading of the Definition's roles) and for overlapping guards; regulatory rules are illustrative, not legal advice |
| Coordination Mechanisms for Financial Agents: Hierarchical Coordination | `ex05_hierarchical_coordination.py` | The target projected onto K_t (position limits, the desk limit and the gross budget) under both readings of K_t; every leg goes through the shield on the running book, and only allowed legs are split across venues by equal marginal cost, checked against SLSQP |
| Specialized Role Decomposition: The TradingAgents Pattern; LLM--MAS--DRL (substrate split); Concrete Examples | `ex06_tradingagents_debate.py` | Analysts behind a mock LLM limited to typed scores, a bounded bull/bear debate, deterministic sizing and the shield; a veto against the trade's direction, bad model output, no conviction, an unresolved debate and confidence below theta escalate (extension: the concession and sizing rules) |
| Mean-Field Game Formulation for Market Agents: Definition (Financial mean-field game), Proposition (Crowding externality) | `ex07_mean_field_crowding.py` | A linear-quadratic liquidation (beta = 1, u a selling rate) solved to a mean-field fixed point and pinned to the closed-form Riccati solution: profit per agent falls as adoption rises; the optimal-rate formula checked at beta = 0.5, 1, 2 (extension: the adoption share psi) |
| Flash Crashes and Systemic Risk From Agent Interaction: Example (Cascade liquidation), Principle (Systemic stress testing) | `ex08_cascade_stress_test.py` | A representative de-risking sale passes the shield alone, yet once correlated margin policies push the forced-sale feedback gain above 1 the drawdown rises steeply with the shock; the crowding-shock row passes only if every one of 8 noise seeds passes, which holds for dispersed policies and fails for correlated ones; the 8-seed range shows that near a gain of 1 a single seed cannot separate runaway from stable rows (extension: policy correlation as dispersion of margin levels, and an amplification limit, chosen to separate the printed rows, standing in for "No single-equilibrium reliance") |

## The six invariant questions

Section "Stable Architecture Versus Dated Implementations" asks six questions of any framework.

| Question | Answered in |
|---|---|
| Control: who decomposes the task and who may override whom? | ex01; ex04 (only the risk agent sets K_t) |
| State: where does durable memory live and who may mutate it? | ex02 (the event log; positions derive from it); ex04 (one writer per key) |
| Messages: typed, minimal, rate-limited, replay-safe? | ex02 (extra fields, wrong senders and duplicates refused; a decision fills only on the proposal and state it was bound to); ex06 (bounded debate) |
| Tools: which identity invokes each tool and under what permission? | ex03 (agent, on-behalf-of user, scope, book, shield) |
| Audit: can the causal path from observation to action be reconstructed? | ex02 (parent links from fill back to observation) |
| Fallback: what happens when the model, tool or context fails? | ex01 to ex08 (every failure, crash, timeout or missing required agent rejects or escalates, naming the cause) |

## Run and test

The notebook [`ch07_multi_agent.ipynb`](ch07_multi_agent.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root:

```bash
.venv/bin/python -m chapters.ch07_multi_agent.ex01_control_topologies
.venv/bin/python -m chapters.ch07_multi_agent.ex02_event_sourced_handoffs
.venv/bin/python -m chapters.ch07_multi_agent.ex03_zero_trust_authorization
.venv/bin/python -m chapters.ch07_multi_agent.ex04_trading_desk_separation
.venv/bin/python -m chapters.ch07_multi_agent.ex05_hierarchical_coordination
.venv/bin/python -m chapters.ch07_multi_agent.ex06_tradingagents_debate
.venv/bin/python -m chapters.ch07_multi_agent.ex07_mean_field_crowding
.venv/bin/python -m chapters.ch07_multi_agent.ex08_cascade_stress_test
.venv/bin/python -m pytest chapters/ch07_multi_agent -q
```

## Expected output (excerpts)

```
# ex01
single agent               4-4           1/1           1       0.00
mesh, fail-closed          4-4           6/6           2       7.50
mesh, fail-open            4-7           4/6           6       7.50
Minimum-autonomy selection: single agent (among multi-agent designs: pipeline)
# ex02
risk decisions whose state replays: 3/3
causal path of the last fill: observation -> proposal -> risk_decision -> execution
tampered fill detected at seq: 7
# ex03
analyst reads another book          reject  BOOK_ENTITLEMENT_CHECK  user-02 is not entitled to desk-02
agent trades for a read-only user   reject  SCOPE_CHECK             submit:trade not granted to execution-agent for user-02
position service times out          reject  SHIELD_CONTEXT_CHECK    policy engine failed closed on TimeoutError
# ex04                       disjoint        overlapping
single fault             executed  inadm.  executed  inadm.  inadmissible trade
risk agent fails open           2       1         1       0  BUY NVDA 600,000
compliance fails open           3       1         3       0  SELL JPM 300,000
# ex05
breach of K_t: positions reading $0, trade on position box $1,997,242
legs through the shield, sells first: 9 of 10 allowed and filled
  NVDA 925,000 not filled (escalate): CVaR 95% $96,163.26 exceeds limit $95,000.00.
venue split of US10Y 1,000,000: 600,289, 314,684, 85,027  cost $960.04 (SLSQP $960.04)
# ex06
MSFT   +0.33, +1.00, +1.00, +1.00    allow      allow     allow     conviction +0.77 at confidence 0.70
NVDA   +1.00, +1.00, +1.00, +1.00    allow      escalate  escalate  shield: CVaR 95% $97,110.39 exceeds limit $95,000.00
AAPL   +1.00, +1.00,   ?  , +1.00    escalate   -         escalate  missing channel(s): ['news']
mock LLM calls: 28 for 7 decisions (a single-agent baseline makes 7)
# ex07
        0.00           0.00000    -0.015473   0.776      1
        1.00           0.07193    -0.040447   0.715     40
Riccati a(0): grid -0.03195, closed form -0.03191
   0.5    -0.1600    -0.1600   -0.4000
   2.0    -0.4472    -0.4472   -0.2000
# ex08
policy rho  gain   dd@0   dd@1   dd@2   dd@3   dd@4   dd@5  worst step  amplification  8-seed range  crowding shock
      0.00  0.61   3.5%   5.4%   7.4%   9.1%  10.1%  11.1%      -0.37%            2.0       2.0-2.4  pass
      0.90  1.94   2.1%   3.1%   8.1%   9.1%  10.1%  11.1%      -0.53%           20.3     11.7-21.3  FAIL
```

## Notes on the text

- Separation of concerns: the guarantee depends on a fault model the text does not state. With disjoint guards (risk limits in K_t, regulatory rules in a post-filter that ignores K_t), ex04 finds three fail-open or disobedient single faults that execute an inadmissible trade, and none under fail-stop faults; with overlapping guards none do, by construction.
- Hierarchical Coordination: the equation projects a trade onto K_t, which the Definition calls position limits. ex05 computes both readings; it uses Pi_K(q*) - q_{t-1}, which equals the printed formula with K_t read as the admissible trades K_t - q_{t-1}. The venue sub-problem is written for a scalar u_target; ex05 solves it per asset.
- Crowding externality: the text prints u* = -dV/dq / ((1+beta) eta), which is linear in dV/dq; the first-order condition gives an exponent 1/beta, so the two agree only for beta = 1. The sign depends on conventions the Definition leaves unstated (the direction of u in dq, and whether V is a value or a cost); ex07 takes u as a selling rate and V as the value, under which the printed sign holds. It reads mu_t in J^i as the drift mu - Lambda u_bar_t.
- Cascade liquidation: the text speaks of discontinuous price dynamics. From the Example's own equation the price path is continuous (ex08's largest one-step move shrinks with the time step), and the drawdown is very steep in the shock but continuous; "abrupt" fits what the model shows.
- Systemic stress testing: Chapter 11's matrix has one row for this, "Crowding shock", whose perturbation is "Increase policy correlation"; ex08 runs that row.

Related code in other chapters: Chapter 11 (the full stress-test matrix), Chapter 12 (mean-field
execution), Chapter 13 (the Agent Audit Trail ledger).

Not covered: the LLM--MAS--DRL backtest figures (external illustration only), named frameworks and
token-cost figures, the (alpha_t, Sigma_alpha) message protocol end to end, retries, circuit breakers
and bulkheads, a mean-field population beyond a point mass, and the packet a reviewer receives on escalate.
