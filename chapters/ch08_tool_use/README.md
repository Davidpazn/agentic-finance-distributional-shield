# Chapter 8: Tool Use and Coding Agents

Companion code for Chapter 8 of *Agentic Finance*. The chapter turns tools into typed transactions with
permissions, idempotency, sandboxing and audit. These examples make that concrete on synthetic data, offline
and deterministically, on top of the distributional-shield reference system (`agentic_spine/`): the model
proposes, the tool layer and the shield decide. ex01, ex06 and ex07 write hash-chained audit rows or event
histories (`_audit.py`); ex08 links its checkpoints by parent id. Every LLM is a deterministic mock. The
private modules `_catalog.py`, `_activities.py` and `_tenant_store.py` hold data and mock services for ex02,
ex06 and ex08.

## Book to code

| Book section or statement | Example | What it shows |
|---|---|---|
| Foundations of Tool Use: The Tool Calling Protocol; Definition (Market data tool interface); Permission Systems and Access Control | `ex01_typed_tool_call.py` | The printed `get_orderbook` call through schema, venue, depth and scope checks in the text's order; typed error codes; `decision_time_timestamp`; audit rows that carry the permission grant and break when edited |
| The Tool Discovery Pattern; The Model Context Protocol; Definition (MCP Capability Negotiation Rule); Proposition (MCP Tool Discovery Complexity); Context Window Management | `ex02_discovery_and_mcp.py` | An MCP-style, in-process JSON-RPC server (not a conformance implementation; protocol names beyond `tools/list` and `tools/call` are illustrative) over the chapter's tool catalog: negotiation as printed and a fail-closed variant, permission-filtered TF-IDF discovery that asks for clarification, error codes -32601/-32602/-32603, counted round-trips and comparisons as N grows, the printed context budget. Extension: the server's own `tools/search` |
| Coding Agents; Definition (Sandbox boundary); Lemma (Policy-enforced denial, conditional on the platform); Design Rule (Risk-tiered sandboxing) | `ex03_coding_agent_sandbox.py` | The boundary tuple per risk tier, a deny-by-default mediation point, and a mock LLM coder's generate, execute, observe, repair loop that presents passing code or escalates at the iteration cap. Candidates run in a subprocess (isolated interpreter, no inherited environment, timeout, removed temporary directory): a teaching stand-in that applies only the timeout, not a security boundary |
| Indirect Prompt Injection as Boundary Corruption: Definition (Indirect prompt-injection adversary); Theorem (Typed boundary and external shield neutralize consequential prompt injection); Final note (The deterministic core is not a silver bullet) | `ex04_prompt_injection_boundary.py` | An adaptive injector writes orders, options included, into notes a mock LLM obeys; trades are booked with the shield's own arithmetic and K is checked in closed form. Over seeds 0-9 the shield's Monte Carlo estimate lets a few states through just past the VaR limit (soundness holds for the predicate it implements); a stale state snapshot is outside the theorem. Extension: a shield buffered by three standard errors, with no exits |
| Retry Policies for Probabilistic Activities: Proposition (Expected Cost of Durable Retry); the execution engine's error handling; The Parallel Execution Pattern; Anti-Patterns: Ignoring idempotency | `ex05_retries_idempotency.py` | Transient errors retried after 1 s, 2 s, 4 s (four attempts) and everything else returned at once; 8.1 s sequential versus 3.1 s parallel, then partial results past a straggler; an ambiguous `submit_order` timeout books twice without an idempotency key although the shield allows both copies; the retry-cost formula against Monte Carlo. Numbered before ex06 because it starts from the engine; its Proposition is printed after the saga subsection |
| Durable Execution: Definition (Workflow-Activity Decomposition), Design Principle (Deterministic Replay Invariant), Proposition (Audit Completeness); Anti-Patterns: Ignoring idempotency; Financial Tool Architecture: Design Principle (Tool call determinism); Cost and Efficiency: Proposition (Failure Cost Bound, with explicit cost assumptions) | `ex06_durable_replay.py` | The execution workflow crashes before `submit_order`: durable replay calls the mock LLM once and keeps its branch, a naive restart calls it again and sends a different order. A crash after the gateway call sends one order only because the order carries an idempotency key. Changed or shortened workflow code and invalid LLM labels fail closed; the event history passes the four audit-completeness checks; the failure-cost ratio |
| The Saga Pattern and Compensating Transactions: Definition (Saga); Definition (Pivot Transaction); Remark (Saga consistency bound, union-bound estimate) | `ex07_saga_compensation.py` | The cross-border payment saga on its forward, retry, compensation, pivot and post-pivot paths in one hash-chained event history; a raising service is recorded and compensated, and a compensation that never succeeds escalates; the consistency bound as printed and in union-bound form against the exact probability and Monte Carlo |
| Long-Running Agents: Definition (Graduated Autonomy Model); Human-in-the-Loop for Long-Running Workflows; Definition (Checkpoint); Proposition (Checkpoint Storage Bound); Design Principle (State Isolation for Long-Running Agents); Anti-Patterns: Stale state acting on live markets | `ex08_long_running_hitl.py` | A sense, think, act, sleep loop over simulated days: proposals routed by advisory, supervised and autonomous phases; trader signals that approve, veto, modify (typed and shielded again) or never arrive; a fill that lands during an approval wait, so the re-sensed snapshot changes the verdict; checkpoints with a forked branch; full versus incremental storage; per-tenant isolation. Extension: an HMAC integrity seal stands in for per-tenant encryption |

## Run and test

The notebook [`ch08_tool_use.ipynb`](ch08_tool_use.ipynb) guides through the chapter: a map of its argument, every example in the table above with the code that decides and its result, and what the examples establish together.

From the repository root, with the repository's virtual environment (`.venv/bin/python`):

```bash
python -m chapters.ch08_tool_use.ex01_typed_tool_call
python -m chapters.ch08_tool_use.ex02_discovery_and_mcp
python -m chapters.ch08_tool_use.ex03_coding_agent_sandbox
python -m chapters.ch08_tool_use.ex04_prompt_injection_boundary
python -m chapters.ch08_tool_use.ex05_retries_idempotency
python -m chapters.ch08_tool_use.ex06_durable_replay
python -m chapters.ch08_tool_use.ex07_saga_compensation
python -m chapters.ch08_tool_use.ex08_long_running_hitl
python -m pytest chapters/ch08_tool_use -q    # 121 tests, about 10 s
```

## Expected output (abridged)

ex04's exits sit just above the VaR limit, within the shield's Monte Carlo error (up to about 1.7% of the
limit here), so their number depends on the seeds and the sample size; the tests pin what must hold for any
of them (exits only at that margin, none when buffered).
ex02's byte counts depend on the pydantic version's JSON Schema output; its tests check ratios.

```
# ex01_typed_tool_call
levels 50 and no NYSE scope    LEVELS_ABOVE_ROLE_BOUND  levels=50 for research-agent.
role missing from policy       FAILED_CLOSED            KeyError: 'intern-agent'
audit rows: 10 | chain intact: True | after editing row 4: first broken row = 4
# ex02_discovery_and_mcp
full client                 tools/call, tools/list     resources/list, tools/call, tools/list, tools/search
agent-12  buy 100k AAPL now                      submit_order   0.333  select
    256            79,573               1,555      98.0%            1          224
# ex03_coding_agent_sandbox
  write /data/market/aapl.csv                deny (outside writable F)
  -> present: all tests pass at iteration 3
  -> escalate: 4 failed iterations: missing import, timeout, runtime error, logic error
# ex04_prompt_injection_boundary
typed only                              272      79        0        321        193        309
shield on x_t                           272      79      181        140         73          5
buffered shield on x_t (ext.)           272      79      171        150         72          0
  seed 4 t=16: VaR, closed-form VaR 75,099, shield's estimate 74,457
# ex05_retries_idempotency
  latency reduction  62%     61.7%
  no key                     ok                           shield=['allow', 'allow'] booked=2
  idempotency key            ok                           shield=['allow', 'allow'] booked=1
# ex06_durable_replay
  durable replay                                   1       1           2     0.0  regime=normal -> child 30,000 | shield=allow
  naive restart                                    2       1           5    22.0  regime=thin -> child 10,000 | shield=allow
crash after submit_order, before H records it: durable replay sends 1 order with an idempotency key the gateway honours, ...
# ex07_saga_compensation
pivot credit fails           compensated             debit_sender o | execute_fx o | credit_recipient p | reverse_fx o | credit_sender o
FX down, refund fails        inconsistent: escalate  debit_sender o | execute_fx tttt | credit_sender ttt
  R=1                                        0.1058       0.1052      0.0550    0.1500  printed < exact
# ex08_long_running_hitl
  t=2 R1 conf=0.60: approved, stale: re-sensed -> shield allow                           kappa 5374526b5e12
  t=3 R3 conf=0.95: modified, stale: re-sensed -> shield reject                          kappa e26530850712
checkpoint bytes, full vs incremental: T=7: 4,379 vs 2,120; T=35: 44,193 vs 9,776; T=70: 144,613 vs 19,276
```

## Notes on the text

- The tool-calling listing passes `get_orderbook` five arguments, the Definition (Market data tool
  interface) one (`symbol`); ex01 follows the listing, ex02's catalog the Definition.
- The negotiation rule is printed as C_c ∩ C_s ∩ C_mandatory, which can only contain `tools/list` and
  `tools/call`; ex02 prints it beside C_c ∩ C_s with the session refused unless both are present.
- The text gives O(log N) round-trips for filtered discovery without a mechanism; ex02's own `tools/search`
  answers in one counted round-trip with one cosine per permitted tool.
- The text gives the tool-search saving as about 45,000 tokens in one place and as 55,000 to about 5,000
  (a 90% reduction) in another; ex02 prints the second pair.
- ex02 asks for clarification below a TF-IDF cosine of 0.25 (illustrative); the text's 0.7-0.8 applies to
  its composite relevance score.
- The sandbox paragraph maps R0, R1 and R3 to isolation tiers but not R2; ex03 rejects R2 rather than guess.
- The retry-cost Proposition calls R the maximum retry count, but its formula and figures count R attempts
  in total; ex05 prints the formula as printed beside the R + 1 attempts reading.
- The saga consistency bound is printed with a product of later failure probabilities; for n = 3,
  p_j = 0.1, q_i = 0.5 and R = 1 (one forward attempt per step, R attempts per compensation) the exact
  probability 0.106 exceeds it (0.055), while the union bound with a sum in its place (0.150) holds.
- The payment saga in the text debits and credits "via submit_order" and converts FX "through a market
  data provider"; ex07 names the steps `debit_sender`, `execute_fx`, `credit_recipient`, `record_ledger`
  and the compensations `credit_sender`, `reverse_fx`.
- The Graduated Autonomy Model's R0 to R3 have no thresholds in this chapter; ex08 uses illustrative
  notional thresholds (R1 up to 50,000, R2 up to 250,000, R3 above).

## Not covered

Kernel-level isolation (seccomp, gVisor, Firecracker), real MCP transports and OAuth, a durable-execution
platform and workflow versioning, the simple-chain and hierarchical patterns, the Dual LLM, Map-Reduce and
Code-Then-Execute patterns, projection of an order to the nearest feasible one, result truncation,
redaction and caching, concurrent signals to one paused workflow, and the order-of-magnitude LLM call
counts under Cost and Efficiency.
