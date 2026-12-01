# Chapter 4 integration notes

Requests for changes outside `chapters/ch04_substrate_memory/`. None of them blocks the examples.

## Gaps in `agentic_spine` that the examples work around

1. **No API to apply an allowed trade to a `PortfolioState`.** The notebook's
   `apply_trade_to_portfolio` (section 5) is not importable. `ex04_memory_classes.BookOfRecord`
   applies an allowed equity trade locally (`exposure[symbol] += signed_notional`), without option
   delta adjustment. Suggested addition: `agentic_spine.apply_trade(portfolio, proposal) -> PortfolioState`,
   with the notebook's delta handling, so every chapter updates the book the same way.
2. **Committee contracts exist only in the notebook, and `AgentOpinion` is not minimal.** Section 21's
   `AgentOpinion` has an unbounded `reason: str` and `metrics: dict[str, Any]`, so any signal can ride
   in `metrics`, which the chapter's "minimal" protocol property forbids; `agent_name` is free text too.
   `ex06_typed_protocol` defines a local `AgentOpinion` with the same field names, `agent_name` limited
   to the notebook's agent names, a length-bounded `reason`, and `metrics` restricted to the numeric
   diagnostics in `data/agentic_finance_multiagent_opinion_log.csv`; its gate also requires the body's
   role and name to match the authenticated sender. Suggested addition: move the committee contracts
   into `agentic_spine.contracts` with those bounds.
