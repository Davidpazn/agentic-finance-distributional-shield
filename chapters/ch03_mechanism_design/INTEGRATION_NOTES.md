# Chapter 3: integration notes

Changes or observations outside `chapters/ch03_mechanism_design/`, for the integrator.

## 1. Notebook section 8 mock parser is not invariant under meaning-preserving rewrites

`mock_llm_propose_trade` in section 8 of both giant notebooks fails the chapter's
mechanism-invariance test on two inputs (checked by executing the cell's function):

| Input | Parsed proposal | Intended |
|---|---|---|
| `Buy 250k AAPL to reduce tracking error.` | SELL AAPL 250,000 | BUY AAPL 250,000 |
| `Per memo 7, buy 250k AAPL.` | BUY AAPL 7 | BUY AAPL 250,000 |

The side is SELL whenever a sell keyword appears anywhere in the text, and the amount
is the first number in the text. Both proposals pass the shield, so the wrong trade
would execute. `ex02_mechanism_invariance.py` reproduces this failure class with its
own `MockSurfaceLLM` (it does not import or copy the notebook cell). Suggested fix for
the notebooks: read the side and amount only from the clause that names the ticker,
as `MockClauseLLM` does, and add these two inputs to the section 8 examples.
