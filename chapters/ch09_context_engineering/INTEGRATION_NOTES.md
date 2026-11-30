# Chapter 9 integration notes

Changes Chapter 9 would like outside `chapters/ch09_context_engineering/`. None is required for
the chapter's code to run.

## `experiments.execution_spine`: a public content-hash helper

The house hash recipe (SHA-256 of `json.dumps(obj, sort_keys=True, default=str,
separators=(",", ":"))`) exists only as the private `_sha`, truncated to 12 characters by
default. Chapter 9 re-states the recipe as `contracts.content_hash` (full 64-character digest)
rather than importing a private name. A public `content_hash(obj, length=64)` in
`experiments.execution_spine` (or in `agentic_spine`) would let every chapter import one
definition.

## Agentic RAG notebook: log the evidence pass and an as-of time

Found while computing the chapter's context quality score over the committed logs (ex08).

- For trade-specific questions the notebook's answer cites evidence from a second,
  symbol-filtered retrieval pass, but `data/agentic_rag_retrieval_log.csv` records only the first,
  unfiltered top-6. In the committed logs, Q001, Q003 and Q004 cite 3 of 9, 4 of 10 and 2 of 8
  evidence ids that cannot be replayed from the retrieval log. Logging the evidence pass (for
  example with a `pass` column, `unfiltered` or `evidence`) would make every cited id replayable.
- The corpus and the logs carry no as-of time, so freshness cannot be measured; ex08 scores it as
  0 (unknown freshness counts as stale). An `as_of` column on `agentic_rag_corpus.csv` would let
  the score use it.

ex08 reads the committed CSVs as they are and does not depend on either change.
