# House standards for chapter examples

Contents: 1. The text is the reference. 2. Organised by chapter, for readers.
3. Well documented, not verbose. 4. Runtime and determinism. 5. One system
across chapters. 6. Tests. 7. Data and privacy. 8. Independence and git.
9. Before you call it done.

## 1. The text is the reference

- Reproduce the book's listings, tables and worked numbers exactly wherever
  they can be derived. A test pins every number you reproduce.
- A listing printed in the book keeps its names, fields and order of checks.
  A change you need (Python 3.9, fail-closed hardening) goes in a separately
  named variant next to it, never in a silent edit.
- Never tune a model or scenario until it hits a printed number. Compute from
  stated assumptions and print `text` and `computed` side by side.
- Where a printed statement is wrong or ambiguous, implement it as printed
  (`..._as_printed`) beside the corrected form, and let a test pin the
  evidence. Wording stays neutral: "the text prints X; this computes Y".
- A parameter the text does not give is a named module constant marked
  `# illustrative, not from the text`. Anything beyond the text is labelled an
  extension in the docstring and the README.

## 2. Organised by chapter, for readers

- Number examples in the order the chapter presents the material.
- Every module opens with:

  ```python
  """Chapter N, <section title>: <statement title, e.g. Proposition (Retry cost)>.

  <One or two sentences: what it shows and what the reader should notice.>
  Run: python -m chapters.<package>.<module>
  """
  ```

  Cite section and statement titles as they are printed in the book, so that
  a reader can find them.
- `README.md`, at most about 120 lines: purpose (one paragraph); a
  "Book to code" table (section or statement, example file, what it shows);
  how to run and test; expected output (3 to 6 real lines per example);
  "Notes on the text"; one line listing what is not covered.
- "Notes on the text" is one neutral line per point, and only where a reader
  comparing the book with your output would otherwise be confused.

## 3. Well documented, not verbose

- One docstring per module, public class and public function; one line unless
  more is needed. Comments say why, or tie a line to the book's equation.
  They never narrate what the code does.
- 50 to 200 lines per example. Pure functions return data; `main()` prints a
  compact table; end with `if __name__ == "__main__": main()`.
- Use the book's notation in names where it helps (`rho_hat`, `kappa`), and
  give overloaded symbols distinct names.
- Type hints everywhere. Contracts are Pydantic v2 with
  `model_config = {"extra": "forbid"}`, as in `agentic_spine.contracts`.
- No dead code, TODOs, commented-out code, debug prints or emojis.

## 4. Runtime and determinism

- Python 3.9 compatible: start with `from __future__ import annotations`; in
  Pydantic models write `Optional[X]`, not `X | None`; avoid `match`,
  `zip(strict=)`, `itertools.pairwise`, `dataclass(slots=..., kw_only=...)`,
  `typing.Self`, `StrEnum`, `datetime.UTC` and `tomllib`.
- Dependencies: numpy, scipy, pandas, pydantic and the standard library. No
  matplotlib or scikit-learn: print tables, no plots.
- Deterministic: `np.random.default_rng(SEED)`; no wall clock, `uuid4`,
  network or environment variables. Time comes from an injected or simulated
  clock. Two runs print the same bytes.
- Each example runs in under 10 s and the chapter's tests in under 60 s.
- Running or testing writes nothing into the repository (use `tempfile` or
  `:memory:`). `git status` stays clean.

## 5. One system across chapters

- Import `agentic_spine` and `experiments.execution_spine`; never copy them or
  notebook cells. Write your own mock LLM.
- Status values in data are the spine's `allow`, `escalate`, `reject`; prose
  says execute, escalate, reject. Any other route (rewrite, request
  information, abstain, fallback) belongs to your own gate around the shield,
  is named explicitly, and a rewritten proposal goes back through
  `evaluate()` before it can execute. Nothing bypasses the shield.
- Hashes follow `experiments.execution_spine`: SHA-256 of
  `json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))`.
  Reuse `policy_version` and `state_hash`. Hash chains use `prev_hash` and
  `row_hash`, with a genesis `prev_hash` of 64 zeros.
- The spine's `audit_id` is random: never hash or compare it. Your own audit
  rows get ids derived from their content.
- Fail closed: an exception, timeout or missing input in any check rejects
  (or escalates where the text says so) and records the exception type. Each
  example with a gate has a test for this.
- Mock LLMs are classes named `Mock...` behind a typed interface, fully
  deterministic, and labelled "mock LLM" in the output.
- Known gaps in the spine, handled the same way everywhere: the shield stops
  at the first failing rule (use `simulate_losses_for_plot` when the text
  needs the other metrics); it has no rewrite or projection API (search
  locally over `evaluate()`); committee and negotiator contracts exist only in
  the notebook (define minimal local ones with the same field names);
  `BasketAction` is not evaluated (check leg by leg and say so).

## 6. Tests

- Each example's test pins (a) the book's numbers or the statement's
  inequality, (b) the fail-closed path, (c) determinism. Assert on returned
  data, not on stdout. Smaller Monte Carlo sizes are fine with a stated
  tolerance.
- No test that only checks that the code runs.

## 7. Data and privacy

- Synthetic data only. Opaque ids (`desk-01`, `client-7f3a`, `reviewer-02`);
  no personal names, emails or account numbers. Tickers already used by the
  spine or the text are fine; any other issuer is fictional.
- Regulatory content follows the text and is labelled "illustrative, not
  legal advice".

## 8. Independence and git

- Never import another chapter; cross-reference in the README instead
  ("see Chapter 8, ex05").
- One commit per example (code, test, README row), with a conventional
  message.

## 9. Before you call it done

- `pytest chapters/<package> -q` passes.
- Every example runs from the repository root.
- `git status --porcelain` is empty.
- No Python 3.10+ syntax from section 4.
