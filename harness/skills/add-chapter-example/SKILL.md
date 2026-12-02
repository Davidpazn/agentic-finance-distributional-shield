---
name: add-chapter-example
description: Adds a runnable, tested example for one statement of the book under chapters/, to this repository's house standards. Use when the user asks to add, write or extend a chapter example, to reproduce a listing, table or worked number from the book in code, or to check an existing example in chapters/ against the standards.
---

# Add a chapter example

An example exists so that a reader can check one statement of the book by
running it. The text is the reference; the code follows it.

Read [the house standards](references/standards.md) in full before writing
anything. They are the rules; this file is the order of work.

## Steps

1. Name the statement. Ask the user for the chapter, the section title and the
   statement (a listing, table, proposition or worked number) if any of the
   three is missing. Do not pick one for them.

2. Find the chapter package, `chapters/chNN_<topic>/`. If it does not exist,
   create it with an `__init__.py`, a `README.md` and a `tests/` directory.
   Examples are numbered in the order the chapter presents them:
   `exNN_<topic>.py`, with its test in `tests/test_chNN_<topic>.py`.

3. Write the example. Start from the module docstring in section 2 of the
   standards, then pure functions that return data, then a `main()` that
   prints a compact table. Import the shield from `agentic_spine` and the
   packet and hashes from `experiments.execution_spine`.

4. Write the test before you trust the output. It pins the book's numbers or
   the statement's inequality, the fail-closed path, and determinism.

5. Add the example's row to the chapter README's "Book to code" table and its
   expected output. Paste real output lines from a run, never lines you wrote
   by hand.

6. Add the example to the chapter's notebook and to the index. Read the section
   "Chapter notebooks" of [CONTRIBUTING.md](../../../CONTRIBUTING.md) and do
   what it lists for a new example: the entry in the chapter's `overview.py`,
   the two notebook cells, the row in `chapters/README.md` and the counts. Then
   execute the notebook and run its test with the commands given there.

7. Run the checks in section 9 of the standards and fix what fails:

   ```bash
   .venv/bin/python -m chapters.<package>.<module>
   .venv/bin/python -m pytest chapters/<package> -q -p no:cacheprovider
   git status --porcelain
   ```

## Rules

- Reproduce what the text states. Never tune a parameter until the output
  matches a printed number: compute from the stated assumptions and show
  `text` and `computed` side by side.
- Where the text and the computation disagree, implement both, let a test pin
  the difference, and tell the user. Do not settle it silently either way.
- Nothing bypasses the shield. A proposal that an example rewrites goes back
  through `evaluate()` before it can execute.
- Do not edit `agentic_spine/`, `experiments/`, `data/` or `tests/` to make an
  example work. If the example needs a change there, stop and say so.
- Synthetic data and opaque ids only.
- Commit only when the user asks, one example per commit.
