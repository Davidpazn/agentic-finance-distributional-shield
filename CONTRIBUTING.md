# Contributing

Everyone who takes part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Questions, issues and ideas

- **A question** about the book or the code goes to [Discussions → Q&A](https://github.com/Davidpazn/agentic-finance-distributional-shield/discussions/categories/q-a), and an open-ended idea to Discussions → Ideas.
- **An issue** uses one of three forms:
  - **Bug report**, when something does not work as documented;
  - **Chapter discrepancy**, when the code, a README or a notebook differs from what the book states (check the chapter README's "Notes on the text" first);
  - **Feature request**, for a concrete, scoped change.
- **A security problem** goes through the private report described in [SECURITY.md](SECURITY.md), never through an issue or a pull request.

## Pull requests

Changes reach this repository only through pull requests; nobody pushes to `main` directly. The pull request template repeats this checklist.

- **Base your pull request on `develop`.** `main` receives tested releases from `develop`.
- **Keep it to one change**, with its tests. Run the whole suite, `.venv/bin/python -m pytest -q`
  (Python 3.9 or later), before you open the pull request; `make test-all` leaves out the
  consistency and packaging checks in `tests/`. CI runs the whole suite on Python 3.9 and 3.12
  together with a lint check, but only once the maintainer approves the run, and a pull request
  merges only after the maintainer has reviewed it.
- **A chapter example follows its chapter.** It cites the section or statement it implements, marks
  anything beyond the text as an extension, and never tunes a parameter to match a printed number.
  The `add-chapter-example` skill in [`harness/skills/`](harness/skills/) holds the house standards.
- **Nothing bypasses the shield**, and nothing executes on a failed or missing check.
- **Synthetic data and opaque ids only**: no real client data, names, credentials or keys.
- **If an output changes**, update the chapter README's expected output and the [chapter's notebook](#chapter-notebooks).

No workflow runs on a pull request until the maintainer approves it.

## Chapter notebooks

Each chapter's notebook, `chapters/<folder>/<folder>.ipynb`, is committed with its outputs. Open it with `.venv/bin/jupyter lab chapters/`. The test runs it and, where the stored outputs come from the same environment as yours, compares what it prints with them:

```bash
.venv/bin/python -m pytest chapters/test_notebooks.py -q -k ch08_tool_use
```

**When you change an example:**

1. Execute its notebook again, with Python 3.12 and the packages of `requirements.lock`, where the committed outputs come from:

   ```bash
   .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
     --ExecutePreprocessor.record_timing=False chapters/<folder>/<folder>.ipynb
   ```

   Without the last option every cell gets a time stamp. Figures are drawn again in your machine's fonts; no test compares them. Appendix A's notebook also prints whether the checkout is clean, so commit your change before you execute that one.

   The notebook's metadata records the environment of its outputs (`companion.outputs_environment`: Python, numpy and platform), and executing does not update it. If you ran it in another one, for example on Linux, write yours there; `output_environment()` in `chapters/test_notebooks.py` returns the string.
2. The lines under "What decides" are a copy of the module's lines, and executing does not update them. If you changed one, edit the copy by hand, in the markdown cell above the example's run cell. The test holds the copy to the module; its message names the example and says "show the module's lines as they are now".

The map, the table of the examples at a glance and the closing table need no editing: `overview.py` in the chapter's folder computes them when the notebook runs. If your change makes a claim of the closing table false, the tests fail.

**When you add an example**, it also needs:

- an entry in `overview.py`: the question it answers, and a function that computes the result by calling the example;
- two cells in its part of the notebook, like those of its neighbours: a markdown cell with the entry's number and title as its heading and the lines that decide, and a cell that runs `main()`;
- its row in the chapter's README and in [`chapters/README.md`](chapters/README.md);
- new counts and numbers: the examples in `chapters/README.md` and the root README, and the example numbers in the contents line at the top of the notebook.
