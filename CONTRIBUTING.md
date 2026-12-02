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
- **If an output changes**, update the chapter README's expected output and re-execute the chapter's notebook.

No workflow runs on a pull request until the maintainer approves it.
