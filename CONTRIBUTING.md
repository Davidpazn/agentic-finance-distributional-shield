# Contributing

Changes reach this repository only through pull requests; nobody pushes to `main` directly.

- **Base your pull request on `develop`.** `main` receives tested releases from `develop`.
- **Keep it to one change**, with its tests. `make test-all` must pass (Python 3.9 or later); CI
  runs it on Python 3.9 and 3.12 together with a lint check, and a pull request merges only after
  CI passes and the maintainer has reviewed it.
- **A chapter example follows its chapter.** It cites the section or statement it implements, marks
  anything beyond the text as an extension, and never tunes a parameter to match a printed number.
  The `add-chapter-example` skill in [`harness/skills/`](harness/skills/) holds the house standards.
- **Nothing bypasses the shield**, and nothing executes on a failed or missing check.
- **Synthetic data and opaque ids only**: no real client data, names, credentials or keys.

The first pull request from a new contributor waits for the maintainer's approval before its
workflows run. Security problems go through the private report described in
[SECURITY.md](SECURITY.md), not through a pull request.
