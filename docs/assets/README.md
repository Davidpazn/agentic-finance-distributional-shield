# Images of the repository

| File | What it shows | Where it is used |
|---|---|---|
| `cover-title.png` | The title as it stands on the book's cover | Top of the root README |
| `architecture-light.png`, `architecture-dark.png` | The path of a proposal: solid lines for the main path, dashed lines for the rejects | Root README |
| `shield-decision-light.png`, `shield-decision-dark.png` | One decision of the shield: the simulated losses, VaR and CVaR with their limits, and the verdict | Root README |
| `shield-decision.json` | The inputs, metrics, limits and verdict behind that figure, and the text printed on it | `tests/test_readme_assets.py` |
| `social-preview.png` | The link card: 140 runnable examples, 16 chapter notebooks, a pip-installable risk shield | Uploaded by hand, see below |

The light and dark versions carry their own ground, so they read as cards on GitHub's white and `#0d1117` pages. The README chooses between them with `<picture>` and `prefers-color-scheme`.

`cover-title.png` is cut from the book's cover, with the cover's own yellow around it and nothing added, and is the same on both pages. It is the book's cover artwork, shown to identify the book: the repository's MIT License covers the code and the other images, not this one.

## The decision figure

The figure shows the example of the root README: a purchase of 500,000 of NVDA on the base portfolio, with `core_policy()`, 20,000 simulations and the seed 20260131. Every result and limit printed on it is recorded in `shield-decision.json`, and `tests/test_readme_assets.py` compares each entry of that record with what `agentic_spine` returns for the same inputs. No test reads the picture itself: if the library's result changes, the test fails and the figure has to be drawn again.

## The link card

GitHub has no API for the social preview. After `social-preview.png` changes, the maintainer uploads it in the repository's Settings, under Social preview.
