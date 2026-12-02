# The guide of the three main notebooks

Each notebook in `notebooks/` starts with a map and an at-a-glance table, has a short lead where each part begins, and ends with what it established and where to go next. Those cells and their pictures are generated. The sections between them are the notebooks as they were released: their numbers, code and stored outputs are the ones the book cites.

| File | What it is |
|---|---|
| `*-map.png` | The sections of a notebook, grouped into parts, at the top |
| `*-decisions.png` | Every decision in the logs, by section and outcome, in the close of the two large notebooks |
| `*-connections.png` | Which notebook writes which logs, and which one needs them, in every close |
| `make_guide.py` | The texts, and the code that computes their numbers and writes the cells and the pictures |
| `guide_pictures.py` | How the pictures are drawn: the style of `chapters/figure_style.py` and the look of the chapter notebooks' maps |

## Regenerate

You need the environment in `.venv` (`make venv`) and the static Regular and Medium files of the font Geist installed. From the repository root:

```bash
.venv/bin/python notebooks/guide/make_guide.py
```

The script does not run the notebooks. It takes the section names from their headings, and the numbers from their stored outputs and from the logs in `data/`. The sentences around the numbers are written in the script. It checks the decisions they describe, and stops if one went another way, for example if an order that the guide calls rejected is allowed.

The guide names sections by number and does not link to them: when GitHub shows a notebook, its headings have no address, so a link to one does not land on it. Links to other notebooks and files work there and in Jupyter.

To change the guide, edit `make_guide.py`, not the cells: all of them have an id that starts with `guide-`, and the next run replaces them. `tests/test_main_notebooks.py` fails if the cells or the text on the pictures are not what the script gives today, or if anything else in a notebook has changed.

After executing one of the notebooks on purpose, run the script again, because the guide quotes its outputs and logs, and put the notebook's new hash in the test.
