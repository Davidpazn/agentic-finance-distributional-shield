# Pictures of the three main notebooks

The notebooks in `notebooks/` show these pictures in their first and last cells. Open a notebook to see them in place.

| File | What it shows |
|---|---|
| `*-map.png` | The sections of a notebook, grouped into parts |
| `*-decisions.png` | Every decision in the logs, by section and outcome: one square per decision |
| `*-connections.png` | Which notebook writes which logs, and which one needs them |

## If you run a notebook again

Run it from top to bottom, with `notebooks/` as the working directory. The decisions and the risk numbers come out the same, because the simulations use fixed seeds; the last digits can differ between platforms. The ids in the audit logs are random and change with every run.

The "At a glance" table, the closing section and the pictures are fixed text and images: a run does not update them. After a change to a notebook, `.venv/bin/python -m pytest -q tests/test_main_notebooks.py` fails where one of their numbers no longer agrees with the stored outputs and the logs in `data/`. Correct it by hand, and put the new hash of the notebook in that test. A new run of Agent negotiator also changes the ids in the logs: run Agentic RAG after it, copy the ten logs to `data/` and run `make manifest`. To undo a run, restore the notebook with git.
