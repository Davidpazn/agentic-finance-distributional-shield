# Agentic Finance — companion code

Code for *Agentic Finance* by Miquel Noguer i Alonso and David Pacheco Aznar (Wiley, ISBN 978-1-394-38087-9). One rule runs through the book and through this repository: **the language model proposes, a versioned deterministic layer decides.** An agent may suggest any action, but nothing executes until typed contracts and a distributional risk shield have judged the portfolio it would produce, and every decision leaves evidence that can be replayed.

```
unstructured instruction
        │
        ▼
typed Pydantic proposal              (semantic validity: fail closed on malformed input)
        │
        ▼
deterministic institutional shield   (restricted lists, notional, concentration,
        │                             gross exposure, long-only, liquidity, DV01 limits)
        ▼
distributional financial shield      (Monte Carlo VaR, CVaR, tail-loss probability,
        │                             stress regimes, heavy tails)
        ▼
execute │ escalate │ reject          (every decision written to an audit log)
```

Everything is offline and deterministic: synthetic market data, mocked language models, fixed seeds, no API keys and no network. It is teaching code, written to be read next to the book, not a trading system.

## Where to start

| If you want to | Go to |
|---|---|
| Follow the chapter you are reading | [`chapters/README.md`](chapters/README.md): every section or statement with an example, mapped to its file. Each chapter folder also has a notebook. |
| Check the book's headline table | `make test && make reproduce`, explained in [`experiments/README.md`](experiments/README.md) |
| See the whole shield in one place | the three notebooks in [`notebooks/`](notebooks/) |
| Put the shield inside an agent harness | [`harness/README.md`](harness/README.md): Claude Code hooks and Agent Skills |
| Use the shield in your own code | `pip install` the library [`agentic_spine/`](agentic_spine/), which everything else imports (see Install) |

The notebooks' outputs are committed, so they read on GitHub without running anything.

## Install

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # or: make venv
.venv/bin/jupyter lab chapters/                           # the chapter notebooks; notebooks/ for the three main ones
```

Python 3.9 or later. `requirements.txt` gives minimum versions (the contracts need Pydantic 2); `requirements.lock` records the exact environment the committed outputs come from (Python 3.12).

To use only the library, the typed contracts and the shields, in your own project, install it from a release; it needs numpy and Pydantic and nothing else:

```bash
pip install "git+https://github.com/Davidpazn/agentic-finance-distributional-shield@v1.0.1"
```

```python
from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio

shield = DistributionalRiskShield(core_policy(), n_simulations=20_000, random_seed=20260131)
decision = shield.evaluate(ProposedAction(symbol="NVDA", side="BUY", notional_value=500_000, rationale="Add to semis."),
                           make_base_portfolio())
print(decision.status, decision.reason)     # escalate, with the limit it breaches
```

## Chapter companions (`chapters/`)

One folder per chapter, fifteen chapters and Appendix A, with 140 short runnable examples. Each example is tied to a section, definition, proposition, table or listing of its chapter, builds on the shield in `agentic_spine/`, and has tests that pin the book's numbers and the fail-closed path. Each folder has:

- a README with what every example shows, its expected output, and notes where the code and the printed text differ;
- a notebook named after the folder, for example [`ch01_agentic_finance_framework.ipynb`](chapters/ch01_agentic_finance_framework/ch01_agentic_finance_framework.ipynb), that runs the examples in the book's order with a few cells that vary an input or draw the result.

```bash
.venv/bin/python -m chapters.ch01_agentic_finance_framework.ex03_nvda_distributional_shield   # run one example
.venv/bin/python -m pytest chapters/ch01_agentic_finance_framework -q                        # test one chapter
```

## The book's headline table (`experiments/`)

`experiments/execution_spine.py` runs the ablation behind the book's headline table (`tab:execution-spine-headline`): one fixed packet of trade proposals through four systems, from raw text with no schema and no shield (B0) to the book's architecture of typed proposals, the shield and audit replay (B3). It uses the same contracts, shields and policy limits as the notebooks, from `agentic_spine/`.

```bash
make test        # the execution-spine assertions
make reproduce   # regenerate the CSVs into data/ and check them against the book's table
```

`make test` followed by `make reproduce` is the evidentiary path the book names; see [`experiments/README.md`](experiments/README.md).

## Notebooks (`notebooks/`)

| Notebook | Sections | What it covers |
|---|---|---|
| [`Agentic_Finance_Giant_Distributional_Shield_All_Examples.ipynb`](notebooks/Agentic_Finance_Giant_Distributional_Shield_All_Examples.ipynb) | 1–23 | Typed contracts → synthetic covariance model → deterministic baseline → distributional shield (VaR, CVaR, tail probability) → worked examples (equity buy and sell, option delta, FX, credit, rates and DV01, basket rebalance) → stress regimes and heavy tails → model card → consolidated audit log → **multi-agent governance committee** (§21–23) |
| [`Agentic_Finance_Giant_Distributional_Shield_Agent_Negotiator.ipynb`](notebooks/Agentic_Finance_Giant_Distributional_Shield_Agent_Negotiator.ipynb) | 1–25 | Everything above, plus the **agent negotiator shield** (§24–25): specialist negotiators that bargain a proposal down to the largest admissible size, but can never weaken the hard risk gates |
| [`Agentic_Finance_Agentic_RAG_Distributional_Shield.ipynb`](notebooks/Agentic_Finance_Agentic_RAG_Distributional_Shield.ipynb) | 1–7 | **Agentic RAG layer**: a TF-IDF evidence corpus built from the shield's audit logs in `data/`, top-k evidence per governance question, and grounded answers that escalate when evidence is weak. The RAG layer explains decisions; it never authorizes execution |

The second notebook is a strict superset of the first; sections 1–23 are identical in both. The RAG notebook reads the audit logs from `data/`, or from its own directory when run standalone. Run a notebook top to bottom (its cells depend on each other); each run writes its audit logs next to the notebook, where they are ignored by git.

- **Multi-agent committee** (§21–23). `ResearchAgent`, `TechnicalAgent`, `RiskAgent` and `ComplianceAgent` vote on each proposal, a `PortfolioManagerAgent` aggregates, and a `MultiAgentShieldOrchestrator` routes every consensus through the distributional shield. The committee can recommend, challenge, escalate or reject; it cannot bypass the shield. See [`docs/README_MULTIAGENT_EXTENSION.md`](docs/README_MULTIAGENT_EXTENSION.md).
- **Agent negotiator shield** (§24–25). `ComplianceNegotiator`, `LiquidityNegotiator`, `DistributionalRiskNegotiator` and `ExecutionNegotiator` run bounded rounds of typed offers, orchestrated by `AgentNegotiatorShield`, with a bisection search for the largest survivable notional. Negotiation may only shrink or condition a trade, never relax a constraint, and the final proposal is checked by the shield again. See [`docs/README_AGENT_NEGOTIATOR_SHIELD.md`](docs/README_AGENT_NEGOTIATOR_SHIELD.md).
- **Agentic RAG layer.** `RetrievalEngine` (TF-IDF and cosine similarity, filtered by symbol and source type) retrieves evidence from the shield's own audit logs. A trade-specific answer quotes the highest-ranked decision row for that trade; weak, missing or contradictory evidence escalates instead of inventing. See [`docs/README_AGENTIC_RAG.md`](docs/README_AGENTIC_RAG.md).

## Skills and hooks (`harness/`)

The same rule inside an agent harness, here Claude Code. [`harness/README.md`](harness/README.md) shows:

- **hooks** that put the shield in front of a paper execution adapter (the shield's allow, escalate and reject become the harness's allow, ask and deny), guard the deterministic core, and keep a hash-chained record of tool calls;
- **five Agent Skills** in [`harness/skills/`](harness/skills/) that hand every number and verdict to a deterministic script: `pre-trade-check`, `replay-decision`, `add-chapter-example`, `model-risk-triage` (Chapter 13) and `control-file-check` (Chapter 15 and Appendix A). The last two show a skill's whole anatomy: `SKILL.md`, `references/`, `scripts/` and `assets/`.

The skills are live in any Claude Code session started in this repository. The hooks are opt-in, and the README explains why project hooks control ordinary behaviour rather than form a security boundary; read it before copying them.

## Tests

```bash
make test             # the execution-spine assertions
make reproduce        # regenerate the execution-spine CSVs and check the book's headline table
make test-chapters    # every chapter example and notebook
make test-harness     # the hooks and the skills
make test-all         # test, test-chapters and test-harness
make verify-manifest  # check data/*.csv against data/MANIFEST.sha256
```

The whole suite passes on Python 3.12 and on Python 3.9 with the minimum versions. CI runs lint and the whole suite on both for a pull request, once the maintainer approves the run.

## Data (`data/`)

All CSVs are synthetic. The execution-spine files come from `make reproduce`; the others from a verified end-to-end run of the Agent_Negotiator and Agentic_RAG notebooks. `MANIFEST.sha256` records the hash of each. The Monte Carlo simulations use fixed seeds, so results reproduce on a given platform; the last digits of VaR, CVaR and tail probability can differ across platforms and BLAS builds, the decisions do not.

| File | Contents |
|---|---|
| `execution_spine_headline.csv` | The book's headline table: schema validity, commits, invalid commits, injection success and replay success for B0–B3 |
| `execution_spine_metrics.csv` | The rates behind that table, per system, each with its counts and exact 95% Clopper–Pearson interval |
| `execution_spine_audit_log.csv` | One row per proposal in the B3 run: decision, reason, risk metrics and the hashes a replay checks |
| `agentic_finance_giant_notebook_audit_log.csv` | One row per shield evaluation across the worked examples and stress variants: status, reason, VaR_95, CVaR_95, tail probability, exposure metrics, rules checked and the governing limits, plus schema rejects and DV01 checks |
| `agentic_finance_multiagent_decision_log.csv` | Final committee decision per proposal: consensus against final status, shield verdict, risk metrics |
| `agentic_finance_multiagent_opinion_log.csv` | One row per agent vote per proposal: role, agent, vote, confidence, reason, diagnostics |
| `agentic_finance_agent_negotiator_shield_outcomes.csv` | Final negotiation outcome per session, six sessions, among them a $5M HY_CDS proposal negotiated down to about $1M |
| `agentic_finance_agent_negotiator_shield_offers.csv` | Offers per round and negotiator: votes, counteroffer notionals, binding terms, diagnostics |
| `agentic_rag_corpus.csv` | The RAG evidence corpus: architecture and governance notes, plus one document per audit row, committee decision, negotiation outcome and offer |
| `agentic_rag_queries.csv` | Example governance and execution questions (Q001–Q006) |
| `agentic_rag_retrieval_log.csv` | Top-k retrieved evidence per question, with TF-IDF cosine scores |
| `agentic_rag_agent_opinion_log.csv` | Retriever, EvidenceQuality, DistributionalRisk and Compliance votes per question |
| `agentic_rag_answer_log.csv` | Final grounded answers with status (answer, escalate, reject) and evidence ids |

## Repository layout

```
├── agentic_spine/      # the typed contracts and the shields, as an importable library
├── experiments/        # the execution-spine ablation (B0–B3) behind the book's headline table
├── chapters/           # one folder per chapter: runnable examples, a notebook, and tests
├── notebooks/          # the three main notebooks, with outputs
├── harness/            # Claude Code hooks, skills, the paper execution adapter, and their tests
├── .claude/skills      # a link to harness/skills/, where Claude Code finds a project's skills
├── data/               # synthetic audit logs, the RAG corpus and the execution-spine CSVs, with a hash manifest
├── docs/               # design notes for the committee, the negotiator and the RAG layer
├── tests/              # execution-spine assertions and cross-chapter consistency checks
├── .github/            # CI (runs on approval), Dependabot, code owners, issue, pull request and discussion forms
├── Makefile            # venv, test, reproduce, test-chapters, test-harness, test-all, verify-manifest
├── requirements.txt    # minimum versions
├── requirements.lock   # the exact environment of the committed outputs
├── pyproject.toml      # packages agentic_spine for pip
├── CITATION.cff        # how to cite the book and the code
├── CONTRIBUTING.md     # how to ask, report and propose a change
├── CODE_OF_CONDUCT.md  # Contributor Covenant
├── SECURITY.md         # how to report a vulnerability
└── LICENSE             # MIT
```

## Design principles

- **Fail closed.** Malformed input, an unknown symbol or any constraint breach gives reject or escalate, never silent execution.
- **Risk is a property of the resulting portfolio**, not of the trade in isolation: the shields evaluate `w_t + a_t`.
- **Agents advise, shields decide.** Neither the committee nor the negotiators can override the deterministic or distributional gates.
- **Everything is audited.** Every evaluation, vote, offer and verdict lands in a typed log.
- **RAG explains, never executes.** Answers cite retrieved evidence and escalate when it is weak.

## Contributing, security and releases

Questions go to [Discussions](https://github.com/Davidpazn/agentic-finance-distributional-shield/discussions); bugs, chapter discrepancies and feature requests to the issue forms. Changes reach `main` only through reviewed pull requests against `develop`; see [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately, as [SECURITY.md](SECURITY.md) describes. Tagged versions are on the [Releases](https://github.com/Davidpazn/agentic-finance-distributional-shield/releases) page.

## Citing

If you use this code, please cite the book: Miquel Noguer i Alonso and David Pacheco Aznar, *Agentic Finance*, Wiley, ISBN 978-1-394-38087-9. [`CITATION.cff`](CITATION.cff) holds the same reference and the code's version, and GitHub's "Cite this repository" button formats it.

## License

The code, notebooks and data in this repository are released under the [MIT License](LICENSE), © 2026 Miquel Noguer i Alonso and David Pacheco Aznar.
