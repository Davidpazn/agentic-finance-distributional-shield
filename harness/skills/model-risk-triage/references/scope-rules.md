# Scope rules: the SR 26-2 model test and the scope table

What Chapter 13 states in "The new model boundary: narrower scope, wider
responsibility", and what the companion code adds to make it executable. A
rule marked *(extension)* or *(illustrative)* is the companion's choice or this
skill's, not the book's. Illustrative, not legal advice.

## What the book states

- **The definition.** The revised guidance defines a model as a complex
  quantitative method, system, or approach that applies statistical, economic,
  or financial theories to process input data into quantitative estimates. It
  then excludes simple arithmetic calculations, deterministic rule-based
  processes, and software that does not rely on such theories.
- **The exclusion.** Generative AI and agentic AI models are outside the
  scope of the revised guidance because they are novel and rapidly evolving.
  That is a scoping clarification, not a safe harbor: institutions remain
  responsible for the governance and controls of what falls outside it.
- **Principle (Out of scope is not out of governance).** A component of a
  financial agent can fall outside the formal scope of model-risk guidance
  without falling outside institutional responsibility. When that happens,
  governance does not disappear; it migrates to adjacent control regimes such
  as technology risk, operational risk, vendor risk, information security,
  market-conduct controls, and an explicit agent control file.
- **Component by component.** A production system should be classified
  component by component, not labeled once at the application level and
  forgotten. This avoids *over-modeling* (treating ordinary control logic as
  a mysterious model and validating it with weak prose instead of
  deterministic tests) and *under-governing* (treating a broad agentic
  workflow as a mere software feature because one or two classical models
  inside it already sit in the model inventory).

## The scope table

The chapter's table, cell for cell. The `kind` column is the companion's name
for each row *(extension)*.

| `kind` | Component in a financial-agent stack | In SR 26-2 model scope? | Primary control regime | Minimum artifact |
|---|---|---|---|---|
| `quant_forecaster` | Probability-of-default, loss-given-default, stress-loss, or execution-cost forecaster | Usually yes | Model risk management | Development pack, validation memo, limitations, ongoing monitoring |
| `nongen_classifier` | Non-generative classifier or ranking model used in surveillance or triage | Often yes | Model risk management plus business controls | Validation evidence, thresholds, escalation rules, monitoring |
| `deterministic_control` | Deterministic limit engine, entitlement service, order validator, or settlement rule set | No | Technology and operational controls | Requirements traceability, test suite, change log, exception handling |
| `llm_summarizer` | Prompted LLM research summarizer with no action rights | No | Agent control file, vendor risk, data governance | Intended-use statement, review protocol, prompt and version record, output-use restrictions |
| `agentic_planner` | Agentic planner that can retrieve data, call tools, and draft actions | No | Agent control file plus operational and security governance | Tool registry, action ontology, permission map, autonomy budget, replay logs |
| `data_store` | Retrieval index, memory store, or context cache | Usually no as such | Data governance, privacy, security, operations | Corpus inventory, retention policy, access controls, invalidation rules |
| `vendor_endpoint` | Third-party frontier model endpoint | No as such, though embedded classical models may be in scope elsewhere | Vendor risk, security, resiliency, change management | Vendor assessment, service terms, fallback, regression pack, issue log |
| `human_control` | Human approval workflow and kill switch | No | Management controls and supervision | Approval matrix, authority chain, incident runbook, tested suspension procedure |

## Questions to ask the user

Each answer is the user's assessment. Explain a question when asked; never
answer it for them.

| Field | Question |
|---|---|
| `kind` | Which row of the scope table describes the component? If two could, which one does it belong to? |
| `applies_theory` | Does it apply statistical, economic or financial theory to its input data? Simple arithmetic, a deterministic rule set or software that relies on no such theory answers no. |
| `quantitative_estimate` | Does it turn input data into a quantitative estimate, such as a forecast, a probability, a score or a loss? |
| `generative_or_agentic` | Is it a generative or agentic AI model, such as a large language model or an agent built on one? |

## How the code applies the book *(extension)*

- **The model test** (`meets_model_definition`, ex01) reads the definition
  through the three traits above: a model applies theory and produces a
  quantitative estimate and is not generative or agentic. The generative or
  agentic exclusion wins over the other two: an LLM agent that emits numbers
  from a statistical model is still not an SR 26-2 model. The three traits
  are the assessor's, as the companion's own component traits are its
  assessment.
- **The table check** (`classify`, ex01). A row whose scope cell ends in
  "yes" (Usually yes, Often yes) expects a model; every other row expects
  none. When the model test and the row disagree, the component goes to
  review rather than to either regime: a "limit engine" that fits a
  volatility is not what its row says.
- **Fail closed.** No declared kind, an unassessed trait or a disagreement
  gives the control regime "Governance review before production
  (unclassified)" and the minimum artifact "Classification memo", never "out
  of scope".
- **Evidence** *(extension, this skill)*. Each comma-separated item of the
  governing row's minimum artifact counts as one piece of evidence. An item
  is on file when the user names it exactly, except that the letters A to Z
  may be in either case and spaces at either end are ignored; no other
  character is folded, so a look-alike name does not count. Every other item
  is missing, and a name that is not an item of the row is reported and not
  counted. The triage is `complete` only when no item is missing.
- **What counts as given** *(extension, this skill)*. A field that is null or
  left out is not given, and neither is text with no visible letter or digit
  (the rule of Chapter 15's readiness gate). Every input field counts,
  `code_ref` and `sophistication` included.
- **Malformed input** *(extension, this skill)*. An unknown field, a value of
  the wrong form or a field given twice means nothing in the input is used:
  `classify` then runs on a component with nothing assessed. The problems are
  reported in the script's own words, never with a name or value from the
  input: unknown fields by their count.
