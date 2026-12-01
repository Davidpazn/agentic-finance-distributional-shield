# Materiality rules: the tier, its drivers and the board's questions

What Chapter 13 states in "Materiality, inherent risk, and aggregate
exposure", and what the companion code adds. A rule marked *(extension)* or
*(illustrative)* is the companion's choice or this skill's, not the book's. The
book names the drivers; it gives no formula. Illustrative, not legal advice.

## What the book states

- **Purpose and exposure.** The revised guidance distinguishes a model's
  inherent risk, exposure, purpose, and use, and explains that model purpose
  together with model exposure determines model materiality. Sound practice
  assesses model risk both individually and in aggregate.
- **Context, not technique.** A technically sophisticated model with tiny
  business impact may deserve lighter governance than a simpler model that
  affects large exposures, regulatory capital, best execution, customer
  outcomes, or suspicious-activity escalation.
- **The whole delegated action chain.** Even where the core agent is formally
  outside SR 26-2 scope, the surrounding institution still needs a
  materiality assessment for the business process it touches. The concrete
  questions: What balance sheet, customer population, trading flow, or
  compliance process can this system influence? How reversible are its
  actions? How quickly can an error propagate? How independent are the
  fallback controls?
- **Principle (Materiality follows decision impact, not algorithmic
  glamour).** The intensity of oversight should be driven primarily by
  exposure, purpose, reversibility, and common-failure potential. A simpler
  component that can move money, deny credit, alter regulatory reporting, or
  change market behavior is usually more material than a more sophisticated
  component whose outputs remain advisory and easily reversible.
- **Aggregate risk.** Shared dependencies (a common foundation model, a
  shared retrieval corpus, a single permission service, a shared memory
  layer, a standard prompt library, a common tool gateway) can make a
  portfolio of individually acceptable components fail jointly. The
  evidence table's trigger: one shared dependency can simultaneously impair
  several material workflows.
- **Two inventory views.** An entity view (every component has an owner,
  purpose, version, status and control pack) and a dependency view (every
  component linked to its data, shared services, vendors, permissions and
  downstream decisions). If the institution cannot query both, the inventory
  is not yet fit for purpose.
- **The board's four questions:** what the system can influence, what could
  go wrong, how quickly the error can spread, and what control layer stops it.

## Questions to ask the user

Each answer is the user's assessment. Never pick a tier for them.

| Field | Question | Values |
|---|---|---|
| `exposure` | What balance sheet, customer population, trading flow or compliance process can it influence, and how large is that? | `LOW`, `MODERATE`, `HIGH`, `CRITICAL` |
| `purpose` | What decision does it serve: advisory and internal, or can it move money, deny credit, alter regulatory reporting or change market behavior? | `LOW`, `MODERATE`, `HIGH`, `CRITICAL` |
| `reversible` | Can its actions be reversed? | `true`, `false` |
| `fast_propagation` | Can an error spread quickly? | `true`, `false` |
| `independent_fallback` | Is the fallback control independent of the component? | `true`, `false` |
| `influences`, `failure_mode`, `stopping_control` | The board's first, second and fourth questions, in the user's words | one line each |
| `sophistication` | What technique does it use? Recorded only. | one line |
| `owner`, `depends_on` | Who owns it, and which shared services, data or vendors does it use? | opaque ids |

The companion's synthetic inventory, for calibration only *(illustrative)*:

| Workflow | Exposure | Purpose | Reversible | Fast | Independent fallback | Tier |
|---|---|---|---|---|---|---|
| internal meeting notes | LOW | LOW | yes | no | yes | LOW |
| analyst reading list | LOW | LOW | yes | no | yes | LOW |
| draft client e-mails, sent after review | MODERATE | MODERATE | yes | no | yes | MODERATE |
| suspicious-activity escalation queue | MODERATE | HIGH | yes | no | yes | HIGH |
| hedges on the desk book | HIGH | HIGH | no | yes | yes | CRITICAL |
| every order on the desk book | HIGH | CRITICAL | no | yes | no | CRITICAL |

## The tier rule in the code *(extension, illustrative parameters)*

`materiality_tier` (ex02):

- Four ordinal tiers: LOW < MODERATE < HIGH < CRITICAL.
- The base tier is the higher of exposure and purpose.
- Any one aggravating driver (not reversible, fast propagation, no
  independent fallback) raises it by `AGGRAVATION_STEP` = 1, never above
  CRITICAL. Two or three together still raise it by one step.
- Sophistication is recorded and never read: the Principle, made a rule.
- Fail closed: a driver that is not assessed gives CRITICAL with the note
  "missing input:" and the names of the missing drivers.

In the record *(extension, this skill)*, the base tier and each driver that
raises it are read off `materiality_tier` itself: the base is the tier with
all three aggravating drivers at their calm values (reversible, slow,
independent fallback), and a driver is listed when, set as assessed with the
other two calm, it gives a tier above the base. At a CRITICAL base no driver
can raise it, so none is listed.

## The board's questions in the code

`board_questions` (ex02) returns the user's three answers and, from
`fast_propagation`, "fast", "slow", or "not assessed" when the speed is not
assessed. The skill reports its answers as returned, and writes "not
assessed" for an answer the user did not give *(extension, this skill)*.

## Aggregate exposure: not part of a one-component triage

`dependency_view` (ex02) needs every workflow that shares a dependency. It
escalates a dependency when at least `AGGREGATE_MIN_MATERIAL` = 2 of its
dependents are at `MATERIAL_TIER` = HIGH or above (the evidence table's
trigger), or when `AGGREGATE_FANOUT` = 3 or more dependents put its aggregate
tier at HIGH or above *(extension, illustrative parameters)*. A single
component cannot be put through it, so the triage records `depends_on` for
that view and runs nothing on it.
