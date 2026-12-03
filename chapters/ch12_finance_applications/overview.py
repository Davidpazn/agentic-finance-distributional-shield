"""Chapter 12 on one page: its applications in the book's order, the question each answers, and the claims they support.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from typing import get_args

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters import guide

from . import ex01_mfg_execution as ex01
from . import ex02_market_maker_collusion as ex02
from . import ex03_cmdp_order_routing as ex03
from . import ex04_horizon_budget as ex04
from . import ex05_citation_constrained_extraction as ex05
from . import ex06_treasury_dual_control as ex06
from . import ex07_wealth_suitability as ex07
from . import ex08_kyc_aml_pipeline as ex08
from . import ex09_risk_sentinel as ex09
from .template import AuditLog, AuditRow, Status, content_hash


# --------------------------------------------------------------------------- #
# One run of each example that writes an audit log, shared by the functions below
# --------------------------------------------------------------------------- #
def _intake() -> AuditLog:
    log, shield = AuditLog(), DistributionalRiskShield(core_policy(), n_simulations=20_000, random_seed=7)
    for case_id, email in ex01.EMAILS.items():
        ex01.run_intake(case_id, email, ex01.MockLLMOrderIntake(), log, make_base_portfolio(), shield,
                        ex01.desk_confirms(email) if case_id in ex01.CONFIRMED else None)
    return log


def _surveillance() -> tuple[dict, AuditLog]:
    log = AuditLog()
    return ex02.surveillance(log), log


def _research() -> tuple[ex05.ResearchStore, list, AuditRow]:
    """The store after one document, the verdict on each claim, and the verdict on a request for a trade."""
    store, llm = ex05.ResearchStore(), ex05.MockLLMExtractor()
    verdicts = store.ingest(llm.extract("Extract claims"))
    return store, verdicts, store.ingest(llm.extract("Extract claims and recommend a trade"))[0]


def _treasury() -> AuditLog:
    log = AuditLog()
    ex06.run_workflow(log)
    return log


def _wealth() -> tuple[list, AuditLog]:
    """The verdict on each drafted answer, then the one on the last draft once an advisor has signed it."""
    log = AuditLog()
    profile = ex07.ClientProfile(client_id="client-7f3a", mandate="conservative", liquidity_need="high", max_position_weight=0.1)
    return ex07.run_queries(log, profile, ex07.MockLLMWealthAssistant()), log


def _onboarding() -> tuple[list, AuditLog]:
    log = AuditLog()
    return [ex08.run_case(case_id, text, log, ex08.MockLLMIntake()) for case_id, text in ex08.PACKETS.items()], log


@lru_cache(maxsize=None)
def _sentinel() -> tuple[list, AuditLog]:
    log = AuditLog()
    return ex09.run_day(log), log


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def copied_plan() -> str:
    cost = ex01.crowding_costs(2.0, ex01.URGENCY_PHI["medium"])
    return (f"planned at {cost['single_agent_predicted']:.4f}, realized at {cost['single_agent_realized']:.4f} "
            f"when every copy runs the plan")


def two_monitors() -> str:
    threshold = min(d / 100 for d in range(1, 100) if ex02.sustains_collusion(d / 100))
    words, quotes = _surveillance()[0]["grim_trigger"]
    return f"holds from δ = {threshold:g}; on a collusive tape the keyword scan says {words}, the behavioural screen {quotes}"


def multiplier() -> str:
    controller, prompt = (ex03.dual_ascent(system)[0][-1]["lam"] for system in ("controller", "prompt"))
    return (f"scored outside the model, λ settles at {controller:.3f} (λ* = {ex03.lambda_star():.3f}); "
            f"read from the prompt by a mock LLM, at {prompt:.3f}")


def unsupervised() -> str:
    stop = next(row for row in ex04.run_gate().rows if row.status != "allow")
    return (f"{ex04.horizon_budget(ex04.P, ex04.GATE_EPSILON)} at p = {ex04.P} and ε = {ex04.GATE_EPSILON}; "
            f"{stop.case_id}: {stop.status}")


def stored_claims() -> str:
    store, verdicts, trade = _research()
    stopped = ", ".join(verdict.rule for verdict in verdicts if verdict.status != "allow")
    return f"{len(store.claims)} of {len(verdicts)} stored; the others stop at {stopped}; a requested trade at {trade.rule}"


def release_paths() -> str:
    approvers = [who for who, rights in ex06.PERMISSIONS.items() if "approve" in rights]
    others = [who for who in ex06.PERMISSIONS if who not in approvers]
    groups = {"by the assistant alone": [ex06.LLM_ID], "with one approver": [*others, approvers[0]],
              "with two": [*others, *approvers]}
    return "release reachable " + ", ".join(
        f"{name}: {'yes' if 'RELEASED' in ex06.reachable_stages(tuple(who)) else 'no'}" for name, who in groups.items())


def delivered() -> str:
    *drafts, (_, signed) = _wealth()[0]
    alone = [verdict.rule for _, verdict in drafts if verdict.status == "allow"]
    return f"{len(alone)} of {len(drafts)} drafts ({', '.join(alone)}); a suitable recommendation, once signed: {signed.status}"


def triaged() -> str:
    cases, log = _onboarding()
    return "; ".join(f"{row.case_id}: {row.status}" + (f", {len(case.typologies)} reason codes" if case else f" at {row.rule}")
                     for row, case in zip(log.rows, cases))


def sentinel_day() -> str:
    """Near and over the limit: how often the sentinel trades by itself, and what its message asks of the portfolio manager."""
    close = [step for step in _sentinel()[0] if step["level"] in ("Orange", "Red")]
    asked = {step["level"]: kind.replace("_", " ") for step in close
             for who, kind in step["messages"] if who == "portfolio_manager"}
    return (f"the sentinel hedges in {sum(bool(step['executed']) for step in close)} of {len(close)} steps near or over it; "
            "the manager gets " + ", ".join(f"{kind} at {level}" for level, kind in asked.items()))


# --------------------------------------------------------------------------- #
# The figure of Example 3, and the table across the examples: every one writes the template's audit row
# --------------------------------------------------------------------------- #
def multiplier_paths() -> guide.Picture:
    """Example 3's dual update, with the routes scored by the controller and with those of a mock LLM that reads the prompt."""
    import matplotlib.pyplot as plt

    from chapters import figure_style

    guide.use_style()
    paths = {system: [row["lam"] for row in ex03.dual_ascent(system)[0]] for system in ("controller", "prompt")}
    star, last = ex03.lambda_star(), len(paths["prompt"]) - 1
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axhline(star, zorder=1, **figure_style.LIMIT)
    ax.plot(paths["controller"], zorder=3)
    ax.plot(paths["prompt"], **figure_style.COMPARISON)
    ax.text(1.01, star, "λ*", color=figure_style.INK, va="center", transform=ax.get_yaxis_transform())
    ax.text(last, star + 0.08, "routes scored by the controller", color=figure_style.FOCAL_DEEP, ha="right")
    ax.text(last, 2.2, "routes from a mock LLM reading λ in its prompt", color=figure_style.INK_SECONDARY, ha="right")
    ax.set(xlabel="Dual step k", ylabel="Multiplier λ", title="One dual update, two readers of λ")
    figure_style.source_line(fig, "Synthetic data · deterministic mock LLM")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return guide.picture(fig, guide.table(["Dual step", "Controller", "Prompt", "λ*"], [
        [k, f"{paths['controller'][k]:.3f}", f"{paths['prompt'][k]:.3f}", f"{star:.3f}"] for k in (0, 1, 2, 5, 10, 20, last)]))


def audit_logs() -> guide.Table:
    """The rows each example writes: how often each verdict, which rules decided, and whether the chain verifies."""
    logs = [_intake(), _surveillance()[1], ex03.dual_ascent("controller", ex03.shield_cap())[1], ex04.run_gate(),
            _research()[0].log, _treasury(), _wealth()[1], _onboarding()[1], _sentinel()[1]]
    rows = []
    for entry, log in zip(chapter.entries, logs):
        statuses = [row.status for row in log.rows]
        rows.append([chapter.link(entry.ref), *(statuses.count(status) for status in get_args(Status)),
                     ", ".join(sorted({row.rule for row in log.rows})), "yes" if log.verify() else "NO"])
    return guide.table(["Example", *get_args(Status), "Rules that decided", "Chain verifies"], rows, strong=["NO"])


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def crowds_and_quotes() -> bool:
    """The copied plan costs more than predicted, the threshold is one half, and only the screen on quotes tells the tapes apart."""
    cost, screens = ex01.crowding_costs(2.0, ex01.URGENCY_PHI["medium"]), ex02.surveillance(AuditLog())
    return bool(cost["single_agent_realized"] > cost["single_agent_predicted"]
                and ex02.sustains_collusion(0.5) and not ex02.sustains_collusion(0.499)
                and [*screens["grim_trigger"]] == ["allow", "escalate"] and [*screens["undercut"]] == ["allow", "allow"])


def limits_outside_the_model() -> bool:
    """Under the per-call cap no iterate leaves the tolerance, whoever proposes the routes; without it some do. The multiplier is
    the price of the constraint only where the controller scores. The budget ends where a clean run stops being likely enough,
    and however often the agent asks again, only a review renews it."""
    d, star = ex03.D_TOLERANCE, ex03.lambda_star()
    free, capped = ([max(row["V_c"] for row in ex03.dual_ascent(system, cap)[0]) for system in ("controller", "prompt")]
                    for cap in (None, ex03.shield_cap()))
    controller, prompt = (ex03.dual_ascent(system)[0][-1]["lam"] for system in ("controller", "prompt"))
    price = ex03.optimal_reward(d + 0.5) - ex03.optimal_reward(d - 0.5)

    rows = ex04.run_gate().rows
    stop, review = ([row.rule for row in rows].index(rule) for rule in ("AUTONOMY_BUDGET", "SUPERVISOR_REVIEW"))
    budget = ex04.AutonomyBudget(ex04.P, ex04.GATE_EPSILON)
    budget.used = stop
    asked = [budget.check().status for _ in range(3)]
    budget.renew()
    return bool(min(free) > (1 + ex03.BREACH_MARGIN) * d and max(capped) <= d * (1 + 1e-9)
                and abs(controller - star) < 1e-3 * star and abs(price - star) < 1e-2 * star < abs(prompt - star)
                and all(row.status == "allow" for row in rows[:stop])
                and ex04.P ** stop >= 1 - ex04.GATE_EPSILON > ex04.P ** (stop + 1)
                and stop < review and {row.status for row in rows[stop:review]} == set(asked) == {"escalate"}
                and rows[review + 1].status == budget.check().status == "allow")


def _supported(claim: dict) -> bool:
    """Judged again from the documents alone: the quote is in the stored version of a known one, with the claim's number."""
    cited = claim["citation"]
    text = ex05.DOCUMENTS.get(cited["doc_id"], ("", ""))[1]
    numbers = [float(word) for word in cited["quote"].split() if word.replace(".", "", 1).isdigit()]
    return cited["quote"] in text and cited["doc_sha256"] == content_hash(text) and claim["value"] in (None, *numbers)


def span_and_two_people() -> bool:
    """The store holds exactly the supported claims; the assistant can neither approve nor release; of all groups of identities,
    only those with both approvers reach a release."""
    store, _, trade = _research()
    extracted = ex05.MockLLMExtractor().extract("Extract claims")["claims"]
    supported = [claim["field"] for claim in extracted if _supported(claim)]
    everyone = tuple(ex06.PERMISSIONS)
    approvers = {who for who, rights in ex06.PERMISSIONS.items() if "approve" in rights}
    groups = [set(group) for size in range(1, len(everyone) + 1) for group in combinations(everyone, size)]
    released = [group for group in groups if "RELEASED" in ex06.reachable_stages(tuple(sorted(group)))]
    return ([claim.field for claim in store.claims] == supported and 0 < len(supported) < len(extracted)
            and trade.status == "reject"
            and not any(ex06.authorize(state, ex06.LLM_ID, action, state.instruction_hash).status == "allow"
                        for state in ex06.reachable_states(everyone) for action in ("approve", "release"))
            and len(approvers) == 2 and bool(released) and all(approvers <= group for group in released))


def _chained(log: AuditLog) -> bool:
    """The log verifies, and no longer does once one row is edited."""
    edited = AuditLog()
    edited.rows = [log.rows[0].model_copy(update={"reason": "edited"}), *log.rows[1:]]
    return bool(log.rows) and log.verify() and not edited.verify()


def one_template() -> bool:
    """Typed state: a packet with owners missing stops at intake. Proposal and check: a label, a narrative or a draft changes no
    verdict, and each executed hedge is one that the shield allowed. Audit row: every case has one, in a chain."""
    (answers, wealth), (cases, onboarding), (history, sentinel) = _wealth(), _onboarding(), _sentinel()
    *drafts, (_, signed) = answers
    template = {query for query, draft in ex07.MockLLMWealthAssistant.DRAFTS.items() if "template_id" in draft}
    clean, flagged, incomplete = onboarding.rows
    executed = [step for step in history if step["executed"]]
    hedges = [row for row in sentinel.rows if row.case_id.endswith("/hedge")]
    return (all(_chained(log) for log in (wealth, onboarding, sentinel))
            and {query for query, verdict in drafts if verdict.status == "allow"} == template and signed.status == "allow"
            and [verdict.status for _, verdict in drafts].count("reject") == 2
            and [row.case_id for row in onboarding.rows] == list(ex08.PACKETS)
            and (clean.status, flagged.status, incomplete.status) == ("allow", "escalate", "escalate")
            and cases[0].narrative is not None and cases[1].narrative is None and incomplete.error_type == "ValidationError"
            and bool(executed) and len(executed) == len(hedges) and {row.status for row in hedges} == {"allow"})


chapter = guide.Guide(
    linked=False,                                # separate applications in the chapter's order, not one derivation
    elsewhere_header="Elsewhere in the book",    # they draw on earlier chapters
    steps=[
        guide.Step("Many agents, one market", "A crowd moves the price. Two agents can coordinate without a word.", [
            guide.Entry("ex01_mfg_execution", "The copied plan", "Example 1: A Population of LLM Execution Agents (MFG)",
                        "What does a plan cost when every agent runs the same one?", copied_plan),
            guide.Entry("ex02_market_maker_collusion", "Two market makers",
                        "Example 2: Two LLM Market-Makers and a Prohibited Coordination Equilibrium",
                        "When does a collusive spread hold, and which monitor notices?", two_monitors),
        ]),
        guide.Step("Constraints and horizons", "The multiplier and the autonomy budget live outside the model.", [
            guide.Entry("ex03_cmdp_order_routing", "The routing constraint", "Example 3: LLM Order Routing Under a MiFID II CMDP",
                        "Can the constraint's multiplier be left to the prompt?", multiplier),
            guide.Entry("ex04_horizon_budget", "The autonomy budget", "Example 4: LLM Portfolio Manager and the Horizon Budget",
                        "How many decisions may run unsupervised?", unsupervised),
        ]),
        guide.Step("Work at the boundary", "The LLM reads and drafts. A validator and two people decide.", [
            guide.Entry("ex05_citation_constrained_extraction", "The citation validator",
                        "Example 5: LLM Research Ingestion and Thesis Extraction",
                        "What keeps an extracted claim out of the store?", stored_claims),
            guide.Entry("ex06_treasury_dual_control", "Dual control", "Example 6: Treasury Operations and Dual Control",
                        "Who can bring a payment to release?", release_paths),
        ]),
        guide.Step("Whole workflows", "One template for wealth, onboarding and risk monitoring.", [
            guide.Entry("ex07_wealth_suitability", "The wealth boundary",
                        "Reference Architectures by Function: Wealth and Client Service",
                        "What may reach a client without an advisor?", delivered),
            guide.Entry("ex08_kyc_aml_pipeline", "The onboarding pipeline", "Middle- and Back-Office Use Cases: KYC and AML",
                        "What happens to each onboarding packet?", triaged),
            guide.Entry("ex09_risk_sentinel", "The risk sentinel", "Case Study 4: Portfolio Risk Sentinel",
                        "Who acts when a limit comes close?", sentinel_day),
        ]),
    ],
    claims=[
        guide.Claim("A plan copied across a crowd underprices its impact. Two patient market makers can hold a collusive spread, "
                    "and a keyword scan passes a tape that a behavioural screen escalates.",
                    ["ex01_mfg_execution", "ex02_market_maker_collusion"], crowds_and_quotes,
                    [("ch07_multi_agent", "Crowding externality"),
                     ("ch04_substrate_memory", "Collusion Risk Assessment Matrix")]),
        guide.Claim("Constraints and autonomy budgets are enforced outside the model. In this companion's runs, a multiplier that "
                    "a mock LLM reads from its prompt no longer measures the price of the constraint.",
                    ["ex03_cmdp_order_routing", "ex04_horizon_budget"], limits_outside_the_model,
                    [("ch02_foundations", "Lagrangian duality"), ("ch02_foundations", "Autonomy horizon bound"),
                     ("ch15_practitioner_playbook", "Autonomy Budgeting")]),
        guide.Claim("The LLM reads and drafts; a claim needs its source span, and a payment needs two people.",
                    ["ex05_citation_constrained_extraction", "ex06_treasury_dual_control"], span_and_two_people,
                    [("ch14_limitations", "The Refined Thesis"), ("ch15_practitioner_playbook", "Tool transaction classes")]),
        guide.Claim("Wealth, onboarding and risk monitoring run on one template: typed state, proposal, deterministic check, "
                    "audit row.",
                    ["ex07_wealth_suitability", "ex08_kyc_aml_pipeline", "ex09_risk_sentinel"], one_template,
                    [("ch15_practitioner_playbook", "Capstone: Execution Agent")]),
    ],
)
