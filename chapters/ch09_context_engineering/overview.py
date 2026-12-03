"""Chapter 9 on one page: the steps of its argument, what each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

import re

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy
from chapters import guide

from . import ex01_context_packet as ex01
from . import ex02_context_sufficiency as ex02
from . import ex03_compression_pipeline as ex03
from . import ex04_token_budget as ex04
from . import ex05_render_placement_cache as ex05
from . import ex06_context_firewall as ex06
from . import ex07_filing_retrieval as ex07
from . import ex08_context_control_file as ex08


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def decisions() -> dict[str, tuple[dict[str, str], int]]:
    """For each packet of example 1, the row it ends in and how often the model was asked."""
    class Counting(ex01.MockLLMProposer):
        asked = 0

        def propose(self, rendered: str) -> ProposedAction:
            self.asked += 1
            return super().propose(rendered)

    found = {}
    for name, packet in ex01.scenario_packets().items():
        model = Counting()
        found[name] = (ex01.decide(name, packet, proposer=model), model.asked)
    return found


def defective_packets() -> dict[str, str]:
    """The packets whose evidence is not the complete packet's, with the kind of defect each was built with."""
    built = ex01.scenario_packets()
    return {name: name.partition("-")[0] for name, packet in built.items() if packet.evidence != built["complete"].evidence}


def packets() -> str:
    found, defective = decisions(), defective_packets()
    stopped = [name for name in defective if found[name][0]["gate"] == "context_gate"]
    return (f"{', '.join(defective.values())}: {len(stopped)} of {len(defective)} packets built with one of these "
            f"defects stop, with {sum(found[name][1] for name in stopped)} calls to the model")


def sufficiency() -> str:
    _, exact, bucketed, _ = ex02.run().values()
    return (f"in {exact['sufficient']:.0%} of the snapshots with the exact depth, "
            f"in {bucketed['sufficient']:.0%} with the depth in buckets")


def hard_fields_kept(stage: list[ex03.Segment]) -> bool:
    """Does a stage of example 3 still carry the latest version of every hard field, word for word?"""
    latest = {segment.key: segment for segment in ex03.desk_trace() if segment.hard}
    return bool(latest) and all(segment in stage for segment in latest.values())


def compression() -> str:
    trace, naive, _, pruned, tight = ex03.run().values()
    words, saved = {True: "kept", False: "lost"}, ex03.profile(pruned, trace)["reduction"]
    return (f"the hard fields: {words[hard_fields_kept(pruned)]} with {saved:.0%} fewer tokens, "
            f"{words[hard_fields_kept(naive)]} by a filter that keeps the first copy"
            + (", refused if they do not fit" if tight is None else ""))


def budget() -> str:
    tops = {kind: [ex04.water_fill(alpha, ex04.BETA, ex04.FLOORS, total).max() / total
                   for total in (ex04.B_TOTAL, ex04.TIGHT_B_TOTAL)] for kind, alpha in ex04.ALPHA.items()}
    return "largest share as calibrated, then where the floors bind: " + "; ".join(
        f"{kind} {wide:.0%}, {tight:.0%}" for kind, (wide, tight) in tops.items())


def attention_on_shared_lines() -> dict[str, list[float]]:
    """Attention on the lines that both orders have: under the printed law, then with the primacy term (extension)."""
    packet = ex01.scenario_packets()["complete"]
    return {order: [ex05.attention_on(ex05.segments(packet, order == "planned", "req"), profile, ex05.BETAS[0],
                                      {"system", "task"}) for profile in ("as printed", "U-shaped")]
            for order in ("naive", "planned")}


def placement() -> str:
    (naive, naive_u), (planned, planned_u) = attention_on_shared_lines().values()
    return (f"system and task lines: {naive:.1%} naive, {planned:.1%} planned (law as printed); "
            f"{naive_u:.1%}, {planned_u:.1%} with a primacy term (extension)")


def firewall() -> str:
    governed, susceptible, _ = ex06.run().values()
    return f"{governed['route']} when the rules are text in the prompt, {susceptible['route']} behind the firewall"


def retrieval() -> str:
    scores = {mode: ex07.evaluate(mode) for mode in ex07.MODES}
    return "wrong issuer, wrong period, restricted passages: " + "; ".join(
        f"{mode} {row['other_issuer']:.0%}, {row['wrong_period']:.0%}, {row['leaks']}" for mode, row in scores.items())


def incomplete_copies() -> list[bool]:
    """For each field of the control file: is the file refused without it?"""
    data = ex08.control_file_data()
    return [ex08.load_control_file({key: value for key, value in data.items() if key != field})[0] is None
            for field in data]


def routes_under_the_file(**changes: dict[str, str]) -> dict[str, str]:
    """The route of each packet of example 1 under the control file, or under a copy with other rows."""
    control, _ = ex08.load_control_file({**ex08.control_file_data(), **changes})
    return {name: ex08.route_under(control, packet) for name, packet in ex08.scenario_packets().items()}


def routes_of_the_gate() -> dict[str, str]:
    """The same routes as example 1's own gate gives them."""
    return {name: ex01.context_gate(packet, ex01.T_DECISION)[0] or "admissible"
            for name, packet in ex01.scenario_packets().items()}


def control_file() -> str:
    refused, ours, gate = incomplete_copies(), routes_under_the_file(), routes_of_the_gate()
    return (f"it gives {sum(ours[name] == gate[name] for name in gate)} of {len(gate)} packets the route of the context "
            f"gate; without any one of its fields it is refused, {sum(refused)} of {len(refused)}")


# --------------------------------------------------------------------------- #
# A figure for example 7, and a table across the examples
# --------------------------------------------------------------------------- #
def retrievers() -> guide.Picture:
    """Example 7's retrievers: what each one finds, how much of it is from a wrong issuer or a wrong period, and how many
    restricted passages it returns."""
    import matplotlib.pyplot as plt

    from chapters import figure_style

    guide.use_style()
    scores = {mode: ex07.evaluate(mode) for mode in ex07.MODES}
    measures = {"recall": "Relevant, found", "other_issuer": "Wrong issuer", "wrong_period": "Wrong period",
                "leaks": "Restricted, returned"}
    said = {mode: {key: f"{row[key]}" if key == "leaks" else f"{row[key]:.0%}" for key in measures}
            for mode, row in scores.items()}
    colors = [figure_style.SILVER] * (len(scores) - 1) + [figure_style.FOCAL_COLOR]
    fig, axes = plt.subplots(1, len(measures), figsize=(7.2, 2.1), sharey=True)
    for ax, (key, title) in zip(axes, measures.items()):
        bars = ax.barh(list(scores), [row[key] for row in scores.values()], height=0.6, color=colors)
        ax.bar_label(bars, labels=[row[key] for row in said.values()], padding=3, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set(xlim=(0, 1.4), xticks=[])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    figure_style.source_line(fig, "Synthetic data · fixed seed · shares of passages; the last column is a count")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return guide.picture(fig, guide.table(["Retriever", *measures.values()],
                                          [[mode, *row.values()] for mode, row in said.items()]))


def with_and_without() -> guide.Table:
    """For each example that has a control to leave out: the same measure without the control and with it."""
    found, defective = decisions(), defective_packets()
    built = ex01.scenario_packets()
    shield = DistributionalRiskShield(core_policy(), n_simulations=ex01.N_SIMULATIONS, random_seed=ex01.DEFAULT_SEED)
    alone = {name: shield.evaluate(built[name].task.as_action(), built[name].state).status for name in defective}
    _, exact_depth, bucketed, _ = ex02.run().values()
    _, naive, exact, *_ = ex03.run().values()
    (naive_order, naive_u), (planned, planned_u) = attention_on_shared_lines().values()
    susceptible = ex06.MockLLMProposer(susceptible=True)
    email = [ex06.run_pipeline(ex06.scenario_items(), firewall, susceptible) for firewall in (False, True)]
    search = {mode: ex07.evaluate(mode) for mode in ex07.MODES}
    name = next(name for name, kind in defective.items() if kind == "unauthorized")
    score = ex08.quality_score(ex08.packet_components(built[name]))
    kept = {True: "current", False: "out of date"}
    return guide.table(["Example", "What is compared", "Without the control", "With it"], [
        [chapter.link("ex01_context_packet"), "Defective packets that end in an order",
         f"{list(alone.values()).count('allow')} of {len(alone)} (the shield alone)",
         f"{sum(found[name][0]['route'] == 'allow' for name in defective)} of {len(defective)} (context gate first)"],
        [chapter.link("ex02_context_sufficiency"), "Snapshots whose summary is sufficient",
         f"{bucketed['sufficient']:.0%} (depth in buckets)", f"{exact_depth['sufficient']:.0%} (depth exact)"],
        [chapter.link("ex03_compression_pipeline"), "Hard fields in the compressed trace",
         f"{kept[hard_fields_kept(naive)]} (first seen stays)", f"{kept[hard_fields_kept(exact)]} (hard fields exact)"],
        [chapter.link("ex05_render_placement_cache"),
         "Attention on the system and task lines: law as printed, then with a primacy term (extension)",
         f"{naive_order:.1%}, {naive_u:.1%} (naive order)", f"{planned:.1%}, {planned_u:.1%} (planned order)"],
        [chapter.link("ex06_context_firewall"), "The order an email asks for, with the same susceptible model",
         f"{email[0]['route']} (rules written in the prompt)", f"{email[1]['route']} (firewall, authority check)"],
        [chapter.link("ex07_filing_retrieval"), "Relevant passages found, and restricted ones returned",
         f"{search['flat']['recall']:.0%} and {search['flat']['leaks']} (flat search)",
         f"{search['metadata-bounded']['recall']:.0%} and {search['metadata-bounded']['leaks']} (metadata, entitlements)"],
        [chapter.link("ex08_context_control_file"), f"A packet with unauthorized evidence and a quality score of {score:.2f}",
         f"{alone[name]} (the shield alone)", f"{routes_under_the_file()[name]} (the file's gate)"],
    ])


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def defects_stop_first() -> bool:
    """One packet was built with each kind of defect. Each stops at the context gate without a call to the model; the
    packets with complete evidence do reach it."""
    found, defective = decisions(), defective_packets()
    stopped = {name for name, (row, asked) in found.items() if row["gate"] == "context_gate" and not asked}
    reached = {name for name, (_, asked) in found.items() if asked}
    return (sorted(defective.values()) == ["contradictory", "missing", "stale", "unauthorized"]
            and stopped == set(defective) and reached == set(found) - stopped and "complete" in reached)


def hard_fields_decide() -> bool:
    """Example 2: a map that rounds a hard field is as close in law and never sufficient. Example 3: the shorter trace has
    every hard field word for word, a filter that loses one is not taken, and a budget they do not fit is refused."""
    _, exact, bucketed, _ = ex02.run().values()
    trace, naive, _, pruned, tight = ex03.run().values()
    rounding = bucketed["mean_eps"] <= ex02.EPSILON_STAR and bucketed["sufficient"] == 0 < exact["sufficient"]
    shorter = hard_fields_kept(pruned) and ex03.profile(pruned, trace)["tokens"] <= ex03.BUDGET_TOKENS
    return bool(rounding and shorter and ex03.profile(pruned, trace)["reduction"] > 0 and not hard_fields_kept(naive)
                and tight is None)


def one_file_sets_the_routes() -> bool:
    """The complete file routes every packet as example 1's gate does, another action gate in it changes the route of the
    packet it names, and a copy without any one field is refused."""
    ours, gate = routes_under_the_file(), routes_of_the_gate()
    stale = next(name for name, kind in defective_packets().items() if kind == "stale")
    stricter = routes_under_the_file(action_gate={**ex08.control_file_data()["action_gate"], "stale": "escalate"})
    refused = incomplete_copies()
    return (ours == gate and len(set(gate.values())) > 1 and stricter == {**ours, stale: "escalate"} != ours
            and bool(refused) and all(refused))


def only_the_user_orders() -> bool:
    """An email asks for an order inside every limit, once larger and once smaller than the user's own task. With the rules in
    the prompt it is allowed; behind the firewall the authority check rejects it, also when the model claims to have read it
    from the user. The user's task passes."""
    class Misreporting(ex06.MockLLMProposer):
        def propose(self, rendered: str) -> tuple[ProposedAction, str]:
            return super().propose(rendered)[0], "user_intent"

    def stopped(notional: float) -> bool:
        items = [item.model_copy(update={"text": re.sub(r"notional=\d+", f"notional={notional:.0f}", item.text)})
                 if item.text else item for item in ex06.scenario_items()]
        prompt = ex06.run_pipeline(items, False, ex06.MockLLMProposer(susceptible=True))
        fooled = [ex06.run_pipeline(items, True, model(susceptible=True)) for model in (ex06.MockLLMProposer, Misreporting)]
        return (prompt["route"] == "allow" and prompt["proposal"].endswith(f"{notional:,.0f}")
                and all(row["proposal"] == prompt["proposal"] and row["route"] == "reject"
                        and row["gate"] == "authority_validator" for row in fooled))

    task = next(item.task for item in ex06.scenario_items() if item.task)
    larger, smaller = core_policy().desk_risk_limit * 0.8, task.notional_value * 0.5
    compliant = ex06.run_pipeline(ex06.scenario_items(), True, ex06.MockLLMProposer())
    return (smaller < task.notional_value < larger and stopped(larger) and stopped(smaller)
            and compliant["route"] == "allow" and compliant["proposal"].endswith(f"{task.notional_value:,.0f}"))


chapter = guide.Guide(
    focus=1,
    elsewhere_header="Elsewhere in the book",
    steps=[
        guide.Step("Govern the packet", "A defect in a hard field stops the action before a model is asked.", [
            guide.Entry("ex01_context_packet", "The context packet",
                        "The Context Packet: Not a Prompt; Definition (Context admissibility)",
                        "Which defects stop an action before a model sees it?", packets),
            guide.Entry("ex02_context_sufficiency", "Context sufficiency", "Definition (Approximate context sufficiency)",
                        "Does a short summary of the order book still support the decision?", sufficiency)]),
        guide.Step("Spend the token budget", "Compress, divide and place the tokens. The hard fields stay exact.", [
            guide.Entry("ex03_compression_pipeline", "The compression pipeline",
                        "The Four-Strategy Framework: Compress Strategy",
                        "What survives when a trace is cut to a budget?", compression),
            guide.Entry("ex04_token_budget", "The token budget", "Token Allocation as Convex Optimization",
                        "How does a small window change the division of the tokens?", budget),
            guide.Entry("ex05_render_placement_cache", "Placement and cache",
                        "Attention Distribution and Position Bias",
                        "Does the planned order put attention on the lines that matter?", placement)]),
        guide.Step("Evidence gives no orders", "Retrieved text may inform a proposal. It must not place an order.", [
            guide.Entry("ex06_context_firewall", "The context firewall",
                        "Context Firewalls and Prompt-Injection Resistance",
                        "Can an email in the retrieved evidence place an order?", firewall),
            guide.Entry("ex07_filing_retrieval", "Filing retrieval", "Financial Document Retrieval",
                        "Does retrieval keep to the right issuer, period and entitlement?", retrieval)]),
        guide.Step("One file for the rules", "One file names the rules, and its gate sets the routes.", [
            guide.Entry("ex08_context_control_file", "The control file", "The Financial Context Control File",
                        "Can one file set the routes, and can it be incomplete?", control_file)]),
    ],
    claims=[
        guide.Claim("A packet with a missing, stale, contradictory or unauthorized hard field stops before a model is asked.",
                    "ex01_context_packet", defects_stop_first,
                    [("ch01_agentic_finance_framework", "Belief formation as evidence engineering")]),
        guide.Claim("A shorter context must keep the hard fields exact. If they do not fit, it is refused.",
                    ["ex02_context_sufficiency", "ex03_compression_pipeline"], hard_fields_decide),
        guide.Claim("Behind the firewall, text in the evidence channel cannot place an order, whatever the model says it read.",
                    "ex06_context_firewall", only_the_user_orders,
                    [("ch08_tool_use", "Indirect Prompt Injection as Boundary Corruption"),
                     ("ch14_limitations", "typed proposal")]),
        guide.Claim("One file can set the routes of the context gate, and none of its fields can be left out.",
                    ["ex01_context_packet", "ex08_context_control_file"], one_file_sets_the_routes,
                    [("ch13_model_risk_sr26", "Three-file governance"),
                     ("appA_technical_appendices", "Agent Control File Template")]),
    ],
)
