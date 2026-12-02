"""Write the guide of the three main notebooks: the map, the at-a-glance table, the part leads and the close.

    .venv/bin/python notebooks/guide/make_guide.py

The guide is made of markdown cells, all with an id that starts with "guide-", and of the pictures in this folder.
Nothing else in a notebook is touched: without those cells, it is the file it was before. The section names come from
the notebooks' headings. The numbers come from the outputs stored in the notebooks and from the logs in data/. The
sentences around them are written here: `expect` checks the decisions they describe, and the script stops when one of
them went another way.

tests/test_main_notebooks.py fails when the notebooks or the pictures are not what this script gives today.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Sequence, Tuple

GUIDE = Path(__file__).resolve().parent
NOTEBOOKS = GUIDE.parent
REPO = NOTEBOOKS.parent
for entry in (REPO, GUIDE):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import guide_pictures as pictures  # noqa: E402  (this folder)

ALL, NEGOTIATOR, RAG = "all-examples", "agent-negotiator", "agentic-rag"
FILES = {
    ALL: "Agentic_Finance_Giant_Distributional_Shield_All_Examples.ipynb",
    NEGOTIATOR: "Agentic_Finance_Giant_Distributional_Shield_Agent_Negotiator.ipynb",
    RAG: "Agentic_Finance_Agentic_RAG_Distributional_Shield.ipynb",
}
NAMES = {ALL: "All examples", NEGOTIATOR: "Agent negotiator", RAG: "Agentic RAG"}
# The five logs the RAG notebook is built on.
LOGS = {
    "audit": "agentic_finance_giant_notebook_audit_log.csv",
    "committee": "agentic_finance_multiagent_decision_log.csv",
    "votes": "agentic_finance_multiagent_opinion_log.csv",
    "negotiated": "agentic_finance_agent_negotiator_shield_outcomes.csv",
    "offers": "agentic_finance_agent_negotiator_shield_offers.csv",
}
# The section that makes each scenario set of the audit log; section 20 puts them together.
SECTION_OF = {
    "core_examples": 7, "mock_llm_examples": 8, "schema_validation": 9, "soft_escalation_policy": 10,
    "institutional_checks": 11, "buy_vs_sell": 12, "option_delta": 13, "multi_asset_examples": 14, "dv01_checks": 15,
    "basket_rebalance": 16, "stress_regimes": 17,
}
OUTCOMES = {"answer": "answered", "allow": "allowed", "escalate": "escalated", "reject": "rejected"}
MALFORMED = ("schema_reject", "state_reject")       # refused before the shield sees it
STRICTNESS = {"allow": 0, "escalate": 1, "reject": 2}
Log = List[Dict[str, str]]


# --- reading ----------------------------------------------------------------------------------------------------

def expect(holds: bool, sentence: str) -> None:
    """Something the guide says, which the data has to bear out."""
    if not holds:
        raise ValueError(f"the guide says what no longer holds: {sentence}")


def read_notebook(key: str) -> dict:
    return json.loads((NOTEBOOKS / FILES[key]).read_text(encoding="utf-8"))


def serialise(notebook: dict) -> bytes:
    """The bytes Jupyter writes, so a cell that did not change does not show up in a diff."""
    return (json.dumps(notebook, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def without_guide(notebook: dict) -> dict:
    return {**notebook, "cells": [cell for cell in notebook["cells"] if not cell["id"].startswith("guide-")]}


def headings(notebook: dict) -> Dict[int, str]:
    """Section number to heading, such as "7. Core examples: allow, reject, escalate, fail closed"."""
    matches = (re.match(r"## ((\d+)\. .+)", "".join(cell["source"])) for cell in notebook["cells"]
               if cell["cell_type"] == "markdown")
    return {int(match.group(2)): match.group(1).strip() for match in matches if match}


def code_cells(notebook: dict, section: int) -> List[dict]:
    """The code cells between the heading of a section and the next one."""
    current, found = 0, []
    for cell in notebook["cells"]:
        match = re.match(r"## (\d+)\. ", "".join(cell["source"]))
        if cell["cell_type"] == "markdown":
            current = int(match.group(1)) if match else current
        elif current == section:
            found.append(cell)
    return found


def printed(notebook: dict, section: int) -> str:
    return "".join("".join(output["text"]) for cell in code_cells(notebook, section) for output in cell["outputs"]
                   if output["output_type"] == "stream")


class _Table(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: List[List[str]] = []
        self.in_cell = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "tr":
            self.rows.append([])
        self.in_cell = tag in ("td", "th")
        if self.in_cell:
            self.rows[-1].append("")

    def handle_endtag(self, tag: str) -> None:
        self.in_cell = False

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.rows[-1][-1] += data


def displayed(notebook: dict, section: int) -> List[Log]:
    """Every table a section displays, as rows of column name to text."""
    tables = []
    for cell in code_cells(notebook, section):
        for output in cell["outputs"]:
            if "text/html" in output.get("data", {}):
                parser = _Table()
                parser.feed("".join(output["data"]["text/html"]))
                header = parser.rows[0][1:]
                tables.append([dict(zip(header, row[1:])) for row in parser.rows[1:]])
    return tables


def log(name: str) -> Log:
    with open(REPO / "data" / LOGS.get(name, f"{name}.csv"), encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def decisions(section: int) -> Log:
    """The logged decisions of a section, in order."""
    if section in (21, 24):
        return log("committee" if section == 21 else "negotiated")
    return [row for row in log("audit") if SECTION_OF[row["scenario_set"]] == section]


def status_of(row: Dict[str, str]) -> str:
    return row.get("final_status") or row["status"]


def one(rows: Log, size: str = "", **values: str) -> Dict[str, str]:
    """The row with these values and this notional value, as the guide writes it; there has to be exactly one."""
    found = [row for row in rows if all(row[name] == value for name, value in values.items())
             and (not size or amount(row["notional_value"]) == size)]
    expect(len(found) == 1, f"one row with {values} {size}")
    return found[0]


# No dollar sign in front of an amount: Jupyter and GitHub read the text between two of them as mathematics.

def amount(value: str | float) -> str:
    """800k for 800000 and 5m for 5000000, the way the notebooks write sizes."""
    number = round(float(value))
    return f"{number / 1_000_000:.3g}m" if number >= 1_000_000 else f"{number / 1_000:.3g}k"


def dollars(value: str | float) -> str:
    return f"{float(value):,.0f}"


def percent(value: str | float) -> str:
    return f"{float(value):.2%}"


def counted(statuses: Sequence[str]) -> str:
    """"4 allowed, 2 escalated, 11 rejected", without the kinds that do not occur."""
    count = Counter(statuses)
    expect(set(count) <= set(OUTCOMES), f"no other status than {sorted(OUTCOMES)}")
    return ", ".join(f"{count[status]} {word}" for status, word in OUTCOMES.items() if count[status])


# --- the results, one function per part -------------------------------------------------------------------------

def baseline_result(notebook: dict) -> str:
    orders = re.findall(r"(EXECUTED|BLOCKED): BUY (\w+) for \$([\d,]+)(?:\n   Reason: (.+))?", printed(notebook, 3))
    stopped = {symbol: (size.replace(",", ""), reason) for verdict, symbol, size, reason in orders
               if verdict == "BLOCKED"}
    expect(sorted(stopped) == ["GME", "TSLA"] and "is restricted" in stopped["GME"][1]
           and "exceeds desk limit" in stopped["TSLA"][1], "the baseline stops a restricted and an oversized order")
    return (f"{len(stopped)} of {len(orders)} orders are stopped: TSLA {amount(stopped['TSLA'][0])} is over the "
            "notional limit, GME is restricted. Nothing looks at the portfolio.")


def policy(notebook: dict) -> dict:
    return json.loads(printed(notebook, 6))


def shield_result(notebook: dict) -> str:
    limits, holding = policy(notebook), displayed(notebook, 6)[0][0]
    value = float(holding["current_exposure"].replace(",", "")) / float(holding["portfolio_weight"])
    return (f"By its simulated loss with the order in it. The limits for a portfolio of {amount(value)}: VaR "
            f"{dollars(limits['max_var_95'])}, CVaR {dollars(limits['max_cvar_95'])}, and a "
            f"{limits['max_probability_loss_exceeds_limit']:.0%} chance of losing more than "
            f"{dollars(limits['loss_limit'])}.")


def tsla(notebook: dict) -> Dict[str, str]:
    """The order the notebook returns to: within every static limit, and still too risky."""
    row, limits = one(decisions(7), symbol="TSLA", side="BUY", size="800k"), policy(notebook)
    expect(row["status"] == "reject" and row["reason"].startswith("Tail-loss probability"), "TSLA fails on its tail")
    static = {"notional_value": "desk_risk_limit", "Max_symbol_weight_after": "max_symbol_weight",
              "Gross_exposure_multiple_after": "max_gross_exposure_multiple", "Trade_ADV_fraction": "max_adv_fraction"}
    expect(row["symbol"] not in limits["restricted_list"]
           and all(float(row[column]) <= limits[limit] for column, limit in static.items()),
           "TSLA 800k is within every static limit")
    return row


def softer_tsla(notebook: dict) -> Dict[str, str]:
    """The same order under the policy of section 10."""
    row = one(decisions(10), symbol="TSLA", side="BUY", size="800k")
    expect(row["status"] == "escalate" and row["reason"].startswith("CVaR")
           and float(row["Loss_limit"]) > float(tsla(notebook)["Loss_limit"]),
           "a policy with a higher loss limit escalates TSLA 800k")
    return row


def thin_credit(notebook: dict) -> Dict[str, str]:
    """The order of section 11 that is large only for the trading volume assumed there."""
    row, limit = one(decisions(11), symbol="HY_CDS"), policy(notebook)["max_adv_fraction"]
    source = "".join("".join(cell["source"]) for cell in code_cells(notebook, 6))
    usual = float(re.search(r'adv_notional = \{[^}]*"HY_CDS": ([\d_.]+)', source).group(1))
    expect(row["status"] == "escalate" and row["reason"].startswith("Trade consumes")
           and float(row["notional_value"]) / usual <= limit < float(row["Trade_ADV_fraction"]),
           "HY_CDS escalates in section 11 because its market is thinner than in section 6")
    return row


def verdict_result(notebook: dict) -> str:
    rows = [row for section in (7, 8, 10, 11) for row in decisions(section)]
    malformed = decisions(9)
    expect(all(row["status"] in MALFORMED for row in malformed), "section 9 is malformed input")
    expect([row for row in rows if row["status"] == "escalate"] == [softer_tsla(notebook), thin_credit(notebook)],
           "both escalations come from other settings than those of section 6")
    limit = policy(notebook)["max_probability_loss_exceeds_limit"]
    return (f"{len(rows)} decisions: {counted([row['status'] for row in rows])}. TSLA 800k passes every static rule "
            f"and is rejected for a {percent(tsla(notebook)['P_loss_gt_limit'])} tail-loss probability (limit "
            f"{limit:.0%}). Both escalations need other settings: a higher loss limit (section 10) and a thinner "
            f"market (section 11). {len(malformed)} malformed inputs never reach the shield.")


def instrument_result(notebook: dict) -> str:
    stock, option = (one(decisions(13), symbol="NVDA", size="600k", asset_class=kind) for kind in ("equity", "option"))
    expect((stock["status"], option["status"]) == ("reject", "allow"), "NVDA is rejected as stock, not as an option")
    others, rates, basket = decisions(14), decisions(15), decisions(16)
    expect({row["status"] for row in others + basket} == {"allow"}, "sections 14 and 16 allow everything")
    rates = sorted(rates, key=lambda row: abs(float(row["dv01_after"])))
    expect([row["status"] for row in rates] == ["allow", "escalate"], "the larger of two DV01 orders escalates")
    return (f"NVDA 600k is rejected as stock ({percent(stock['P_loss_gt_limit'])} tail-loss probability) and allowed "
            f"as an option ({percent(option['P_loss_gt_limit'])}). All {len(others)} FX, credit, rates and commodity "
            f"orders and all {len(basket)} legs of the basket pass. Under a separate DV01 check, the larger of "
            f"{len(rates)} orders escalates.")


def regimes() -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """One order under normal covariance, four times that covariance, and heavy tails."""
    rows = decisions(17)
    expect([row["regime"] for row in rows] == ["normal_covariance", "crisis_4x_covariance", "student_t_df4"],
           "the regimes of section 17")
    expect(len({(row["symbol"], row["side"], row["notional_value"]) for row in rows}) == 1, "section 17 has one order")
    expect([row["status"] for row in rows] == ["allow", "reject", "allow"], "only the crisis regime rejects it")
    normal, crisis, heavy = rows
    expect(float(heavy["VaR_95"]) < float(normal["VaR_95"]) and float(heavy["CVaR_95"]) > float(normal["CVaR_95"]),
           "heavy tails lower VaR and raise CVaR")
    before = [row for row in log("audit") if row["Distribution"] and row not in rows]
    expect({(row["Distribution"], float(row["Stress_multiplier"])) for row in before} == {("normal", 1.0)},
           "every simulation before section 17 has normal returns and one covariance matrix")
    return normal, crisis, heavy


def stress_result(notebook: dict) -> str:
    normal, crisis, heavy = regimes()
    return (f"{normal['symbol']} {amount(normal['notional_value'])} is allowed at normal covariance "
            f"({percent(normal['P_loss_gt_limit'])} tail-loss probability) and rejected at four times that covariance "
            f"({percent(crisis['P_loss_gt_limit'])}). With heavy tails it stays allowed: VaR falls from "
            f"{dollars(normal['VaR_95'])} to {dollars(heavy['VaR_95'])}, and CVaR rises from "
            f"{dollars(normal['CVaR_95'])} to {dollars(heavy['CVaR_95'])}.")


def record_result(notebook: dict) -> str:
    rows = log("audit")
    expect(all(row["status"] and row["reason"] for row in rows), "every audit row has a status and a reason")
    judged = [row["status"] for row in rows if row["status"] not in MALFORMED]
    return (f"One table of {len(rows)} decisions, each with its status and its reason: {counted(judged)}, and "
            f"{len(rows) - len(judged)} refused as malformed.")


def never_overruled(rows: Log) -> None:
    """The shield's status is its verdict on the order as finally submitted, which may be smaller than the one asked."""
    expect(all(STRICTNESS[row["final_status"]] >= STRICTNESS[row["shield_status"]] for row in rows),
           "no final status is weaker than the shield's")


def committee_result(notebook: dict) -> str:
    rows = log("committee")
    never_overruled(rows)
    expect(len(log("votes")) == 4 * len(rows), "four agents vote on each order")
    nvda = one(rows, symbol="NVDA")
    asking = [vote["role"] for vote in log("votes")
              if vote["committee_id"] == nvda["committee_id"] and vote["vote"] != "support"]
    expect((nvda["shield_status"], nvda["final_status"], len(asking)) == ("allow", "escalate", 1),
           "one agent escalates an NVDA order that the shield allows")
    return (f"{len(rows)} orders: {counted([row['final_status'] for row in rows])}. The shield allows NVDA "
            f"{amount(nvda['notional_value'])}; the {asking[0]} agent asks for a person, so it escalates.")


def as_asked(row: Dict[str, str]) -> str:
    """The shield's verdict on a negotiated order before anyone changed it, from the offers of the first round."""
    asked, size = (float(row[name]) for name in ("original_notional_value", "negotiated_notional_value"))
    offers = [offer for offer in log("offers") if offer["session_id"] == row["session_id"]]
    first = [offer for offer in offers if offer["round_index"] == offers[0]["round_index"]
             and offer["agent_name"] == "DistributionalRiskNegotiator"]
    if not first:
        expect("is restricted" in row["shield_reason"], "only a restricted symbol never gets to the risk negotiator")
        return row["shield_status"]
    verdict = first[0]["diagnostic_original_shield_status"]
    expect(size < asked if verdict else (size, row["shield_status"]) == (asked, "allow"),
           "an order is cut exactly when the shield does not allow it as asked")
    return verdict or "allow"


def negotiator_result(notebook: dict) -> str:
    rows = log("negotiated")
    never_overruled(rows)
    refused = [row for row in rows if as_asked(row) == "reject"]
    expect([(row["symbol"], row["final_status"]) for row in refused]
           == [("NVDA", "escalate"), ("TSLA", "escalate"), ("GME", "reject"), ("HY_CDS", "allow")],
           "of the orders refused as asked, HY_CDS passes, NVDA and TSLA need a person, and GME is rejected")
    expect({row["final_status"] for row in rows if row not in refused} == {"allow"}, "the other orders are allowed")
    _, _, restricted, credit = refused
    expect(float(restricted["negotiated_notional_value"]) == 0, "no size of GME is left")
    return (f"The shield refuses {len(refused)} of {len(rows)} orders as asked. HY_CDS is cut from "
            f"{amount(credit['original_notional_value'])} to {amount(credit['negotiated_notional_value'])} and "
            "allowed. NVDA and TSLA are cut and still need a person. No size of GME is admissible.")


def corpus_result(notebook: dict) -> str:
    sources = Counter(row["source_file"] for row in log("agentic_rag_corpus"))
    notes = sources.pop("inline_policy_docs")
    expect(set(sources) == set(LOGS.values()), "the corpus comes from the five logs and the policy notes")
    return (f"{sum(sources.values()) + notes} documents: {sum(sources.values())} rows from the shield's {len(sources)} "
            f"logs and {notes} policy notes.")


def evidence_rule(notebook: dict) -> Tuple[str, str]:
    """The lowest retrieval score and the number of kinds of source that count as evidence, from the code."""
    source = "".join("".join(cell["source"]) for cell in code_cells(notebook, 4))
    return (re.search(r"^WEAK_SCORE_THRESHOLD = ([\d.]+)$", source, re.MULTILINE).group(1),
            re.search(r"weak_evidence = top_score < WEAK_SCORE_THRESHOLD or source_diversity < (\d+)", source).group(1))


def fixed_answers_come_first(notebook: dict) -> None:
    source = "".join("".join(cell["source"]) for cell in code_cells(notebook, 4))
    places = [source.find(line) for line in (
        "if question_symbols:", 'if "PYDANTIC" in q_upper or "TYPED" in q_upper:',
        'if "AUDIT" in q_upper or "GOVERNANCE" in q_upper or "CONTROLS" in q_upper:')]
    places.append(source.rfind("if weak_evidence:"))
    expect(-1 not in places and places == sorted(places),
           "without a trade, questions on typing, audit and governance are answered before the evidence is looked at")


def review_result(notebook: dict) -> str:
    score, kinds = evidence_rule(notebook)
    fixed_answers_come_first(notebook)
    return ("A question about a trade is answered from the logged decisions on that symbol. It escalates when the best "
            f"retrieval score is under {score}, fewer than {kinds} kinds of source turn up, or the decisions do not "
            "cover it or disagree. Without a trade, a question on typing, audit or governance gets a fixed answer, "
            "whatever the evidence; any other escalates when the evidence is weak.")


def questions(notebook: dict) -> Log:
    """The six logged questions and the ad hoc one of section 6, which only the stored outputs hold."""
    asked = re.search(r'^question = "(.+)"$', "".join(code_cells(notebook, 6)[0]["source"]), re.MULTILINE).group(1)
    _, reviewers, answers = displayed(notebook, 6)
    score = re.search(r"score ([\d.]+);", reviewers[0]["reason"]).group(1)
    return log("agentic_rag_answer_log") + [{**answers[0], "user_question": asked, "top_score": score}]


def answers_result(notebook: dict) -> str:
    rows = questions(notebook)
    expect(len(rows) == 6 + 1, "there are six prepared questions and one more")
    return (f"{len(rows)} questions: {counted([row['final_status'] for row in rows])}. What was decided about a trade "
            "comes back unchanged.")


# --- the parts --------------------------------------------------------------------------------------------------

class Part(NamedTuple):
    letter: str
    title: str
    idea: str                       # for the map
    sections: Dict[int, str]        # number to the short name on the pictures, made of words of the heading
    question: str
    lead: str                       # what the part does and how it follows from the one before
    result: Callable[[dict], str]


SHIELD_PARTS = [
    Part("A", "Contracts and a baseline", "The order, and the simplest gate.",
         {1: "Typed contracts", 2: "Synthetic market", 3: "Deterministic baseline"},
         "What do static rules catch on their own?",
         "The notebook starts with the order an agent may propose and the market it is judged in. The simplest gate "
         "comes first: a restricted list and a limit on size.",
         baseline_result),
    Part("B", "The distributional shield", "The gate that looks at the portfolio.",
         {4: "Distributional risk shield", 5: "Audit and execution routing", 6: "Portfolio and risk policy"},
         "How does the gate judge the whole portfolio, and by which limits?",
         "The baseline never looks at the positions an order adds to. This part builds the gate that does, and sets "
         "the portfolio and the limits that the examples start from.",
         shield_result),
    Part("C", "Allow, escalate, reject", "Which orders pass, wait or stop.",
         {7: "Core examples", 8: "Mock LLM boundary", 9: "Validation, fail-closed", 10: "Soft escalation",
          11: "Concentration and liquidity"},
         "Which orders execute, which wait for a person, which stop?",
         "The gate is complete, so it gets orders: ordinary, too large, restricted, unknown and malformed. Sections 10 "
         "and 11 also try other policies and a thinner market.",
         verdict_result),
    Part("D", "Across instruments", "The same gate for other trades.",
         {12: "Equity: buy versus sell", 13: "Option-delta", 14: "FX, credit, rates, commodity", 15: "DV01 check",
          16: "Basket rebalance"},
         "Does one gate serve other trades than buying a stock?",
         "Part C was mostly about stock purchases. Here the same shield compares a purchase with a sale and a stock "
         "with its option, and meets other asset classes and a basket. A separate DV01 check covers what return "
         "covariance does not express.",
         instrument_result),
    Part("E", "Stress regimes", "The same order, other assumptions.",
         {17: "Stress and heavy tails", 18: "Loss-distribution plots"},
         "Does a verdict survive a change of regime?",
         "Every simulation so far assumed normal returns and one covariance matrix. This part keeps the order fixed "
         "and changes the assumption.",
         stress_result),
    Part("F", "The governance record", "The decisions so far, in one log.",
         {19: "Model-card summary", 20: "Consolidated audit log"},
         "What is left for someone who reviews the decisions?",
         "The decisions of parts C, D and E come together in one log, next to a model card with the shield's rules and "
         "its known limitations.",
         record_result),
    Part("G", "The committee", "Agents vote in front of the gate.",
         {21: "Multi-agent shield", 22: "Multi-agent statement", 23: "Final architecture statement"},
         "What changes when several agents judge the order?",
         "Until now one proposal met one shield. Here four agents vote, a fifth weighs the votes, and the shield keeps "
         "the last word.",
         committee_result),
    Part("H", "The negotiator", "Agents bargain in front of the gate.",
         {24: "Agent negotiator", 25: "Negotiator statement"},
         "Can a refused order be made admissible?",
         "The committee can only vote on an order as it stands. Negotiators may make it smaller or attach conditions, "
         "and the shield checks what they agree on.",
         negotiator_result),
]
RAG_PARTS = [
    Part("A", "The evidence", "The shield’s logs, row by row.",
         {1: "Shield evidence logs", 2: "The RAG corpus"},
         "What may the agent cite?",
         "The shield has already decided and logged why. This part loads those logs and turns every row into a "
         "document that can be quoted.",
         corpus_result),
    Part("B", "Retrieval and review", "Is there enough to answer from?",
         {3: "Retrieval engine", 4: "Agentic review"},
         "How does a question become a grounded answer?",
         "With the evidence in place, the agent looks up the rows that match a question and decides whether they carry "
         "an answer.",
         review_result),
    Part("C", "The answers", "What it says, and what it hands over.",
         {5: "Example query set", 6: "Ad hoc question", 7: "Governance interpretation"},
         "What does it answer, and what does it hand to a person?",
         "The agent now meets six prepared questions and one it has no good evidence for.",
         answers_result),
]
PARTS = {ALL: SHIELD_PARTS[:-1], NEGOTIATOR: SHIELD_PARTS, RAG: RAG_PARTS}

# How a question can end, from the code of section 4 of Agentic RAG, as its map shows it.
RAG_ENDINGS = [
    pictures.Ending("Answered", ["The trade was allowed, a", "fixed answer fits, or the", "evidence is good enough",
                                 "for another question"]),
    pictures.Ending("Rejected", ["The trade was rejected"]),
    pictures.Ending("Escalated", ["The trade was escalated;", "the evidence is weak,", "missing or contradictory",
                                  "and no fixed answer fits;", "or the fixed answer is to", "ask a person"]),
]


def section_range(part: Part) -> str:
    return f"{min(part.sections)}–{max(part.sections)}"


# --- the markdown cells -----------------------------------------------------------------------------------------

CHAPTERS = {
    "1": "ch01_agentic_finance_framework", "7": "ch07_multi_agent", "9": "ch09_context_engineering",
    "11": "ch11_benchmarks_deployment", "15": "ch15_practitioner_playbook",
}


def chapter(number: str) -> str:
    return f"[Chapter {number}](../chapters/{CHAPTERS[number]}/{CHAPTERS[number]}.ipynb)"


def other(key: str) -> str:
    return f"[{NAMES[key]}]({FILES[key]})"


def image(name: str, alt: str) -> str:
    return f'<img src="guide/{name}.png" width="{pictures.WIDTH}" alt="{alt}">'


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    return "\n".join("| " + " | ".join(line) + " |" for line in [header, [":---"] * len(header), *rows])


def part_heading(part: Part) -> str:
    return f"Part {part.letter}. {part.title}"


def front_cell(key: str) -> str:
    gate = ("An agent may propose a trade. It may not execute one. This notebook builds the gate in between, sends it "
            "orders, keeps the record, and then puts ")
    rules = "The market data is synthetic, and the agents are fixed rules: no language model is called."
    text = {
        ALL: f"{gate}a committee of agents in front of it. {rules}",
        NEGOTIATOR: f"{gate}agents in front of it: a committee that votes and negotiators that bargain. {rules} "
                    f"Sections 1–23 are the {other(ALL)} notebook; sections 24–25 are only here.",
        RAG: "The shield has decided; this notebook explains its decisions. It answers a question about a trade from "
             "the shield's own logs, and hands it to a person when the evidence is weak. Questions on typing, audit "
             "and governance get fixed answers. No answer authorizes a trade. The logs come from synthetic market "
             "data, and the agent is text search and fixed rules: no language model is called.",
    }[key]
    return f"# {NAMES[key]}, on one page\n\n{text}\n\n{image(key + '-map', map_alt(key))}"


def glance_cell(key: str, notebook: dict) -> str:
    """Parts and sections are named, not linked: GitHub gives a notebook's headings no address to link to."""
    rows = [[f"**{part.letter}. {part.title}**", section_range(part), part.question, part.result(notebook)]
            for part in PARTS[key]]
    units = "" if key == RAG else "Amounts are in US dollars; VaR and CVaR are at 95% over one day. "
    return ("## At a glance\n\n" + table(["Part", "Sections", "Question", "Result"], rows) +
            f"\n\n{units}The numbers are computed from the outputs stored in this notebook and the logs in "
            "[`data/`](../data/) by [`make_guide.py`](guide/make_guide.py).")


def part_cell(part: Part) -> str:
    return f"# {part_heading(part)}\n\n**{part.question}** {part.lead}\n\nSections {section_range(part)}."


def shield_claims(key: str, notebook: dict) -> List[List[str]]:
    order, (normal, crisis, _) = tsla(notebook), regimes()
    softer_tsla(notebook)
    unknown = [row for section in (7, 8) for row in decisions(section) if "outside the approved" in row["reason"]]
    expect([(row["symbol"], row["status"]) for row in unknown] == [("SHIB", "reject"), ("UNKNOWN", "reject")],
           "an unknown ticker and an unreadable request are rejected")
    agents = [21, 24] if key == NEGOTIATOR else [21]
    judged = [row for section in agents for row in decisions(section)]
    never_overruled(judged)
    expect([row for row in judged if row["final_status"] != row["shield_status"]]
           == [one(log("committee"), symbol="NVDA")], "one decision is stricter than the shield's, in the committee")
    expect(all(float(row["negotiated_notional_value"]) <= float(row["original_notional_value"])
               for row in log("negotiated")), "negotiators never ask for more")
    return [
        ["A well-formed order is not yet a safe one.",
         f"TSLA 800k is valid and within every static limit. It is rejected for a {percent(order['P_loss_gt_limit'])} "
         f"chance of losing more than {dollars(order['Loss_limit'])} (section 7).",
         f"{chapter('1')}, distributional shielding"],
        ["The verdict depends on the policy and the regime, not on the order alone.",
         f"A policy with a higher loss limit escalates the same TSLA order (section 10). {normal['symbol']} "
         f"{amount(normal['notional_value'])} goes from {normal['status']} to {crisis['status']} at four times the "
         "covariance (section 17).",
         f"{chapter('11')}, stress tests"],
        ["What cannot be checked does not execute.",
         f"{len(decisions(9))} malformed inputs are refused (section 9). So are an unknown ticker (section 7) and a "
         "request the parser cannot read (section 8).",
         f"{chapter('9')}, missing fields fail closed"],
        ["A decision leaves a record that can be reviewed.",
         f"{len(log('audit'))} rows with a status and a reason (section 20), and a log of every vote (section 21)" +
         (" and every offer (section 24)." if key == NEGOTIATOR else "."),
         f"{chapter('15')}, audit logging and replay"],
        ["Agents cannot overrule the shield.",
         f"In {len(judged)} decisions the final status is never weaker than the shield's verdict on the order as "
         "finally submitted. Once it is stricter: an agent asked for a person (section 21)." +
         (" Negotiators keep the size of an order or cut it (section 24)." if key == NEGOTIATOR else ""),
         f"{chapter('1')}, committees and negotiation; {chapter('7')}, multi-agent architectures"],
    ]


def question_rows(notebook: dict) -> List[List[str]]:
    status = {row["doc_id"]: row["status"] for row in log("agentic_rag_corpus")}
    threshold = evidence_rule(notebook)[0]
    rows = []
    for row in questions(notebook):
        kind, quoted = row["risk_status"], re.search(r"Evidence (\w+):", row["answer"])
        if kind in ("shield_allowed", "distributional_reject", "conditional_acceptance"):
            verdict = status[quoted.group(1)]
            expect(("answer" if verdict == "allow" else verdict) == row["final_status"],
                   "a decision comes back unchanged")
            why = f"The logged decision is {verdict} (`{quoted.group(1)}`)."
        elif kind == "weak_evidence":
            expect(float(row["top_score"]) < float(threshold), "the ad hoc question is under the threshold")
            why = f"The score is under {threshold}."
        elif kind == "rag_fail_closed":
            why = "The fixed answer is no: weak evidence goes to a person."
        else:
            expect(kind in ("conceptual", "governance"), f"every outcome has a sentence, also {kind!r}")
            why = "A fixed answer on the framework, with the rows it cites."
        rows.append([row["user_question"], f"{float(row['top_score']):.2f}", OUTCOMES[row["final_status"]], why])
    return rows


def close_cell(key: str, notebook: dict) -> str:
    expect([len(names) for names in connections().values()] == [3, 5, 5],
           "All examples writes three logs, Agent negotiator five, and Agentic RAG reads five")
    if key == RAG:
        expect(f'DATA_DIR = BASE_DIR if (BASE_DIR / "{LOGS["audit"]}").exists() else BASE_DIR.parent / "data"'
               in "".join("".join(cell["source"]) for cell in notebook["cells"]),
               "Agentic RAG looks for the logs in its own folder, then in data/")
    links = {
        ALL: [f"The {other(NEGOTIATOR)} notebook repeats sections 1–23 and adds the negotiators (24–25).",
              f"The {other(RAG)} notebook answers questions from the logs. It needs all five, and this notebook writes "
              "three: after a run here, run Agent negotiator too."],
        NEGOTIATOR: [f"The {other(RAG)} notebook answers questions from the five logs that this notebook writes.",
                     f"The {other(ALL)} notebook is sections 1–23 without the negotiators."],
        RAG: ["This notebook runs as it is, from the logs in [`data/`](../data/). Once the shield's audit log is in "
              "the folder it runs in, it reads all five logs from there.",
              f"The {other(NEGOTIATOR)} notebook makes the decisions explained here and writes all five logs. "
              f"{other(ALL)} writes three of them: if you have run it in this folder, run Agent negotiator too."],
    }[key] + [
        "The [chapter companions](../chapters/README.md) have a notebook per chapter and map the book's sections to "
        "short examples.",
        "The [execution-spine experiment](../experiments/README.md) compares this kind of gate with three weaker "
        "systems on one fixed packet of proposals, and regenerates the book's headline table.",
        "The library [`agentic_spine`](../agentic_spine/) holds the same contracts and shields for your own code.",
    ]
    if key == RAG:
        evidence = ["About a trade, the agent repeats the logged decision, cites the row it rests on, and escalates "
                    "when the evidence is weak, missing or contradictory. A question on typing, audit or governance "
                    "gets a fixed answer, whatever the evidence.",
                    table(["Question", "Best score", "Outcome", "Why"], question_rows(notebook))]
    else:
        evidence = [table(["Claim", "Evidence here", "Taken up in"], shield_claims(key, notebook)),
                    image(key + "-decisions", decisions_alt(key))]
    return "\n\n".join(["# What this notebook established", *evidence, "## Where to go next",
                        image(key + "-connections", CONNECTIONS_ALT), "\n".join(f"- {link}" for link in links)])


def guide_cells(key: str, notebook: dict) -> Dict[str, str]:
    """Id to text, in order."""
    leads = {f"guide-part-{part.letter.lower()}": part_cell(part) for part in PARTS[key]}
    return {"guide-front": front_cell(key), "guide-glance": glance_cell(key, notebook), **leads,
            "guide-close": close_cell(key, notebook)}


def with_guide(key: str, notebook: dict) -> dict:
    """The notebook with today's guide: front and table above the title, a lead before each part, the close last."""
    original = without_guide(notebook)
    named = headings(original)
    expect([number for part in PARTS[key] for number in part.sections] == sorted(named), "each section is in one part")
    for part in PARTS[key]:
        for number, short in part.sections.items():
            spare = set(re.findall(r"\w+", short.lower())) - set(re.findall(r"\w+", named[number].lower()))
            expect(spare <= {"the", "and"}, f"the short name of section {number} is made of words of its heading")

    new = {name: {"cell_type": "markdown", "id": name, "metadata": {}, "source": text.splitlines(keepends=True)}
           for name, text in guide_cells(key, original).items()}
    lead = {f"## {named[min(part.sections)]}": new[f"guide-part-{part.letter.lower()}"] for part in PARTS[key]}
    cells = [new["guide-front"], new["guide-glance"]]
    for cell in original["cells"]:
        first_line = "".join(cell["source"]).split("\n")[0].strip()
        if cell["cell_type"] == "markdown" and first_line in lead:
            cells.append(lead.pop(first_line))
        cells.append(cell)
    expect(not lead, "every part starts at a section heading")
    return {**original, "cells": cells + [new["guide-close"]]}


# --- the pictures, and their text for readers who do not see them -----------------------------------------------

def map_steps(key: str) -> List[pictures.Step]:
    """The parts in reading order. All examples also shows, dashed, the part that only Agent negotiator has."""
    steps = []
    for part in RAG_PARTS if key == RAG else SHIELD_PARTS:
        here = part in PARTS[key]
        lines = [(str(number), name) for number, name in part.sections.items()] if here else [
            ("", f"Sections {section_range(part)}, in the"), ("", f"{NAMES[NEGOTIATOR]} notebook")]
        steps.append(pictures.Step(part.letter, part.title, part.idea, lines, focal=part.letter == "B",
                                   elsewhere=not here))
    return steps


def map_alt(key: str) -> str:
    parts = [f"{step.letter} {step.title}: " +
             (" " if step.elsewhere else ", ").join(f"{number} {name}".strip() for number, name in step.lines)
             for step in map_steps(key)]
    endings = [f"{ending.title}: {' '.join(ending.lines)}" for ending in RAG_ENDINGS if key == RAG]
    ending = f" How a question can end. {'; '.join(endings)}." if endings else ""
    return f"Map of the notebook. {'; '.join(parts)}.{ending}"


def decision_groups(key: str) -> List[Tuple[str, List[pictures.Section]]]:
    """Per part, the sections that log decisions. Malformed input is a hollow square among the rejected."""
    logged = {*SECTION_OF.values(), 21, 24}
    groups = []
    for part in PARTS[key]:
        members = [pictures.Section(number, name, [
            ("reject", True) if status_of(row) in MALFORMED else (status_of(row), False) for row in decisions(number)])
            for number, name in part.sections.items() if number in logged]
        if members:
            groups.append((part.letter, members))
    return groups


def decisions_alt(key: str) -> str:
    words = {("allow", False): "allowed", ("escalate", False): "escalated", ("reject", False): "rejected",
             ("reject", True): "refused as malformed"}
    sections = []
    for _, members in decision_groups(key):
        for section in members:
            count = Counter(section.marks)
            sections.append(f"{section.number} {section.name}: " +
                            ", ".join(f"{count[mark]} {word}" for mark, word in words.items() if count[mark]))
    return f"Every decision in the logs, by section. {'; '.join(sections)}."


def connections() -> Dict[str, List[str]]:
    """The logs that each notebook writes, and those the RAG notebook reads, as its code says."""
    found = {}
    for key in FILES:
        source = "\n".join("".join(cell["source"]) for cell in read_notebook(key)["cells"]
                           if cell["cell_type"] == "code")
        named = dict(re.findall(r'^(\w+) = "([\w.]+\.csv)"$', source, re.MULTILINE))        # output_csv = "....csv"
        call = ("read_csv" if key == RAG else "to_csv") + r'\((?:DATA_DIR / )?(?:"([\w.]+)"|(\w+))'
        files = {quoted or named.get(variable) for quoted, variable in re.findall(call, source)}
        found[key] = [name for name, file in LOGS.items() if file in files]
    return found


CONNECTIONS_ALT = ("How the three notebooks connect. All examples writes the logs of the shield and the committee. Agent "
                   "negotiator writes the same logs and those of the negotiators. Agentic RAG needs them all.")


def connections_picture(key: str) -> pictures.Canvas:
    logs, count = connections(), {name: len(headings(read_notebook(name))) for name in FILES}
    extra = [name for name in logs[NEGOTIATOR] if name not in logs[ALL]]
    expect(logs[ALL] + extra == logs[NEGOTIATOR] == logs[RAG], "Agentic RAG reads what Agent negotiator writes")
    return pictures.draw_connections(
        ("Writes the logs", "The logs", f"Reads all {len(logs[RAG])}"),
        (pictures.Box(NAMES[ALL], f"Sections 1–{count[ALL]}", key == ALL),
         pictures.Box(NAMES[NEGOTIATOR], f"The same, and {count[ALL] + 1}–{count[NEGOTIATOR]}", key == NEGOTIATOR)),
        (pictures.Box(f"{len(logs[ALL])} files", "Shield and committee"),
         pictures.Box(f"{len(extra)} files", "Negotiators")),
        pictures.Box(NAMES[RAG], f"Sections 1–{count[RAG]}", key == RAG))


def draw_all() -> Dict[str, pictures.Canvas]:
    """File name to drawing, in the house style."""
    def draw() -> Dict[str, pictures.Canvas]:
        drawn = {}
        for key in FILES:
            drawn[f"{key}-map.png"] = pictures.draw_map(
                map_steps(key), "How a question can end", RAG_ENDINGS if key == RAG else ())
            drawn[f"{key}-connections.png"] = connections_picture(key)
            if key != RAG:
                drawn[f"{key}-decisions.png"] = pictures.draw_decisions(
                    "Every decision in the logs", decision_groups(key),
                    ["One square per decision. Hollow: malformed input,", "refused before it reaches the shield."])
        return drawn

    return pictures.in_house_style(draw)


def register_geist() -> None:
    """Geist for this process, or an error, because a silent substitute would change the pictures. The files are read
    afresh: matplotlib's font cache does not notice a font installed after it was written."""
    from matplotlib import font_manager

    files = {Path(path).name: path for path in font_manager.findSystemFonts()}
    for name in ("Geist-Regular.ttf", "Geist-Medium.ttf"):
        if name not in files:
            raise SystemExit(f"Install the static files of the font Geist (Google Fonts) first: {name} is missing")
        font_manager.fontManager.addfont(files[name])


def main() -> None:
    notebooks = {key: serialise(with_guide(key, read_notebook(key))) for key in FILES}
    register_geist()
    drawings = draw_all()
    for canvas in drawings.values():
        canvas.check_fit()
    for name, canvas in drawings.items():
        (GUIDE / name).write_bytes(canvas.png())
    for key, content in notebooks.items():
        (NOTEBOOKS / FILES[key]).write_bytes(content)
    print(f"Wrote the guide of {len(notebooks)} notebooks and {len(drawings)} pictures.")


if __name__ == "__main__":
    main()
