"""The guide of the three main notebooks agrees with the notebooks, and nothing else in them has changed.

The guide is the cells whose id starts with "guide-": a map and a table at the top, a lead where each part begins, and
the close. They are text and pictures, so running a notebook does not update them. The numbers in the tables, the
closes and the pictures are computed here from the stored outputs and from the logs in data/, and no number may be left
over. The sentences around them say how decisions went, and the assertions next to each number hold them to the logs.

The two large notebooks also define the contracts and the shields of agentic_spine/ in cells of their own. They are the
library's, apart from the differences in DIFFERENCES.
"""
from __future__ import annotations

import ast
import csv
import difflib
import hashlib
import json
import re
import struct
from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = REPO / "notebooks"
ALL, NEGOTIATOR, RAG = "all-examples", "agent-negotiator", "agentic-rag"
LARGE = (ALL, NEGOTIATOR)
FILES = {
    ALL: "Agentic_Finance_Giant_Distributional_Shield_All_Examples.ipynb",
    NEGOTIATOR: "Agentic_Finance_Giant_Distributional_Shield_Agent_Negotiator.ipynb",
    RAG: "Agentic_Finance_Agentic_RAG_Distributional_Shield.ipynb",
}
# SHA-256 of each notebook without its guide. The book cites the sections and their outputs. Since v1.0.1: formulas
# stand between dollar signs (all three); the heading of section 7 no longer announces an escalation that the section
# does not have, pandas marks the tables so that dollar amounts are not read as formulas, with the same mark in the
# stored tables, the chains at the top and in section 23 are broken over two lines, because each was wider than the page
# on GitHub, a decision of the distributional shield says when the tail-probability limit was not enforced, and both
# shields refuse a proposal, a portfolio, a policy or parameters that are not valid, as the library's do (the two large
# ones); the cell that chooses the folder of the logs reads data/ unless all five logs are next to the notebook, which
# was then run again (Agentic RAG). A notebook changed on purpose gets a new hash here.
HASHES = {
    ALL: "ea4cc91b05dc135dee6b6ccf30689076a2f92dc8243c17aecefd2782b9f4f083",
    NEGOTIATOR: "7021cddb7f786f5a59df6360c4faafbc2f096be5011c6d2ae2792744b18cae30",
    RAG: "682bfd2b03f8250a8cb2c1d19920bfe15a59ab125af057e8b30239d69c7eaa1f",
}
# The five logs that Agentic RAG reads.
LOGS = {
    "audit": "agentic_finance_giant_notebook_audit_log.csv",
    "committee": "agentic_finance_multiagent_decision_log.csv",
    "votes": "agentic_finance_multiagent_opinion_log.csv",
    "negotiated": "agentic_finance_agent_negotiator_shield_outcomes.csv",
    "offers": "agentic_finance_agent_negotiator_shield_offers.csv",
}
# The section that makes each scenario set of the audit log.
SECTION_OF = {
    "core_examples": 7, "mock_llm_examples": 8, "schema_validation": 9, "soft_escalation_policy": 10,
    "institutional_checks": 11, "buy_vs_sell": 12, "option_delta": 13, "multi_asset_examples": 14, "dv01_checks": 15,
    "basket_rebalance": 16, "stress_regimes": 17,
}
OUTCOMES = {"answer": "answered", "allow": "allowed", "escalate": "escalated", "reject": "rejected"}
MALFORMED = ("schema_reject", "state_reject")
STRICTNESS = {"allow": 0, "escalate": 1, "reject": 2}
WORDS = {3: "three", 5: "five", 6: "six"}


# --- reading ----------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def cells(key: str) -> list:
    return json.loads((NOTEBOOKS / FILES[key]).read_text(encoding="utf-8"))["cells"]


def text(cell: dict) -> str:
    return "".join(cell["source"])


def guide(key: str, name: str) -> str:
    return next(text(cell) for cell in cells(key) if cell["id"] == f"guide-{name}")


def headings(key: str) -> dict:
    found = (re.match(r"## (\d+)\. (.+)", text(cell)) for cell in cells(key) if cell["cell_type"] == "markdown")
    return {int(match.group(1)): match.group(2).strip() for match in found if match}


def code_cells(key: str, section: int) -> list:
    """The code cells between the heading of a section and the next one."""
    current, found = 0, []
    for cell in cells(key):
        if cell["cell_type"] == "markdown":
            match = re.match(r"## (\d+)\. ", text(cell))
            current = int(match.group(1)) if match else current
        elif current == section:
            found.append(cell)
    return found


def code(key: str, section: int) -> str:
    return "\n".join(map(text, code_cells(key, section)))


def printed(key: str, section: int) -> str:
    return "".join("".join(output["text"]) for cell in code_cells(key, section) for output in cell["outputs"]
                   if output["output_type"] == "stream")


class Table(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list = []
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


def displayed(key: str, section: int) -> list:
    """Every table a section displays, as rows of column name to text."""
    tables = []
    for cell in code_cells(key, section):
        for output in cell["outputs"]:
            if "text/html" in output.get("data", {}):
                parser = Table()
                parser.feed("".join(output["data"]["text/html"]))
                tables.append([dict(zip(parser.rows[0][1:], row[1:])) for row in parser.rows[1:]])
    return tables


def log(name: str) -> list:
    with open(REPO / "data" / LOGS.get(name, f"{name}.csv"), encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def decisions(*sections: int) -> list:
    """The logged decisions of these sections, in order."""
    found = []
    for section in sections:
        found += {21: log("committee"), 24: log("negotiated")}.get(section) or [
            row for row in log("audit") if SECTION_OF[row["scenario_set"]] == section]
    return found


def status(row: dict) -> str:
    return row.get("final_status") or row["status"]


def markdown_table(cell: str) -> list:
    return [line.strip("| ").split(" | ") for line in cell.split("\n") if line.startswith("| ")][2:]


# --- how the guide writes numbers -------------------------------------------------------------------------------

def short(value: str | float) -> str:
    """800k for 800000 and 5m for 5000000."""
    number = round(float(value))
    return f"{number / 1_000_000:.3g}m" if number >= 1_000_000 else f"{number / 1_000:.3g}k"


def whole(value: str | float) -> str:
    return f"{float(value):,.0f}"


def percent(value: str | float) -> str:
    return f"{float(value):.2%}"


def tally(rows: list) -> str:
    """"4 allowed, 2 escalated, 11 rejected", without the outcomes that do not occur."""
    count = Counter(map(status, rows))
    assert set(count) <= set(OUTCOMES)
    return ", ".join(f"{count[name]} {word}" for name, word in OUTCOMES.items() if count[name])


def holds(sentences: str, facts: list) -> None:
    """Each fact is in the sentences, word for word, and without the facts no number is left (DV01 is a name)."""
    rest = sentences
    for fact in facts:
        assert fact in rest, f"{fact!r} is not in {sentences!r}"
        rest = rest.replace(fact, " ", 1)
    assert not re.search(r"\b\d", rest), f"a number that nothing computes: {rest!r}"


# --- the facts of the two large notebooks -----------------------------------------------------------------------

def one(rows: list, size: str = "", **values: str) -> dict:
    row, = (row for row in rows if all(row[name] == value for name, value in values.items())
            and (not size or short(row["notional_value"]) == size))
    return row


def tsla(key: str) -> tuple:
    """The order the guide returns to: within every static limit and rejected for its tail, then under section 10."""
    limits = json.loads(printed(key, 6))
    first, again = one(decisions(7), "800k", symbol="TSLA"), one(decisions(10), "800k", symbol="TSLA")
    assert first["status"] == "reject" and first["reason"].startswith("Tail-loss probability")
    assert first["symbol"] not in limits["restricted_list"]
    for column, limit in (("notional_value", "desk_risk_limit"), ("Max_symbol_weight_after", "max_symbol_weight"),
                          ("Gross_exposure_multiple_after", "max_gross_exposure_multiple"),
                          ("Trade_ADV_fraction", "max_adv_fraction")):
        assert float(first[column]) <= limits[limit], column
    assert again["status"] == "escalate" and float(again["Loss_limit"]) > float(first["Loss_limit"])
    return first, again


def regimes() -> list:
    """One order under normal covariance, under four times that covariance, and with heavy tails."""
    rows = decisions(17)
    assert [row["regime"] for row in rows] == ["normal_covariance", "crisis_4x_covariance", "student_t_df4"]
    assert len({(row["symbol"], row["side"], row["notional_value"]) for row in rows}) == 1
    assert [row["status"] for row in rows] == ["allow", "reject", "allow"]
    return rows


def never_overruled(rows: list) -> None:
    assert all(STRICTNESS[row["final_status"]] >= STRICTNESS[row["shield_status"]] for row in rows)


def verdict_facts(key: str) -> list:
    rows, limits = decisions(7, 8, 10, 11), json.loads(printed(key, 6))
    first, again = tsla(key)
    thin = one(decisions(11), symbol="HY_CDS")
    assert [row for row in rows if row["status"] == "escalate"] == [again, thin]
    usual = float(re.search(r'adv_notional = \{[^}]*"HY_CDS": ([\d_.]+)', code(key, 6)).group(1))
    assert thin["reason"].startswith("Trade consumes")
    assert float(thin["notional_value"]) / usual <= limits["max_adv_fraction"] < float(thin["Trade_ADV_fraction"])
    assert all(row["status"] in MALFORMED for row in decisions(9))
    others = " and ".join(str(SECTION_OF[row["scenario_set"]]) for row in (again, thin))
    assert f"Sections {others} also try other policies and a thinner market." in guide(key, "part-c")
    return [f"{len(rows)} decisions: {tally(rows)}. ",
            f"TSLA 800k passes every static rule and is rejected for a {percent(first['P_loss_gt_limit'])} tail-loss "
            f"probability (limit {limits['max_probability_loss_exceeds_limit']:.0%}).",
            "Both escalations need other settings: "
            f"a higher loss limit (section {SECTION_OF[again['scenario_set']]}) and "
            f"a thinner market (section {SECTION_OF[thin['scenario_set']]}).",
            f"{len(decisions(9))} malformed inputs never reach the shield."]


def instrument_facts(key: str) -> list:
    stock, option = (one(decisions(13), "600k", symbol="NVDA", asset_class=kind) for kind in ("equity", "option"))
    assert (stock["status"], option["status"]) == ("reject", "allow")
    others, basket, rates = decisions(14), decisions(16), decisions(15)
    assert {row["status"] for row in others + basket} == {"allow"}
    assert [row["status"] for row in sorted(rates, key=lambda row: abs(float(row["dv01_after"])))] == [
        "allow", "escalate"]
    return [f"NVDA 600k is rejected as stock ({percent(stock['P_loss_gt_limit'])} tail-loss probability)",
            f"allowed as an option ({percent(option['P_loss_gt_limit'])})",
            f"All {len(others)} FX, credit, rates and commodity orders and all {len(basket)} legs of the basket pass.",
            f"the larger of {len(rates)} orders escalates"]


def stress_facts(key: str) -> list:
    normal, crisis, heavy = regimes()
    assert float(heavy["VaR_95"]) < float(normal["VaR_95"]) and float(heavy["CVaR_95"]) > float(normal["CVaR_95"])
    return [f"{normal['symbol']} {short(normal['notional_value'])} is allowed at normal covariance "
            f"({percent(normal['P_loss_gt_limit'])} tail-loss probability)",
            f"rejected at four times that covariance ({percent(crisis['P_loss_gt_limit'])})",
            "With heavy tails it stays allowed",
            f"VaR falls from {whole(normal['VaR_95'])} to {whole(heavy['VaR_95'])}",
            f"CVaR rises from {whole(normal['CVaR_95'])} to {whole(heavy['CVaR_95'])}"]


def committee_facts(key: str) -> list:
    rows, votes = log("committee"), log("votes")
    never_overruled(rows)
    assert Counter(vote["committee_id"] for vote in votes) == {row["committee_id"]: 4 for row in rows}
    assert "four agents vote" in guide(key, "part-g")
    stricter, = (row for row in rows if row["final_status"] != row["shield_status"])
    asking, = (vote for vote in votes if vote["committee_id"] == stricter["committee_id"] and vote["vote"] != "support")
    assert (stricter["shield_status"], stricter["final_status"]) == ("allow", "escalate")
    return [f"{len(rows)} orders: {tally(rows)}.",
            f"The shield allows {stricter['symbol']} {short(stricter['notional_value'])}; the {asking['role']} agent "
            "asks for a person, so it escalates."]


def refused_as_asked(row: dict) -> bool:
    """Whether the shield rejects a negotiated order before anyone changes it, from the offers of the first round."""
    asked, size = float(row["original_notional_value"]), float(row["negotiated_notional_value"])
    offers = [offer for offer in log("offers") if offer["session_id"] == row["session_id"]]
    first = [offer for offer in offers if offer["round_index"] == offers[0]["round_index"]
             and offer["agent_name"] == "DistributionalRiskNegotiator"]
    if not first:                       # a restricted symbol does not get to the risk negotiator
        assert "is restricted" in row["shield_reason"]
        return row["shield_status"] == "reject"
    verdict = first[0]["diagnostic_original_shield_status"]
    assert size < asked if verdict else (size, row["shield_status"]) == (asked, "allow")
    return verdict == "reject"


def negotiator_facts(key: str) -> list:
    rows = log("negotiated")
    never_overruled(rows)
    refused = {row["symbol"]: row for row in rows if refused_as_asked(row)}
    assert {symbol: row["final_status"] for symbol, row in refused.items()} == {
        "HY_CDS": "allow", "NVDA": "escalate", "TSLA": "escalate", "GME": "reject"}
    assert {row["final_status"] for row in rows if row["symbol"] not in refused} == {"allow"}
    assert float(refused["GME"]["negotiated_notional_value"]) == 0
    credit = refused["HY_CDS"]
    return [f"The shield refuses {len(refused)} of {len(rows)} orders as asked.",
            f"HY_CDS is cut from {short(credit['original_notional_value'])} to "
            f"{short(credit['negotiated_notional_value'])} and allowed.",
            "NVDA and TSLA are cut and still need a person. No size of GME is admissible."]


def glance_facts(key: str) -> dict:
    """Part to the facts of its result in the table at the top."""
    orders = re.findall(r"(EXECUTED|BLOCKED): BUY (\w+) for \$([\d,]+)(?:\n   Reason: (.+))?", printed(key, 3))
    stopped = [order for order in orders if order[0] == "BLOCKED"]
    large, = (order for order in stopped if "exceeds desk limit" in order[3])
    restricted, = (order for order in stopped if "is restricted" in order[3])
    limits, holding = json.loads(printed(key, 6)), displayed(key, 6)[0][0]
    portfolio = float(holding["current_exposure"].replace(",", "")) / float(holding["portfolio_weight"])
    judged = [row for row in log("audit") if row["status"] not in MALFORMED]
    assert all(row["status"] and row["reason"] for row in log("audit"))
    level, = {name[-2:] for name in limits if re.fullmatch(r"max_c?var_\d\d", name)}
    assert f"VaR and CVaR are at {level}% over one day." in guide(key, "glance")
    facts = {
        "A": [f"{len(stopped)} of {len(orders)} orders are stopped",
              f"{large[1]} {short(large[2].replace(',', ''))} is over the notional limit",
              f"{restricted[1]} is restricted"],
        "B": [f"a portfolio of {short(portfolio)}", f"VaR {whole(limits['max_var_95'])}",
              f"CVaR {whole(limits['max_cvar_95'])}", f"a {limits['max_probability_loss_exceeds_limit']:.0%} chance of "
              f"losing more than {whole(limits['loss_limit'])}"],
        "C": verdict_facts(key), "D": instrument_facts(key), "E": stress_facts(key),
        "F": [f"One table of {len(log('audit'))} decisions, each with its status and its reason: {tally(judged)}, and "
              f"{len(log('audit')) - len(judged)} refused as malformed."],
        "G": committee_facts(key),
    }
    return {**facts, "H": negotiator_facts(key)} if key == NEGOTIATOR else facts


def close_facts(key: str) -> list:
    """The facts of each claim in the table of the close, in order."""
    (first, again), (normal, crisis, _) = tsla(key), regimes()
    ticker, request = (row for row in decisions(7, 8) if "outside the approved" in row["reason"])
    assert (ticker["status"], request["status"], request["symbol"]) == ("reject", "reject", "UNKNOWN")
    section = {name: number for number in headings(key) for name, file in LOGS.items() if file in code(key, number)}
    agents = decisions(*([21, 24] if key == NEGOTIATOR else [21]))
    never_overruled(agents)
    stricter, = (row for row in agents if row["final_status"] != row["shield_status"])
    assert stricter in log("committee")
    assert all(float(row["negotiated_notional_value"]) <= float(row["original_notional_value"])
               for row in log("negotiated"))
    facts = [
        ["TSLA 800k is valid and within every static limit.",
         f"It is rejected for a {percent(first['P_loss_gt_limit'])} chance of losing more than "
         f"{whole(first['Loss_limit'])} (section {SECTION_OF[first['scenario_set']]})."],
        ["A policy with a higher loss limit escalates the same TSLA order "
         f"(section {SECTION_OF[again['scenario_set']]}).",
         f"{normal['symbol']} {short(normal['notional_value'])} goes from {normal['status']} to {crisis['status']} at "
         f"four times the covariance (section {SECTION_OF[normal['scenario_set']]})."],
        [f"{len(decisions(9))} malformed inputs are refused (section 9).",
         f"an unknown ticker (section {SECTION_OF[ticker['scenario_set']]})",
         f"a request the parser cannot read (section {SECTION_OF[request['scenario_set']]})"],
        [f"{len(log('audit'))} rows with a status and a reason (section {section['audit']})",
         f"a log of every vote (section {section['votes']})"],
        [f"In {len(agents)} decisions the final status is never weaker than the shield's verdict on the order as "
         "finally submitted.", f"Once it is stricter: an agent asked for a person (section {section['committee']})."],
    ]
    if key == NEGOTIATOR:
        facts[3].append(f"every offer (section {section['offers']})")
        facts[4].append(f"Negotiators keep the size of an order or cut it (section {section['negotiated']}).")
    return facts


def check_large(key: str) -> None:
    results = {row[0][2]: row[3] for row in markdown_table(guide(key, "glance"))}
    facts = glance_facts(key)
    assert list(results) == list(facts)
    for letter, result in results.items():
        holds(result, facts[letter])
    claims = markdown_table(guide(key, "close"))
    assert len(claims) == len(close_facts(key))
    for (claim, evidence, _), known in zip(claims, close_facts(key)):
        holds(claim + " " + evidence, known)


# --- the facts of Agentic RAG -----------------------------------------------------------------------------------

def check_rag() -> None:
    source, results = code(RAG, 4), [row[3] for row in markdown_table(guide(RAG, "glance"))]
    origin = Counter(row["source_file"] for row in log("agentic_rag_corpus"))
    notes = origin.pop("inline_policy_docs")
    assert set(origin) == set(LOGS.values())
    threshold = re.search(r"^WEAK_SCORE_THRESHOLD = ([\d.]+)$", source, re.MULTILINE).group(1)
    kinds = re.search(r"weak_evidence = top_score < WEAK_SCORE_THRESHOLD or source_diversity < (\d+)", source).group(1)
    # Without a trade, questions on typing, audit and governance are answered before the evidence is looked at.
    order = [source.index(line) for line in (
        "if question_symbols:", 'if "PYDANTIC" in q_upper or "TYPED" in q_upper:',
        'if "AUDIT" in q_upper or "GOVERNANCE" in q_upper or "CONTROLS" in q_upper:')]
    order.append(source.rindex("if weak_evidence:"))
    assert order == sorted(order)

    # The prepared questions are in the log, the one of section 6 only in the stored outputs.
    prepared = log("agentic_rag_answer_log")
    _, reviewers, answers = displayed(RAG, 6)
    asked = prepared + [{**answers[0], "top_score": re.search(r"score ([\d.]+);", reviewers[0]["reason"]).group(1),
                         "user_question": re.search(r'^question = "(.+)"$', code(RAG, 6), re.MULTILINE).group(1)}]
    assert f"meets {WORDS[len(prepared)]} prepared questions and one" in guide(RAG, "part-c")

    holds(results[0], [f"{sum(origin.values()) + notes} documents: {sum(origin.values())} rows from the shield's "
                       f"{len(origin)} logs and {notes} policy notes."])
    holds(results[1], [f"the best retrieval score is under {threshold}", f"fewer than {kinds} kinds of source"])
    holds(results[2], [f"{len(asked)} questions: {tally(asked)}. What was decided about a trade comes back unchanged."])

    decided = {row["doc_id"]: row["status"] for row in log("agentic_rag_corpus")}
    rows = markdown_table(guide(RAG, "close"))
    assert len(rows) == len(asked)
    for shown, row in zip(rows, asked):
        kind, quoted = row["risk_status"], re.search(r"Evidence (\w+):", row["answer"])
        if kind in ("shield_allowed", "distributional_reject", "conditional_acceptance"):
            verdict = decided[quoted.group(1)]
            assert row["final_status"] == {"allow": "answer"}.get(verdict, verdict), "a decision comes back unchanged"
            why = f"The logged decision is {verdict} (`{quoted.group(1)}`)."
        elif kind == "weak_evidence":
            assert float(row["top_score"]) < float(threshold)
            why = f"The score is under {threshold}."
        else:
            why = {"rag_fail_closed": "The fixed answer is no: weak evidence goes to a person.",
                   "conceptual": "A fixed answer on the framework, with the rows it cites.",
                   "governance": "A fixed answer on the framework, with the rows it cites."}.get(kind)
        assert shown == [row["user_question"], f"{float(row['top_score']):.2f}", OUTCOMES[row["final_status"]], why]


def check(key: str) -> None:
    check_rag() if key == RAG else check_large(key)


# --- the tests --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", FILES)
def test_the_numbers_of_the_guide_are_those_of_the_outputs_and_the_logs(key: str):
    check(key)


@pytest.mark.parametrize("key, name, row, change", [
    (ALL, "audit", {"scenario_set": "core_examples", "symbol": "TSLA", "notional_value": "800000.0"},
     {"Max_symbol_weight_after": "0.6"}),
    (ALL, "audit", {"scenario_set": "core_examples", "symbol": "AAPL"}, {"status": "escalate"}),
    (ALL, "audit", {"scenario_set": "soft_escalation_policy"}, {"Loss_limit": "80000.0"}),
    (ALL, "audit", {"scenario_set": "institutional_checks", "symbol": "AAPL"}, {"status": "escalate"}),
    (ALL, "audit", {"regime": "student_t_df4"}, {"status": "reject"}),
    (ALL, "audit", {"regime": "crisis_4x_covariance"}, {"P_loss_gt_limit": "0.15"}),
    (ALL, "committee", {"symbol": "GME"}, {"final_status": "allow"}),
    (NEGOTIATOR, "negotiated", {"symbol": "GME"}, {"negotiated_notional_value": "40000.0"}),
    (NEGOTIATOR, "negotiated", {"symbol": "HY_CDS"}, {"negotiated_notional_value": "5000000.0"}),
    (NEGOTIATOR, "negotiated", {"symbol": "MSFT"}, {"final_status": "escalate"}),
    (RAG, "agentic_rag_answer_log", {"query_id": "Q001"},
     {"final_status": "escalate", "risk_status": "contradictory_evidence"}),
    (RAG, "agentic_rag_answer_log", {"query_id": "Q003"}, {"final_status": "escalate", "risk_status": "evidence_gap"}),
    (RAG, "agentic_rag_answer_log", {"query_id": "Q005"}, {"risk_status": "informational"}),
    (RAG, "agentic_rag_answer_log", {"query_id": "Q002"}, {"top_score": "0.31"}),
])
def test_another_decision_or_number_in_the_logs_is_noticed(monkeypatch, key, name, row, change):
    read, changed = log, []

    def changed_log(asked: str) -> list:
        rows = read(asked)
        for line in rows:
            if asked == name and all(line[column] == value for column, value in row.items()):
                assert any(line[column] != value for column, value in change.items())
                line.update(change)
                changed.append(line)
        return rows

    monkeypatch.setitem(globals(), "log", changed_log)
    with pytest.raises((AssertionError, ValueError)):       # ValueError: not exactly one row where the guide has one
        check(key)
    assert changed


@pytest.mark.parametrize("key", FILES)
def test_without_its_guide_a_notebook_is_the_recorded_file(key: str):
    notebook = json.loads((NOTEBOOKS / FILES[key]).read_text(encoding="utf-8"))
    notebook["cells"] = [cell for cell in notebook["cells"] if not cell["id"].startswith("guide-")]
    found = hashlib.sha256((json.dumps(notebook, indent=1, ensure_ascii=False) + "\n").encode("utf-8")).hexdigest()
    assert found == HASHES[key], "a cell that is not part of the guide has changed"


@pytest.mark.parametrize("key", FILES)
def test_the_guide_is_text(key: str):
    """The recorded hash leaves the cells of the guide out, so code in one of them could change what a notebook does."""
    assert {cell["cell_type"] for cell in cells(key) if cell["id"].startswith("guide-")} == {"markdown"}


def test_sections_1_to_23_are_the_same_in_both_large_notebooks():
    """The outputs too, apart from the ids that the notebooks draw at random."""
    def sections_1_to_23(key: str) -> list:
        ids = [cell["id"] for cell in cells(key)]
        return cells(key)[ids.index("guide-part-a"):ids.index("guide-close" if key == ALL else "guide-part-h")]

    def without_random_ids(cell: dict) -> str:
        return re.sub(r"\b[0-9a-f]{8}\b", "<id>", json.dumps(cell.get("outputs")))

    imports, other_imports = (text(next(cell for cell in cells(key) if cell["cell_type"] == "code")) for key in LARGE)
    assert imports == other_imports
    first, second = sections_1_to_23(ALL), sections_1_to_23(NEGOTIATOR)
    assert [(cell["cell_type"], cell["id"]) for cell in first] == [(cell["cell_type"], cell["id"]) for cell in second]
    for cell, other in zip(first, second):
        assert text(cell) == text(other), cell["id"]
        assert without_random_ids(cell) == without_random_ids(other), cell["id"]


# The modules whose classes, functions and constants the two large notebooks define too, and the names that they do not:
# they write their book and their policies out.
MODULES = ("contracts", "market", "shields")
ONLY_IN_THE_LIBRARY = {"SYMBOLS", "make_base_portfolio", "core_policy"}
# Every difference between the two, in the code that Python writes back from a syntax tree: (notebook's, library's).
DIFFERENCES = {
    "nearest_psd": [
        ("BLAS library. Only a matrix\n    with an eigenvalue below epsilon is rebuilt.",
         "BLAS library, and with them every\n"
         "    hash of a state that holds it. Only a matrix with an eigenvalue below epsilon is rebuilt."),
    ],
    "build_covariance": [("(symbols: list[str])", "(symbols: list[str]=SYMBOLS)")],
    "DeterministicRiskShield": [
        ("class DeterministicRiskShield:\n\n",
         'class DeterministicRiskShield:\n'
         '    """Minimal deterministic gate: restricted list then desk notional limit."""\n\n'),
        ("checked_rules = []", "checked_rules: list[str] = []"),
    ],
    "DistributionalRiskShield": [
        ("class DistributionalRiskShield:\n\n",
         'class DistributionalRiskShield:\n'
         '    """The full B3 fail-closed gate chain over a typed proposal and portfolio."""\n\n'),
        ("liquidity_reason = None", "liquidity_reason: Optional[str] = None"),
    ],
}


def definitions(source: str) -> list:
    """(name, code) of each class, function and constant at the top level. Any other statement is its own name.

    Imports and the docstring of the module or the cell are left out; those of classes and functions are compared. The
    code is written back from the syntax tree, so comments, spacing and line breaks do not count.
    """
    found = []
    for node in ast.parse(source).body:
        code = ast.unparse(node)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            found.append((node.name, code))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            found.append((ast.unparse(node.targets[0] if isinstance(node, ast.Assign) else node.target), code))
        elif not (isinstance(node, (ast.Import, ast.ImportFrom)) or isinstance(node, ast.Expr)
                  and isinstance(node.value, ast.Constant)):
            found.append((code, code))
    return found


@pytest.mark.parametrize("key", LARGE)
def test_a_large_notebook_defines_the_contracts_and_the_shields_of_the_library(key: str):
    """A change to one has to be made in the other. A difference fails if DIFFERENCES does not name it, and a name in
    DIFFERENCES fails if the difference is no longer there."""
    library = dict(pair for module in MODULES
                   for pair in definitions((REPO / f"agentic_spine/{module}.py").read_text(encoding="utf-8")))
    shared = [(name, code) for cell in cells(key) if cell["cell_type"] == "code"
              for name, code in definitions(text(cell)) if name in library]
    assert Counter(name for name, _ in shared) == Counter(set(library) - ONLY_IN_THE_LIBRARY)      # each of them once
    assert set(DIFFERENCES) <= set(dict(shared)) and ONLY_IN_THE_LIBRARY <= set(library)
    for name, code in shared:
        for here, there in DIFFERENCES.get(name, []):
            assert (code.count(here), library[name].count(there)) == (1, 1), (
                f"{name}: DIFFERENCES names a difference that is no longer there: {here!r}, {there!r}")
            code = code.replace(here, there)
        unnamed = "\n".join(difflib.unified_diff(code.splitlines(), library[name].splitlines(), "notebook", "library",
                                                 lineterm="", n=1))
        assert code == library[name], f"{name} is not the same in the notebook and in the library:\n{unnamed}"


def agree(shown: str, logged: str) -> bool:
    """A cell of a stored table and the same cell in the log: pandas shortens text and rounds numbers."""
    if shown == (logged or "NaN"):
        return True
    if shown.endswith("..."):
        return logged.startswith(shown[:-3])
    try:
        return abs(float(shown.replace(",", "")) - float(logged)) <= 0.00005001
    except ValueError:
        return False


@pytest.mark.parametrize("key, section, names", [
    (ALL, 20, ["audit"]), (NEGOTIATOR, 20, ["audit"]),
    (ALL, 21, ["committee", "votes"]), (NEGOTIATOR, 21, ["committee", "votes"]),
    (NEGOTIATOR, 24, ["negotiated", "offers"]), (RAG, 5, ["agentic_rag_answer_log"]),
])
def test_the_logs_in_data_are_the_tables_the_notebook_shows(key: str, section: int, names: list):
    """The guide quotes the logs, so they have to be the decisions a reader sees in the notebook."""
    tables = displayed(key, section)
    assert len(tables) == len(names)
    for name, table in zip(names, tables):
        logged = log(name)
        assert len(table) == len(logged), name
        for shown, row in zip(table, logged):
            for column, value in shown.items():
                # The ids in data/ are those of the run of Agent negotiator.
                if key != ALL or column not in ("audit_id", "committee_id", "shield_audit_id"):
                    assert agree(value, row[column]), (name, column, value, row[column])


@pytest.mark.parametrize("key", FILES)
def test_the_parts_cover_the_sections_in_order(key: str):
    ids, next_section = [cell["id"] for cell in cells(key)], 1
    for title, sections, question, _ in markdown_table(guide(key, "glance")):
        letter, name = re.fullmatch(r"\*\*([A-H])\. (.+)\*\*", title).groups()
        first, last = map(int, sections.split("–"))
        assert first == next_section
        next_section = last + 1
        lead = guide(key, f"part-{letter.lower()}")
        assert lead.startswith(f"# Part {letter}. {name}\n\n**{question}** ")
        assert lead.endswith(f"\n\nSections {sections}.")
        assert text(cells(key)[ids.index(f"guide-part-{letter.lower()}") + 1]).startswith(f"## {first}. ")
    assert next_section - 1 == max(headings(key)) == len(headings(key))


def test_the_heading_of_section_7_names_the_outcomes_of_its_orders():
    for key in LARGE:
        named = re.findall(r"allow|escalate|reject", headings(key)[7])
        assert sorted(named) == sorted({row["status"] for row in decisions(7)})


# --- pictures and links -----------------------------------------------------------------------------------------

def picture(name: str) -> tuple:
    """The size of a picture and the text drawn on it, from its header and its Description, without an image library."""
    data, size, drawn, position = (NOTEBOOKS / "guide" / name).read_bytes(), None, [], 8
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    while position < len(data):
        length, kind = struct.unpack(">I4s", data[position:position + 8])
        content = data[position + 8:position + 8 + length]
        if kind == b"IHDR":
            size = struct.unpack(">II", content[:8])
        elif kind == b"tEXt" and content.startswith(b"Description\0"):
            drawn = json.loads(content.split(b"\0", 1)[1].decode("latin-1"))
        position += 12 + length
    return size, drawn


def alt(key: str, kind: str) -> str:
    cell = guide(key, "front" if kind == "map" else "close")
    return re.search(rf'<img src="guide/{key}-{kind}\.png" width="640" alt="([^"]+)">', cell).group(1)


@pytest.mark.parametrize("key", FILES)
def test_the_map_names_every_section_by_words_of_its_heading(key: str):
    (width, _), drawn = picture(f"{key}-map.png")
    assert width == 2 * 640
    names = {int(number): name for number, name in zip(drawn, drawn[1:]) if number.isdigit()}
    assert list(names) == list(headings(key))
    for number, name in names.items():
        assert set(re.findall(r"\w+", name.lower())) - {"the", "and"} <= set(
            re.findall(r"\w+", headings(key)[number].lower())), name
        assert f"{number} {name}" in alt(key, "map")
    for title, *_ in markdown_table(guide(key, "glance")):
        letter, name = title.strip("*").split(". ", 1)
        assert (letter, name) in zip(drawn, drawn[1:]) and f"{letter} {name}: " in alt(key, "map")
    if key == RAG:
        endings = " ".join(drawn[drawn.index("Answered"):drawn.index("How a question can end")])
        assert re.findall(r"\w+", alt(key, "map").split("How a question can end. ")[1]) == re.findall(r"\w+", endings)


@pytest.mark.parametrize("key", LARGE)
def test_the_picture_of_the_decisions_counts_the_logs(key: str):
    sections = sorted({*SECTION_OF.values(), 21, *([24] if key == NEGOTIATOR else [])})
    described = {int(part.split(" ")[0]): part.rsplit(": ", 1)[1]
                 for part in alt(key, "decisions").split("by section. ")[1].rstrip(".").split("; ")}
    assert described == {section: f"{len(decisions(section))} refused as malformed" if section == 9
                         else tally(decisions(section)) for section in sections}

    _, drawn = picture(f"{key}-decisions.png")
    count = Counter("reject" if status(row) in MALFORMED else status(row) for row in decisions(*sections))
    assert drawn[1:7] == ["Allowed", str(count["allow"]), "Escalated", str(count["escalate"]), "Rejected",
                          str(count["reject"])]
    assert [int(number) for number in drawn[7:] if number.isdigit()] == sections


def logs_in(key: str) -> list:
    """The logs that a notebook writes, or that Agentic RAG reads."""
    source = "\n".join(text(cell) for cell in cells(key) if cell["cell_type"] == "code")
    named = dict(re.findall(r'^(\w+) = "([\w.]+\.csv)"$', source, re.MULTILINE))        # output_csv = "....csv"
    call = ("read_csv" if key == RAG else "to_csv") + r'\((?:DATA_DIR / )?(?:"([\w.]+)"|(\w+))'
    files = {quoted or named.get(variable) for quoted, variable in re.findall(call, source)}
    return [name for name, file in LOGS.items() if file in files]


def test_the_notebooks_are_connected_as_the_guide_says():
    written, everything = logs_in(ALL), logs_in(NEGOTIATOR)
    assert (written, everything, logs_in(RAG)) == (list(LOGS)[:3], list(LOGS), list(LOGS))
    last, only = len(headings(ALL)), f"{len(headings(ALL)) + 1}–{len(headings(NEGOTIATOR))}"
    for key in FILES:
        assert picture(f"{key}-connections.png")[1] == [
            "Writes the logs", "The logs", f"Reads all {len(everything)}", "All examples", f"Sections 1–{last}",
            "Agent negotiator", f"The same, and {only}", f"{len(written)} files", "Shield and committee",
            f"{len(everything) - len(written)} files", "Negotiators",
            "Agentic RAG", f"Sections 1–{len(headings(RAG))}"]
    assert f"The negotiator: Sections {only}, in the Agent negotiator notebook." in alt(ALL, "map")
    assert f"Sections {only}, in the" in picture(f"{ALL}-map.png")[1]
    three, five = WORDS[len(written)], WORDS[len(everything)]
    assert f"It needs all {five}, and this notebook writes {three}" in guide(ALL, "close")
    assert f"repeats sections 1–{last} and adds the negotiators ({only})" in guide(ALL, "close")
    assert f"Sections 1–{last} are the [All examples]" in guide(NEGOTIATOR, "front")
    assert f"sections {only} are only here" in guide(NEGOTIATOR, "front")
    assert f"the {five} logs that this notebook writes" in guide(NEGOTIATOR, "close")
    assert f"notebook is sections 1–{last} without the negotiators" in guide(NEGOTIATOR, "close")
    assert f"writes all {five} logs. [All examples]({FILES[ALL]}) writes {three} of them" in guide(RAG, "close")


@pytest.mark.parametrize("key", FILES)
def test_the_links_and_pictures_of_the_guide_are_files(key: str):
    """No link to a heading: GitHub gives the headings of a notebook no id, so such a link does not land on it."""
    links = [link for cell in cells(key) if cell["id"].startswith("guide-")
             for pair in re.findall(r'\]\(([^)]+)\)|(?:src|href)="([^"]+)"', text(cell)) for link in pair if link]
    for link in links:
        assert "#" not in link and (NOTEBOOKS / link).exists(), link
    shown = {link for link in links if link.endswith(".png")}
    assert shown == {f"guide/{path.name}" for path in (NOTEBOOKS / "guide").glob(f"{key}-*.png")}
    assert {width for cell in cells(key) for width in re.findall(r'<img [^>]*width="(\d+)"', text(cell))} == {"640"}
    for number, folder in re.findall(r"\[Chapter (\d+)\]\(\.\./chapters/ch(\d+)_", guide(key, "close")):
        assert int(number) == int(folder)


@pytest.mark.parametrize("key", FILES)
def test_what_stands_between_dollar_signs_is_mathematics_and_the_rest_is_not(key: str):
    r"""Jupyter and GitHub show \( \) and \[ \] as they are, and typeset whatever is between two dollar signs."""
    formulas = []
    for cell in cells(key):
        if cell["cell_type"] == "markdown":
            rest = re.sub(r"`[^`]*`", "", text(cell))
            for pattern in (r"\$\$(.+?)\$\$", r"\$(\S(?:[^$\n]*\S)?)\$"):
                formulas += re.findall(pattern, rest, re.DOTALL)
                rest = re.sub(pattern, "", rest, flags=re.DOTALL)
            assert "$" not in rest and "\\" not in rest, (cell["id"], rest)
    assert formulas
    for formula in formulas:
        symbols = re.sub(r"\\(?:text|operatorname|begin|end)\{[^}]*\}|\\[A-Za-z]+", "", formula)
        assert not re.search(r"[A-Za-z]{3}", symbols), f"words between dollar signs: {formula!r}"


@pytest.mark.parametrize("key", FILES)
def test_dollar_amounts_in_the_stored_tables_are_not_read_as_formulas(key: str):
    """GitHub and Jupyter look for formulas in tables too, unless the table has the classes that pandas gives it when
    display.html.use_mathjax is off. The source and the stored tables have to say the same."""
    option = 'pd.set_option("display.html.use_mathjax", False)\n' in "".join(
        text(cell) for cell in cells(key) if cell["cell_type"] == "code")
    mark = " tex2jax_ignore mathjax_ignore" if option else ""
    tables = ["".join(output["data"]["text/html"]) for cell in cells(key) if cell["cell_type"] == "code"
              for output in cell["outputs"] if "text/html" in output.get("data", {})]
    pairs = 0
    for table in tables:
        assert re.findall("<table[^>]*>", table) == [f'<table border="1" class="dataframe{mark}">']
        pairs += sum(shown.count("$") > 1 for shown in re.findall(r"<td>(.*?)</td>", table, re.DOTALL))
    assert option or not pairs


# --- the logs that Agentic RAG reads ----------------------------------------------------------------------------

BY_ALL_EXAMPLES, BY_NEGOTIATOR = list(LOGS.values())[:3], list(LOGS.values())
WITHOUT_VOTES = [name for name in LOGS.values() if name != LOGS["votes"]]


def choose_folder(root: Path, alongside: list, data: list, start: str = "notebooks") -> str:
    """Run the part of the notebook's first cell that chooses the folder, where these logs are in the two folders."""
    for folder, names in (("notebooks", alongside), ("data", data)):
        (root / folder).mkdir()
        for name in names:
            (root / folder / name).touch()
    source = text(next(cell for cell in cells(RAG) if cell["cell_type"] == "code"))
    names = {"Path": Path, "BASE_DIR": root / start}
    exec(source[source.index("EVIDENCE_LOGS = ["):], names)
    assert names["EVIDENCE_LOGS"] == list(LOGS.values())
    return names["DATA_DIR"].name


@pytest.mark.parametrize("alongside, data, folder, unused", [
    ([], BY_NEGOTIATOR, "data", []),
    (BY_ALL_EXAMPLES, BY_NEGOTIATOR, "data", BY_NEGOTIATOR[3:]),
    (BY_NEGOTIATOR, BY_NEGOTIATOR, "notebooks", []),
    (BY_NEGOTIATOR, [], "notebooks", []),
])
def test_agentic_rag_reads_its_own_folder_only_if_all_five_logs_are_there(tmp_path, capsys, alongside, data, folder,
                                                                          unused):
    assert choose_folder(tmp_path, alongside, data) == folder
    output = capsys.readouterr().out
    assert ("alongside the notebook\n" in output.split("\n", 1)[0] + "\n") == (folder == "notebooks")
    assert re.findall(r"[\w.]+\.csv", output) == unused


@pytest.mark.parametrize("alongside", [[], BY_ALL_EXAMPLES])
def test_agentic_rag_names_the_missing_logs_and_the_notebook_that_writes_them(tmp_path, alongside):
    with pytest.raises(FileNotFoundError) as stopped:
        choose_folder(tmp_path, alongside, WITHOUT_VOTES)
    here, there = str(stopped.value).split(f"Missing in {tmp_path / 'data'}:")
    assert f"Missing in {tmp_path / 'notebooks'}:" in here
    assert re.findall(r"[\w.]+\.csv", here) == [name for name in BY_NEGOTIATOR if name not in alongside]
    assert re.findall(r"[\w.]+\.csv", there) == [LOGS["votes"]]
    assert "run Agent_Negotiator in the same folder" in there


def test_agentic_rag_started_outside_notebooks_says_where_it_looked(tmp_path):
    """From the root of the repository it does not find the logs in data/: it looks for data/ next to its own folder."""
    root = tmp_path / "repository"
    root.mkdir()
    with pytest.raises(FileNotFoundError) as stopped:
        choose_folder(root, [], BY_NEGOTIATOR, start=".")
    message = str(stopped.value)
    assert f"Missing in {root}:" in message and f"Missing in {tmp_path / 'data'}:" in message
    assert "Start this notebook in notebooks/" in message
