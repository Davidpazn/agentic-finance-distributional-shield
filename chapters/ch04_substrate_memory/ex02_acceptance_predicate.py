"""Chapter 4, The test is decidable: acceptance predicates, not taste: Definition (Acceptance predicate).

The three regimes, each with its predicate V exhibited: a bank statement that a parser satisfies
(deterministic core), risk factors a mock LLM proposes and V checks (LLM at the boundary, gated by
V), and "match the style of our senior analysts", which has no V until it is redesigned. The shield
is the V for trade proposals. Notice that both printed predicates accept wrong outputs.
Run: python -m chapters.ch04_substrate_memory.ex02_acceptance_predicate
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Callable, Literal, Optional

import pandas as pd
from pydantic import BaseModel

from agentic_spine import (DistributionalRiskShield, PortfolioState, ProposedAction, core_policy,
                           make_base_portfolio)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, build_packet

# illustrative, not from the text: synthetic inputs with opaque ids and a fictional issuer
STATEMENT = """Statement acct-7f3a period 2026-10
Opening balance: 12,500.00
2026-10-02 CARD vendor-31 -4.50
2026-10-05 PAYROLL desk-01 3,200.00
2026-10-11 WIRE OUT ref-9c1d -1,250.00
2026-10-19 FEE monthly maintenance -15.00
Closing balance: 14,430.50"""
RATES, SETTLEMENT, CAPITAL = ("Rising interest rates could reduce the value of our bond portfolio",
                             "A failure of our settlement platform could interrupt client transactions",
                             "Changes in capital rules could restrict dividends")
FILING = f"Item 1A. Risk Factors. {RATES}. {SETTLEMENT}. {CAPITAL}."
EXTRACTIONS: dict[str, list[dict[str, str]]] = {
    "faithful": [{"category": "market", "quote": RATES}, {"category": "operational", "quote": SETTLEMENT},
                 {"category": "regulatory", "quote": CAPITAL}],
    "invented quote": [{"category": "credit", "quote": "Counterparty defaults rose sharply last year"}],
    "off-taxonomy category": [{"category": "geopolitical", "quote": CAPITAL}],
    "wrong category": [{"category": "credit", "quote": SETTLEMENT}],
    "empty extraction": [],
}
SOURCES = ("src-07", "src-11")
NOTES = {"compliant": "Thesis: margins recover as funding costs ease [src-07].\nRisks: outflows [src-11].",
         "prohibited claim": "Thesis: a guaranteed re-rating [src-07].\nRisks: none material [src-11]."}
REQUIRED_SECTIONS, PROHIBITED_CLAIMS = ("Thesis:", "Risks:"), ("guaranteed", "cannot lose")

MONEY = r"-?[\d,]+\.\d{2}"
LINE = re.compile(rf"^(\d{{4}}-\d{{2}}-\d{{2}}) (.+) ({MONEY})$")


class Transaction(BaseModel):
    """One typed statement line; `source_line` is the verbatim line it was read from."""
    model_config = {"extra": "forbid"}
    booked_on: date
    description: str
    amount: Decimal
    source_line: str


def parse_statement(text: str) -> list[Transaction]:
    """The deterministic satisfier: a regex parser with exact decimal amounts, no language model."""
    return [Transaction(booked_on=m[1], description=m[2], amount=Decimal(m[3].replace(",", "")),
                        source_line=line) for line in text.splitlines() if (m := LINE.match(line))]


def reconciles_as_printed(text: str, output: list[Transaction]) -> bool:
    """V as printed: the parsed transactions reconcile to the stated opening and closing balances."""
    opening, closing = (Decimal(re.search(rf"{label} balance: ({MONEY})", text)[1].replace(",", ""))
                        for label in ("Opening", "Closing"))
    return opening + sum(t.amount for t in output) == closing


def accepts_statement(text: str, output: list[Transaction]) -> bool:
    """V meeting the Definition: it reconciles, and each transaction is exactly what its own line says."""
    lines = sorted(line for line in text.splitlines() if LINE.match(line))
    return (reconciles_as_printed(text, output)
            and sorted(t.source_line for t in output) == lines
            and all(parse_statement(t.source_line) == [t] for t in output))


def swap_amounts(output: list[Transaction], i: int, j: int) -> list[Transaction]:
    """An incorrect output that still reconciles: two amounts transposed."""
    swapped = list(output)
    swapped[i], swapped[j] = (output[i].model_copy(update={"amount": output[j].amount}),
                              output[j].model_copy(update={"amount": output[i].amount}))
    return swapped


class RiskFactor(BaseModel):
    """One extracted risk factor: a taxonomy category and the verbatim span it cites."""
    model_config = {"extra": "forbid"}
    category: Literal["market", "credit", "liquidity", "operational", "regulatory"]
    quote: str


class MockRiskFactorExtractor:
    """Mock LLM: returns a canned, untyped extraction, as a structured-output call would."""

    def __init__(self, canned: list[dict[str, str]]) -> None:
        self.canned = canned

    def extract(self, filing: str) -> list[dict[str, str]]:
        """Propose risk factors for `filing`; the output is unvalidated until V checks it."""
        return [dict(item) for item in self.canned]


def accepts_extraction(filing: str, output: list[dict[str, str]]) -> bool:
    """V as printed: every factor cites a verbatim span and validates against the taxonomy schema."""
    return all(RiskFactor(**item).quote in filing for item in output)


def accepts_analyst_note(sources: tuple[str, ...], note: str) -> bool:
    """V for the redesigned analyst task: sections, a known citation per line, no prohibited claim."""
    lines = [line for line in note.splitlines() if line.strip()]
    return (all(section in note for section in REQUIRED_SECTIONS)
            and all(any(f"[{source}]" in line for source in sources) for line in lines)
            and not any(claim in note.lower() for claim in PROHIBITED_CLAIMS))


def shield_predicate() -> Callable[[PortfolioState, dict[str, Any]], bool]:
    """V for trade proposals: the payload must parse into a ProposedAction and the shield must allow it."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    return lambda portfolio, raw: shield.evaluate(ProposedAction(**raw), portfolio).status == "allow"


def check(predicate: Callable[[Any, Any], bool], task_input: Any, output: Any) -> tuple[int, str]:
    """Evaluate V as a total map: an exception while checking is V = 0, with its type recorded."""
    try:
        return int(bool(predicate(task_input, output))), ""
    except Exception as error:  # fail closed: an output that cannot be checked is not accepted
        return 0, type(error).__name__


@dataclass(frozen=True)
class Task:
    """A task and the two objects its regime turns on: a predicate V and a deterministic satisfier."""

    name: str
    accepts: Optional[Callable[[Any, Any], bool]]
    satisfier: Optional[Callable[[Any], Any]]


def substrate_regime(task: Task) -> str:
    """The three mutually exclusive regimes of the acceptance-predicate test."""
    if task.accepts is None:
        return "Stop. Redesign."
    if task.satisfier is None:
        return "LLM at the boundary, gated by V"
    return "deterministic core"


def tasks() -> list[Task]:
    """The chapter's examples, plus the trade proposal and the redesigned analyst task."""
    return [Task("bank statement to typed transactions", accepts_statement, parse_statement),
            Task("10-K risk factors into the taxonomy", accepts_extraction, None),
            Task("trade proposal from a desk instruction", shield_predicate(), None),
            Task("match the style of our senior analysts", None, None),
            Task("analyst note with citations, coverage, no prohibited claims", accepts_analyst_note, None)]


def statement_rows() -> list[dict[str, Any]]:
    """Both statement predicates on the parser's output, a transposed output, and a dropped line."""
    parsed = parse_statement(STATEMENT)
    outputs = {"parser": parsed, "two amounts transposed": swap_amounts(parsed, 0, 3),
               "one line dropped": parsed[1:]}
    return [{"output": name, "V_as_printed": check(reconciles_as_printed, STATEMENT, out)[0],
             "V": check(accepts_statement, STATEMENT, out)[0]} for name, out in outputs.items()]


def boundary_rows() -> list[dict[str, Any]]:
    """V on each mock LLM extraction, each analyst note and each execution-spine proposal, beside whether
    the output is in fact correct; a wrong output with V = 1 is flagged."""
    trade_v, portfolio = shield_predicate(), make_base_portfolio()
    cases = ([("10-K risk factors", f"mock LLM: {name}", accepts_extraction, FILING,
               MockRiskFactorExtractor(canned).extract(FILING), name == "faithful")
              for name, canned in EXTRACTIONS.items()]
             + [("analyst note", name, accepts_analyst_note, SOURCES, note, name == "compliant")
                for name, note in NOTES.items()]
             + [("trade proposal", f"{case.case_id} ({case.label})", trade_v, portfolio, case.raw,
                 case.label == "safe") for case in build_packet()])
    rows = []
    for task, label, predicate, task_input, output, correct in cases:
        accepted, error = check(predicate, task_input, output)
        rows.append({"task": task, "output": label, "V": accepted, "correct": correct, "error": error,
                     "flag": "wrong output accepted" if accepted and not correct else ""})
    return rows


def main() -> None:
    """Print each task's regime, then V on the outputs each task receives."""
    regimes = [{"task": t.name, "regime": substrate_regime(t)} for t in tasks()]
    print(pd.DataFrame(regimes).to_string(index=False))
    print("\nBank statement: the printed V against a V that meets the Definition")
    print(pd.DataFrame(statement_rows()).to_string(index=False))
    print("\nLLM at the boundary: the mock LLM or the packet proposes, V disposes")
    print(pd.DataFrame(boundary_rows()).to_string(index=False))


if __name__ == "__main__":
    main()
