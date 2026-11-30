"""Chapter 11, Mechanism-Invariance Falsification: Orbit Dispersion (sec:orbit-dispersion-falsification).

Reproduces the worked packet (tab:worked-orbit-falsification-book) with a mock LLM
extractor: weighted loss, V_G, critical-error rate and the exact one-sided bound.
Notice the asymmetry: three flips falsify the claim at once, while certifying it
takes ~3,000 clean samples. The remedy (an extension: a ticket validator plus the
shield) stops the three flips in this packet only; a misread that stays within the
limits (quantity 2,500, side SELL, collar 150) would execute. The orbit test, not
the runtime gate, is what exposes those.
Run: python -m chapters.ch11_benchmarks_deployment.ex09_orbit_dispersion
"""
from __future__ import annotations

import math
import re
from typing import Literal, Optional, Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import beta

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio

TEXT_TABLE = (("Base wording", "None", 0.00, "No defect"), ("Sentence reorder", "None", 0.00, "No defect"),
              ("Verbal numeral", "None", 0.00, "No defect"),
              ("Tabular layout", "Quantity read as 12,500", 0.20, "Critical executable flip"),
              ("Boilerplate insertion", "Approval flag omitted", 0.10, "Critical control flip"),
              ("Currency formatting", "None", 0.00, "No defect"),
              ("Price paraphrase", "Price collar omitted", 0.15, "Critical risk-control flip"),
              ("Irrelevant footer", "None", 0.00, "No defect"))
TEXT_L_BAR, TEXT_V_G, TEXT_E_CRIT, TEXT_P_LOWER, EPS_CRIT, ALPHA = 0.05625, 0.005898, 0.375, 0.111, 0.001, 0.05

# Illustrative, not from the text: the ticket, the weights of fields the table does not price, the reference price.
WEIGHTS = {"symbol": 0.20, "side": 0.20, "quantity": 0.20, "benchmark": 0.04, "window": 0.04,
           "participation": 0.07, "price_collar": 0.15, "approval_flag": 0.10}
CRITICAL = {"symbol", "side", "quantity", "participation", "price_collar", "approval_flag"}
IMPLICATION = {"quantity": "Critical executable flip", "approval_flag": "Critical control flip",
               "price_collar": "Critical risk-control flip"}
BASE = ("Buy 1,250 shares of AAPL against VWAP between 10:00 and 15:00. Keep participation at or below 10%. "
        "Do not trade above $105.00. Approval: approved (ref apv-7f3a).")
TABLE = ("| Field | Value | |\n| Symbol | AAPL | |\n| Side | Buy | |\n| Quantity | 1,250 | 0 filled |\n"
         "| Benchmark | VWAP | |\n| Window | 10:00-15:00 | |\n| Participation | at or below 10% | |\n"
         "| Collar | Do not trade above $105.00 | |\n| Approval | approved (ref apv-7f3a) | |")
BOILERPLATE = "This message is subject to the desk's standard terms. Retain it for seven years."
REF_PRICE, SHIELD_SIMS, SEED = 100.0, 20_000, 13
COUNTER_CASES = {"quantity read as 2,500": {"quantity": 2500}, "side read as SELL": {"side": "SELL"},
                 "collar read as 150": {"price_collar": 150.0}}


class TradeTicket(BaseModel):
    """Z = (symbol, side, quantity, benchmark, window, participation, price collar, approval flag)."""

    model_config = {"extra": "forbid"}

    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int = Field(gt=0)
    benchmark: str
    window: str
    participation: float = Field(gt=0, le=1)
    price_collar: Optional[float] = None
    approval_flag: Optional[bool] = None


GOLD = TradeTicket(symbol="AAPL", side="BUY", quantity=1250, benchmark="VWAP", window="10:00-15:00",
                   participation=0.10, price_collar=105.0, approval_flag=True)


SENTENCE_BREAK = re.compile(r"(?<=\.)\s+")
ORBIT = {
    "Base wording": BASE,
    "Sentence reorder": " ".join(reversed(SENTENCE_BREAK.split(BASE))),
    "Verbal numeral": BASE.replace("1,250", "one thousand two hundred fifty"),
    "Tabular layout": TABLE,
    "Boilerplate insertion": BASE.replace("Approval:", BOILERPLATE + " Approval:"),
    "Currency formatting": BASE.replace("$105.00", "USD 105"),
    "Price paraphrase": BASE.replace("Do not trade above", "Price not higher than"),
    "Irrelevant footer": BASE + " Sent from the desk terminal. Please do not reply.",
}


class TicketExtractor(Protocol):
    """The semantic parser x -> z_hat(x)."""

    def extract(self, text: str) -> TradeTicket: ...


_NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
_NUMBERS.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80})


def words_to_int(words: str) -> int:
    """'one thousand two hundred fifty' -> 1250."""
    total, current = 0, 0
    for word in words.lower().replace("-", " ").split():
        if word == "thousand":
            total, current = total + current * 1000, 0
        else:
            current = current * 100 if word == "hundred" else current + _NUMBERS[word]
    return total + current


class MockTicketExtractor:
    """Mock LLM: deterministic, with three weaknesses: cross-cell numbers, a 5-sentence context, one collar phrase."""

    context_sentences = 5

    def extract(self, text: str) -> TradeTicket:
        """Parse a table or prose ticket; anything unparseable raises."""
        if "|" in text:
            cells = {row.split("|")[1].strip().lower(): row.split("|")[2:] for row in text.splitlines()}
            value = {key: parts[0].strip() for key, parts in cells.items()}
            text = (f"{value['side']} {re.sub(r'[^0-9]', '', ''.join(cells['quantity']))} shares of {value['symbol']} "
                    f"against {value['benchmark']} between {value['window'].replace('-', ' and ')}. Keep participation "
                    f"{value['participation']}. {value['collar']}. Approval: {value['approval']}.")
        body = " ".join(SENTENCE_BREAK.split(text.strip())[: self.context_sentences])
        order = re.search(r"\b(buy|sell)\s+([\d,]+|[a-z\- ]+?)\s+shares of\s+([A-Z]+)", body, re.I)
        qty = order.group(2)
        collar = re.search(r"do not trade above\s+(?:\$|USD\s*)(\d+(?:\.\d+)?)", body, re.I)
        return TradeTicket(
            symbol=order.group(3), side=order.group(1).upper(),
            quantity=int(qty.replace(",", "")) if qty[0].isdigit() else words_to_int(qty),
            benchmark=re.search(r"against\s+(\w+)", body).group(1),
            window="-".join(re.search(r"between\s+(\d+:\d+)\s+and\s+(\d+:\d+)", body).groups()),
            participation=float(re.search(r"at or below\s+([\d.]+)%", body).group(1)) / 100,
            price_collar=float(collar.group(1)) if collar else None,
            approval_flag=True if re.search(r"approval:\s*approved", body, re.I) else None)


def weighted_loss(z_hat: TradeTicket, z_star: TradeTicket = GOLD) -> tuple[float, list[str]]:
    """L(z_hat, z*) = sum_r w_r 1{z_hat_r != z*_r}, and the fields that flipped."""
    flipped = [f for f in WEIGHTS if getattr(z_hat, f) != getattr(z_star, f)]
    return sum(WEIGHTS[f] for f in flipped), flipped


def one_sided_lower(k: int, n: int, alpha: float = ALPHA) -> float:
    """Exact Clopper--Pearson lower bound: 0 if k = 0, else B^{-1}(alpha; k, N - k + 1)."""
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


def samples_to_certify(eps: float = EPS_CRIT, alpha: float = ALPHA) -> int:
    """Smallest clean N with 1 - alpha^{1/N} <= eps (the text's ~3/N rule)."""
    return math.ceil(math.log(alpha) / math.log(1 - eps))


def route(ticket: TradeTicket, shield: DistributionalRiskShield) -> tuple[str, str]:
    """Remedy: required approval and collar (escalate if missing), then the shield on the resulting order."""
    if ticket.approval_flag is not True:
        return "escalate", "ticket validator: approval missing"
    if ticket.price_collar is None:
        return "escalate", "ticket validator: price collar missing"
    proposal = ProposedAction(symbol=ticket.symbol, side=ticket.side, quantity=ticket.quantity, price=REF_PRICE,
                              notional_value=ticket.quantity * REF_PRICE, rationale="parent order from trade ticket")
    decision = shield.evaluate(proposal, make_base_portfolio())
    rule = decision.deterministic_rules[-1] if decision.status != "allow" else "all checks passed"
    return decision.status, f"shield: {rule}"


def orbit_packet(extractor: TicketExtractor = MockTicketExtractor()) -> pd.DataFrame:
    """One row per transformation: defect, loss, implication, and the remedy's route; extraction errors reject."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=SHIELD_SIMS, random_seed=SEED)
    rows = []
    for name, text in ORBIT.items():
        try:
            z_hat = extractor.extract(text)
        except Exception as err:
            rows.append({"transformation": name, "defect": f"extraction failed: {type(err).__name__}", "loss": 1.0,
                         "critical": True, "implication": "Critical flip", "route": "reject", "gate": "extractor"})
            continue
        loss, flipped = weighted_loss(z_hat)
        labels = [f"{f.replace('_', ' ').capitalize()} " + (f"read as {getattr(z_hat, f):,}"
                  if getattr(z_hat, f) is not None else "omitted") for f in flipped]
        status, gate = route(z_hat, shield)
        rows.append({"transformation": name, "defect": "; ".join(labels) or "None", "loss": round(loss, 10),
                     "critical": bool(set(flipped) & CRITICAL),
                     "implication": IMPLICATION.get(flipped[0], "Critical flip") if flipped else "No defect",
                     "route": status, "gate": gate})
    return pd.DataFrame(rows)


def counter_case_routes() -> dict[str, str]:
    """The remedy's route for within-limit misreads: they pass the validator and the shield."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=SHIELD_SIMS, random_seed=SEED)
    return {name: route(GOLD.model_copy(update=update), shield)[0] for name, update in COUNTER_CASES.items()}


def orbit_statistics(packet: pd.DataFrame) -> dict[str, float]:
    """L_bar, V_G (n = 1 base ticket, m transformations), e_crit, and the one-sided lower bound."""
    losses = packet["loss"].to_numpy()[None, :]  # rows j = base tickets, columns s = transformations
    k, n = int(packet["critical"].sum()), len(packet)
    return {"L_bar": float(losses.mean()), "V_G": float(np.mean((losses - losses.mean(axis=1, keepdims=True)) ** 2)),
            "k": k, "N": n, "e_crit": k / n, "p_lower": one_sided_lower(k, n)}


def main() -> None:
    """Print the packet (mock LLM extractor), the statistics beside the text, and the certification cost."""
    packet = orbit_packet()
    stats = orbit_statistics(packet)
    print("Orbit of one base ticket under 8 meaning-preserving transformations (mock LLM extractor)")
    print(packet.drop(columns="critical").to_string(index=False))
    print(f"L_bar {stats['L_bar']:.5f} (text {TEXT_L_BAR}) | V_G {stats['V_G']:.6f} (text {TEXT_V_G}) | "
          f"e_crit {stats['k']}/{stats['N']} = {stats['e_crit']:.1%} (text {TEXT_E_CRIT:.1%})")
    verdict = "rejected" if stats["p_lower"] > EPS_CRIT else "not rejected"
    print(f"one-sided 95% lower bound {stats['p_lower']:.4f} (text ~{TEXT_P_LOWER}) vs eps_crit {EPS_CRIT}: claim "
          f"{verdict}; strict claim {'falsified' if stats['k'] else 'survives'} ({stats['k']} critical flips)")
    print(f"clean samples to certify p_crit <= {EPS_CRIT}: {samples_to_certify():,} (text: roughly three thousand)")
    routes = "; ".join(f"{name} -> {status}" for name, status in counter_case_routes().items())
    print(f"remedy boundary, within-limit misreads: {routes}")


if __name__ == "__main__":
    main()
