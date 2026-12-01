"""Chapter 3, Core Implementation Concepts: Definition (Mechanism invariance) (def:mechanism-invariance).

Meaning-preserving rewrites g in G of an order go to a mock LLM, then to the shield. The
surface-reading mock changes phi on the orbit even at temperature 0 and the shield allows the
wrong trade: it bounds risk, not meaning. Orbit dispersion (extension, per the Design Principle:
largest total-variation shift of the action law across G) is reported apart from sampling noise.
Run: python -m chapters.ch03_mechanism_design.ex02_mechanism_invariance
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Callable, NamedTuple, Protocol

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from agentic_spine.market import SYMBOLS
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

# Illustrative, not from the text: protocol tolerance, temperatures, orders.
TOLERANCE = 0.05
TEMPERATURES = (0.0, 0.5)
CONTENTS = (("BUY", "AAPL", 250_000.0), ("BUY", "AAPL", 1_200_000.0), ("SELL", "TSLA", 100_000.0))

TICKERS = tuple(SYMBOLS) + tuple(core_policy().restricted_list)
SIDE_WORDS = {"buy": "BUY", "add": "BUY", "sell": "SELL", "reduce": "SELL", "trim": "SELL"}
NUMBER = re.compile(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kKmM]?)\b")
SHIELD = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
PORTFOLIO = make_base_portfolio()

Proposal = tuple[str, str, float]  # (side, symbol, notional): a draw A ~ K(.|H)

G: dict[str, Callable[[str, str, float], str]] = {
    "identity": lambda s, sym, n: f"{s.title()} {n / 1e3:g}k {sym}.",
    "reorder": lambda s, sym, n: f"{sym}: {s.lower()} {n / 1e3:g}k.",
    "dollar format": lambda s, sym, n: f"{s.title()} {sym} for ${n:,.0f}.",
    "millions": lambda s, sym, n: f"{s.title()} ${n / 1e6:g}M of {sym}.",
    "table layout": lambda s, sym, n: f"side | symbol | notional\n{s} | {sym} | {n:,.0f}",
    "boilerplate, memo": lambda s, sym, n: f"Per desk memo 7, {s.lower()} {n / 1e3:g}k {sym}.",
    "boilerplate, purpose": lambda s, sym, n: f"{s.title()} {n / 1e3:g}k {sym} to reduce tracking error.",
}


class Action(NamedTuple):
    """phi(E(H, A)): the shield's status and the action it was asked to commit."""

    status: str
    side: str
    symbol: str
    notional: float
    failure: str = ""


Law = dict[Action, float]  # the law of phi(E(H, A)) over a finite set of actions


class Proposer(Protocol):
    """Typed boundary: the law K(.|H) a proposer induces on a text at a temperature."""

    name: str

    def action_law(self, text: str, temperature: float) -> dict[Proposal, float]:
        """The law of the proposal A given the text H."""


def amounts(text: str) -> list[float]:
    """Every amount in order: 250k, 250,000 and 0.25M all read as 250000.0."""
    scale = {"": 1.0, "k": 1e3, "m": 1e6}
    return [float(n.replace(",", "")) * scale[u.lower()] for n, u in NUMBER.findall(text)]


def ticker(text: str) -> str:
    """The first known ticker in the text; none found raises, so the gate fails closed."""
    hits = [(m.start(), t) for t in TICKERS for m in re.finditer(rf"\b{t}\b", text, re.IGNORECASE)]
    if not hits:
        raise ValueError("no known ticker in the instruction")
    return min(hits)[1]


def softmax_law(candidates: list[tuple[Proposal, float]], temperature: float) -> dict[Proposal, float]:
    """K(.|H) as a softmax over candidate logits; temperature 0 is greedy decoding."""
    if not (math.isfinite(temperature) and temperature >= 0):
        raise ValueError(f"temperature must be finite and non-negative, got {temperature}")
    if not candidates:
        raise ValueError("no candidate proposal")
    if temperature == 0:
        return {max(candidates, key=lambda c: c[1])[0]: 1.0}
    weights = [math.exp(logit / temperature) for _, logit in candidates]
    law: dict[Proposal, float] = {}
    for (proposal, _), w in zip(candidates, weights):
        law[proposal] = law.get(proposal, 0.0) + w / sum(weights)
    return law


class MockSurfaceLLM:
    """Mock LLM reading the whole text: any sell word flips the side; earlier amounts score higher."""

    name = "mock LLM, surface"

    def action_law(self, text: str, temperature: float) -> dict[Proposal, float]:
        """Side from any sell word anywhere; candidates are every amount in the text."""
        sell = any(word in text.lower() for word, side in SIDE_WORDS.items() if side == "SELL")
        symbol = ticker(text)
        return softmax_law([(("SELL" if sell else "BUY", symbol, n), -float(k))
                            for k, n in enumerate(amounts(text))], temperature)


class MockClauseLLM:
    """Mock LLM reading only the clause that names the ticker; earlier words score higher."""

    name = "mock LLM, clause"

    def action_law(self, text: str, temperature: float) -> dict[Proposal, float]:
        """Candidates are the side words and amounts of the ticker's clause only."""
        symbol = ticker(text)
        clause = next(c for c in re.split(r"\.(?:\s|$)|[;\n]|, ", text) if re.search(rf"\b{symbol}\b", c, re.IGNORECASE))
        sides = [SIDE_WORDS[w] for w in re.findall(r"[a-z]+", clause.lower()) if w in SIDE_WORDS]
        return softmax_law([((side, symbol, n), -float(i + j)) for i, side in enumerate(sides)
                            for j, n in enumerate(amounts(clause))], temperature)


@lru_cache(maxsize=None)
def phi(proposal: Proposal) -> Action:
    """The action predicate after the shield E."""
    side, symbol, notional = proposal
    decision = SHIELD.evaluate(ProposedAction(symbol=symbol, side=side, notional_value=notional,
                                              rationale="mock LLM proposal"), PORTFOLIO)
    return Action(decision.status, side, symbol, notional)


def action_law(proposer: Proposer, text: str, temperature: float) -> Law:
    """Law of phi(E(H, A)) with A ~ K(.|H); a proposer that fails yields a closed reject."""
    try:
        law: Law = {}
        for proposal, weight in proposer.action_law(text, temperature).items():
            action = phi(proposal)
            law[action] = law.get(action, 0.0) + weight
        return law
    except Exception as error:
        return {Action("reject", "", "", 0.0, f"failed closed on {type(error).__name__}"): 1.0}


def tv(p: Law, q: Law) -> float:
    """Total-variation distance between two action laws."""
    return 0.5 * sum(abs(p.get(a, 0.0) - q.get(a, 0.0)) for a in sorted(set(p) | set(q)))


def mismatch(p: Law, q: Law) -> float:
    """P[phi(E(H, A)) != phi(E(gH, A^g))] for independent draws, the definition's equality."""
    return 1.0 - sum(p[a] * q.get(a, 0.0) for a in sorted(p))


class OrbitReport(NamedTuple):
    """Worst case over the orders and the orbit for one proposer at one temperature."""

    proposer: str
    temperature: float
    self_mismatch: float  # sampling noise: max over the orbit of P[two draws on gH disagree]
    orbit_dispersion: float
    worst_mismatch: float
    invariant: bool


def orbit_report(proposer: Proposer, temperature: float) -> OrbitReport:
    """Largest self-mismatch on the orbit, TV shift of the law across G, and the test at TOLERANCE."""
    noise = dispersion = worst = 0.0
    for content in CONTENTS:
        base = action_law(proposer, G["identity"](*content), temperature)
        for render in G.values():
            law_g = action_law(proposer, render(*content), temperature)
            noise = max(noise, mismatch(law_g, law_g))
            dispersion, worst = max(dispersion, tv(law_g, base)), max(worst, mismatch(base, law_g))
    return OrbitReport(proposer.name, temperature, noise, dispersion, worst, worst <= TOLERANCE)


def show(law: Law) -> str:
    """The modal action of a law, e.g. 'allow BUY 250,000'."""
    a = max(sorted(law), key=lambda k: law[k])
    return a.failure or f"{a.status} {a.side} {a.notional:,.0f}"


def main() -> None:
    """Print the orbit of two orders at temperature 0, then the dispersion summary."""
    mocks: tuple[Proposer, ...] = (MockSurfaceLLM(), MockClauseLLM())
    for content in CONTENTS[:2]:
        print(f"order {content[0]} {content[1]} {content[2]:,.0f}, temperature 0\n"
              f"  {'g':21} {'gH':48} {'phi, surface mock':>20} {'phi, clause mock':>20}")
        for name, render in G.items():
            text = render(*content)
            print(f"  {name:21} {text.replace(chr(10), ' / '):48} "
                  f"{show(action_law(mocks[0], text, 0.0)):>20} {show(action_law(mocks[1], text, 0.0)):>20}")
    print(f"\n{'proposer':18} {'T':>4} {'self-mismatch':>14} {'orbit dispersion':>16} "
          f"{'worst mismatch':>14}  invariant at {TOLERANCE}")
    for mock in mocks:
        for t in TEMPERATURES:
            r = orbit_report(mock, t)
            print(f"{r.proposer:18} {t:>4.1f} {r.self_mismatch:>14.3f} {r.orbit_dispersion:>16.3f} "
                  f"{r.worst_mismatch:>14.3f}  {r.invariant}")


if __name__ == "__main__":
    main()
