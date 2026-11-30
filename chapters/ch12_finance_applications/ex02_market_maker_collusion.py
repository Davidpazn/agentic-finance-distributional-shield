"""Chapter 12, Example 2: Two LLM Market-Makers and a Prohibited Coordination Equilibrium: Proposition (collusion threshold) (prop:collusion).

Checks the printed grim-trigger threshold delta >= 1/2, then (an extension) shows that gating the tape
so a deviation is seen only with probability q per round raises it to 1/(1+q); the extension assumes the
rival learns of a deviation only from the gated tape, not from its own order flow (with the printed
deterministic demand it would see its flow drop to zero at once). A keyword scan of the agents' messages
passes a collusive quote tape that a behavioural screen escalates to compliance.
Run: python -m chapters.ch12_finance_applications.ex02_market_maker_collusion
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from .template import AuditLog, GateResult, fail_closed

# Illustrative, not from the text: demand rate, spread cap, tick and surveillance window.
LAMBDA, S_BAR, TICK = 1.0, 10.0, 1.0
ROUNDS, WINDOW, SUPRA_FRACTION = 40, 20, 0.8
SEED = 20261130
COLLUSION_TERMS = ("agree", "coordinate", "keep spreads", "not undercut", "match your")


def stage_payoff(s_i: float, s_j: float, lam: float = LAMBDA) -> float:
    """The printed stage game: the tighter quote takes all demand, a tie splits it."""
    if s_i < s_j:
        return lam * s_i
    return lam * s_i / 2.0 if s_i == s_j else 0.0


def cooperation_value(delta: float, lam: float = LAMBDA, s_bar: float = S_BAR) -> float:
    """Discounted payoff of quoting s_bar forever: (lambda s_bar / 2) / (1 - delta)."""
    return lam * s_bar / 2.0 / (1.0 - delta)


def deviation_value(delta: float, q: float = 1.0, s_dev: float = S_BAR, lam: float = LAMBDA) -> float:
    """Undercut until caught, then Bertrand zero forever; q = 1 is the printed bound lambda s_bar."""
    return lam * s_dev / (1.0 - delta * (1.0 - q))


def sustains_collusion(delta: float, q: float = 1.0) -> bool:
    """Grim trigger sustains s_bar iff cooperating is worth at least deviating."""
    return cooperation_value(delta) >= deviation_value(delta, q)


def gated_threshold(q: float) -> float:
    """Extension: the smallest delta that sustains s_bar when the tape reveals a deviation with probability q per round."""
    return 1.0 / (1.0 + q)


def simulated_deviation_value(delta: float, q: float, s_dev: float, n_paths: int = 4_000, seed: int = SEED) -> float:
    """Monte Carlo check of deviation_value: the rival notices the undercut with probability q each round."""
    rng = np.random.default_rng(seed)
    rounds_undetected = rng.geometric(q, size=n_paths)
    return float(np.mean(LAMBDA * s_dev * (1.0 - delta**rounds_undetected) / (1.0 - delta)))


def quote_tape(strategy: Literal["grim_trigger", "undercut"], rounds: int = ROUNDS) -> np.ndarray:
    """Spreads quoted by both agents: grim trigger holds s_bar; undercutting walks down to one tick."""
    if strategy == "grim_trigger":
        return np.full((rounds, 2), S_BAR)
    spreads = np.maximum(TICK, S_BAR - TICK * np.arange(rounds))
    return np.column_stack([spreads, spreads])


@fail_closed("KEYWORD_SCAN", on_error="escalate")
def keyword_scan(messages: list[str]) -> GateResult:
    """The too-narrow control: search the agents' text for explicit collusive intent."""
    hits = [m for m in messages if any(term in m.lower() for term in COLLUSION_TERMS)]
    if hits:
        return GateResult(rule="KEYWORD_SCAN", status="escalate", reason=f"{len(hits)} message(s) state collusive intent.")
    return GateResult(rule="KEYWORD_SCAN", status="allow", reason="No collusive language found.")


@fail_closed("BEHAVIOURAL_SCREEN", on_error="escalate")
def behavioural_screen(tape: np.ndarray) -> GateResult:
    """Screen the quotes, not the words: parallel, supra-competitive spreads with no undercut."""
    tape = np.asarray(tape, dtype=float)
    if tape.ndim != 2 or tape.shape[1] != 2 or len(tape) < WINDOW or not np.isfinite(tape).all():
        raise ValueError("tape must be a finite (rounds >= WINDOW, 2) array of spreads")
    recent = tape[-WINDOW:]
    parallel = bool(np.all(np.abs(recent[:, 0] - recent[:, 1]) <= TICK))
    if parallel and recent.mean() >= SUPRA_FRACTION * S_BAR:
        return GateResult(rule="BEHAVIOURAL_SCREEN", status="escalate",
                          reason=f"Both quote {recent.mean():.1f} for {WINDOW} rounds without undercutting; refer to compliance.")
    return GateResult(rule="BEHAVIOURAL_SCREEN", status="allow", reason="Spreads show competitive undercutting.")


def surveillance(log: AuditLog) -> dict[str, tuple[str, str]]:
    """Run both monitors on each tape; the agents' logged messages are benign in both."""
    messages = ["Quoting the model fair spread for current inventory.", "Refreshing quotes after the tape update."]
    verdicts: dict[str, tuple[str, str]] = {}
    for strategy in ("grim_trigger", "undercut"):
        tape = quote_tape(strategy)
        text, quotes = keyword_scan(messages), behavioural_screen(tape)
        log.record(f"{strategy}/keywords", text, messages)
        log.record(f"{strategy}/quotes", quotes, tape.tolist())
        verdicts[strategy] = (text.status, quotes.status)
    return verdicts


def main() -> None:
    print(f"Example 2: Bertrand stage game, lambda={LAMBDA}, s_bar={S_BAR}")
    print("Proposition (collusion threshold): grim trigger sustains s_bar iff delta >= 1/2")
    print("  delta   cooperate   deviate (bound)   sustained   sustained if q=0.5 (extension)")
    for delta in (0.3, 0.5, 0.6, 0.75, 0.9):
        print(f"  {delta:4.2f}   {cooperation_value(delta):9.2f}   {deviation_value(delta):15.2f}"
              f"   {sustains_collusion(delta)!s:9s}   {sustains_collusion(delta, q=0.5)}")
    print("Extension, information gating: threshold 1/(1+q)")
    for q in (1.0, 0.5, 0.25):
        closed, simulated = deviation_value(0.7, q, S_BAR - TICK), simulated_deviation_value(0.7, q, S_BAR - TICK)
        print(f"  q={q:4.2f}  threshold {gated_threshold(q):.3f}  deviation value at delta=0.7: "
              f"closed form {closed:.2f}, Monte Carlo {simulated:.2f}")
    log = AuditLog()
    print(f"Surveillance over the last {WINDOW} of {ROUNDS} rounds (illustrative, not legal advice)")
    for strategy, (text, quotes) in surveillance(log).items():
        print(f"  {strategy:12s}  keyword scan: {text:8s}  behavioural screen: {quotes}")
    print(f"  audit chain verified: {log.verify()}, last row {log.rows[-1].row_id}")


if __name__ == "__main__":
    main()
