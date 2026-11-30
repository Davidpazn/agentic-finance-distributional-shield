"""Chapter 4, The Three-Game Decomposition and When a Protocol Forbids a Class of Equilibria: Proposition
(Cheap talk strictly enlarges the equilibrium set) and Proposition (Removal-based protocol exclusion).

A desk agent knows a client's order direction theta; a market-making agent sets a quote skew on a
five-point grid. Over every pure-strategy equilibrium, free messages add one in which theta leaks into
the quote (when |b| <= 1/2); removing the message class removes it and keeps the babbling one. In the
market-maker example, grim trigger sustains a collusive spread only while the tape is readable
(delta >= 1/2); removing read_tape excludes it at every delta.
Run: python -m chapters.ch04_substrate_memory.ex11_protocol_exclusion
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import pandas as pd

THETAS = (0, 1)  # the client sells or buys, equally likely
FREE_MESSAGES = ("m0", "m1")
TYPED_MESSAGES = ("m0",)  # the restricted protocol: one null message, i.e. the object-level game alone

# illustrative, not from the text
SKEWS = (0.0, 0.25, 0.5, 0.75, 1.0)
BIASES = (0.1, 0.3, 0.6, 0.9)
DEMAND, COLLUSIVE_SPREAD = 1.0, 0.02
DELTAS = (0.3, 0.49, 0.5, 0.7, 0.95)


def u_receiver(a: float, theta: int) -> float:
    """The market-making agent wants its skew to match the client's direction."""
    return -(a - theta) ** 2


def u_sender(a: float, theta: int, b: float) -> float:
    """The desk agent wants the skew shifted by its bias b: interests partially aligned."""
    return -(a - theta - b) ** 2


def equilibria(messages: tuple[str, ...], b: float) -> list[dict[str, Any]]:
    """Every pure Nash equilibrium of the object-level game times the communication game over messages M."""
    if not math.isfinite(b):
        raise ValueError("the sender's bias must be finite")
    found = []
    receiver_rules = [dict(zip(messages, skews)) for skews in itertools.product(SKEWS, repeat=len(messages))]
    for sigma in itertools.product(messages, repeat=len(THETAS)):  # sigma[theta] is the message sent
        for rho in receiver_rules:
            sender_best = all(u_sender(rho[sigma[t]], t, b) >= max(u_sender(rho[m], t, b) for m in messages)
                              for t in THETAS)
            value = sum(u_receiver(rho[sigma[t]], t) for t in THETAS)
            receiver_best = all(value >= sum(u_receiver(alt[sigma[t]], t) for t in THETAS)
                                for alt in receiver_rules)
            if sender_best and receiver_best:
                found.append({"sigma": sigma, "rho": rho, "outcome": tuple(rho[sigma[t]] for t in THETAS)})
    return found


def leaks(equilibrium: dict[str, Any]) -> bool:
    """The bad class: the quote depends on the client's direction."""
    return len(set(equilibrium["outcome"])) > 1


def cheap_talk_row(b: float) -> dict[str, Any]:
    """Cheap talk: embedding and strictness in outcomes. Removal: conditions (i), (ii) and the result."""
    free, alone = equilibria(FREE_MESSAGES, b), equilibria(TYPED_MESSAGES, b)
    removed = set(FREE_MESSAGES) - set(TYPED_MESSAGES)
    prior_actions = {e["outcome"][0] for e in alone}  # Gamma_O's equilibria: one skew whatever theta is
    babbling = [{"sigma": ("m0",) * len(THETAS), "rho": dict.fromkeys(FREE_MESSAGES, a),
                 "outcome": (a,) * len(THETAS)} for a in prior_actions]
    bad, good = [e for e in free if leaks(e)], [e for e in free if not leaks(e)]
    return {"b": b, "outcomes_O": sorted({e["outcome"] for e in alone}),
            "outcomes_O_x_C": sorted({e["outcome"] for e in free}),
            "embeds": all(e in free for e in babbling),
            "strict_in_outcomes": len({e["outcome"] for e in free}) > len({e["outcome"] for e in alone}),
            "cond_i": all(any(m in removed for m in e["sigma"]) for e in bad),
            "cond_ii": {e["outcome"] for e in good} <= {e["outcome"] for e in alone},
            "leak_after_removal": any(leaks(e) for e in alone)}


def grim_trigger_sustainable(delta: float, read_tape: bool) -> bool:
    """Grim trigger on the collusive spread (Chapter 12, Proposition (collusion threshold)), with or
    without read_tape."""
    if not 0.0 < delta < 1.0:
        raise ValueError("the discount factor must lie in (0, 1)")
    cooperate = DEMAND * COLLUSIVE_SPREAD / 2.0 / (1.0 - delta)
    # With the tape, an undercut is seen and punished with zero spreads; without it, it is never seen.
    deviate = DEMAND * COLLUSIVE_SPREAD if read_tape else DEMAND * COLLUSIVE_SPREAD / (1.0 - delta)
    return cooperate >= deviate


def main() -> None:
    """Print the cheap-talk and removal results for each bias, then the market-maker table."""
    print("Sender-receiver game: Gamma_O alone against Gamma_O x Gamma_C with free messages")
    print(pd.DataFrame([cheap_talk_row(b) for b in BIASES]).to_string(index=False))
    rows = [{"delta": d, "collusion with read_tape": grim_trigger_sustainable(d, True),
             "collusion without read_tape": grim_trigger_sustainable(d, False)} for d in DELTAS]
    print("\nRepeated Bertrand market makers: is the collusive spread sustainable by grim trigger?")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
