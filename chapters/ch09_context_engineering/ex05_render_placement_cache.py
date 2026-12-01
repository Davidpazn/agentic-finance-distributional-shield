"""Chapter 9, Attention Distribution and Position Bias: Empirical Claim (Position Bias in Causal Attention) and Corollary (Optimal Critical Information Placement), with Prompt Caching.

Renders the ex01 packet two ways and measures the attention its critical lines receive. Under
the decay law as printed, E[alpha_j] ~ (L-j+1)^-beta, the first positions get the least
attention, so the Corollary's "place at the beginning" needs a separate primacy assumption
(an extension here). A stable prefix also makes the prompt cacheable, and a cache keyed by
content and V_t refuses a prefix that outlived its policy.
Run: python -m chapters.ch09_context_engineering.ex05_render_placement_cache
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

from experiments.execution_spine import policy_version

from .contracts import ContextPacket, content_hash, estimated_tokens
from .ex01_context_packet import scenario_packets

BETAS = (0.5, 0.8)  # as printed: beta ~ 0.5-0.8 in measured ranges

# Illustrative, not from the text: the weight of the primacy term in the U-shaped extension,
# the number of retrieved filler notes that make the context long, and the tool schema text.
PRIMACY_WEIGHT = 1.0
N_NOTES = 60
TOOL_SCHEMA = "TOOLS: propose_trade(symbol: str, side: BUY|SELL, notional_value: float, rationale: str)"


def mean_attention(q: np.ndarray, k: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Definition (Attention Score Distribution): bar alpha_j from position L, averaged over the H heads.

    q is (H, d_k) at position L and k is (H, L, d_k). The additive positional logit bias (length L)
    is an extension, not part of the Definition; with bias 0 this is the Definition exactly."""
    logits = np.einsum("hd,hld->hl", q, k) / np.sqrt(q.shape[1]) + bias
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)).mean(axis=0)


def decay_as_printed(length: int, beta: float) -> np.ndarray:
    """E[bar alpha_j] proportional to (L - j + 1)^-beta, normalised over j = 1..L."""
    profile = (length - np.arange(1, length + 1) + 1.0) ** -beta
    return profile / profile.sum()


def u_shaped(length: int, beta: float) -> np.ndarray:
    """Extension: the printed recency term plus a primacy term PRIMACY_WEIGHT * j^-beta."""
    j = np.arange(1, length + 1)
    profile = (length - j + 1.0) ** -beta + PRIMACY_WEIGHT * j ** -beta
    return profile / profile.sum()


def segments(packet: ContextPacket, planned: bool, request_id: str) -> list[tuple[str, str, bool]]:
    """(label, text, critical) in render order; planned puts the stable prefix first and restates limits last."""
    policy, task = packet.authority.policy, packet.task
    system = (f"SYSTEM: {packet.authority.desk_id}; policy {packet.versions['policy']}; desk limit "
              f"{policy.desk_risk_limit:,.0f}; single name {policy.max_symbol_weight:.0%}; restricted "
              f"{', '.join(sorted(policy.restricted_list))}")
    header = f"REQUEST {request_id}"
    evidence = "\n".join(f"EVIDENCE [{e.source_id}] {e.field} = {e.value}" for e in packet.evidence)
    notes = [f"RETRIEVED [doc-{i:03d}] sector commentary: flows mixed, no change to guidance, see disclosures"
             for i in range(N_NOTES)]
    restated = f"CONSTRAINTS: desk limit {policy.desk_risk_limit:,.0f}; restricted {', '.join(sorted(policy.restricted_list))}"
    task_line = f"TASK: {task.side} {task.symbol} notional={task.notional_value:.0f}"
    if planned:
        return ([("system", system, True), ("tools", TOOL_SCHEMA, False), ("evidence", evidence, False)]
                + [("note", n, False) for n in notes]
                + [("memory", "\n".join(packet.memory), False), ("request", header, False),
                   ("constraints", restated, True), ("task", task_line, True)])
    half = N_NOTES // 2
    return ([("request", header, False)] + [("note", n, False) for n in notes[:half]]
            + [("system", system, True), ("tools", TOOL_SCHEMA, False)]
            + [("note", n, False) for n in notes[half:]]
            + [("evidence", evidence, False), ("memory", "\n".join(packet.memory), False), ("task", task_line, True)])


def attention_on(parts: list[tuple[str, str, bool]], profile_of: str, beta: float,
                 labels: Optional[set[str]] = None) -> float:
    """Expected attention mass on the given segments (default: the critical ones), laid out by estimated tokens."""
    sizes = [estimated_tokens(text) for _, text, _ in parts]
    length = sum(sizes)
    profile = decay_as_printed(length, beta) if profile_of == "as printed" else u_shaped(length, beta)
    edges = np.concatenate(([0], np.cumsum(sizes)))
    chosen = [i for i, (label, _, critical) in enumerate(parts) if (label in labels if labels else critical)]
    return float(sum(profile[edges[i]:edges[i + 1]].sum() for i in chosen))


def stable_prefix(parts: list[tuple[str, str, bool]]) -> str:
    """The leading run of segments that do not change between requests (cacheable)."""
    prefix = []
    for label, text, _ in parts:
        if label not in ("system", "tools"):
            break
        prefix.append(text)
    return "\n".join(prefix)


class PromptCache:
    """Prefix cache keyed by the hash of the prefix and V_t, so a policy change changes the key."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def lookup(self, prefix: str, versions: dict[str, str]) -> bool:
        """True on a hit; a miss stores the prefix under its new key."""
        key = content_hash({"prefix": prefix, "versions": versions})
        hit = key in self.entries
        self.entries[key] = prefix
        return hit


def admit_cached_prefix(prefix: str, packet: ContextPacket) -> str:
    """A prefix may be reused only if its SYSTEM line names the policy version in force; else it fails closed."""
    try:
        current = policy_version(packet.authority.policy)
        cached = re.search(r"^SYSTEM: [^\n]*?; policy ([^;\n]+);", prefix, re.MULTILINE)
        if cached and cached.group(1) == current:
            return "reuse"
        return "reject: cached prefix outlived its policy"
    except Exception as error:
        return f"reject: prefix check failed closed on {type(error).__name__}"


def run() -> dict[str, object]:
    """Attention on critical lines per order, the printed law's implied numbers, and the cache checks."""
    packet = scenario_packets()["complete"]
    orders = {name: segments(packet, name == "planned", "req-0001") for name in ("naive", "planned")}
    length = sum(estimated_tokens(text) for _, text, _ in orders["planned"])
    implied = {beta: (decay_as_printed(length, beta)[0] / decay_as_printed(length, beta)[-1],
                      decay_as_printed(length, beta)[: length // 10].sum(),
                      decay_as_printed(length, beta)[-(length // 10):].sum()) for beta in BETAS}
    profiles = ("as printed", "U-shaped")
    attention = {(name, profile, beta): attention_on(parts, profile, beta)
                 for name, parts in orders.items() for profile in profiles for beta in BETAS}
    system_only = {(name, profile): attention_on(parts, profile, 0.5, {"system"})
                   for name, parts in orders.items() for profile in profiles}
    # An identity, not evidence: with q = 0 the keys drop out and softmax(-beta log(L-j+1)) is the printed law.
    j = np.arange(1, length + 1)
    identity_gap = float(np.abs(mean_attention(np.zeros((1, 1)), np.zeros((1, length, 1)),
                                               -0.5 * np.log(length - j + 1.0)) - decay_as_printed(length, 0.5)).max())
    cache, cached_share = PromptCache(), {}
    for name in orders:
        warm, second = (stable_prefix(segments(packet, name == "planned", rid)) for rid in ("req-0001", "req-0002"))
        cache.lookup(warm, packet.versions)
        hit = second != "" and cache.lookup(second, packet.versions)
        cached_share[name] = estimated_tokens(second) / length if hit else 0.0
    tightened = packet.authority.policy.model_copy(update={"desk_risk_limit": 500_000.0})
    changed = packet.model_copy(update={
        "authority": packet.authority.model_copy(update={"policy": tightened}),
        "versions": {**packet.versions, "policy": policy_version(tightened)}})
    old_prefix = stable_prefix(orders["planned"])
    return {"length": length, "implied": implied, "attention": attention, "system_only": system_only,
            "identity_gap": identity_gap, "cached_share": cached_share,
            "hit_after_change": cache.lookup(stable_prefix(segments(changed, True, "req-0003")), changed.versions),
            "stale_reuse": admit_cached_prefix(old_prefix, changed), "fresh_reuse": admit_cached_prefix(old_prefix, packet)}


def main() -> None:
    """Print the printed law's implications, attention on critical lines, and the cache checks."""
    r = run()
    print(f"Decay law as printed, L = {r['length']:,} estimated tokens (4 chars/token)")
    for beta, (ratio, first, last) in r["implied"].items():
        print(f"  beta {beta}: position 1 gets {ratio:.4f} of position L; first 10% of positions {first:.1%}, "
              f"last 10% {last:.1%}")
    print(f"\n{'order':<8} {'profile':<22} " + " ".join(f"{'beta ' + str(b):>9}" for b in BETAS))
    for name in ("naive", "planned"):
        for profile in ("as printed", "U-shaped"):
            label = profile if profile == "as printed" else "U-shaped (extension)"
            print(f"{name:<8} {label:<22} " + " ".join(f"{r['attention'][(name, profile, b)]:>9.1%}" for b in BETAS))
    s = r["system_only"]
    print(f"system block alone, beta 0.5: as printed {s[('planned', 'as printed')]:.2%} at the beginning vs "
          f"{s[('naive', 'as printed')]:.2%} mid-context; U-shaped (extension) {s[('planned', 'U-shaped')]:.2%} vs "
          f"{s[('naive', 'U-shaped')]:.2%}")
    print(f"identity: softmax(-beta log(L-j+1)) against the printed law, max gap {r['identity_gap']:.1e}")
    print(f"\nprefix cache across two requests: planned {r['cached_share']['planned']:.1%} of tokens cached, "
          f"naive {r['cached_share']['naive']:.1%}; after a policy change the key changes "
          f"(hit: {r['hit_after_change']})")
    print(f"old cached prefix, same policy: {r['fresh_reuse']}; after the change: {r['stale_reuse']}")


if __name__ == "__main__":
    main()
