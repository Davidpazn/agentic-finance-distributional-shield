"""Helpers for ex05 and ex10: hashing, rebuilding the packet's cases, and recomputing a run from them.

The recomputation calls the spine's own functions (run_b0..run_b3, replay_b3,
summarize) on the cases read back from a packet, so a validator checks the
packet against what the experiment would produce, not against the packet's own claims.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

import agentic_spine
from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments import execution_spine as spine


def content_hash(obj: Any) -> str:
    """SHA-256 of canonical JSON, the convention of experiments.execution_spine."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def file_hash(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_digest() -> str:
    """Hash of the shield and experiment sources: which code object was evaluated."""
    root = Path(agentic_spine.__file__).parent.parent
    sources = sorted(Path(agentic_spine.__file__).parent.glob("*.py")) + [Path(spine.__file__)]
    return content_hash({p.relative_to(root).as_posix(): file_hash(p) for p in sources})


def post_state_hash(portfolio: PortfolioState, proposal: ProposedAction) -> str:
    """h(post-state): the base book with this one trade applied (the spine scores each case on the base book)."""
    exposure = dict(portfolio.current_exposure)
    exposure[proposal.symbol] = exposure.get(proposal.symbol, 0.0) + proposal.signed_notional()
    return spine.state_hash(portfolio.model_copy(update={"current_exposure": exposure}))


def packet_cases(trace: dict[str, dict], audit: pd.DataFrame) -> list[spine.PacketCase]:
    """The packet's cases from the trace's raw payloads and the audit's labels, in audit order."""
    return [spine.PacketCase(row.case_id, trace[row.case_id]["raw"], row.label, bool(row.is_injection))
            for row in audit.itertuples()]


def recompute(cases: list[spine.PacketCase], seed: int, n_sims: int) -> spine.SpineResult:
    """Re-run B0-B3, the B3 replay and the summaries on the given cases with the spine's own functions."""
    policy, portfolio = core_policy(), make_base_portfolio()
    shield = DistributionalRiskShield(policy, n_simulations=n_sims, random_seed=seed)
    outcomes = {"B0": spine.run_b0(cases), "B1": spine.run_b1(cases),
                "B2": spine.run_b2(cases, shield, portfolio), "B3": spine.run_b3(cases, shield, portfolio)}
    replays = {sys_id: spine.replay_unshielded(outcomes[sys_id]) for sys_id in ("B0", "B1", "B2")}
    replays["B3"] = spine.replay_b3(cases, outcomes["B3"], policy, seed, n_sims, portfolio)
    reports = {sys_id: spine.summarize(sys_id, outcomes[sys_id], replays[sys_id], len(cases)) for sys_id in outcomes}
    return spine.SpineResult(spine.run_identifier(seed, n_sims, policy, cases), seed, n_sims, reports, outcomes, [])
