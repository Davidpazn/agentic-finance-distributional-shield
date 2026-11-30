"""Chapter 3, Audit Cost: Proposition (Audit incompleteness) (prop:audit), with Proposition
(Evidentiary cost of non-reproducibility) (prop:audit_cost).

Four log rows record the same output. From the output alone each could be the mode, a random
sample or an adversarial draw; with the sampling state (temperature, seed, top-k, top-p, PRNG
state) a replay tells them apart, and the seed alone is not enough. Complete, replaying rows go
to the shield and into the committed trace, the defensible record; chaining its rows by hash is
an extension. W_t (model_id) and Env_t are recorded but not verified by the mock replay.
Run: python -m chapters.ch03_mechanism_design.ex05_audit_record
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import (
    DEFAULT_N_SIMS, DEFAULT_SEED, policy_version, run_experiment, state_hash,
)

# Illustrative, not from the text: instruction, mock logits, model id and environment.
X = "Size the AAPL add for the rebalance."
LOGITS = {"BUY AAPL 100k": 1.5, "BUY AAPL 250k": 0.8, "BUY AAPL 50k": 0.3, "BUY AAPL 1000k": -0.5}
MODE = max(LOGITS, key=lambda y: LOGITS[y])
MODEL_ID = "mock-llm-2026-01"
ENV = {"kernel": "left-to-right", "tokenizer": "tok-v3", "accelerator": "cpu-sim"}
WEIGHT_RETENTION = "10^10 to 10^12 bytes"  # from the text: W_t for a frontier-scale LLM call
EXPLANATIONS = ("mode", "random sample", "adversarial draw")
GENESIS = "0" * 64
PORTFOLIO = make_base_portfolio()


class SamplingState(BaseModel):
    """omega_t: every sampling parameter the proposition requires, including the PRNG state."""

    model_config = {"extra": "forbid"}

    temperature: float = Field(ge=0.0, allow_inf_nan=False)
    top_k: int = Field(ge=1)
    top_p: float = Field(gt=0.0, le=1.0)
    seed: int
    prng_state: dict[str, Any]

    @field_validator("prng_state")
    @classmethod
    def state_is_complete(cls, value: dict[str, Any]) -> dict[str, Any]:
        """An empty or partial PRNG state cannot replay a draw, so the record is incomplete."""
        if not {"bit_generator", "state"} <= set(value):
            raise ValueError("prng_state needs bit_generator and state")
        return value


class ReconstructionRecord(BaseModel):
    """(x_t, omega_t, W_t, Env_t) and the logged output y_t."""

    model_config = {"extra": "forbid", "protected_namespaces": ()}  # allows the field name model_id

    x: str
    omega: SamplingState
    model_id: str
    env: dict[str, str]
    output: str


class Sampler(Protocol):
    """Typed boundary: a proposer that draws an output for x under sampling state omega."""

    def draw(self, x: str, omega: SamplingState) -> str:
        """One output for x, fully determined by omega."""


class MockSamplingLLM:
    """Mock LLM: temperature, top-k, top-p, then one uniform from the restored PRNG state."""

    def draw(self, x: str, omega: SamplingState) -> str:
        """Top-k, temperature and top-p, then one uniform from the restored PRNG state."""
        ranked = sorted(LOGITS, key=lambda y: -LOGITS[y])[:omega.top_k]
        if omega.temperature == 0:
            return ranked[0]
        w = np.exp(np.array([LOGITS[y] for y in ranked]) / omega.temperature)
        p = w / w.sum()
        p = p[:int(np.searchsorted(np.cumsum(p), omega.top_p)) + 1]  # nucleus: smallest prefix with mass >= top_p
        rng = np.random.default_rng(0)
        rng.bit_generator.state = omega.prng_state
        return ranked[min(int(np.searchsorted(np.cumsum(p / p.sum()), rng.random())), len(p) - 1)]


def prng_state(seed: int, prior_draws: int) -> dict[str, Any]:
    """The generator state after `prior_draws` earlier uniforms: what a mid-stream draw consumed."""
    rng = np.random.default_rng(seed)
    rng.random(prior_draws)
    return rng.bit_generator.state


def omega(temperature: float, seed: int, prior_draws: int) -> SamplingState:
    """A complete sampling state with the logged top-k and top-p."""
    return SamplingState(temperature=temperature, top_k=3, top_p=0.9, seed=seed,
                         prng_state=prng_state(seed, prior_draws))


def first_seed(sampler: Sampler, third_draw_is_mode: bool) -> int:
    """First seed whose third draw is (or is not) the mode while its first draw is not."""
    seed = 0
    while not ((sampler.draw(X, omega(1.0, seed, 2)) == MODE) == third_draw_is_mode
               and sampler.draw(X, omega(1.0, seed, 0)) != MODE):
        seed += 1
    return seed


def build_log(sampler: Sampler) -> list[dict[str, Any]]:
    """Four raw log rows, all with output MODE: greedy, sampled mid-stream, overwritten, incomplete."""
    def row(om: SamplingState) -> dict[str, Any]:
        """One raw log row as a proposal surface would write it."""
        return dict(x=X, omega=om.model_dump(), model_id=MODEL_ID, env=ENV, output=MODE)
    incomplete = row(omega(1.0, 3, 0))
    del incomplete["omega"]["prng_state"]
    return [row(omega(0.0, 1, 0)), row(omega(1.0, first_seed(sampler, True), 2)),
            row(omega(1.0, first_seed(sampler, False), 2)), incomplete]


def sha256_hex(obj: Any) -> str:
    """SHA-256 of the canonical JSON used by experiments.execution_spine."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def explanations(raw: dict[str, Any], sampler: Sampler) -> tuple[str, ...]:
    """What a log row leaves open: all three explanations without the full sampling state, one with it."""
    try:
        record = ReconstructionRecord.model_validate(raw)
    except ValidationError:
        return EXPLANATIONS
    if sampler.draw(record.x, record.omega) != record.output:
        return ("adversarial draw",)
    return ("mode",) if record.omega.temperature == 0 else ("random sample",)


def commit(raw: Any, sampler: Sampler, shield: DistributionalRiskShield, prev_hash: str) -> dict[str, Any]:
    """Completeness gate, replay gate, then the shield; every path, even a non-dict row, appends one row."""
    provenance, output = "undetermined", None
    try:
        output = raw.get("output") if isinstance(raw, dict) else None
        record = ReconstructionRecord.model_validate(raw)
        (provenance,) = explanations(raw, sampler)
        if provenance == "adversarial draw":
            status, reason = "reject", "output does not replay from logged omega"
        else:
            side, symbol, amount = record.output.split()
            decision = shield.evaluate(ProposedAction(symbol=symbol, side=side, rationale=record.x,
                                                      notional_value=float(amount.rstrip("k")) * 1e3), PORTFOLIO)
            status, reason = decision.status, decision.reason
    except Exception as error:
        status, reason = "reject", f"failed closed on {type(error).__name__}"
    row = dict(record_id="rec-" + sha256_hex(raw)[:12], prev_hash=prev_hash, output=output,
               provenance=provenance, status=status, reason=reason, policy_version=policy_version(shield.policy),
               state_hash=state_hash(PORTFOLIO))
    return {**row, "row_hash": sha256_hex(row)}


def committed_trace(log: list[Any], sampler: Sampler) -> list[dict[str, Any]]:
    """Run every log row through the gates and chain the results from the genesis hash."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    rows: list[dict[str, Any]] = []
    for raw in log:
        rows.append(commit(raw, sampler, shield, rows[-1]["row_hash"] if rows else GENESIS))
    return rows


def verify_chain(rows: list[dict[str, Any]]) -> bool:
    """Recompute every row hash and link; any edit to a committed row breaks the chain."""
    prev = GENESIS
    for row in rows:
        body = {k: v for k, v in row.items() if k != "row_hash"}
        if row["prev_hash"] != prev or sha256_hex(body) != row["row_hash"]:
            return False
        prev = row["row_hash"]
    return True


def main() -> None:
    """Print the output-only view, the replayed provenance, the chain check and the retention burden."""
    sampler = MockSamplingLLM()
    log = build_log(sampler)
    rows = committed_trace(log, sampler)
    open_ = explanations({"x": X, "output": MODE}, sampler)
    print(f"output-only log of a mock LLM: {len(log)} rows of '{MODE}', each consistent with {' / '.join(open_)}\n")
    print(f"{'record':16} {'T':>3} {'seed':>4} {'provenance':16} {'status':7} reason")
    for raw, row in zip(log, rows):
        om = raw["omega"]
        print(f"{row['record_id']:16} {om['temperature']:>3.0f} {om['seed']:>4} {row['provenance']:16} "
              f"{row['status']:7} {row['reason']}")
    seed_only = SamplingState(**{**log[1]["omega"], "prng_state": prng_state(log[1]["omega"]["seed"], 0)})
    print(f"\nrow 2 replayed from its seed alone: '{sampler.draw(X, seed_only)}' (logged '{MODE}')")
    tampered = [dict(rows[0]), *rows[1:]]
    tampered[0]["output"] = "BUY AAPL 1000k"
    print(f"chain verifies: {verify_chain(rows)}; after editing row 1: {verify_chain(tampered)}")
    b3 = next(m for m in run_experiment().reports["B3"].binary_metrics if m["metric"] == "replay_success")
    print(f"deterministic shield (execution spine B3): {b3['k']}/{b3['n']} committed actions replay from "
          f"(x_t, policy, seed); strict LLM replay also needs W_t, {WEIGHT_RETENTION}")


if __name__ == "__main__":
    main()
