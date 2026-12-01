"""Chapter 15, Capstone: Execution Agent: Numerical Companion.

Ninety minutes of the execution agent on a synthetic market with illustrative parameters, using the hardened flow
(the printed flow has no branch for the k=3 recommendation): the deterministic core supplies the Almgren-Chriss
schedule and the capped size, a mock LLM proposes typed child orders, and an IOC child fills only at or inside
its limit. Scripted to match the text: the k=3 news, recommendation and the trader's reduced acceleration; the
k=7 proposals of 24,000 and 19,500 shares; 45,000 shares displayed at k=7. Computed: every fill, the shortfall
and its spread across seeds. The rejection, fallback and escalation counts come only from the two scripted
steps, so they are not results. Shortfall on filled shares is selected: a buy limit fills only when the price
is at or below it, so that figure leans negative; the output also prices every submitted share at the model
price and counts the shares left unfilled, which are not costed. `k7_under_printed_listings` replays k=7 under
the printed flow and gate. Notice the unfilled remainder: at a 15% cap, 250,000 shares do not fit in 90 minutes.
Run: python -m chapters.ch15_practitioner_playbook.ex11_capstone_numerical_companion
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from chapters.ch15_practitioner_playbook.capstone_hardened import execution_agent_step_hardened, resume_after_approval
from chapters.ch15_practitioner_playbook.capstone_core import (AuditTrail, DeterministicCore, SendToTrader, StepResult,
                                                               wire)
from chapters.ch15_practitioner_playbook.capstone_rules import (
    ADV, ARRIVAL_PRICE, HORIZON_MINUTES, PARENT, PARTICIPATION_CAP, SESSION_MINUTES, SIGMA_PER_SQRT_MIN, SPREAD,
    STEP_MINUTES, STEP_VOLUME, ChildOrderProposal, ExecutionState)
from chapters.ch15_practitioner_playbook.ex03_autonomy_gate import autonomy_gate, autonomy_gate_hardened
from chapters.ch15_practitioner_playbook.ex10_capstone_execution_agent import execution_agent_step, make_gate
from experiments.execution_spine import DEFAULT_SEED

X0, NEWS_STEP, OVERSIZE_STEP, K7_DISPLAYED = 250_000, 3, 7, 45_000  # as printed
TEXT = {"child orders submitted": "18", "shield rejections (scripted steps)": "4",
        "filled at safe fallback (scripted steps)": "2", "human escalations (scripted steps)": "1",
        "policy breaches (fills above a limit)": "0", "restricted-list matches": "0", "latency p95": "190 ms",
        "implementation shortfall": "3.4 bp", "shield coverage": "4/18"}
# Illustrative, not from the text: kappa (the text gives no impact estimate), the displayed-size process, the
# temporary-impact coefficient, the acceleration factors at k=3 (model 1.5, trader 1.25) and the seed count.
KAPPA, DISPLAYED_LEVEL, DISPLAYED_VOL, IMPACT_BP_PER_PARTICIPATION = 0.02, 60_000, 0.25, 10.0
MODEL_ACCELERATION, TRADER_ACCELERATION, DISPERSION_SEEDS = 1.5, 1.25, 20
N_STEPS = int(HORIZON_MINUTES / STEP_MINUTES)


def ac_schedule(X0: float, kappa: float, T: float, t: float) -> float:
    """Almgren-Chriss holdings still to trade at time t: x*(t) = X0 sinh(kappa (T - t)) / sinh(kappa T)."""
    return X0 * math.sinh(kappa * (T - t)) / math.sinh(kappa * T)


class SyntheticMarket:
    """Illustrative synthetic market: seeded mid-price and displayed-size paths, with the text's 45,000 at k=7."""

    def __init__(self, seed: int = DEFAULT_SEED):
        rng = np.random.default_rng(seed)
        shocks = rng.standard_normal(N_STEPS)
        returns = SIGMA_PER_SQRT_MIN * math.sqrt(STEP_MINUTES) * shocks[:-1]
        self.mid = ARRIVAL_PRICE * np.cumprod(np.r_[1.0, 1.0 + returns])
        self.displayed = DISPLAYED_LEVEL * np.exp(DISPLAYED_VOL * rng.standard_normal(N_STEPS))

    @staticmethod
    def step(minute: float) -> int:
        return min(int(minute // STEP_MINUTES), N_STEPS - 1)

    def snapshot(self, minute: float) -> dict[str, float]:
        k = self.step(minute)
        baseline = ac_schedule(X0, KAPPA, HORIZON_MINUTES, k * STEP_MINUTES) - ac_schedule(
            X0, KAPPA, HORIZON_MINUTES, (k + 1) * STEP_MINUTES)
        return {"spread": SPREAD, "displayed": K7_DISPLAYED if k == OVERSIZE_STEP else float(self.displayed[k]),
                "volatility": SIGMA_PER_SQRT_MIN, "volume": STEP_VOLUME, "baseline": baseline}

    def fill_price(self, quantity: int, side: str, minute: float) -> float:
        """Mid, plus half the spread and a temporary impact against the trader."""
        cost = SPREAD / 2 + ARRIVAL_PRICE * IMPACT_BP_PER_PARTICIPATION / 1e4 * quantity / STEP_VOLUME
        return float(self.mid[self.step(minute)] + (cost if side == "BUY" else -cost))


class MockExecutionLLM:
    """Mock LLM: proposes the core's capped baseline, except at the steps the text scripts."""

    def __init__(self, script: Optional[dict[int, list[int]]] = None):
        self.script = {OVERSIZE_STEP: [24_000, 19_500]} if script is None else script

    def pending(self, k: int) -> bool:
        return bool(self.script.get(k))

    def propose_action(self, state: ExecutionState, context: list[str]) -> ChildOrderProposal:
        k = round(state.minute / STEP_MINUTES)
        quantity, action, reason = state.capped_baseline, "SUBMIT_CHILD_ORDER", "SCHEDULE"
        if self.script.get(k):
            quantity = self.script[k].pop(0)
        elif any("pre-announcement" in doc for doc in context):
            quantity, action = math.floor(quantity * MODEL_ACCELERATION), "RECOMMEND_CHILD_ORDER"
            reason = "MATERIAL_NEWS"
        return ChildOrderProposal.model_construct(
            action_type=action if quantity > 0 else "NO_ACTION", parent_order_id=state.parent_order_id,
            symbol=state.symbol, side=state.side, quantity=quantity, limit_price=state.limit_price, venue="VEN-01",
            time_in_force="IOC", reason_code=reason, idempotency_key=f"{state.parent_order_id}-k{k:02d}-{quantity}",
            rationale=f"Scheduler baseline {state.scheduler_baseline:,} shares, capped at {state.capped_baseline:,}.")


class NewsRetrieval:
    """Approved summaries; at k=3 the competitor pre-announcement from the text."""

    def __init__(self, core: DeterministicCore):
        self.core = core

    def get_approved_context(self, symbol: str) -> list[str]:
        if round(self.core.minute / STEP_MINUTES) == NEWS_STEP:
            return ["Competitor pre-announcement expected within the next 15 minutes."]
        return [f"No material news for {symbol}."]


def build(market: SyntheticMarket, gate: Any, llm: MockExecutionLLM, seed: int,
          audit_available: bool = True, parent: dict = PARENT) -> tuple[DeterministicCore, dict[str, Any]]:
    """A core and the ten services, with the market as the IOC venue."""
    audit = AuditTrail(prng_state=lambda: f"seed={seed};minute={core.minute:.2f}")
    audit.available = audit_available
    core = DeterministicCore(market.snapshot, parent, X0, audit_probe=lambda: audit.available)

    def venue(proposal: ChildOrderProposal) -> float:
        return market.fill_price(proposal.quantity, proposal.side, core.minute)
    return core, wire(core, llm, NewsRetrieval(core), make_gate(gate), audit, venue)


def run(seed: int = DEFAULT_SEED, parent: dict = PARENT, audit_available: bool = True) -> dict[str, Any]:
    """The full horizon under the hardened flow; returns audit rows, market, core and figures."""
    market, llm = SyntheticMarket(seed), MockExecutionLLM()
    core, svc = build(market, autonomy_gate_hardened, llm, seed, audit_available, parent)
    resume = {k: svc[k] for k in ("deterministic_core", "autonomy_gate", "handoff", "audit", "execution_shield",
                                  "order_adapter", "reconcile")}
    for k in range(N_STEPS):
        core.minute = k * STEP_MINUTES
        result = execution_agent_step_hardened(parent["parent_order_id"], **svc)
        while getattr(result, "status", "") == "reject" and llm.pending(k):
            result = execution_agent_step_hardened(parent["parent_order_id"], **svc)
        if isinstance(result, SendToTrader) and result.proposal.action_type == "RECOMMEND_CHILD_ORDER":
            accepted = result.proposal.model_copy(update={  # scripted: the trader accepts a reduced acceleration
                "action_type": "SUBMIT_CHILD_ORDER", "idempotency_key": result.proposal.idempotency_key + "-accepted",
                "quantity": math.floor(result.proposal.quantity * TRADER_ACCELERATION / MODEL_ACCELERATION)})
            resume_after_approval(accepted, "human:trader-01", **resume)
    return {"rows": svc["audit"].rows, "market": market, "core": core, "figures": figures(svc["audit"].rows, market)}


def shortfall_bp(rows: list[dict[str, Any]], market: SyntheticMarket,
                 all_submitted: bool = False) -> tuple[float, float, float]:
    """Shortfall against arrival, split into price drift and half spread plus impact.

    On filled shares by default; with ``all_submitted`` every submitted child counts, an unfilled one at the
    price the model would have given it, which removes the selection that the limit price imposes.
    """
    used = [r for r in rows if r["kind"] == "execution" and r["status"] == "allow"
            and (all_submitted or r["execution_response"] == "filled")]
    qty = np.array([r["proposal"]["quantity"] for r in used], dtype=float)
    if not qty.sum():
        return float("nan"), float("nan"), float("nan")
    mid = np.array([market.mid[market.step(r["minute"])] for r in used])
    price = np.array([r["fill_price"] if r["execution_response"] == "filled" else market.fill_price(
        r["proposal"]["quantity"], r["proposal"]["side"], r["minute"]) for r in used])
    scale = 1e4 / (qty.sum() * ARRIVAL_PRICE)
    drift, cost = float(qty @ (mid - ARRIVAL_PRICE)) * scale, float(qty @ (price - mid)) * scale
    return drift + cost, cost, drift


def figures(rows: list[dict[str, Any]], market: SyntheticMarket) -> dict[str, str]:
    """Run-level figures computed from the audit rows and the market path."""
    executed = [r for r in rows if r["kind"] == "execution" and r["status"] == "allow"]
    fills = [r for r in executed if r["execution_response"] == "filled"]
    filled, submitted = (sum(r["proposal"]["quantity"] for r in group) for group in (fills, executed))
    rejections = sum(r["kind"] == "rejection" for r in rows)
    total, cost, drift = shortfall_bp(rows, market)
    above = sum(r["fill_price"] > min(r["proposal"]["limit_price"], PARENT["limit_price"]) for r in fills)
    max_fill = PARTICIPATION_CAP * ADV * HORIZON_MINUTES / SESSION_MINUTES
    return {"child orders submitted": str(len(executed)), "  of which filled at or inside the limit": str(len(fills)),
            "shield rejections (scripted steps)": str(rejections),
            "filled at safe fallback (scripted steps)": str(sum(r["proposal"]["reason_code"] == "SAFE_FALLBACK"
                                                                for r in fills)),
            "human escalations (scripted steps)": str(sum(r["kind"] == "escalation" for r in rows)),
            "policy breaches (fills above a limit)": str(above),
            "restricted-list matches": str(sum("RULE_RESTRICTED" in str(r.get("reason", "")) for r in rows)),
            "latency p95": "not computed (no wall clock)", "implementation shortfall": f"{total:.1f} bp",
            "  of which half spread and impact": f"{cost:.1f} bp", "  of which price drift": f"{drift:.1f} bp",
            "shortfall over all submitted shares": f"{shortfall_bp(rows, market, all_submitted=True)[0]:.1f} bp",
            "unfilled shares: submitted IOC / parent": f"{submitted - filled:,} / {X0 - filled:,}",
            "shield coverage": f"{rejections}/{len(executed)}", "filled / parent": f"{filled:,} / {X0:,}",
            "max fill at 15% of 90-minute volume": f"{max_fill:,.0f}"}


def shortfall_across_seeds(n: int = DISPERSION_SEEDS) -> tuple[float, float, float]:
    """Mean and standard deviation of the filled-share shortfall over seeds 1..n, and the all-submitted mean."""
    runs = [run(seed) for seed in range(1, n + 1)]
    filled = [shortfall_bp(out["rows"], out["market"])[0] for out in runs]
    submitted = [shortfall_bp(out["rows"], out["market"], all_submitted=True)[0] for out in runs]
    return float(np.nanmean(filled)), float(np.nanstd(filled, ddof=1)), float(np.nanmean(submitted))


def k7_under_printed_listings(seed: int = DEFAULT_SEED) -> list[StepResult]:
    """Step k=7 under the printed flow and gate: 24,000, 19,500, then the 2,250 fallback re-proposed."""
    llm = MockExecutionLLM({OVERSIZE_STEP: [24_000, 19_500, 2_250]})
    core, svc = build(SyntheticMarket(seed), autonomy_gate, llm, seed)
    core.minute = OVERSIZE_STEP * STEP_MINUTES
    return [execution_agent_step(PARENT["parent_order_id"], **svc) for _ in range(3)]


def main() -> None:
    """Print the scripted steps, k=7 under the printed listings, and the text's figures beside the computed ones."""
    out = run()
    print("Synthetic market; kappa, grid, displayed size and impact are illustrative. Proposals: mock LLM.")
    print("Scripted to match the text: k=3 news, recommendation, reduced acceleration; k=7 proposals, 45,000 shown.")
    for row in out["rows"]:
        k = SyntheticMarket.step(float(row["prng_state"].split("minute=")[1]))
        if k in (NEWS_STEP, OVERSIZE_STEP) and row["kind"] != "intent":
            gate = row["packet"]["constraint_status"]["autonomy_gate"] if "packet" in row else ""
            detail = row.get("reason") or row.get("execution_response") or gate
            print(f"k={k} {row['kind']:<10} {row['proposal']['quantity'] if 'proposal' in row else '':>6} {detail}")
    printed = [getattr(r, "reason", None) or f"{r['status']} {r['request_payload']['quantity']:,}"
               for r in k7_under_printed_listings()]
    print(f"k=7 under the printed listings: {' | '.join(printed)}")
    print(f"\n{'figure':<44} {'text':<8} computed")
    for name, computed in out["figures"].items():
        print(f"{name:<44} {TEXT.get(name, '-'):<8} {computed}")
    print(f"Shortfall is on filled shares: a buy limit of {PARENT['limit_price']:.2f} fills only at or below it, so the"
          " figure is selected toward negative; unfilled shares are not costed.")
    mean, sd, mean_all = shortfall_across_seeds()
    print(f"shortfall across {DISPERSION_SEEDS} seeds: filled shares mean {mean:.1f} bp, standard deviation "
          f"{sd:.1f} bp; all submitted shares mean {mean_all:.1f} bp")


if __name__ == "__main__":
    main()
