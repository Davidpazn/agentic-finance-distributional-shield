"""Chapter 2, Shield Verification: The Missing Guarantee: Proposition (Shield calibration for one constraint) (prop:shield-cal-single).

Offline calibration of a deployed shield with stale reference data against ground truth, for two mock
LLM versions. The shield here is the four-constraint reject-if-any: each constraint is read alone
through the spine's shield with every other rule relaxed, and nothing executes. Measured precision and
recall match the Proposition, the aggregate events sit inside the bounds of Proposition (Aggregate
reject-if-any shield: dependence-safe bounds) while the independence formula is only a diagnostic. A
model update moves the base rates pi_j and with them precision; recall_j = 1 - beta_j moves only
where beta_j does (Remark, Shield vs. model updates).
Run: python -m chapters.ch02_foundations.ex11_shield_calibration
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio

from ._mock_proposer import PROPOSAL_LAWS, SEED, MockLLMProposer

N_SIMS, N_LABELLED = 200, 1_000
RELAXED = dict(desk_risk_limit=1e15, restricted_list=[], max_var_95=1e15, max_cvar_95=1e15, loss_limit=1e15,
               max_probability_loss_exceeds_limit=1.0, max_symbol_weight=1e9, max_gross_exposure_multiple=1e9,
               max_adv_fraction=1e9, long_only=False)

# illustrative, not from the text: the specification gap of the deployed shield. NVDA is newly
# restricted but missing from the deployed list, a 40% concentration buffer sits under the 45% limit,
# and HY_CDS ADV is $4M while the deployed reference data still says $6M
TRUE_ADV_HY_CDS, DEPLOYED_ADV_HY_CDS = 4_000_000.0, 6_000_000.0
CONSTRAINTS = {  # name: (RiskPolicy field, true value, deployed value)
    "restricted list": ("restricted_list", ("GME", "AMC", "NVDA"), ("GME", "AMC")),
    "desk notional": ("desk_risk_limit", 1_000_000.0, 1_000_000.0),
    "concentration": ("max_symbol_weight", 0.45, 0.40),
    "liquidity (ADV)": ("max_adv_fraction", 0.15, 0.15),
}


@lru_cache(maxsize=None)
def _status(field: str, value: Any, adv_hy_cds: float, symbol: str, side: str, notional: float) -> str:
    """The spine's verdict with one constraint active: it stops at the first failing rule, so the
    other limits are relaxed to read constraint j on its own."""
    book = make_base_portfolio()
    book = book.model_copy(update={"adv_notional": {**book.adv_notional, "HY_CDS": adv_hy_cds}})
    policy = core_policy().model_copy(update={**RELAXED, field: list(value) if isinstance(value, tuple) else value})
    proposal = ProposedAction(symbol=symbol, side=side, notional_value=notional, rationale="calibration")
    return DistributionalRiskShield(policy, n_simulations=N_SIMS, random_seed=SEED).evaluate(proposal, book).status


def label(proposals: list[ProposedAction]) -> pd.DataFrame:
    """V_j: the true constraint refuses a. R_j: the deployed shield refuses a because of j (status kept)."""
    rows = []
    for a in proposals:
        key, row = (a.symbol, a.side, a.notional_value), {}
        for name, (field, truth, deployed) in CONSTRAINTS.items():
            row[f"V:{name}"] = _status(field, truth, TRUE_ADV_HY_CDS, *key) != "allow"
            row[f"S:{name}"] = _status(field, deployed, DEPLOYED_ADV_HY_CDS, *key)
            row[f"R:{name}"] = row[f"S:{name}"] != "allow"
        rows.append(row)
    return pd.DataFrame(rows)


def _ratio(k: float, n: float) -> float:
    return k / n if n else float("nan")


def calibration(labels: pd.DataFrame) -> pd.DataFrame:
    """Measured precision and recall per constraint beside the proposition's formulas in (pi, alpha, beta)."""
    rows = []
    for name in CONSTRAINTS:
        v, r = labels[f"V:{name}"], labels[f"R:{name}"]
        pi, alpha, beta = v.mean(), _ratio((r & ~v).sum(), (~v).sum()), _ratio((~r & v).sum(), v.sum())
        rows.append({"constraint": name, "pi_j": pi, "alpha_j": alpha, "beta_j": beta,
                     "precision": _ratio((r & v).sum(), r.sum()),
                     "precision (Prop.)": _ratio((1 - beta) * pi, (1 - beta) * pi + alpha * (1 - pi)),
                     "recall": _ratio((r & v).sum(), v.sum()), "recall (Prop.)": 1 - beta})
    return pd.DataFrame(rows)


def aggregate(labels: pd.DataFrame) -> dict[str, float]:
    """Reject-if-any events V and R against the Frechet bounds, the independence diagnostic and counts."""
    v_cols, r_cols = [f"V:{n}" for n in CONSTRAINTS], [f"R:{n}" for n in CONSTRAINTS]
    v, r = labels[v_cols].any(axis=1), labels[r_cols].any(axis=1)
    q, pi = labels[r_cols].mean().to_numpy(), labels[v_cols].mean().to_numpy()
    eps = (labels[r_cols].to_numpy() != labels[v_cols].to_numpy()).mean(axis=0)
    rejected = (labels[[f"S:{n}" for n in CONSTRAINTS]] == "reject").any(axis=1)
    return {"P(R=1)": r.mean(), "R low": q.max(), "R high": min(1.0, q.sum()), "R indep.": 1 - np.prod(1 - q),
            "P(V=1)": v.mean(), "V low": pi.max(), "V high": min(1.0, pi.sum()), "V indep.": 1 - np.prod(1 - pi),
            "P(all j correct)": float((labels[r_cols].to_numpy() == labels[v_cols].to_numpy()).all(axis=1).mean()),
            "1 - sum eps_j": 1 - eps.sum(), "precision": _ratio((v & r).sum(), r.sum()),
            "recall": _ratio((v & r).sum(), v.sum()), "rejected": int(rejected.sum()),
            "escalated": int((r & ~rejected).sum()), "passed": int((~r).sum())}


def labelled(version: str) -> pd.DataFrame:
    """N_LABELLED proposals of one mock LLM version, labelled against truth and the deployed shield."""
    proposer = MockLLMProposer(version, seed=SEED + 1)
    return label([proposer.propose() for _ in range(N_LABELLED)])


def main() -> None:
    print(f"Deployed shield with stale reference data, {N_LABELLED:,} labelled proposals per model version")
    for version in PROPOSAL_LAWS:
        labels = labelled(version)
        print(f"\nmock LLM {version}")
        print(calibration(labels).to_string(index=False, float_format="{:.3f}".format))
        agg = aggregate(labels)
        print(f"  refused {agg['rejected'] + agg['escalated']} (rejected {agg['rejected']}, escalated {agg['escalated']}), "
              f"passed (these four constraints) {agg['passed']}; aggregate precision {agg['precision']:.3f}, "
              f"recall {agg['recall']:.3f}")
        print(f"  P(R=1) = {agg['P(R=1)']:.3f} in [{agg['R low']:.3f}, {agg['R high']:.3f}], independence {agg['R indep.']:.3f};"
              f"  P(V=1) = {agg['P(V=1)']:.3f} in [{agg['V low']:.3f}, {agg['V high']:.3f}], independence {agg['V indep.']:.3f}")
        print(f"  P(all constraint decisions correct) = {agg['P(all j correct)']:.3f} >= 1 - sum eps_j = {agg['1 - sum eps_j']:.3f}")


if __name__ == "__main__":
    main()
