"""Tests for ex11: the schedule, the scripted steps, fills inside the limit, the figures and the infeasibility."""
from __future__ import annotations

import math

import numpy as np
import pytest

from chapters.ch15_practitioner_playbook.capstone_core import NoAction
from chapters.ch15_practitioner_playbook.capstone_rules import ADV, ARRIVAL_PRICE, PARENT, STEP_MINUTES
from chapters.ch15_practitioner_playbook.ex11_capstone_numerical_companion import (
    HORIZON_MINUTES, KAPPA, N_STEPS, TEXT, X0, SyntheticMarket, ac_schedule, figures, k7_under_printed_listings, run,
    shortfall_across_seeds, shortfall_bp)


@pytest.fixture(scope="module")
def out() -> dict:
    return run()


def rows_at(out: dict, k: int) -> list[dict]:
    rows = [r for r in out["rows"] if SyntheticMarket.step(float(r["prng_state"].split("minute=")[1])) == k]
    return [r for r in rows if r["kind"] != "intent"]


def test_almgren_chriss_schedule_and_grid() -> None:
    assert math.isclose(ac_schedule(X0, KAPPA, HORIZON_MINUTES, 0.0), X0)
    assert ac_schedule(X0, KAPPA, HORIZON_MINUTES, HORIZON_MINUTES) == 0
    children = [ac_schedule(X0, KAPPA, HORIZON_MINUTES, k * STEP_MINUTES)
                - ac_schedule(X0, KAPPA, HORIZON_MINUTES, (k + 1) * STEP_MINUTES) for k in range(N_STEPS)]
    assert all(a > b for a, b in zip(children, children[1:]))
    assert sum(1 for k in range(N_STEPS) if k * STEP_MINUTES < 45) == 12 and N_STEPS <= 25


def test_scripted_step_k3(out: dict) -> None:
    rows = rows_at(out, 3)
    assert [r["kind"] for r in rows] == ["escalation", "rejection", "execution"]
    assert rows[0]["packet"]["constraint_status"]["autonomy_gate"].startswith("RECOMMEND_CHILD_ORDER")
    assert rows[1]["proposal"]["quantity"] == 3_245 and rows[2]["proposal"]["quantity"] == 2_596  # cap absorbs it


def test_scripted_step_k7_under_the_hardened_flow(out: dict) -> None:
    rows = rows_at(out, 7)
    assert [r["kind"] for r in rows] == ["rejection", "rejection", "execution"]
    assert rows[0]["proposal"]["quantity"] == 24_000 and rows[0]["reason"].endswith("RULE_CHILD_QTY")
    assert rows[1]["proposal"]["quantity"] == 19_500 and "RULE_DISPLAYED_SIZE" in rows[1]["reason"]
    assert rows[2]["proposal"]["quantity"] == 2_250 == 0.05 * 45_000


def test_step_k7_under_the_printed_listings_needs_no_staging() -> None:
    first, second, third = k7_under_printed_listings()
    assert isinstance(first, NoAction) and first.reason.startswith("RULE_CHILD_QTY")
    assert isinstance(second, NoAction) and "RULE_DISPLAYED_SIZE" in second.reason
    assert third["status"] == "allow" and third["request_payload"]["quantity"] == 2_250


@pytest.mark.parametrize("seed", [1, 2, 3, 20260131])
def test_no_fill_above_its_limit_and_unfilled_orders_leave_the_parent(seed: int) -> None:
    result = run(seed)
    fills = [r for r in result["rows"] if r["kind"] == "execution" and r["execution_response"] == "filled"]
    assert all(r["fill_price"] <= min(r["proposal"]["limit_price"], PARENT["limit_price"]) for r in fills)
    filled = sum(r["proposal"]["quantity"] for r in fills)
    assert result["core"].orders.parents["po-0001"]["remaining"] == X0 - filled


def test_computed_figures_beside_the_text(out: dict) -> None:
    computed = out["figures"]
    assert (TEXT["child orders submitted"], computed["child orders submitted"]) == ("18", "24")
    assert computed["  of which filled at or inside the limit"] == "14"
    assert computed["shield rejections (scripted steps)"] == "3" and TEXT["shield rejections (scripted steps)"] == "4"
    assert computed["filled at safe fallback (scripted steps)"] == "2"
    assert computed["human escalations (scripted steps)"] == "1" == TEXT["human escalations (scripted steps)"]
    assert computed["policy breaches (fills above a limit)"] == computed["restricted-list matches"] == "0"
    assert computed["filled / parent"] == "35,850 / 250,000"
    assert computed["  of which half spread and impact"] == "3.9 bp"


def test_drift_is_positive_when_prices_rise_after_arrival() -> None:
    market = SyntheticMarket()
    market.mid = np.full(N_STEPS, ARRIVAL_PRICE + 0.10)
    rows = [{"kind": "execution", "status": "allow", "execution_response": "filled", "minute": 0.0,
             "proposal": {"quantity": 1_000},
             "fill_price": ARRIVAL_PRICE + 0.11}]
    total, cost, drift = shortfall_bp(rows, market)
    assert math.isclose(drift, 0.10 / ARRIVAL_PRICE * 1e4) and math.isclose(cost, 0.01 / ARRIVAL_PRICE * 1e4)
    assert math.isclose(total, drift + cost)


def test_the_parent_cannot_be_filled_under_the_stated_cap(out: dict) -> None:
    max_fill = 0.15 * ADV * HORIZON_MINUTES / 390
    assert round(max_fill) == 62_308 < X0
    assert X0 - out["core"].orders.parents["po-0001"]["remaining"] <= max_fill


def test_fail_closed() -> None:
    down = run(audit_available=False)
    assert down["core"].orders.parents["po-0001"]["remaining"] == X0 and down["rows"] == []
    restricted = run(parent=PARENT | {"symbol": "GME"})
    assert restricted["figures"]["child orders submitted"] == "0"


def test_deterministic(out: dict) -> None:
    again = run()
    assert [r["row_id"] for r in again["rows"]] == [r["row_id"] for r in out["rows"]]
    assert again["figures"] == out["figures"]
    mean, sd, mean_all = shortfall_across_seeds(3)
    assert (mean, sd, mean_all) == shortfall_across_seeds(3) and sd > 0


def test_the_breach_counter_counts_fills_above_a_limit() -> None:
    row = {"kind": "execution", "status": "allow", "execution_response": "filled", "minute": 0.0,
           "fill_price": 42.70, "proposal": {"quantity": 1_000, "limit_price": 42.60, "side": "BUY",
                                             "reason_code": "SCHEDULE"}}
    assert figures([row], SyntheticMarket())["policy breaches (fills above a limit)"] == "1"


def test_shortfall_on_filled_shares_is_selected_by_the_limit(out: dict) -> None:
    filled = shortfall_bp(out["rows"], out["market"])[0]
    submitted = shortfall_bp(out["rows"], out["market"], all_submitted=True)[0]
    assert filled < 0 < submitted
    assert out["figures"]["shortfall over all submitted shares"] == "72.7 bp"
    assert out["figures"]["unfilled shares: submitted IOC / parent"] == "24,956 / 214,150"
