"""The images of the README exist at their stated sizes, and the decision figure's numbers are the library's.

Image bytes are not compared: they depend on the versions of the browser, matplotlib and the fonts. The sizes are read
from the PNG header, so the test needs no image library.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import pytest

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "docs" / "assets"
SIZES = {
    "banner-light.png": (2560, 640),
    "banner-dark.png": (2560, 640),
    "architecture-light.png": (2560, 1360),
    "architecture-dark.png": (2560, 1360),
    "shield-decision-light.png": (2560, 1280),
    "shield-decision-dark.png": (2560, 1280),
    "social-preview.png": (1280, 640),
}
RECORD = json.loads((ASSETS / "shield-decision.json").read_text(encoding="utf-8"))


def png_size(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR"
    return struct.unpack(">II", header[16:24])


@pytest.mark.parametrize("name", sorted(SIZES))
def test_every_image_is_there_at_its_size(name: str):
    assert png_size(ASSETS / name) == SIZES[name]


def test_the_social_preview_is_under_githubs_limit():
    assert (ASSETS / "social-preview.png").stat().st_size < 1_000_000


def test_the_decision_figure_states_what_the_library_returns():
    policy = core_policy()
    shield = DistributionalRiskShield(policy, n_simulations=RECORD["n_simulations"], random_seed=RECORD["random_seed"])
    decision = shield.evaluate(ProposedAction(**RECORD["proposal"]), make_base_portfolio())
    report = decision.distributional_report

    assert (RECORD["status"], RECORD["reason"]) == (decision.status, decision.reason)
    assert set(RECORD["metrics"]) == {"var_95", "cvar_95", "probability_loss_exceeds_limit"}
    for name, value in RECORD["metrics"].items():
        assert value == pytest.approx(getattr(report, name), rel=1e-9), name
    for name, value in RECORD["limits"].items():
        assert value == getattr(policy, name), name

    printed = RECORD["printed"]
    assert printed["output"] == f"{decision.status} {decision.reason}"
    assert printed["var_95"] == f"${report.var_95:,.0f}" and printed["max_var_95"] == f"${policy.max_var_95:,.0f}"
    assert printed["cvar_95"] == f"${report.cvar_95:,.0f}" and printed["max_cvar_95"] == f"${policy.max_cvar_95:,.0f}"
    assert printed["tail_probability"] == f"{report.probability_loss_exceeds_limit:.2%}"
    assert printed["max_tail_probability"] == f"{policy.max_probability_loss_exceeds_limit:.2%}"
    # The shares of each limit, the loss limit, the run's size and seed, and the title: every entry of the record.
    assert printed["var_95_share"] == f"{report.var_95 / policy.max_var_95:.0%}"
    assert printed["cvar_95_share"] == f"{report.cvar_95 / policy.max_cvar_95:.0%}"
    assert printed["tail_probability_share"] == (
        f"{report.probability_loss_exceeds_limit / policy.max_probability_loss_exceeds_limit:.0%}")
    assert printed["loss_limit"] == f"${policy.loss_limit:,.0f}"
    assert printed["n_simulations"] == f"{shield.n_simulations:,}" and printed["random_seed"] == str(shield.random_seed)
    proposal = RECORD["proposal"]
    assert printed["title"] == f"The shield {decision.status}s a ${proposal['notional_value']:,} purchase of {proposal['symbol']}"
    assert set(printed) == {"title", "output", "var_95", "max_var_95", "var_95_share", "cvar_95", "max_cvar_95",
                            "cvar_95_share", "loss_limit", "tail_probability", "max_tail_probability",
                            "tail_probability_share", "n_simulations", "random_seed"}


def test_the_link_card_does_not_claim_more_than_the_repository_holds():
    """A new example may wait for the next upload of the card; a missing one may not."""
    examples, notebooks = map(int, re.search(r"(\d+) runnable examples, (\d+) chapter notebooks",
                                             (ASSETS / "README.md").read_text(encoding="utf-8")).groups())
    assert examples <= len(list((REPO / "chapters").glob("*/ex[0-9][0-9]_*.py")))
    assert notebooks <= len([path for path in (REPO / "chapters").glob("*/*.ipynb") if path.stem == path.parent.name])
