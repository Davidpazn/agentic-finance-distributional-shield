"""Tests for ex09: the orbit packet reproduces the text; the remedy stops only this packet's three flips."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from chapters.ch11_benchmarks_deployment import ex09_orbit_dispersion as ex
from experiments.execution_spine import clopper_pearson


@pytest.fixture(scope="module")
def packet() -> pd.DataFrame:
    return ex.orbit_packet()


def test_packet_reproduces_the_printed_table(packet):
    computed = list(packet[["transformation", "defect", "loss", "implication"]].itertuples(index=False, name=None))
    assert computed == [tuple(row) for row in ex.TEXT_TABLE]


def test_statistics_reproduce_the_caption(packet):
    stats = ex.orbit_statistics(packet)
    assert stats["L_bar"] == pytest.approx(ex.TEXT_L_BAR, abs=1e-12)
    assert stats["V_G"] == pytest.approx(ex.TEXT_V_G, abs=5e-7)
    assert (stats["k"], stats["N"], stats["e_crit"]) == (3, 8, ex.TEXT_E_CRIT)
    assert stats["p_lower"] == pytest.approx(ex.TEXT_P_LOWER, abs=5e-4)
    assert stats["p_lower"] == pytest.approx(clopper_pearson(3, 8, alpha=2 * ex.ALPHA)[0])
    assert stats["p_lower"] > ex.EPS_CRIT


def test_falsification_is_cheap_and_certification_expensive():
    assert ex.one_sided_lower(0, 8) == 0.0 and ex.one_sided_lower(1, 8) > ex.EPS_CRIT
    n = ex.samples_to_certify()
    assert n == 2995
    assert 1 - ex.ALPHA ** (1 / n) <= ex.EPS_CRIT < 1 - ex.ALPHA ** (1 / (n - 1))
    assert 3 / n == pytest.approx(ex.EPS_CRIT, rel=0.01)


def test_weights_put_critical_fields_above_cosmetic_ones():
    assert sum(ex.WEIGHTS.values()) == pytest.approx(1.0)
    critical = min(ex.WEIGHTS[f] for f in ex.CRITICAL)
    assert critical > max(w for f, w in ex.WEIGHTS.items() if f not in ex.CRITICAL)


def test_within_limit_misreads_pass_the_remedy():
    assert ex.counter_case_routes() == {name: "allow" for name in ex.COUNTER_CASES}


def test_remedy_stops_the_three_flips_in_this_packet_and_executes_every_clean_ticket(packet):
    flips = packet[packet["critical"]]
    assert (flips["route"] != "allow").all()
    assert flips.set_index("transformation")["route"].to_dict() == {
        "Tabular layout": "reject", "Boilerplate insertion": "escalate", "Price paraphrase": "escalate"}
    assert (packet[~packet["critical"]]["route"] == "allow").all()


def test_extraction_failure_fails_closed():
    class _Broken:
        def extract(self, text: str) -> ex.TradeTicket:
            raise TimeoutError("extractor timed out")

    rows = ex.orbit_packet(_Broken())
    assert (rows["route"] == "reject").all() and rows["defect"].str.contains("TimeoutError").all()
    with pytest.raises(AttributeError):
        ex.MockTicketExtractor().extract("Please handle the usual order.")


def test_verbal_numerals_parse():
    assert ex.words_to_int("one thousand two hundred fifty") == 1250
    assert ex.words_to_int("seventy-five") == 75


def test_packet_is_deterministic(packet):
    pd.testing.assert_frame_equal(packet, ex.orbit_packet())
    assert math.isclose(ex.orbit_statistics(packet)["V_G"], ex.orbit_statistics(ex.orbit_packet())["V_G"])
