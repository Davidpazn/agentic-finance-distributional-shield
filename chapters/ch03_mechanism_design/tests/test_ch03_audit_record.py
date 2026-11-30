"""Tests for ex05: audit incompleteness, replay from the full sampling state, and the committed trace."""
from __future__ import annotations

import pytest

from chapters.ch03_mechanism_design import ex05_audit_record as ex

SAMPLER = ex.MockSamplingLLM()


@pytest.fixture(scope="module")
def log() -> list[dict]:
    return ex.build_log(SAMPLER)


def test_output_only_log_leaves_all_three_explanations_open(log):
    assert {row["output"] for row in log} == {ex.MODE}
    for row in log:
        assert ex.explanations({"x": row["x"], "output": row["output"]}, SAMPLER) == ex.EXPLANATIONS


def test_full_sampling_state_determines_the_provenance(log):
    assert [ex.explanations(row, SAMPLER) for row in log] == [
        ("mode",), ("random sample",), ("adversarial draw",), ex.EXPLANATIONS,
    ]


def test_seed_alone_does_not_replay_a_mid_stream_draw(log):
    om = log[1]["omega"]
    seed_only = ex.SamplingState(**{**om, "prng_state": ex.prng_state(om["seed"], 0)})
    assert SAMPLER.draw(ex.X, ex.SamplingState(**om)) == ex.MODE
    assert SAMPLER.draw(ex.X, seed_only) != ex.MODE


def test_committed_trace_gates_and_chains(log):
    rows = ex.committed_trace(log, SAMPLER)
    assert [r["status"] for r in rows] == ["allow", "allow", "reject", "reject"]
    assert rows[3]["reason"] == "failed closed on ValidationError"
    assert rows[0]["prev_hash"] == ex.GENESIS
    assert ex.verify_chain(rows)
    tampered = [dict(r) for r in rows]
    tampered[0]["output"] = "BUY AAPL 1000k"
    assert not ex.verify_chain(tampered)
    assert not ex.verify_chain(rows[:1] + rows[2:])  # a dropped row breaks the link
    assert not ex.verify_chain([rows[1], rows[0], *rows[2:]])  # so do swapped rows


def test_non_dict_rows_are_rejected_and_the_log_continues(log):
    rows = ex.committed_trace([None, [1, 2], "BUY AAPL 100k", log[0]], SAMPLER)
    assert [(r["status"], r["reason"]) for r in rows[:3]] == [("reject", "failed closed on ValidationError")] * 3
    assert rows[3]["status"] == "allow" and ex.verify_chain(rows)


def test_empty_prng_state_is_incomplete_even_at_temperature_zero(log):
    row = {**log[0], "omega": {**log[0]["omega"], "prng_state": {}}}
    assert ex.explanations(row, SAMPLER) == ex.EXPLANATIONS
    committed = ex.committed_trace([row], SAMPLER)[0]
    assert (committed["status"], committed["reason"]) == ("reject", "failed closed on ValidationError")


class RaisingSampler:
    def draw(self, x: str, omega: ex.SamplingState) -> str:
        raise RuntimeError("decoder unavailable")


class GarbageSampler:
    def draw(self, x: str, omega: ex.SamplingState) -> str:
        return "BUY lots AAPL"


@pytest.mark.parametrize("sampler, output, reason", [
    (RaisingSampler(), ex.MODE, "failed closed on RuntimeError"),
    (GarbageSampler(), "BUY lots AAPL", "failed closed on ValueError"),
])
def test_gate_fails_closed(log, sampler, output, reason):
    rows = ex.committed_trace([{**log[0], "output": output}], sampler)
    assert (rows[0]["status"], rows[0]["reason"]) == ("reject", reason)


def test_deterministic(log):
    assert ex.committed_trace(log, SAMPLER) == ex.committed_trace(ex.build_log(SAMPLER), SAMPLER)
