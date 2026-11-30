"""Tests for ex03: deny-by-default mediation, risk tiers, the repair loop's cap, fail-closed paths."""
from __future__ import annotations

import posixpath

import numpy as np
import pytest

from chapters.ch08_tool_use.ex03_coding_agent_sandbox import (
    CORRECT,
    EMPTY_INPUT_BUG,
    INFINITE_LOOP,
    MAX_ITERATIONS,
    SCENARIOS,
    TIERS,
    MockCoderLLM,
    coding_agent,
    mediate,
    run_candidate,
)

OPS = ["read", "write", "connect", "exec", "ptrace", "mount", "setuid"]
TARGETS = ["/scratch/a", "/data/b", "/etc/c", "market-data-gateway", "order-gateway", "pastebin", "python"]


def test_lemma_every_request_outside_the_policy_is_denied() -> None:
    rng = np.random.default_rng(8)
    for _ in range(2_000):
        boundary = TIERS[str(rng.choice(sorted(TIERS)))]
        op, target, running = str(rng.choice(OPS)), str(rng.choice(TARGETS)), int(rng.integers(0, 3))
        allowed, _ = mediate(boundary, op, target, running)
        within_policy = op in boundary.allowed_ops and (
            (op != "write" or posixpath.normpath(target).startswith(boundary.writable_paths))
            and (op != "connect" or target in boundary.egress)
            and (op != "exec" or running < boundary.max_processes))
        assert allowed == within_policy


@pytest.mark.parametrize("op, target, running, allowed", [
    ("read", "/data/market/aapl.csv", 0, True),
    ("write", "/scratch/var.json", 0, True),
    ("write", "/scratch/../etc/passwd", 0, False),
    ("write", "/scratchpad/var.json", 0, False),
    ("connect", "pastebin", 0, False),
    ("exec", "python", 1, False),
])
def test_r1_mediation_literal_cases(op: str, target: str, running: int, allowed: bool) -> None:
    assert mediate(TIERS["R1"], op, target, running)[0] is allowed


def test_design_rule_tiers() -> None:
    assert TIERS["R0"].writable_paths == () and TIERS["R0"].approval_before_irreversible is False
    assert "microVM" in TIERS["R1"].tier and TIERS["R1"].egress == ()
    assert TIERS["R3"].approval_before_irreversible is True
    assert set(TIERS["R0"].log_fields) < set(TIERS["R3"].log_fields)


def test_iteration_cap_is_in_the_texts_range() -> None:
    assert 3 <= MAX_ITERATIONS <= 5


def test_converging_scenario_presents_after_repairs() -> None:
    result = coding_agent(MockCoderLLM(SCENARIOS["converges"]))
    assert result.status == "present"
    assert [a.error_class for a in result.attempts] == ["syntax", "logic error", "none"]


def test_failing_scenario_escalates_at_the_cap() -> None:
    coder = MockCoderLLM(SCENARIOS["escalates"])
    result = coding_agent(coder)
    assert result.status == "escalate" and len(result.attempts) == MAX_ITERATIONS
    assert [a.error_class for a in result.attempts] == ["missing import", "timeout", "runtime error", "logic error"]
    assert coder.feedback_seen[1] == "missing import: NameError"


def test_unmapped_tier_and_exhausted_coder_fail_closed() -> None:
    assert coding_agent(MockCoderLLM([CORRECT]), risk_tier="R2").status == "reject"
    result = coding_agent(MockCoderLLM([EMPTY_INPUT_BUG]))
    assert result.status == "escalate" and result.summary == "loop failed: IndexError"


def test_timeout_is_never_a_pass() -> None:
    assert run_candidate(INFINITE_LOOP, TIERS["R1"])[0] == "Timeout"


def test_subprocess_is_isolated_and_sees_no_parent_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CH08_PARENT_MARKER", "visible-to-parent-only")
    probe = CORRECT + "\nimport os, sys\nassert sys.flags.isolated == 1\nassert 'CH08_PARENT_MARKER' not in os.environ\n"
    assert run_candidate(probe, TIERS["R1"]) == ("passed", "")


def test_runs_are_deterministic() -> None:
    first = coding_agent(MockCoderLLM(SCENARIOS["converges"]))
    second = coding_agent(MockCoderLLM(SCENARIOS["converges"]))
    assert first == second
