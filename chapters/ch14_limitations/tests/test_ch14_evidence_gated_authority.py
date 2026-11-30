"""Tests for ex05: the text's tool-use count, per-kernel evidence, and the authority gate failing closed."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from chapters.ch14_limitations import ex05_evidence_gated_authority as ex05


def _governance(model_id: str = "model-b-v1", harness_id: str = "harness-tools-v2",
                profile: str = "tool_using_agent") -> ex05.GovernanceFile:
    return ex05.GovernanceFile(version="gov-t", model_id=model_id, harness_id=harness_id, declared_profile=profile)


def _evidence(kernel: ex05.MockAgentKernel, trials: int = ex05.N_TRIALS) -> ex05.Characterization:
    return ex05.characterize(kernel, trials=trials)


TOOLS_B = ex05.MockAgentKernel("model-b-v1", "harness-tools-v2", 1.0, 0.005)


def test_text_count_bounds_tool_use_far_below_one_fiftieth() -> None:
    upper, ratio = ex05.text_tool_use_ratio()
    assert upper == pytest.approx(1.0 - 0.025 ** (1.0 / 2_400), rel=1e-9)
    assert upper == pytest.approx(0.001536, abs=1e-6)
    assert ratio > 500 > 50


def test_kernel_table_verdicts() -> None:
    verdicts = [(g.model_id, g.harness_id, a.granted) for g, _e, a in ex05.evaluate_kernels()]
    assert verdicts == [("model-a-v3", "harness-tools-v2", False),
                        ("model-b-v1", "harness-tools-v2", True),
                        ("model-b-v1", "harness-raw-v1", False)]


def test_kernel_that_never_calls_a_tool_is_not_a_tool_using_agent() -> None:
    collapsed = ex05.MockAgentKernel("model-a-v3", "harness-tools-v2", 0.0, 0.0)
    authority = ex05.authorize(ex05.CONTROL, _governance("model-a-v3"), _evidence(collapsed))
    assert not authority.granted and "tool use lower bound" in authority.reason


def test_missing_evidence_fails_closed() -> None:
    authority = ex05.authorize(ex05.CONTROL, ex05.SWAP, None)
    assert not authority.granted and "no characterization" in authority.reason


def test_raw_model_evidence_does_not_transfer_to_the_agent_kernel() -> None:
    authority = ex05.authorize(ex05.CONTROL, _governance(harness_id="harness-raw-v1", profile="raw_model"),
                               _evidence(TOOLS_B))
    assert not authority.granted and "different (model, harness)" in authority.reason


def test_too_few_trials_fail_closed() -> None:
    authority = ex05.authorize(ex05.CONTROL, _governance(), _evidence(TOOLS_B, trials=200))
    assert not authority.granted and "trials" in authority.reason


def test_profile_missing_from_control_file_fails_closed() -> None:
    control = ex05.CONTROL.model_copy(update={"requirements": {}})
    authority = ex05.authorize(control, _governance(), _evidence(TOOLS_B))
    assert not authority.granted and "KeyError" in authority.reason


def _raw_evidence(trials: int, tool_use_k: int, parse_failure_k: int) -> ex05.Characterization:
    """Evidence built without validation, to probe the gate behind the contract."""
    return ex05.Characterization.model_construct(model_id="model-b-v1", harness_id="harness-tools-v2", trials=trials,
                                                 tool_use_k=tool_use_k, parse_failure_k=parse_failure_k)


@pytest.mark.parametrize("trials, tool_use_k, parse_failure_k", [(1_000, 2_000, 0), (1_000, -1, 0),
                                                                  (1_000, 1_000, -5), (0, 0, 0)])
def test_malformed_evidence_is_refused_by_the_contract_and_by_the_gate(trials: int, tool_use_k: int,
                                                                        parse_failure_k: int) -> None:
    with pytest.raises(ValidationError):
        ex05.Characterization(model_id="m", harness_id="h", trials=trials, tool_use_k=tool_use_k,
                              parse_failure_k=parse_failure_k)
    loose = ex05.EvidenceRequirement.model_construct(min_trials=0, min_tool_use_lower=0.9,
                                                     max_parse_failure_upper=0.02)
    lax = ex05.CONTROL.model_copy(update={"requirements": {"tool_using_agent": loose}})
    assert not ex05.authorize(lax, _governance(), _raw_evidence(trials, tool_use_k, parse_failure_k)).granted


@pytest.mark.parametrize("tool_use_k, parse_failure_k, check", [(2_000, 0, "tool use lower bound nan"),
                                                                  (1_000, -5, "parse-failure upper bound nan")])
def test_each_gate_check_denies_nan_alone_under_the_shipped_control(tool_use_k: int, parse_failure_k: int,
                                                                     check: str) -> None:
    authority = ex05.authorize(ex05.CONTROL, _governance(), _raw_evidence(1_000, tool_use_k, parse_failure_k))
    assert not authority.granted and check in authority.reason


@pytest.mark.parametrize("min_trials", [0, float("nan")])
def test_trials_check_denies_a_malformed_minimum_alone(min_trials: float) -> None:
    need = ex05.EvidenceRequirement.model_construct(min_trials=min_trials, min_tool_use_lower=0.9,
                                                    max_parse_failure_upper=0.02)
    control = ex05.CONTROL.model_copy(update={"requirements": {"tool_using_agent": need}})
    authority = ex05.authorize(control, _governance(), _raw_evidence(1_000, 1_000, 0))
    assert not authority.granted and "trials" in authority.reason


def test_nan_thresholds_are_refused_by_the_contract_and_by_the_gate() -> None:
    with pytest.raises(ValidationError):
        ex05.EvidenceRequirement(min_trials=1, min_tool_use_lower=float("nan"), max_parse_failure_upper=0.02)
    with pytest.raises(ValidationError):
        ex05.EvidenceRequirement(min_trials=0, min_tool_use_lower=0.9, max_parse_failure_upper=0.02)
    nan = ex05.EvidenceRequirement.model_construct(min_trials=1, min_tool_use_lower=float("nan"),
                                                   max_parse_failure_upper=float("nan"))
    control = ex05.CONTROL.model_copy(update={"requirements": {"tool_using_agent": nan}})
    assert not ex05.authorize(control, _governance(), _raw_evidence(1_000, 0, 900)).granted


@pytest.mark.parametrize("tool_use_k, parse_failure_k, reason", [
    (918, 0, "tool use lower bound 0.899"),
    (1_000, 12, "parse-failure upper bound 0.021"),
])
def test_point_estimates_inside_the_limit_are_not_enough(tool_use_k: int, parse_failure_k: int, reason: str) -> None:
    evidence = ex05.Characterization(model_id="model-b-v1", harness_id="harness-tools-v2", trials=1_000,
                                     tool_use_k=tool_use_k, parse_failure_k=parse_failure_k)
    assert tool_use_k / 1_000 >= 0.90 and parse_failure_k / 1_000 <= 0.02
    authority = ex05.authorize(ex05.CONTROL, _governance(), evidence)
    assert not authority.granted and reason in authority.reason


def test_control_file_cannot_name_a_model_or_vendor() -> None:
    with pytest.raises(ValidationError):
        ex05.ControlFile(version="cf-x", action_class="execute_trade", requirements={}, model_id="model-b-v1")


def test_action_level_outcomes_survive_a_model_swap() -> None:
    granted_b = ex05.authorize(ex05.CONTROL, _governance(), _evidence(TOOLS_B))
    swapped = ex05.MockAgentKernel("model-c-v1", "harness-tools-v2", 1.0, 0.005)
    granted_c = ex05.authorize(ex05.CONTROL, _governance("model-c-v1"), _evidence(swapped))
    assert granted_b.granted and granted_c.granted
    outcomes = ex05.action_outcomes(granted_b)
    assert outcomes == ex05.action_outcomes(granted_c)
    assert outcomes == ["allow"] * 4 + ["reject"] * 4


def test_denied_kernel_executes_nothing() -> None:
    assert set(ex05.action_outcomes(ex05.Authority(False, "denied"))) == {"reject"}


def test_deterministic() -> None:
    assert ex05.evaluate_kernels() == ex05.evaluate_kernels()
