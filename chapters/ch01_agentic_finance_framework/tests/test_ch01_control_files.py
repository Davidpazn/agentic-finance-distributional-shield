"""Pins the delegation boundary and the protocol rule's five artifacts, each enforced by its own fault."""
from __future__ import annotations

from dataclasses import replace

import pytest

from chapters.ch01_agentic_finance_framework import ex09_control_files as ex09
from chapters.ch01_agentic_finance_framework.ex09_control_files import (
    LLM_MAY,
    MONITORS,
    NON_DELEGABLE,
    ControlFile,
    registry,
    review,
    scenarios,
)


def test_lists_as_printed():
    assert NON_DELEGABLE == ("official arithmetic", "admissibility", "execution authority", "evidence ownership",
                             "objective definition")
    assert LLM_MAY == ("summarize", "extract", "draft", "compare", "explain", "propose")
    assert MONITORS == ("stale rules", "failed lookups", "solver failures", "exception drift")
    # the five artifacts, in the rule's order: specification, test vectors, dependencies, owner and reviewer, monitoring
    assert list(ControlFile.model_fields)[:6] == [
        "specification", "test_vectors", "dependencies", "owner", "reviewer", "monitoring"]


def test_each_fault_blocks_deployment():
    got = {label: review(components) for label, components in scenarios().items()}
    assert {label: v["deploy"] for label, v in got.items()} == {
        "as built": "go", "LLM holds execution authority": "no-go", "reviewer is the owner": "no-go",
        "reference feed drops GME": "no-go", "policy review overdue": "no-go",
    }
    assert got["LLM holds execution authority"]["mock-llm-proposer"] == "delegation breach: execution authority"
    assert got["reviewer is the owner"]["risk-shield"] == "coded opinion: missing owner and independent reviewer"
    assert got["reference feed drops GME"]["risk-shield"] == "failing test vector: restricted symbol"
    assert got["policy review overdue"]["risk-shield"] == "stale rule: review overdue"


def test_vectors_run_against_the_real_components():
    for component in registry():
        if component.control_file is not None:
            for vector in component.control_file.test_vectors:
                assert component.run(vector.inputs) == vector.expected, vector.name


def test_llm_with_an_unlisted_function_is_a_breach():
    components = registry()
    components[0] = replace(components[0], owns=components[0].owns | {"approve"})
    assert review(components)["mock-llm-proposer"] == "delegation breach: approve"


def test_missing_control_file_is_a_coded_opinion():
    components = registry()
    components[2] = replace(components[2], control_file=None)
    verdicts = review(components)
    assert verdicts["order-adapter"] == "coded opinion: no control file" and verdicts["deploy"] == "no-go"


def test_runner_exception_fails_closed():
    def broken(inputs):
        raise ConnectionError("reference data service unreachable")

    components = registry()
    components[1] = replace(components[1], run=broken)
    verdicts = review(components)
    assert verdicts["risk-shield"] == "failed closed on ConnectionError" and verdicts["deploy"] == "no-go"


def test_unowned_function_blocks_deployment():
    components = [c for c in registry() if c.name != "audit-ledger"]
    assert review(components)["deploy"] == "no-go (unowned: evidence ownership)"


def test_deterministic():
    assert review(registry()) == review(registry())


def _with_shield_file(**update) -> list:
    components = registry()
    shield = components[1]
    components[1] = replace(shield, control_file=shield.control_file.model_copy(update=update))
    return components


def _shield_deps(**update) -> dict:
    return {**registry()[1].control_file.dependencies, **update}


@pytest.mark.parametrize("update, missing", [
    ({"specification": "  "}, "specification"),
    ({"test_vectors": [v for v in registry()[1].control_file.test_vectors if v.kind != "edge case"]},
     "edge-case and incident vectors"),
    ({"dependencies": _shield_deps(covariance="agentic_spine.build_covariance")},
     "versioned dependencies, tolerance and fallback"),
    ({"dependencies": _shield_deps(policy="")}, "versioned dependencies, tolerance and fallback"),
    ({"dependencies": {k: v for k, v in _shield_deps().items() if k != "fallback"}},
     "versioned dependencies, tolerance and fallback"),
    ({"dependencies": {k: v for k, v in _shield_deps().items() if k != "tolerance"}},
     "versioned dependencies, tolerance and fallback"),
    ({"owner": ""}, "owner and independent reviewer"),
    ({"reviewer": " "}, "owner and independent reviewer"),
    ({"monitoring": list(MONITORS[:3])}, "monitoring"),
])
def test_each_artifact_is_enforced(update, missing):
    verdicts = review(_with_shield_file(**update))
    assert verdicts["risk-shield"] == f"coded opinion: missing {missing}" and verdicts["deploy"] == "no-go"


def test_adapter_vector_binds_the_allow_to_the_trade():
    adapter = registry()[2]
    vector = next(v for v in adapter.control_file.test_vectors if v.name == "allow for a restricted trade never fills")
    assert adapter.run(vector.inputs) == {"fills": 0}


def test_retry_vector_counts_executions_not_keys(monkeypatch):
    class _NoLookup(ex09.OrderAdapter):  # the key lookup removed; results still filed under the one key
        def submit(self, key, trade, decision):
            self.results.pop(key, None)
            return super().submit(key, trade, decision)

    monkeypatch.setattr(ex09, "OrderAdapter", _NoLookup)
    assert review(registry())["order-adapter"] == "failing test vector: retry with the same key"


def test_reviewer_equal_to_owner_up_to_whitespace_is_not_independent():
    owner = registry()[1].control_file.owner
    assert review(_with_shield_file(reviewer=f"{owner} "))["risk-shield"] == (
        "coded opinion: missing owner and independent reviewer")
