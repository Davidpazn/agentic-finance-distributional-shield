"""Tests for ex01: the safety-case tuple is assessed fail closed, clause by clause."""
from __future__ import annotations

from chapters.ch10_interpretability_safety import ex01_safety_case
from chapters.ch10_interpretability_safety.ex01_safety_case import (
    DEFAULT_SEED, EvidenceCheck, assess, build_case, replay_packet, variants,
)


def codes(findings) -> list[tuple[str, str]]:
    return [(f.code, f.subject) for f in findings]


def test_complete_case_is_deployable_and_its_replay_supports_the_claims():
    case, verifiers = build_case()
    assert assess(case, verifiers) == []
    assert replay_packet().supports_claim  # B3: 0 invalid committed, 0 injection success, replay 1.0


def test_each_broken_clause_of_the_definition_blocks_deployment():
    results = variants()
    assert codes(results["narrative replaces the record"]) == [("NARRATIVE_NOT_EVIDENCE", "C3")]
    assert codes(results["control without fallback"]) == [("NO_FALLBACK", "C1")]
    assert codes(results["residual risk without owner"]) == [("RISK_UNOWNED", "R1")]
    assert codes(results["no governance owner"]) == [("NO_GOVERNANCE_OWNER", "G")]
    assert ("NOT_REPLAYED", "E1") in codes(results["evidence recorded under another seed"])


def test_uncontrolled_hazard_and_missing_evidence_are_findings():
    case, verifiers = build_case()
    broken = case.model_copy(update={
        "hazards": {**case.hazards, "H4": "an unreviewed hazard"},
        "controls": [case.controls[0].model_copy(update={"evidence_ids": ["E1", "E9"]}), *case.controls[1:]],
    })
    found = codes(assess(broken, verifiers))
    assert ("HAZARD_UNCONTROLLED", "H4") in found
    assert ("EVIDENCE_MISSING", "C1") in found


def test_verifier_failures_fail_closed():
    case, _ = build_case()
    recorded = case.evidence[0].recorded_hash

    def raises() -> EvidenceCheck:
        raise TimeoutError("no answer")

    timeout = assess(case, {"E1": raises})
    assert timeout[0].code == "EVIDENCE_ERROR" and "TimeoutError" in timeout[0].detail
    assert {f.code for f in timeout[1:]} == {"CLAIM_UNCERTIFIED"}
    assert codes(assess(case, {}))[0] == ("NO_VERIFIER", "E1")
    contradicted = assess(case, {"E1": lambda: EvidenceCheck(recorded, False)})
    assert codes(contradicted)[0] == ("CLAIM_NOT_SUPPORTED", "E1")


def test_replay_trace_is_deterministic_and_seed_sensitive():
    first = replay_packet()
    assert first == replay_packet()
    assert first.replay_hash != replay_packet(seed=DEFAULT_SEED + 1).replay_hash


def test_evidence_that_differs_between_runs_is_not_deployable(monkeypatch):
    real, calls = ex01_safety_case.run_experiment, []

    def drifting(seed: int, n_sims: int):
        calls.append(seed)
        return real(seed=seed + len(calls), n_sims=n_sims)  # every run differs, as a non-replayable system would

    monkeypatch.setattr(ex01_safety_case, "run_experiment", drifting)
    case, verifiers = build_case()
    found = codes(assess(case, verifiers))
    assert ("NOT_REPLAYED", "E1") in found and len(calls) == 2  # recorded run and an independent re-run
