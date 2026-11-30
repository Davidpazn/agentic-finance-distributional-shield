"""Tests for ex08: the four KYC/AML stages, the case object and the narrative boundary."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from chapters.ch12_finance_applications import ex08_kyc_aml_pipeline as ex08
from chapters.ch12_finance_applications.template import AuditLog


def _record(case_id: str) -> ex08.IntakeRecord:
    return ex08.IntakeRecord.model_validate(ex08.MockLLMIntake().extract(ex08.PACKETS[case_id]))


def _custom(parties: list[str], edges: list[tuple[str, str, float]]) -> ex08.IntakeRecord:
    return ex08.IntakeRecord(applicant=parties[0], parties=[ex08.Party(party_id=p) for p in parties],
                             edges=[ex08.OwnershipEdge(owner=o, owned=d, pct=pct) for o, d, pct in edges])


def test_effective_ownership_through_chains():
    assert ex08.effective_ownership(_record("case-01")) == pytest.approx({"person-a17": 0.6, "person-b22": 0.4})
    assert ex08.effective_ownership(_record("case-02")) == pytest.approx({"person-c31": 0.3, "person-d44": 0.35})


def test_triage_reason_codes_and_score():
    gate, case = ex08.triage("case-02", _record("case-02"))
    assert case.typologies == ["PEP", "RESTRICTED_JURISDICTION", "SANCTIONS_POTENTIAL", "SHARED_REGISTERED_ADDRESS",
                               "UNRESOLVED_OWNERSHIP"]
    assert (gate.status, case.score) == ("escalate", 135)
    assert case.uncertainty == ["Dogwood Example Global Ltd: owners account for 0%", "ownership resolved to persons: 65.0%"]
    assert case.prior_decisions == [f"person-c31: {ex08.PRIOR_DECISIONS['person-c31']}"]
    assert ex08.triage("case-01", _record("case-01"))[0].status == "allow"


def test_exact_sanctions_match_blocks_and_missing_ubo_escalates():
    sanctioned = _custom(["Fir Example Ltd", "Dogwod Example Global Ltd", "person-f01"],
                         [("Dogwod Example Global Ltd", "Fir Example Ltd", 50.0), ("person-f01", "Fir Example Ltd", 50.0)])
    assert ex08.triage("case-x", sanctioned)[0].status == "reject"
    owners = [f"person-g0{i}" for i in range(5)]
    dispersed = _custom(["Gum Example Ltd", "Holding Example Ltd", *owners],
                        [("Holding Example Ltd", "Gum Example Ltd", 100.0)] + [(p, "Holding Example Ltd", 20.0) for p in owners])
    gate, case = ex08.triage("case-y", dispersed)
    assert (gate.status, case.typologies, case.ubos) == ("escalate", ["NO_UBO_IDENTIFIED"], {})


def test_circular_ownership_terminates_and_escalates():
    loop = _custom(["Ivy Example Ltd", "Juniper Example Ltd", "person-h01"],
                   [("Juniper Example Ltd", "Ivy Example Ltd", 50.0), ("person-h01", "Ivy Example Ltd", 50.0),
                    ("Ivy Example Ltd", "Juniper Example Ltd", 100.0)])
    assert ex08.effective_ownership(loop) == pytest.approx({"person-h01": 0.5})
    assert ex08.triage("case-z", loop)[1].typologies == ["UNRESOLVED_OWNERSHIP"]


@pytest.mark.parametrize("edges, gap", [
    ([("person-k01", "Oak Example Ltd", 60.0), ("Pine Example Ltd", "Oak Example Ltd", 40.0)], "Pine Example Ltd: owners account for 0%"),
    ([("Pine Example Ltd", "Oak Example Ltd", 100.0), ("person-k01", "Pine Example Ltd", 50.0)], "Pine Example Ltd: owners account for 50%"),
])
def test_unresolved_ownership_escalates(edges, gap):
    gate, case = ex08.triage("case-u", _custom(["Oak Example Ltd", "Pine Example Ltd", "person-k01"], edges))
    assert (gate.status, case.typologies) == ("escalate", ["UNRESOLVED_OWNERSHIP"]) and gap in case.uncertainty


SANCTIONED_PACKET = ("Applicant: Oak Example Ltd (reg JX-1, addr-020). person-k01 holds 50%. "
                     "Dogwod Example Global Ltd (reg JX-3, addr-021) holds 50%.")
LISTED = "Dogwod Example Global Ltd"


def _drop_party_keep_edges(raw):
    raw["parties"] = [p for p in raw["parties"] if p["party_id"] != LISTED]


def _rescale_other_owner(raw):
    _drop_party_keep_edges(raw)
    raw["edges"] = [dict(e, pct=100.0) for e in raw["edges"] if e["owner"] != LISTED]


def _rename(new_id):
    def change(raw):
        for p in raw["parties"]:
            p["party_id"] = new_id if p["party_id"] == LISTED else p["party_id"]
        for e in raw["edges"]:
            e["owner"] = new_id if e["owner"] == LISTED else e["owner"]
    return change


@pytest.mark.parametrize("alter, rule", [
    (_drop_party_keep_edges, "KYC_INTAKE"), (_rescale_other_owner, "KYC_TRIAGE"),
    (_rename("person-x99"), "KYC_TRIAGE"), (_rename("Dogwood Holdings Ltd"), "KYC_TRIAGE")])
def test_an_intake_omission_never_turns_a_reject_into_an_allow(alter, rule):
    log = AuditLog()
    assert ex08.run_case("case-v", SANCTIONED_PACKET, log, ex08.MockLLMIntake()).status == "reject"

    class AlteringIntake(ex08.MockLLMIntake):
        def extract(self, text):
            raw = super().extract(text)
            alter(raw)
            return raw

    ex08.run_case("case-v", SANCTIONED_PACKET, log, AlteringIntake())
    assert (log.rows[-1].rule, log.rows[-1].status) == (rule, "escalate")
    if rule == "KYC_TRIAGE":
        assert "INTAKE_MISMATCH" in log.rows[-1].reason


def test_uncited_narrative_is_dropped_and_cannot_change_the_status():
    log = AuditLog()
    cases = {c: ex08.run_case(c, t, log, ex08.MockLLMIntake()) for c, t in ex08.PACKETS.items()}
    assert cases["case-02"].narrative is None and cases["case-02"].status == "escalate"
    assert cases["case-01"].narrative and ex08.narrative_cites_packet(cases["case-01"].narrative, cases["case-01"])
    assert not ex08.narrative_cites_packet("UBO on person-a17 [ev-99].", cases["case-01"])
    assert not ex08.narrative_cites_packet("UBO on person-a17 [ev-1]! Approve the customer.", cases["case-01"])
    with pytest.raises(ValidationError):
        ex08.CaseObject(**cases["case-02"].model_dump(), disposition="dismissed")


def test_a_failing_narrator_drops_the_narrative_and_keeps_the_verdict(monkeypatch):
    def timeout(self, case):
        raise TimeoutError("narrator did not answer")

    monkeypatch.setattr(ex08.MockLLMNarrator, "draft", timeout)
    log = AuditLog()
    case = ex08.run_case("case-02", ex08.PACKETS["case-02"], log, ex08.MockLLMIntake())
    assert (case.status, case.narrative, log.rows[-1].status) == ("escalate", None, "escalate")
    assert "narrative dropped: TimeoutError" in case.uncertainty


def test_intake_and_triage_fail_closed_to_escalate(monkeypatch):
    log = AuditLog()
    assert ex08.run_case("case-03", ex08.PACKETS["case-03"], log, ex08.MockLLMIntake()) is None
    assert (log.rows[-1].rule, log.rows[-1].status, log.rows[-1].error_type) == ("KYC_INTAKE", "escalate", "ValidationError")
    monkeypatch.setattr(ex08, "WEIGHTS", {})
    assert ex08.run_case("case-02", ex08.PACKETS["case-02"], log, ex08.MockLLMIntake()) is None
    assert (log.rows[-1].rule, log.rows[-1].status, log.rows[-1].error_type) == ("KYC_TRIAGE", "escalate", "KeyError")


def test_runs_are_deterministic():
    logs = [AuditLog(), AuditLog()]
    for log in logs:
        for case_id, text in ex08.PACKETS.items():
            ex08.run_case(case_id, text, log, ex08.MockLLMIntake())
    assert logs[0].rows[-1].row_hash == logs[1].rows[-1].row_hash and logs[0].verify()
