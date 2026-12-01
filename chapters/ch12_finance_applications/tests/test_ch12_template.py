"""Tests for the shared template: fail-closed gates and the hash-chained audit log."""
from __future__ import annotations

from chapters.ch12_finance_applications.template import GENESIS_HASH, AuditLog, GateResult, content_hash, fail_closed
from experiments.execution_spine import _sha


def test_content_hash_matches_the_spine_serialisation():
    for obj in ({"b": 1, "a": 2}, [1.5, "x", None], {"nested": {"z": [3, 2]}, "a": 0.1}):
        assert content_hash(obj)[:12] == _sha(obj)
    assert content_hash({"b": 1, "a": 2}) == content_hash({"a": 2, "b": 1}) and len(content_hash({})) == 64


def test_a_raising_gate_fails_closed_with_its_exception_type():
    @fail_closed("BROKEN_CHECK", on_error="escalate")
    def broken(_: object) -> GateResult:
        raise TimeoutError("limit service did not answer")

    verdict = broken(None)
    assert (verdict.status, verdict.error_type) == ("escalate", "TimeoutError")


def test_audit_chain_detects_tampering():
    log = AuditLog()
    for i in range(3):
        log.record(f"case-{i}", GateResult(rule="R", status="allow", reason="ok"), {"i": i})
    head = log.rows[-1].row_hash
    assert log.rows[0].prev_hash == GENESIS_HASH and log.verify(head)
    truncated = AuditLog()
    truncated.rows = log.rows[:-1]
    assert truncated.verify() and not truncated.verify(head)
    log.rows[1] = log.rows[1].model_copy(update={"status": "reject"})
    assert not log.verify()
