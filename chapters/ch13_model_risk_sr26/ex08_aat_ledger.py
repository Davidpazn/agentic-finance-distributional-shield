"""Chapter 13, Immutable audit: Agent Audit Trail as work-in-progress pattern (sec:aat): append-only, cryptographically linked storage.

Writes the execution-spine audit rows to an append-only SHA-256 hash chain of
AAT-style records with salted payload commitments and per-record signatures,
verified against an anchor (record count and head hash) kept outside the ledger.
Notice the tamper caught at its index, the truncation caught only by the anchor,
and an erasure that leaves the chain valid. HMAC-SHA256 stands in for the draft's
ECDSA: a verifier needs the producer's key and could forge with it. Extensions:
the external anchor, and the demo key and seeded salt source.
Run: python -m chapters.ch13_model_risk_sr26.ex08_aat_ledger
"""
from __future__ import annotations

import hashlib
import hmac
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, model_validator

from agentic_spine import core_policy, make_base_portfolio
from experiments.execution_spine import SpineResult, build_packet, replay_b3, run_experiment

from ._canonical import canonical_json, sha256_hex
from ._table import format_table
from .ex05_three_file_governance import companion_package

GENESIS = "0" * 64
# Illustrative, not from the text: a demo key and a seeded salt source so runs repeat. In production the key
# lives in an HSM and salts come from os.urandom, so deleting a salt makes its payload unrecoverable.
DEMO_SIGNING_KEY = b"ch13-demo-key-not-a-secret"
SALT_SEED = 1308


class AATRecord(BaseModel):
    """AAT-style record of ASCII strings, integers, lists and null, so the spine serialisation is RFC 8785 JSON."""

    model_config = {"extra": "forbid", "frozen": True, "protected_namespaces": ()}

    seq: int
    record_id: str
    agent_id: str
    agent_version: str
    policy_version: str
    model_identifier: str
    input_hash: str
    output_hash: str
    decision: str
    human_reviewer: Optional[str]
    tool_call_refs: list[str]
    context_refs: list[str]
    model_call_refs: list[str]
    tombstone_for: Optional[str]
    prev_hash: str
    row_hash: str
    signature: str

    @model_validator(mode="after")
    def ascii_only(self) -> "AATRecord":
        for value in self.model_dump().values():
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, str) and not item.isascii():
                    raise ValueError("AAT records hold ASCII text only")
        return self


def sign(key: bytes, row_hash: str) -> str:
    """Per-record signature over the row hash (HMAC stand-in for ECDSA)."""
    return hmac.new(key, row_hash.encode("ascii"), hashlib.sha256).hexdigest()


class Ledger:
    """Append-only record chain plus an erasable store of salted payloads."""

    def __init__(self, key: bytes = DEMO_SIGNING_KEY, salt_seed: int = SALT_SEED) -> None:
        self.records: list[AATRecord] = []
        self.payloads: dict[str, tuple[str, Any]] = {}
        self._key = key
        self._rng = np.random.default_rng(salt_seed)

    def commit(self, payload: Any) -> str:
        """Store a payload under a salted hash; the chain only ever sees the hash."""
        salt = self._rng.bytes(16).hex()
        digest = sha256_hex({"salt": salt, "payload": payload})
        self.payloads[digest] = (salt, payload)
        return digest

    def append(self, **fields: Any) -> AATRecord:
        """Link to the previous row, derive the record id from content, hash and sign."""
        body = {"seq": len(self.records), "tombstone_for": None, **fields,
                "prev_hash": self.records[-1].row_hash if self.records else GENESIS}
        body["record_id"] = "aat-" + sha256_hex(body)[:12]
        row_hash = sha256_hex(body)
        record = AATRecord(**body, row_hash=row_hash, signature=sign(self._key, row_hash))
        self.records.append(record)
        return record

    def head(self) -> tuple[int, str]:
        """The anchor to publish outside the ledger: record count and last row hash."""
        return len(self.records), self.records[-1].row_hash if self.records else GENESIS

    def erase(self, record_id: str, requested_by: str) -> AATRecord:
        """Erasure request: append the tombstone first, then drop both payloads and their salts."""
        target = next((r for r in self.records if r.record_id == record_id), None)
        if target is None:
            raise KeyError(f"{record_id}: no such record")
        digests = [target.input_hash, target.output_hash]
        if not all(d in self.payloads for d in digests):
            raise KeyError(f"{record_id}: payloads already erased or never stored")
        tombstone = self.append(
            input_hash=self.commit({"erasure_request": requested_by}), output_hash=self.commit({"erased": record_id}),
            agent_id=target.agent_id, agent_version=target.agent_version, policy_version=target.policy_version,
            model_identifier="none", decision="tombstone", human_reviewer=requested_by, tool_call_refs=[],
            context_refs=[], model_call_refs=[], tombstone_for=record_id)
        for digest in digests:
            del self.payloads[digest]
        return tombstone


def verify_chain(records: list[AATRecord], anchor: tuple[int, str],
                 key: bytes = DEMO_SIGNING_KEY) -> tuple[bool, Optional[int], str]:
    """Recompute links, hashes and signatures, then match the external anchor; any error fails closed."""
    prev, index = GENESIS, 0
    try:
        if not records:
            return False, 0, "empty ledger"
        for index, record in enumerate(records):
            if record.seq != index:
                return False, index, "sequence gap"
            if record.prev_hash != prev:
                return False, index, "prev_hash does not link"
            if sha256_hex(record.model_dump(exclude={"row_hash", "signature"})) != record.row_hash:
                return False, index, "row_hash does not match the record"
            if not hmac.compare_digest(sign(key, record.row_hash), record.signature):
                return False, index, "signature invalid"
            prev = record.row_hash
        if (len(records), prev) != tuple(anchor):
            return False, None, f"head does not match the anchor ({len(records)} records, anchor {anchor[0]})"
        return True, None, f"{len(records)} records verified"
    except Exception as error:
        return False, index, f"{type(error).__name__}: {error}"


def verify_payloads(ledger: Ledger) -> dict[str, int]:
    """Each committed payload is intact, erased under a tombstone, pending erasure, or a finding."""
    erased = {r.tombstone_for for r in ledger.records if r.tombstone_for}
    counts: dict[str, int] = {}
    for record in ledger.records:
        for digest in (record.input_hash, record.output_hash):
            if digest in ledger.payloads:
                salt, payload = ledger.payloads[digest]
                intact = sha256_hex({"salt": salt, "payload": payload}) == digest
                status = ("erasure pending" if record.record_id in erased else "match") if intact else "altered"
            else:
                status = "erased (tombstoned)" if record.record_id in erased else "missing"
            counts[status] = counts.get(status, 0) + 1
    return counts


def export_jsonl(records: list[AATRecord]) -> str:
    """Transport-agnostic export: one canonical JSON record per line."""
    return "\n".join(canonical_json(r.model_dump()) for r in records)


def build_ledger(result: SpineResult, salt_seed: int = SALT_SEED) -> Ledger:
    """One record per B3 audit row; references derive from salted commitments, never from raw payloads."""
    package, raw = companion_package(), {c.case_id: c.raw for c in build_packet()}
    ledger = Ledger(salt_seed=salt_seed)
    for row in result.audit_rows:
        inp, out = ledger.commit(raw[row["case_id"]]), ledger.commit(row)
        ledger.append(input_hash=inp, output_hash=out, agent_id=package.agent_id, agent_version=package.agent_version,
                      policy_version=row["policy_version"], model_identifier=package.agent_control_file.vendor_model_id,
                      decision=row["status"], human_reviewer=None,
                      tool_call_refs=[f"exec:{inp[:16]}"] if row["committed"] else [],
                      context_refs=[f"state:{row['state_hash']}"], model_call_refs=[f"llm-call:{inp[:16]}"])
    return ledger


def main() -> None:
    result = run_experiment()
    ledger = build_ledger(result)
    records, anchor = ledger.records, ledger.head()
    print(f"AAT ledger | {records[0].agent_id} v{records[0].agent_version} | signatures: HMAC-SHA256 (text: ECDSA)")
    print(format_table([{"seq": r.seq, "record": r.record_id, "decision": r.decision, "prev_hash": r.prev_hash[:12],
                         "row_hash": r.row_hash[:12]} for r in records]))
    print(f"\nanchor published outside the ledger: {anchor[0]} records, head {anchor[1][:12]}")
    print(f"verify: {verify_chain(records, anchor)}")
    flipped = records[5].model_copy(update={"decision": "allow"})
    print(f"flip record 5 to allow: {verify_chain(records[:5] + [flipped] + records[6:], anchor)}")
    rehashed = flipped.model_copy(update={"row_hash": sha256_hex(flipped.model_dump(exclude={"row_hash", "signature"}))})
    print(f"...and recompute its row_hash: {verify_chain(records[:5] + [rehashed] + records[6:], anchor)}")
    print(f"drop the last two records: {verify_chain(records[:-2], anchor)}")
    ledger.erase(records[0].record_id, requested_by="privacy-officer-01")
    anchor = ledger.head()  # the producer re-publishes the anchor after every append, the tombstone included
    print(f"erasure tombstone: {verify_chain(ledger.records, anchor)} | payloads {verify_payloads(ledger)}")
    print("salts are seeded here for reproducible output; in production they are random and deleted with the payload")
    reparsed = [AATRecord.model_validate_json(line) for line in export_jsonl(ledger.records).splitlines()]
    k, n = replay_b3(build_packet(), result.outcomes["B3"], core_policy(), result.seed, result.n_sims,
                     make_base_portfolio())
    print(f"JSON Lines export re-verified: {verify_chain(reparsed, anchor)[0]} | "
          f"integrity and replay: replay {k}/{n}")


if __name__ == "__main__":
    main()
