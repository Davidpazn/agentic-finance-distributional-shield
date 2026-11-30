"""Tests for the local hash helper: it must agree with the spine's public hash functions."""
from __future__ import annotations

from agentic_spine import core_policy, make_base_portfolio
from chapters.ch15_practitioner_playbook._hashing import canonical_hash
from experiments.execution_spine import policy_version, state_hash


def test_agrees_with_the_spine() -> None:
    portfolio, policy = make_base_portfolio(), core_policy()
    assert canonical_hash(portfolio.model_dump(mode="json"), 12) == state_hash(portfolio)
    assert f"{policy.name}@{canonical_hash(policy.model_dump(mode='json'), 8)}" == policy_version(policy)


def test_key_order_does_not_matter_and_length_truncates() -> None:
    assert canonical_hash({"a": 1, "b": 2}) == canonical_hash({"b": 2, "a": 1})
    assert len(canonical_hash("x")) == 64 and canonical_hash("x", 10) == canonical_hash("x")[:10]
