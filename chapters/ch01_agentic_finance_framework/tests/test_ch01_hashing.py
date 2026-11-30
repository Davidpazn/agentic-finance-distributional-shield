"""Pins h(.) to the house convention of experiments.execution_spine."""
from __future__ import annotations

from chapters.ch01_agentic_finance_framework.hashing import GENESIS_HASH, content_hash
from experiments.execution_spine import _sha


def test_matches_the_execution_spine():
    obj = {"symbol": "AAPL", "notional_value": 100_000.0, "nested": {"b": [1, 2], "a": None}}
    assert content_hash(obj)[:12] == _sha(obj)
    assert len(content_hash(obj)) == 64 and GENESIS_HASH == "0" * 64


def test_key_order_is_ignored_and_separators_are_pinned():
    assert content_hash({"a": 1, "b": 2}) == content_hash({"b": 2, "a": 1})
    assert content_hash({"a": 1, "b": 2}) == "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777"
