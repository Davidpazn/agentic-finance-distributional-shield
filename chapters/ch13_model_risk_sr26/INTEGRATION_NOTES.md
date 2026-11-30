# Chapter 13 integration notes

Changes requested outside `chapters/ch13_model_risk_sr26/`. None blocks the chapter: each gap is worked around locally.

## 1. A public, full-length hash helper in the spine

- **Where:** `experiments/execution_spine.py` (or `agentic_spine`).
- **Gap:** the house hash convention lives in the private `_sha(obj, length)`, which truncates to 12 or 8 hex
  characters. Hash chains and approval fingerprints need the full 64-hex digest, so ex05, ex06 and ex08 re-state
  the convention in `chapters/ch13_model_risk_sr26/_canonical.py` (`canonical_json`, `sha256_hex`).
- **Request:** export `canonical_json(obj) -> str` and `sha256_hex(obj) -> str` (full length) next to
  `policy_version` and `state_hash`, and have `_sha` call them. Chapter 13 would then import them and drop
  `_canonical.py`; every chapter's chains and fingerprints would share one function.
