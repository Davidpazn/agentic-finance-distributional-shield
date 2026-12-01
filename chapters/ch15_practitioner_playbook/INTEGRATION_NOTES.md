# Chapter 15 integration notes

Requests for changes outside `chapters/ch15_practitioner_playbook/`. Nothing here blocks the
chapter: each item has a local workaround already in place.

## experiments/execution_spine.py

- **Public canonical hash.** The spine's hash recipe (SHA-256 of
  `json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))`) lives in a private `_sha`.
  Chapter 15 restates it in `_hashing.canonical_hash` and tests that it agrees with `state_hash` and
  `policy_version`. A public `canonical_hash(obj, length=64)` in the spine would remove the restatement.

## agentic_spine/shields.py

- **Random `audit_id`.** `DistributionalRiskShield.evaluate` sets `audit_id` from `uuid4`, so two
  evaluations of the same proposal differ in that field. ex07 (replay) and ex02 (handoff audit link)
  exclude it when hashing or comparing. Deriving it from the proposal, state and policy hashes would
  make shield decisions byte-identical on replay.

## agentic_spine/market.py

- **Spurious warnings at minimum versions.** Under Python 3.9.6 with the minimum numpy that
  `requirements.txt` allows, `nearest_psd` (line 26) emits divide-by-zero, overflow and invalid-value
  `RuntimeWarning`s from its matmul; `tests/test_execution_spine.py` shows the same (75 warnings). Results
  and all tests are unaffected. A `np.errstate` guard there, or a numpy floor that avoids it, would quiet them.
