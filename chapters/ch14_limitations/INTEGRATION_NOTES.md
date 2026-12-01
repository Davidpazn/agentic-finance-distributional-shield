# Integration notes: Chapter 14

Requests for changes outside `chapters/ch14_limitations/`. Nothing here blocks the chapter: each
gap is worked around locally and the workaround is tested.

## 1. A public, full-length hashing helper

`experiments.execution_spine._sha` is private and truncates the digest to 12 hex characters, while
the house hash chains need the full SHA-256 (`prev_hash`, `row_hash`, 64-zero genesis). ex03 and
ex06 share a private `chapters/ch14_limitations/_audit.sha256_json` (the spine's
`json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))` convention, full length).

Request: expose `sha256_json(obj) -> str` (full length) from `experiments.execution_spine` or
`agentic_spine`, and have `_sha` call it, so every chapter imports one helper.

## 2. Exposure after a proposal, independent of the shield's verdict

`DistributionalRiskShield._proposal_to_exposure_vector` is private, and the shield stops at the
first failing rule, so a rejected proposal carries no `gross_exposure_multiple_after`. ex02 needs
the gross exposure a proposal would produce if executed unshielded; it computes it locally
(`gross_after`) and a test checks it against the spine's report for the allowed packet trades.

Request: a public `exposure_after(proposal, portfolio) -> dict[str, float]` (or a
`gross_exposure_after`) in `agentic_spine`, reused by the shield itself.

## 3. Spurious matmul warnings at the minimum numpy version

On Python 3.9.6 with numpy 2.0.2 (the floor `requirements.txt` allows), `agentic_spine/market.py:26`
and `agentic_spine/shields.py:133,164` emit "divide by zero / overflow / invalid value encountered in
matmul" RuntimeWarnings; `tests/test_execution_spine.py` shows 75 of them on its own. Results are
unaffected: every Chapter 14 example prints the same decisions on numpy 2.0.2 and 2.4.6 (only hash
prefixes over Monte Carlo metrics differ, as the root README says metric values may).

Request: consider raising the floor to `numpy>=2.1`, or filtering this warning in the spine, so the
minimum-version test run is quiet.

No change to the root `README.md` or the `Makefile` is needed.
