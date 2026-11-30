# Chapter 11: integration notes

Gaps in the shared code that this chapter hit, and how it works around them. Nothing
here is needed for the chapter to run; each item is a request for the integrator.

1. **Public content hash.** `experiments.execution_spine._sha` is private and truncates
   to 12 hex characters. `ex05_replay_packet` needs full-length SHA-256 hashes for the
   replay packet, so it defines `content_hash` with the same canonical-JSON convention.
   Request: expose a public helper in `experiments.execution_spine` (for example
   `content_hash(obj, length=None)`) so chapters stop redefining it.
2. **Status vocabulary in the spine experiment.** `CaseOutcome.status` uses `committed`,
   `unparsed` and `schema_reject` beside the shield's `allow` / `escalate` / `reject`, and
   `data/execution_spine_audit_log.csv` carries `schema_reject`. `ex04` prints these as the
   spine emits them. If the house vocabulary should also hold for experiment outputs, the
   spine would need a mapping; this chapter does not change it.
3. **99% tail metrics.** `DistributionalRiskShield` reports VaR/CVaR at 95% only, while the
   chapter's headline outcomes name 95%/99% tail-loss diagnostics. A 99% report (or a
   `quantiles` argument) in the shield would let the replay packet carry both.
4. **Optional Makefile target.** `make test` runs only `tests/test_execution_spine.py`.
   Suggested: a target that also runs `.venv/bin/python -m pytest chapters -q`
   (this chapter's suite takes 7 to 12 s).
5. **Spurious matmul warnings at the minimum numpy.** Under Python 3.9.6 with numpy 2.0.2
   (the floor `requirements.txt` allows) on macOS arm64, `agentic_spine/market.py`
   (`nearest_psd`) and `agentic_spine/shields.py` (`multivariate_normal`) emit
   "divide by zero / overflow / invalid value encountered in matmul" RuntimeWarnings, as
   does `ex02` once. The chapter's output is byte-identical to numpy 2.4.6, so the values
   are unaffected. Raising the floor to a numpy release without the Accelerate warnings, or
   filtering them in a shared `pytest.ini`, would quiet the 3.9 test run.
