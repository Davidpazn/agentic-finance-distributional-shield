# Execution-spine ablation (B0--B3) for the agentic-finance distributional shield.
#
# PYTHON can be overridden, e.g.  make reproduce PYTHON=.venv/bin/python
# Defaults to a local .venv if present, otherwise python3.
PYTHON ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
# sha256sum on Linux, shasum on macOS; both read and write the same manifest format.
SHA256 ?= $(shell command -v sha256sum >/dev/null 2>&1 && echo sha256sum || echo shasum -a 256)

.PHONY: reproduce spine test test-chapters test-harness test-all manifest verify-manifest venv clean help

help:
	@echo "make venv             - create .venv and install requirements"
	@echo "make reproduce        - regenerate the execution-spine CSVs into data/ and verify the book table"
	@echo "make spine            - regenerate the CSVs without the verification gate"
	@echo "make test             - run the execution-spine assertions"
	@echo "make test-chapters    - run the tests of the per-chapter examples in chapters/"
	@echo "make test-harness     - run the tests of the skills and hooks showcase in harness/"
	@echo "make test-all         - run all three"
	@echo "make verify-manifest  - check data/*.csv against data/MANIFEST.sha256"
	@echo "make manifest         - rewrite data/MANIFEST.sha256 after an intended data change"
	@echo "make clean            - remove generated execution-spine CSVs"

venv:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements.txt

reproduce:
	$(PYTHON) experiments/execution_spine.py --outdir data --check

spine:
	$(PYTHON) experiments/execution_spine.py --outdir data

test:
	$(PYTHON) -m pytest tests/test_execution_spine.py -q

# The book's evidentiary path is `make test` then `make reproduce`; the chapter
# examples are teaching code and are tested separately.
test-chapters:
	$(PYTHON) -m pytest chapters -q

test-harness:
	$(PYTHON) -m pytest harness -q

test-all: test test-chapters test-harness

# The manifest records the committed CSVs. Metric digits can differ across
# platforms and BLAS builds (see README), so a mismatch after `make reproduce`
# on another machine means "different floating-point digits", not tampering:
# the decision columns are what `make reproduce` verifies.
verify-manifest:
	$(SHA256) -c data/MANIFEST.sha256

manifest:
	$(SHA256) data/*.csv > data/MANIFEST.sha256

clean:
	rm -f data/execution_spine_headline.csv \
	      data/execution_spine_metrics.csv \
	      data/execution_spine_audit_log.csv
