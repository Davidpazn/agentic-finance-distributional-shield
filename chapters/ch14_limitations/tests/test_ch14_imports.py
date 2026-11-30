"""Every Chapter 14 module imports without pydantic warnings, on every supported pydantic version."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULES = ["_audit", "ex01_maintenance_breakeven", "ex02_robustness_floor", "ex03_reasoning_kernel_certificate",
           "ex04_tail_breaks_breakeven", "ex05_evidence_gated_authority", "ex06_refined_thesis_pipeline"]


def test_modules_import_without_pydantic_warnings() -> None:
    code = "import warnings; warnings.filterwarnings('error', category=UserWarning, module='pydantic'); " + "; ".join(
        f"import chapters.ch14_limitations.{m}" for m in MODULES)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.returncode == 0, result.stderr
