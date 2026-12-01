"""Shared fixtures: no test reads a live CLAUDE_PROJECT_DIR, and none writes inside the repository."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterator, Optional

import pytest

REPO = Path(__file__).resolve().parents[2]
if "harness" not in sys.modules:
    # Loaded by location and under its own name, so the tests do not depend on how pytest was started.
    _spec = importlib.util.spec_from_file_location(
        "harness", REPO / "harness" / "__init__.py", submodule_search_locations=[str(REPO / "harness")])
    sys.modules["harness"] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules["harness"])


def _state_listing() -> list[tuple[str, int]]:
    state = REPO / ".harness-state"
    return sorted((str(path), path.stat().st_size) for path in state.rglob("*")) if state.exists() else []


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Hooks fall back to this repository unless a test sets the variable; the repository's state must not move."""
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    before = _state_listing()
    yield
    assert _state_listing() == before, "a test wrote into the repository's .harness-state"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty throwaway project directory that the hooks take for the project root."""
    root = (tmp_path / "project").resolve()
    root.mkdir()
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(root))
    return root


@pytest.fixture
def run_script() -> Callable[..., subprocess.CompletedProcess]:
    """Run a script of this repository the way the harness does: its own process, a payload on stdin."""

    def run(script: str, *args: str, stdin: str = "", project_dir: Optional[Path] = None,
            root: Path = REPO) -> subprocess.CompletedProcess:
        env = {key: value for key, value in os.environ.items() if key != "CLAUDE_PROJECT_DIR"}
        if project_dir is not None:
            env["CLAUDE_PROJECT_DIR"] = str(project_dir)
        return subprocess.run([sys.executable, str(root / script), *args], input=stdin, env=env,
                              cwd=str(root), capture_output=True, text=True, timeout=120)

    return run
