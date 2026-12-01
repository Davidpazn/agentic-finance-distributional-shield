"""The installable library and the citation file agree with the code: one version, the same dependency floors,
and a package that contains the whole library.

pyproject.toml is read with a few patterns rather than a TOML parser, so the test also runs on Python 3.9,
which has no tomllib.
"""
from __future__ import annotations

import re
from pathlib import Path

import agentic_spine

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = (REPO / "pyproject.toml").read_text(encoding="utf-8")
CITATION = (REPO / "CITATION.cff").read_text(encoding="utf-8")


def floors(lines: list[str]) -> dict[str, str]:
    """Package name to minimum version, for every line that states one."""
    matches = (re.match(r'"?([A-Za-z0-9_.-]+)>=([\d.]+)', line.strip()) for line in lines)
    return {match.group(1).lower(): match.group(2) for match in matches if match}


def test_one_version_everywhere():
    version = re.search(r'^version = "([^"]+)"$', PYPROJECT, flags=re.MULTILINE).group(1)
    assert agentic_spine.__version__ == version
    assert re.search(r"^version: (\S+)$", CITATION, flags=re.MULTILINE).group(1) == version


def test_the_package_needs_what_the_library_imports_at_the_floors_the_repository_states():
    declared = floors(re.search(r"^dependencies = \[\n(.*?)\n\]", PYPROJECT, flags=re.MULTILINE | re.DOTALL)
                      .group(1).strip().rstrip(",").split(",\n"))
    required = floors([line for line in (REPO / "requirements.txt").read_text().splitlines()
                       if re.match(r"[A-Za-z]", line)])
    assert declared == {name: required[name] for name in ("numpy", "pydantic")}
    third_party = {re.match(r"(?:from|import) ([A-Za-z_]+)", line).group(1)
                   for path in (REPO / "agentic_spine").glob("*.py") for line in path.read_text().splitlines()
                   if re.match(r"(?:from|import) [A-Za-z_]", line)}
    assert third_party - {"__future__", "enum", "math", "typing", "uuid"} == {"numpy", "pydantic"}


def test_the_package_ships_the_library_and_the_citation_names_the_book():
    assert re.search(r'^packages = \["agentic_spine"\]$', PYPROJECT, flags=re.MULTILINE)
    assert 'license = "MIT"' in PYPROJECT and (REPO / "LICENSE").read_text().startswith("MIT License")
    assert 'isbn: "978-1-394-38087-9"' in CITATION and 'title: "Agentic Finance"' in CITATION
