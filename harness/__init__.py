"""Skills and hooks showcase: the book's proposal-and-authority rule, enforced in an agent harness.

Importing this package makes the repository's three packages importable by
name. An entry script runs this file by path instead, and then the repository
root answers to those three names and to no other: libraries look for optional
modules while they import, and a file planted at the root under such a name
would otherwise run inside the hooks (Chapter 8: the code that enforces a rule
must not load from where the governed agent can write).
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]


class RepositoryFinder(importlib.abc.MetaPathFinder):
    """Find the three first-party packages at the repository root, and nothing else there when exclusive."""

    NAMES = ("agentic_spine", "experiments", "harness")

    def __init__(self, root: Path, exclusive: bool) -> None:
        # Bound here, not looked up later: an entry script runs this file by path, outside any module.
        self._root, self._exclusive = str(root), exclusive
        self._find, self._realpath, self._sys = importlib.machinery.PathFinder.find_spec, os.path.realpath, sys
        self._builtin, self._frozen = frozenset(sys.builtin_module_names), importlib.machinery.FrozenImporter

    def find_spec(self, fullname: str, path: Optional[Sequence[str]] = None, target: Any = None) -> Any:
        """Return a spec for a first-party package; refuse any other top-level name that the root offers."""
        if fullname in self.NAMES:
            return self._find(fullname, [self._root])
        if fullname in self._builtin or self._frozen.find_spec(fullname) is not None:
            return None  # Python's own finders come next and load these; a file on a path never stands in for them
        if self._exclusive and path is None and self._find(fullname, [self._root]) is not None:
            # Something else at the root answers to this name, and the root may be on sys.path
            # (experiments.execution_spine puts it there). Take the name from elsewhere, or not at all.
            elsewhere = [entry for entry in self._sys.path if self._realpath(entry or ".") != self._root]
            spec = self._find(fullname, elsewhere)
            if spec is None:
                raise ModuleNotFoundError(f"No module named {fullname!r} outside the repository root", name=fullname)
            return spec
        return None


# Run by path (an entry script): exclusive. Imported by name (the tests, where pytest itself puts the
# root on sys.path): the three names are found and nothing is refused. The file may run twice.
if not any(type(finder).__name__ == "RepositoryFinder" for finder in sys.meta_path):
    sys.meta_path.insert(0, RepositoryFinder(ROOT, exclusive=__name__ != "harness"))
