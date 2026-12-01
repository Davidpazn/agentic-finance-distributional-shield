"""PreToolUse hook that guards the deterministic core and its evidence (Chapter 8, sandbox boundary).

It is the "requiring confirmation" enforcement of Chapter 10's runtime rules.
A file edit inside the guarded set asks the human first, and an edit to a
secrets-like file is denied. Both forms of a path are checked, its lexical form
(`..` removed as text) and its physical form (links followed), because the hook
cannot know which of the two a tool will open. Each form is compared with the
set as text, and by identity: the device and inode of every directory on the
way to it against those of the project root and the guarded entries, so
another spelling of the same directory does not slip through. A path that
cannot be resolved counts as guarded too.

The check on Bash is best effort. It knows a short list of commands that
write and reads the words of the command; it does not run a shell. Any other
way of writing passes unseen. The permission system and the sandbox are the
hard boundary; this hook only makes the ordinary mistake visible. It asks, and
only a deny is documented to hold in every permission mode.
"""
from __future__ import annotations

import fnmatch
import os
import re
import runpy
import shlex
import sys
from pathlib import Path
from typing import Any, Optional

try:
    if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "harness" / "__init__.py"))
    from harness.hooks import hookio
except BaseException as error:  # nothing can answer on stdout yet: exit code 2 is the blocking channel
    sys.stderr.write(f"protect_core failed closed on {type(error).__name__} while importing.\n")
    raise SystemExit(2)

# The shield, the experiment and the evidence; then everything a hook runs, trusts or is built from.
GUARDED = ("agentic_spine", "experiments", "data", "tests", "harness", ".claude", hookio.STATE_DIR_NAME, ".venv",
           "requirements.lock", "requirements.txt", "Makefile",
           ".git")  # its hooks run on the next commit, so a write there is code a human will execute
ROOT_SUFFIXES = (".py", ".pyc", ".pyo", ".pth", ".so", ".pyd")  # at the project root Python can import these
SECRETS = (".env", ".env.*", "*.env", ".envrc", ".netrc", "*.pem", "*.key", "credentials*", "secrets.*", "id_rsa*")
EDIT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")
PATH_FIELDS = ("file_path", "notebook_path")
WRITE_COMMANDS = {"rm", "mv", "cp", "tee", "truncate", "dd", "ln", "install", "patch", "chmod", "chown"}
GIT_REWRITES = {"checkout", "restore", "reset", "stash", "clean", "apply", "switch", "merge", "rebase", "pull"}
MAKE_WRITERS = {"clean", "reproduce", "spine", "manifest", "venv"}
INSTALLERS, INSTALL_VERBS = {"pip", "pip3", "uv", "conda", "poetry"}, {"install", "uninstall", "add", "sync"}
OPERATOR_CHARS = set("();<>|&")
ASK_REASON = ("This touches the deterministic core or its evidence (the shield, the experiment, the data, "
              "the tests, the harness, its state, its interpreter or git's own files). "
              "A human confirms such a change.")

Parts = tuple  # a path as case-folded components
Identity = tuple  # (st_dev, st_ino): the same for every spelling of one file


def _parts(path: Any) -> Parts:
    # Compared without case: the default macOS file system treats AGENTIC_SPINE as agentic_spine.
    return tuple(part.casefold() for part in Path(path).parts)


def _forms(cwd: Any, text: Any) -> Optional[list[Path]]:
    """The lexical and the physical form of a path, or None when it cannot be resolved."""
    try:
        # A home-relative path, or one padded with blanks, may not mean to the tool what it says here.
        if not isinstance(text, str) or not text or text != text.strip() or text.startswith("~"):
            return None
        path = Path(text)
        if not path.is_absolute():
            if not isinstance(cwd, str) or not cwd:
                return None
            path = Path(cwd) / path
        return [Path(os.path.normpath(path)), path.resolve()]
    except (OSError, RuntimeError, ValueError):
        return None


def _identity(path: Path) -> Optional[Identity]:
    """Device and inode of what the path names, links followed; None when nothing is there yet."""
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_dev, info.st_ino


def _spelled(forms: list[Path], shell: bool) -> bool:
    """Guarded as text: a form starts with a spelling of a guarded entry, or is an importable file at the root."""
    for root in hookio.project_spellings():
        for base in (_parts(root), _parts(Path(root).resolve())):
            items = [base + _parts(name) for name in GUARDED]
            items += [_parts((Path(root) / name).resolve()) for name in GUARDED]
            for form in map(_parts, forms):
                if any(form[:len(item)] == item or (shell and item[:len(form)] == form) for item in items):
                    return True
                if form[:-1] == base and form[-1:] and form[-1].endswith(ROOT_SUFFIXES):
                    return True
    return False


def _same_file(forms: list[Path], shell: bool) -> bool:
    """Guarded by identity: a form passes through a guarded entry, or is an importable file at the root.

    Each directory on the way is compared by device and inode, so the spelling does not matter. For an
    editing tool a new entry at the root counts too. On Bash, where a word need not be a path, it does
    not; there a word also counts when it names a directory that holds the root or a guarded entry.
    """
    root = hookio.project_root()
    root_id = _identity(root)
    if root_id is None:
        return False
    entries = {_identity(root / name) for name in GUARDED} - {None}
    holders: set = set()
    if shell:
        for path in (root, *(root / name for name in GUARDED)):
            real = Path(os.path.realpath(path))
            holders |= {_identity(each) for each in (real, *real.parents)} - {None}
    for form in forms:
        chain = [*reversed(form.parents), form]
        ids = [_identity(path) for path in chain]
        if ids[-1] in holders:
            return True
        for step in range(1, len(chain)):
            if ids[step] in entries:
                return True
            if ids[step - 1] == root_id:  # chain[step] is an entry at the project root
                importable = step == len(chain) - 1 and form.name.casefold().endswith(ROOT_SUFFIXES)
                if importable or (ids[step] is None and not shell):
                    return True
    return False


def guarded(forms: Optional[list[Path]], shell: bool = False) -> bool:
    """True if a path is guarded or could not be resolved. With `shell`, also if it holds a guarded path."""
    if forms is None:
        return True
    try:
        return _spelled(forms, shell) or _same_file(forms, shell)
    except (OSError, ValueError):
        return True


def secret_like(*names: Any) -> bool:
    """True if any of the file names looks like a secret."""
    lowered = [Path(name).name.lower() for name in names if isinstance(name, (str, Path))]
    return any(fnmatch.fnmatchcase(name, pattern) for name in lowered for pattern in SECRETS)


def _split(command: str) -> list[str]:
    """Shell words and operators; a command shlex cannot read is split without regard to quotes."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return re.findall(r"[();<>|&]+|[^\s();<>|&'\"]+", command)


def rewrites_the_tree(tokens: list[str]) -> bool:
    """True for the commands that write wherever they are aimed: git rewrites, make targets, package installs."""
    names = {token.rsplit("/", 1)[-1] for token in tokens}
    return bool(("git" in names and names & GIT_REWRITES) or ("make" in names and names & MAKE_WRITERS)
                or (names & INSTALLERS and names & INSTALL_VERBS))


def writes(tokens: list[str]) -> bool:
    """True if the words contain one of the file-writing operations this hook knows."""
    names = [token.rsplit("/", 1)[-1] for token in tokens]
    if WRITE_COMMANDS.intersection(names):
        return True
    if {"sed", "gsed"} & set(names) and any(re.match(r"-[A-Za-z]*i|--in-place", token) for token in tokens):
        return True
    if ("sort" in names and any(token.startswith("-o") for token in tokens)) or {"find", "-delete"} <= set(names):
        return True
    for index, token in enumerate(tokens):
        if ">" in token and OPERATOR_CHARS.issuperset(token):
            target = tokens[index + 1] if index + 1 < len(tokens) else ""
            copies_descriptor = token.endswith(">&") and (target.isdigit() or target == "-")
            if not copies_descriptor and target != "/dev/null":
                return True
    return False


def names_guarded_path(tokens: list[str], cwd: Any) -> bool:
    """True if a word of the command, or the value after an `=`, is in the guarded set or contains part of it."""
    words = [token for token in tokens if not OPERATOR_CHARS.issuperset(token)]
    words += [word.split("=", 1)[1] for word in words if "=" in word]
    return any(guarded(_forms(cwd, word), shell=True) for word in words if word)


@hookio.fail_closed("PreToolUse")
def decide(payload: dict[str, Any]) -> hookio.Answer:
    """Ask before a write to the guarded set, deny an edit to a secrets-like file, else no decision."""
    tool, tool_input, cwd = payload["tool_name"], payload["tool_input"], payload.get("cwd")
    if not isinstance(tool_input, dict):
        raise TypeError("the tool input is not an object")
    if tool in EDIT_TOOLS:
        # Every path field is read: a harmless one must not hide a guarded one.
        given = [tool_input[field] for field in PATH_FIELDS if field in tool_input] or [None]
        resolved = [form for path in given for form in (_forms(cwd, path) or [])]
        if secret_like(*given, *resolved):
            return hookio.pre_tool_use("deny", "This looks like a secrets file. Agents do not edit secrets.")
        return hookio.pre_tool_use("ask", ASK_REASON) if any(guarded(_forms(cwd, path)) for path in given) else {}
    if tool == "Bash":
        command = tool_input["command"]
        if not isinstance(command, str):
            raise TypeError("the command is not a string")
        tokens = _split(command)
        if rewrites_the_tree(tokens) or (writes(tokens) and names_guarded_path(tokens, cwd)):
            return hookio.pre_tool_use("ask", ASK_REASON + " (Best-effort check on a shell command.)")
    return {}


def main() -> int:
    """Hook entry point: payload on stdin, at most one JSON object on stdout."""
    return hookio.run(decide, "PreToolUse")


if __name__ == "__main__":
    raise SystemExit(main())
