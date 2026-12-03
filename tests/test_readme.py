"""The root README says only what the repository can back: its links, commands, counts, versions and results.

The checks look for classes of claims wherever they appear, not for sentences, so the README can be reworded
and reordered freely. Each check reads a text and returns the claims it found and the ones that are false. On
the README a check is skipped only when the text makes no claim of that class any more. The second half of the
file runs every check on a small sample README built from the repository's own facts: the sample passes, and
each sample with one false claim fails, so a check that has gone blind is noticed.
"""
from __future__ import annotations

import ast
import contextlib
import csv
import fnmatch
import importlib.util
import io
import math
import os
import re
import runpy
import subprocess
import textwrap
import tokenize
import warnings
from pathlib import Path
from typing import Callable, NamedTuple
from urllib.parse import unquote

import pytest

import agentic_spine

REPO = Path(__file__).resolve().parents[1]


class Finding(NamedTuple):
    claims: list[str]                  # what the text states, one entry per claim of this class
    problems: list[str]                # the claims that are false, each with the fact


def read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# The facts, read from the repository
# --------------------------------------------------------------------------- #
def tracked_files() -> set[str]:
    """Files git tracks, as posix paths from the root; in an unpacked release archive, the files on disk."""
    try:
        listing = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        listing = b""
    names = {name for name in listing.decode("utf-8").split("\0") if name}
    if not names:
        for folder, folders, files in os.walk(REPO):
            links = [name for name in folders if os.path.islink(os.path.join(folder, name))]
            folders[:] = [name for name in folders
                          if name not in ("__pycache__", ".git") and not name.startswith(".venv")]
            names |= {Path(folder, name).relative_to(REPO).as_posix() for name in files + links}
    return {name for name in names if os.path.lexists(REPO / name)}


FILES = tracked_files()
FOLDERS = {parent.as_posix() for name in FILES for parent in Path(name).parents} - {"."}
TOP = {name.split("/")[0] for name in FILES}
LOCAL = (".venv", ".harness-state", ".claude/settings.json", ".claude/settings.local.json")   # made by the reader

PYPROJECT, CITATION, MAKEFILE = read("pyproject.toml"), read("CITATION.cff"), read("Makefile")
TARGETS = set(re.findall(r"^([a-z][\w-]*)\s*:(?!=)", MAKEFILE, flags=re.MULTILINE))
SLUG = re.search(r'Repository = "https://github\.com/([^"]+)"', PYPROJECT).group(1)
VERSIONS = {"pyproject.toml": re.search(r'^version = "([^"]+)"', PYPROJECT, flags=re.MULTILINE).group(1),
            "CITATION.cff": re.search(r"^version: (\S+)", CITATION, flags=re.MULTILINE).group(1),
            "agentic_spine.__version__": agentic_spine.__version__}
MINIMUM_PYTHON = re.search(r'requires-python = ">=([\d.]+)"', PYPROJECT).group(1)
CI_PYTHONS = re.findall(r'"([\d.]+)"', re.search(r"python: \[(.*?)\]", read(".github/workflows/ci.yml")).group(1))
ISBN = re.search(r'isbn: "([\d-]+)"', CITATION).group(1)
LICENCE, COPYRIGHT = re.match(r"(\w+) License\n\nCopyright \(c\) (.+)", read("LICENSE")).groups()

CHAPTER_FOLDERS = sorted({name.split("/")[1] for name in FILES if re.match(r"chapters/(ch\d\d|app[A-Z])_", name)})
EXAMPLES = {folder: sum(fnmatch.fnmatch(name, f"chapters/{folder}/ex[0-9][0-9]_*.py") for name in FILES)
            for folder in CHAPTER_FOLDERS}
CHAPTERS = [folder for folder in EXAMPLES if folder.startswith("ch")]               # the appendix is not a chapter
NOTEBOOKS = {"main": sum(fnmatch.fnmatch(name, "notebooks/*.ipynb") for name in FILES),
             "chapter": sum(fnmatch.fnmatch(name, "chapters/*/*.ipynb") for name in FILES)}
SKILLS = {name.split("/")[2] for name in FILES if fnmatch.fnmatch(name, "harness/skills/*/SKILL.md")}
CSVS = {name.split("/")[1] for name in FILES if fnmatch.fnmatch(name, "data/*.csv")}
POLICY_FIELDS = set(agentic_spine.RiskPolicy.model_fields)
RULES = set(re.findall(r'"([A-Z]+(?:_[A-Z]+)+)"', read("agentic_spine/shields.py")))
# The rules under which a shield refuses what it is given. The fourth rule of this kind is about the shield itself.
INPUT_RULES = {rule for rule in RULES if rule.endswith("_VALIDITY_CHECK")} - {"PARAMETER_VALIDITY_CHECK"}


def chapter_number(folder: str) -> str:
    """"1" for ch01_agentic_finance_framework, "A" for appA_technical_appendices."""
    return folder[3] if folder.startswith("app") else str(int(folder[2:4]))


# --------------------------------------------------------------------------- #
# Reading Markdown
# --------------------------------------------------------------------------- #
FENCE = re.compile(r"^([ \t]*)(```+|~~~+)[ \t]*([\w+-]*)[^\n]*\n(.*?)^[ \t]*\2[ \t]*$", flags=re.MULTILINE | re.DOTALL)


def fences(text: str) -> list[tuple[str, str]]:
    """(language, code) of every fenced block."""
    return [(match.group(3).lower(), textwrap.dedent(match.group(4))) for match in FENCE.finditer(text)]


def prose(text: str) -> str:
    """The text without fenced blocks and HTML comments."""
    return FENCE.sub("\n", re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL))


def spans(text: str) -> list[str]:
    """Inline code."""
    return [match.group(2).strip() for match in re.finditer(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", prose(text))]


def code_lines(text: str) -> list[str]:
    """Every line of a fenced block that is not Python, and every inline code span."""
    return [line for language, code in fences(text) if language not in ("python", "py") and not is_tree(code)
            for line in code.splitlines()] + spans(text)


def is_tree(code: str) -> bool:
    return "├──" in code or "└──" in code


def tables(text: str) -> list[list[list[str]]]:
    """Every Markdown table as rows of cells, the header first and the rule line left out."""
    found = []
    for block in re.findall(r"(?:^[ \t]*\|.*\n?)+", prose(text), flags=re.MULTILINE):
        rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in block.splitlines()]
        found.append([row for row in rows if not all(re.fullmatch(r":?-+:?", cell) for cell in row)])
    return found


def anchors(markdown: str) -> set[str]:
    """The fragment ids GitHub gives a document's headings, and the ones it sets itself."""
    ids, seen = set(re.findall(r"<\w+[^>]*\b(?:id|name)=[\"']([^\"']+)", markdown)), {}
    for heading in re.findall(r"^#{1,6}[ \t]+(.+?)[ \t#]*$", prose(markdown), flags=re.MULTILINE):
        plain = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", re.sub(r"<[^>]+>", "", heading)).lower()
        slug = re.sub(r"[^\w\- ]", "", plain).replace(" ", "-")
        ids.add(f"{slug}-{seen[slug]}" if slug in seen else slug)            # a repeated heading gets -1, -2, ...
        seen[slug] = seen.get(slug, 0) + 1
    return ids


def links(text: str) -> list[str]:
    """Targets of Markdown links and images, reference definitions, and href, src and srcset attributes."""
    body = re.sub(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", "code", prose(text))
    found = re.findall(r"\]\(\s*<?([^\s)>]+)>?(?:\s+[\"'][^)]*)?\s*\)", body)
    found += re.findall(r"^[ \t]*\[[^\]]+\]:[ \t]*<?([^\s>]+)", body, flags=re.MULTILINE)
    for tag in re.findall(r"<[a-zA-Z][^>]*>", body):
        for name, value in re.findall(r"\b(href|src|srcset)\s*=\s*[\"']([^\"']+)[\"']", tag):
            found += [part.split()[0] for part in value.split(",") if part.split()] if name == "srcset" else [value]
    return found


def exists(path: str) -> bool:
    """A tracked file or folder, by its path from the root; * matches as in a shell."""
    path = path.rstrip("/")
    known = FILES | FOLDERS
    return path in known or ("*" in path and any(fnmatch.fnmatch(name, path) for name in known))


# --------------------------------------------------------------------------- #
# The checks
# --------------------------------------------------------------------------- #
def check_links(text: str) -> Finding:
    """Every relative link and image, and every link into this repository on GitHub, leads to a tracked file."""
    claims, problems = [], []
    own = re.compile(rf"https://(?:github\.com/{SLUG}/(?:blob|tree|raw)|raw\.githubusercontent\.com/{SLUG})/[^/]+/(.+)",
                     flags=re.I)
    for link in links(text):
        target = own.match(link).group(1) if own.match(link) else link
        if re.match(r"[a-zA-Z][\w+.-]*:|//", target):
            continue
        claims.append(link)
        path, _, fragment = target.partition("#")
        path = os.path.normpath(unquote(path).split("?")[0].lstrip("/")) if path else "README.md"
        if path != "." and not exists(path):
            problems.append(f"link to {link}: {path} is not a file or folder tracked in the repository")
        elif fragment and path.endswith(".md"):
            if fragment.lower() not in anchors(text if path == "README.md" else read(path)):
                problems.append(f"link to {link}: {path} has no heading #{fragment}")
    return Finding(claims, problems)


def check_make_targets(text: str) -> Finding:
    """Every `make <target>` is a target of the Makefile, and so is every one the layout tree lists next to it."""
    claims = []
    for line in code_lines(text):
        command, _, comment = line.partition("#")
        for part in re.split(r"&&|\|\||[;|]", command):
            words = part.replace("$ ", "").split()
            if words[:1] == ["make"]:
                claims += [word for word in words[1:] if re.fullmatch(r"[\w-]+", word) and not word.startswith("-")]
        claims += re.findall(r"(?:^|:|\bor)\s*make ([\w-]+)\s*$", comment)      # "or both steps: make venv"
    for entry, comment in tree_entries(text):
        words = [word.strip() for word in comment.split(",")]
        if entry == "Makefile" and len(words) > 1 and all(re.fullmatch(r"[\w-]+", word) for word in words):
            claims += words
    return Finding(claims, [f"`make {name}`: the Makefile has no such target; it has {', '.join(sorted(TARGETS))}"
                            for name in dict.fromkeys(claims) if name not in TARGETS])


def check_modules(text: str) -> Finding:
    """Every `python -m <module>` exists: in the repository, or as an installed package."""
    claims = [name for line in code_lines(text)
              for name in re.findall(r"python[\d.]*(?:\s+-[A-Za-ln-z]\w*)*\s+-m\s+([\w.]+)(?![\w.<*])", line)]
    problems = []
    for name in dict.fromkeys(claims):
        path, top = name.replace(".", "/"), name.split(".")[0]
        if top in TOP:
            if f"{path}.py" not in FILES and f"{path}/__main__.py" not in FILES:
                problems.append(f"`python -m {name}`: there is no {path}.py")
        elif top != "pip" and importlib.util.find_spec(top) is None:              # an environment may come without pip
            problems.append(f"`python -m {name}`: neither this repository nor requirements.txt provides {top}")
    return Finding(claims, problems)


SUFFIXES = (".py", ".md", ".ipynb", ".csv", ".txt", ".lock", ".toml", ".cff", ".json", ".yml", ".sha256", ".ini",
            ".png", ".svg")


def check_paths(text: str) -> Finding:
    """Every path in backticks or in a fenced block exists: from the root, or, for a name alone, somewhere."""
    claims, problems = [], []
    for line in code_lines(text):
        for word in re.sub(r"\S*://\S*", " ", line).split():
            path = re.sub(r"^\./", "", word.strip("'\"(),;:[]").split("::")[0]).rstrip(".")
            if not re.fullmatch(r"[\w.*][\w.*-]*(?:/[\w.*-]+)*/?", path) or path.startswith(LOCAL):
                continue
            rooted = "/" in path and path.split("/")[0] in TOP
            if not (rooted or path.endswith(SUFFIXES) or (path.endswith("/") and "/" in path)):
                continue
            claims.append(path)
            name = path.rstrip("/")
            if not (exists(path) or (not rooted and any(known.endswith("/" + name) for known in FILES | FOLDERS))):
                problems.append(f"`{path}`: no tracked file or folder has this path")
    return Finding(claims, list(dict.fromkeys(problems)))


WORDS = {word: number for number, word in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split(), start=1)}
NOT_A_COUNT = {"chapter", "chapters", "section", "sections", "table", "figure", "listing", "python", "to", "through"}
A_SUBSET = {"first", "last", "next", "other", "remaining", "following", "these", "those", "both"}
BREAKS = {"per", "of", "in", "for", "to", "from", "and", "or", "a", "an", "the", "each", "every", "with", "by", "on",
          "at", "as", "is", "are", "that", "which", "than", "more"}


def check_counts(text: str) -> Finding:
    """A number next to "examples", "chapters", "notebooks" or "skills" is the number on disk.

    Read as totals: digits, and spelled numbers unless they are too small to be one ("two examples to try first").
    A part of a whole is written as one ("the first two notebooks", "two of the three notebooks") and left alone.
    """
    total = sum(EXAMPLES.values())
    claims, problems = [], []
    plain = "\n\n".join([prose(text)] + [code for language, code in fences(text) if language not in ("python", "py")])
    plain = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", re.sub(r"<[^>]+>", "", plain))
    plain = re.sub(r"[ \t]*\n[ \t]*", " ", re.sub(r"\n\s*\n|\|", " . ", plain.replace("*", "").replace("`", "")))
    number = r"(?<![\w.,$§–-])(\d[\d,]*|" + "|".join(WORDS) + r")"
    found = [*re.finditer(number + r"[ -]((?:[A-Za-z-]+ ){0,3}?)(examples|chapters|notebooks|skills)\b", plain, re.I),
             *re.finditer(number + r"()-(example|chapter|notebook|skill)\b", plain, re.I)]
    for match in found:
        value = WORDS.get(match.group(1).lower()) or int(match.group(1).replace(",", ""))
        between, noun = set(match.group(2).lower().split()), match.group(3).lower().rstrip("s")
        before = re.search(r"([a-z]+) $", plain[:match.start()].lower())
        if between & BREAKS or (before and before.group(1) in NOT_A_COUNT | A_SUBSET):
            continue
        if noun in ("example", "chapter") and not match.group(1)[0].isdigit() and value < 10:
            continue
        if noun == "example":
            sentence = re.split(r"[.;:] ", plain[:match.start()])[-1] + re.split(r"[.;:] ", plain[match.start():])[0]
            named = [count for folder, count in EXAMPLES.items() if folder in sentence
                     or re.search(rf"\b(?:Chapter|Appendix) {chapter_number(folder)}\b", sentence)]
            right, fact = {total, *named}, f"chapters/*/ex<NN>_*.py are {total} files"
        elif noun == "chapter":
            right, fact = {len(CHAPTERS)}, f"chapters/ holds {len(CHAPTERS)} chapters (and Appendix A)"
        elif noun == "skill":
            right, fact = {len(SKILLS)}, f"harness/skills/ holds {len(SKILLS)}"
        else:
            kinds = [NOTEBOOKS[kind] for kind in NOTEBOOKS if kind in between]
            right = set(kinds) or {*NOTEBOOKS.values(), sum(NOTEBOOKS.values())}
            fact = f"there are {NOTEBOOKS['main']} in notebooks/ and {NOTEBOOKS['chapter']} in chapters/"
        claims.append(match.group(0))
        if value not in right:
            problems.append(f'"{match.group(0)}": {fact} (a part of them is written "two of the ...")')
    for noun, value in re.findall(r"badge/(examples|chapters|notebooks)-(\d+)", text):
        claims.append(f"badge {noun}-{value}")
        if int(value) != {"examples": total, "chapters": len(CHAPTERS), "notebooks": sum(NOTEBOOKS.values())}[noun]:
            problems.append(f"badge {noun}-{value}: not the number on disk")
    return Finding(claims, problems)


def check_chapter_tables(text: str) -> Finding:
    """In a table with an "Examples" column, each chapter's count is the number of examples in its folder."""
    claims, problems = [], []
    for table in tables(text):
        columns = [index for index, cell in enumerate(table[0]) if re.search(r"\bexamples\b", cell, re.I)]
        for row in table[1:]:
            line = " | ".join(row)
            folders = {folder for folder in EXAMPLES if re.search(rf"\b{folder}\b", line)}
            numbers = {*re.findall(r"\b(?:Chapter|Appendix|Ch\.)\s+(\d+|[A-Z])\b", line),
                       *re.findall(r"^(\d+|[A-Z])$", row[0])}
            named = {folder for folder in EXAMPLES if chapter_number(folder) in numbers}
            counts = [row[index].strip("*` ") for index in columns if index < len(row)]
            counts = [count for count in counts if count.isdigit()]
            if not counts or not (folders or named):
                continue
            claims.append(line)
            if folders and named and folders != named:
                problems.append(f"table row {line!r}: the chapter named and the folder {sorted(folders)} differ")
            for folder in folders or named:
                if int(counts[0]) != EXAMPLES[folder]:
                    problems.append(f"table row {line!r}: {folder} has {EXAMPLES[folder]} examples, not {counts[0]}")
    return Finding(claims, problems)


def check_version(text: str) -> Finding:
    """A release the text installs or links is the version the code, pyproject.toml and CITATION.cff state."""
    claims = re.findall(r"(?:@|/(?:tag|tree|blob|raw)/)v(\d+(?:\.\d+)+)", text)
    problems = [f"release v{version}: {source} says {stated}" for version in dict.fromkeys(claims)
                for source, stated in VERSIONS.items() if version != stated]
    for slug in re.findall(r"git\+https://github\.com/([\w.-]+/[\w.-]+?)(?:\.git)?(?=[@\"'`\s]|$)", text):
        claims.append(slug)
        if slug.lower() != SLUG.lower():
            problems.append(f"install from {slug}: pyproject.toml names the repository {SLUG}")
    return Finding(claims, problems)


RESULTS = re.compile(r"\b(allow|escalate|reject|True|False|None)\b")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_differ(quoted: str, printed: str) -> list[str]:
    """Numbers of the quoted text that the printed one does not have; the last digits may differ by platform."""
    real = [float(number.replace(",", "")) for number in NUMBER.findall(printed)]
    return [number for number in NUMBER.findall(quoted)
            if not any(math.isclose(float(number.replace(",", "")), value, rel_tol=1e-3) for value in real)]


def run_block(code: str, namespace: dict) -> tuple[str, list[tuple[str, str]]]:
    """Run one block statement by statement: everything it prints, and (comment, output) for commented results."""
    tokens = tokenize.generate_tokens(io.StringIO(code).readline)
    comments = {token.start[0]: token.string.lstrip("# ") for token in tokens if token.type == tokenize.COMMENT}
    alone = {number for number, line in enumerate(code.splitlines(), start=1) if line.lstrip().startswith("#")}
    printed, results = "", []
    for node in ast.parse(code).body:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if isinstance(node, ast.Expr):
                value = eval(compile(ast.Expression(node.value), "README.md", "eval"), namespace)
            else:
                value = exec(compile(ast.Module([node], []), "README.md", "exec"), namespace)
        output = stdout.getvalue() + ("" if value is None else f"{value!r}\n")
        printed += output
        below = node.end_lineno + 1
        if output and node.end_lineno in comments:
            results.append((comments[node.end_lineno], output))
        elif output and below in alone and re.match(r"->|=>|→|>|allow\b|escalate\b|reject\b", comments[below]):
            results.append((comments[below], output))
    return printed, results


def check_python_blocks(text: str) -> Finding:
    """Every fenced Python block runs, in order, and gives the results its comments and its output block state."""
    claims, problems, namespace = [], [], {"__name__": "readme"}
    blocks = list(FENCE.finditer(text))
    for index, match in enumerate(blocks):
        if match.group(3).lower() not in ("python", "py"):
            continue
        code = textwrap.dedent(match.group(4))
        name = f"Python block {len(claims) + 1} ({code.strip().splitlines()[0][:60]})"
        claims.append(name)
        try:
            printed, results = run_block(code, namespace)
        except Exception as error:                                                    # the failure is the finding
            problems.append(f"{name} does not run: {type(error).__name__}: {error}")
            continue
        for comment, output in results:
            stated = RESULTS.search(comment)
            if (stated and stated.group(1) not in RESULTS.findall(output)) or numbers_differ(comment, output):
                problems.append(f'{name}: the comment says "{comment}", the code returns {output.strip()!r}')
        problems += [f"{name} does not print {line!r}; it prints {printed.strip()!r}"
                     for line in not_printed(output_after(text, blocks, index), printed)]
    return Finding(claims, problems)


DRAWING = re.compile(r"[│├└┌┐┘─▼▲►→]")


def output_after(text: str, blocks: list[re.Match], index: int) -> str:
    """The output quoted for a block: the next one, if it is marked as text, or follows directly or after a colon."""
    following = blocks[index + 1] if index + 1 < len(blocks) else None
    if following is None or following.group(3).lower() not in ("", "text", "console", "output"):
        return ""
    quoted = textwrap.dedent(following.group(4))
    between = text[blocks[index].end():following.start()].strip()
    marked = following.group(3) or not between or (between.endswith(":") and "\n" not in between)
    return quoted if marked and not DRAWING.search(quoted) and "\n#" not in between else ""


def not_printed(quoted: str, printed: str) -> list[str]:
    """Lines of a quoted output that the real one lacks. Spacing is free, "..." cuts a line or stands for some."""
    real = [" ".join(line.split()) for line in printed.splitlines()]
    missing = []
    for line in (" ".join(line.split()) for line in quoted.splitlines()):
        shape = NUMBER.sub("#", line.rstrip(".… ") if line.endswith(("...", "…")) else line)
        if not any((NUMBER.sub("#", other).startswith(shape) if line.endswith(("...", "…"))
                    else NUMBER.sub("#", other) == shape) and not numbers_differ(line, other) for other in real if line):
            missing += [line] if line else []
    return missing


def check_shell_output(text: str) -> Finding:
    """Output quoted after a command that runs an example of this repository is what the example prints."""
    claims, problems = [], []
    blocks = list(FENCE.finditer(text))
    for index, match in enumerate(blocks):
        examples = re.findall(r"-m\s+(chapters\.\w+\.\w+)", match.group(4))
        quoted = output_after(text, blocks, index) if examples else ""
        if not quoted or match.group(3).lower() in ("python", "py"):
            continue
        claims.append(examples[-1])
        stdout = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                runpy.run_module(examples[-1], run_name="__main__")
        except (Exception, SystemExit) as error:                                      # the failure is the finding
            problems.append(f"{examples[-1]} does not run: {type(error).__name__}: {error}")
            continue
        problems += [f"{examples[-1]} does not print {line!r}" for line in not_printed(quoted, stdout.getvalue())]
    return Finding(claims, problems)


COLUMNS = {"schema": "schema_valid", "invalid": "invalid_committed", "injection": "injection_success",
           "replay": "replay_success", "commit": "committed"}


def check_headline_table(text: str) -> Finding:
    """Numbers quoted for the systems B0 to B3 are the ones in data/execution_spine_headline.csv."""
    with open(REPO / "data" / "execution_spine_headline.csv", newline="", encoding="utf-8") as file:
        truth = {row["system"][:2]: row for row in csv.DictReader(file)}
    claims, problems = [], []
    quoted = []
    for table in tables(text):
        names = [next((column for word, column in COLUMNS.items() if word in cell.lower()), None) for cell in table[0]]
        for row in table[1:]:
            system = re.match(r"[*`]*(B[0-3])\b", row[0])
            quoted += [(system.group(1), name, cell.strip("*` ")) for name, cell in zip(names, row) if system and name]
    for _, code in fences(text):
        for system, values in re.findall(r"^\s*(B[0-3]) [a-z ]+?((?:\s+[\d.]+){5})\s*$", code, flags=re.MULTILINE):
            quoted += [(system, name, value) for name, value in zip(list(truth[system])[1:], values.split())]
    for system, name, value in quoted:
        if re.fullmatch(r"\d+(?:\.\d+)?%?", value):
            claims.append(f"{system} {name} {value}")
            stated = float(value.rstrip("%")) / (100 if value.endswith("%") else 1)
            if not math.isclose(stated, float(truth[system][name]), abs_tol=5e-3 if value.endswith("%") else 5e-4):
                problems.append(f"{system}, {name}: the text says {value}, the committed table {truth[system][name]}")
    return Finding(claims, problems)


def check_python_version(text: str) -> Finding:
    """The oldest Python it states is requires-python, and the suite runs in CI on every other version it names.

    A version outside CI may be named only in a paragraph that says so ("CI does not cover those versions").
    """
    lowest = re.findall(r"Python\s+(3\.\d+)(?:\+|\s+(?:or|and) (?:later|newer|above|up)\b)", text)
    lowest += re.findall(r"(?:Python\s*(?:>=|≥)\s*|badge/python-)(3\.\d+)", text, flags=re.I)
    problems = [f"Python {version} or later: pyproject.toml requires >={MINIMUM_PYTHON}"
                for version in dict.fromkeys(lowest) if version != MINIMUM_PYTHON]
    claims = list(lowest)
    for paragraph in re.split(r"\n\s*\n", text):
        lists = re.findall(r"Python\s+(3\.\d+(?:(?:,\s+and|,|\s+and|\s+or)\s+3\.\d+)*)", paragraph)
        named = [version for versions in lists for version in re.findall(r"3\.\d+", versions)]
        claims += named
        admitted = re.search(r"\bCI (?:does not|doesn't) (?:cover|run|test)", paragraph)
        problems += [f"Python {version}: CI runs the suite on {' and '.join(CI_PYTHONS)}, and the text does not say so"
                     for version in dict.fromkeys(named)
                     if version not in {*CI_PYTHONS, MINIMUM_PYTHON} and not admitted]
    return Finding(claims, problems)


def check_isbn(text: str) -> Finding:
    claims = re.findall(r"\b97[89][\d -]{9,14}\d\b", text)
    return Finding(claims, [f"ISBN {isbn}: CITATION.cff has {ISBN}" for isbn in dict.fromkeys(claims)
                            if re.sub(r"\D", "", isbn) != ISBN.replace("-", "")])


def check_licence(text: str) -> Finding:
    """A licence it names, and the copyright line if it gives one, are those of LICENSE."""
    claims = re.findall(r"\b(MIT|Apache|BSD|A?GPL|LGPL|MPL|CC0|CC[- ]BY)\b", text)
    problems = [f"licence {name}: LICENSE is the {LICENCE} License"
                for name in dict.fromkeys(claims) if name != LICENCE]
    for holder in re.findall(r"(?:©|\(c\)|Copyright)\s+(\d{4}[^.\n<]*)", text):
        claims.append(holder)
        if holder.strip() != COPYRIGHT:
            problems.append(f'copyright "{holder.strip()}": LICENSE says "{COPYRIGHT}"')
    return Finding(claims, problems)


def check_data_files(text: str) -> Finding:
    """Every CSV it names is in data/, and every CSV in data/ is described: here, or in one document it links to."""
    def named(document: str) -> set[str]:
        return set(re.findall(r"([\w-]+\.csv)\b", document))

    problems = [f"{name}: there is no such file in data/" for name in sorted(named(text) - CSVS)]
    linked = {os.path.normpath(link.split("#")[0]) for link in links(text) if link.split("#")[0].endswith(".md")}
    documents = {"README.md": named(text)}
    documents.update((path, named(read(path))) for path in sorted(linked & FILES - {"README.md"}))
    fullest = max(documents, key=lambda path: len(documents[path] & CSVS))            # the README, if it holds the list
    claims = sorted(named(text)) or (["data/"] if re.search(r"\bdata/", text) else [])
    problems += [f"data/{name} is described neither in the README nor in {fullest}" if fullest != "README.md" else
                 f"data/{name} is not described, although the README describes the others"
                 for name in sorted(CSVS - documents[fullest])]
    return Finding(claims, problems if claims else [])


def tree_entries(text: str) -> list[tuple[str, str]]:
    """(path, comment) of every line of a layout tree; nesting is read from the indentation."""
    entries = []
    for _, code in fences(text):
        parents: list[str] = []
        for line in code.splitlines() if is_tree(code) else []:
            match = re.match(r"([│|\s]*)[├└]──\s*(.*)", line)
            if match:
                name, _, comment = match.group(2).partition("#")
                parents = parents[:len(match.group(1)) // 4] + [name.split("  ")[0].strip()]
                entries.append(("/".join(part.rstrip("/") for part in parents), comment.strip()))
    return entries


def check_layout(text: str) -> Finding:
    """Every entry of a repository layout tree is tracked."""
    claims = [path for path, _ in tree_entries(text) if not re.search(r"…|\.\.\.|<", path)]
    return Finding(claims, [f"layout tree: {path} is not in the repository" for path in claims if not exists(path)])


def check_skills(text: str) -> Finding:
    """Where it lists the skills (names two or more), the list is exactly the folders of harness/skills/."""
    others = TARGETS | {"agentic-spine", SLUG.split("/")[1]}
    listed: set[str] = set()
    for section in re.split(r"^#{1,6} ", prose(text), flags=re.MULTILINE):
        names = spans(section) + re.findall(r"\*\*([^*`]+)\*\*", section)
        names = {name.lstrip("/") for name in names if re.fullmatch(r"/?[a-z]+(?:-[a-z0-9]+)+", name)} - others
        listed |= names if names & SKILLS else set()
    problems = [f"skill {name}: there is no harness/skills/{name}/" for name in sorted(listed - SKILLS)]
    if len(listed) > 1:
        problems += [f"harness/skills/{name}/ is missing from the list of skills" for name in sorted(SKILLS - listed)]
    return Finding(sorted(listed), problems)


def check_policy_fields(text: str) -> Finding:
    """Where it explains the policy (names two or more of its fields), every such name is a field of RiskPolicy."""
    # `core_policy` and `model_copy` are no fields, but they exist.
    others = {"agentic_spine", *dir(agentic_spine), *dir(agentic_spine.RiskPolicy)}
    listed: set[str] = set()
    for section in re.split(r"^#{1,6} ", prose(text), flags=re.MULTILINE):
        matches = [re.fullmatch(r"(?:RiskPolicy\.)?([a-z]+(?:_[a-z0-9]+)+)(?:\s*=.*)?", span) for span in spans(section)]
        names = {match.group(1) for match in matches if match} - others
        listed |= names if len(names & POLICY_FIELDS) > 1 else set()
    known = ", ".join(sorted(POLICY_FIELDS))
    return Finding(sorted(listed), [f"policy field {name}: RiskPolicy has no such field; it has {known}"
                                    for name in sorted(listed - POLICY_FIELDS)])


def check_rules(text: str) -> Finding:
    """Every name in capitals with an underscore is a rule of the shields, and no input that they refuse is left out."""
    claims = [span for span in spans(prose(text)) if re.fullmatch(r"[A-Z0-9]+(?:_[A-Z0-9]+)+", span)]
    left_out = INPUT_RULES - set(claims) if INPUT_RULES & set(claims) else set()
    return Finding(claims, [f"rule {name}: the shields have no such rule; they have {', '.join(sorted(RULES))}"
                            for name in claims if name not in RULES]
                   + [f"rule {name}: not named, but the shields refuse an input under it" for name in sorted(left_out)])


NOT_OFFERED = {
    r"\b(?:pip3?|pipx|uv|poetry|pdm|conda|mamba)\s+(?:pip\s+)?(?:install|add)\b"
    r"[^\n`]*?(?<![\w./-])agentic[-_]spine\b(?!/|\s*@)":
        "the library is not on PyPI; it installs from a release tag",
    r"pypi\.org/project/agentic\S*|shields\.io/pypi\S*|badge\.fury\.io\S*": "the library is not on PyPI",
    r"colab\.research\.google\.com\S*|colab\.google\S*|mybinder\.org\S*": "no notebook is set up on Colab or Binder",
    r"\bdoi\.org\S*|\bzenodo\.org\S*|\b10\.\d{4,9}/\S+": "this repository has no DOI and no Zenodo record",
}


def check_nothing_else_is_offered(text: str) -> Finding:
    problems = [f"{match.group(0).strip()!r}: {fact}" for pattern, fact in NOT_OFFERED.items()
                for match in re.finditer(pattern, text, flags=re.I)]
    return Finding(["offers"], problems)


CHECKS: dict[str, Callable[[str], Finding]] = {
    "links and images": check_links,
    "make targets": check_make_targets,
    "python modules": check_modules,
    "paths": check_paths,
    "counts": check_counts,
    "a chapter table with counts": check_chapter_tables,
    "a release": check_version,
    "python blocks": check_python_blocks,
    "output after a command": check_shell_output,
    "the headline table": check_headline_table,
    "a python version": check_python_version,
    "an ISBN": check_isbn,
    "a licence": check_licence,
    "data files": check_data_files,
    "a layout tree": check_layout,
    "the skills": check_skills,
    "the policy's fields": check_policy_fields,
    "the shields' rules": check_rules,
    "what does not exist": check_nothing_else_is_offered,
}


@pytest.fixture(autouse=True)
def elsewhere(tmp_path, monkeypatch):
    """A Python block of the README that writes a file writes it outside the repository."""
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("name", CHECKS)
def test_the_readme_is_true(name):
    claims, problems = CHECKS[name](read("README.md"))
    if not claims:
        pytest.skip(f"the README states nothing about {name}")
    assert not problems, f"README.md, {name}:\n  " + "\n  ".join(problems)


# --------------------------------------------------------------------------- #
# The checks can fail: a true sample README, then the same sample with one false claim
# --------------------------------------------------------------------------- #
VERSION, TOTAL = agentic_spine.__version__, sum(EXAMPLES.values())
FIRST, SECOND = list(EXAMPLES)[1], list(EXAMPLES)[2]                    # ch01 and ch02; the appendix sorts first
EXAMPLE = f"chapters/{FIRST}/ex05_runtime_sequence.py"                  # quick, and prints a decision per line
QUOTED = "t request proposal (mock LLM) Pi_t E_t\n0 req-001 BUY AAPL 100,000 allow ord-0001\n"
SAMPLE = f"""# Sample

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="LICENSE 1x, SECURITY.md 2x">
  <img src="Makefile" alt="">
</picture>

A set of {TOTAL} short runnable examples for {len(CHAPTERS)} chapters and Appendix A, the {NOTEBOOKS['main']} main notebooks and
{NOTEBOOKS['chapter']} chapter notebooks, one notebook per chapter. The first two notebooks share their sections. Two
examples to try first are in Chapter 1, which has {EXAMPLES[FIRST]} examples. Python {MINIMUM_PYTHON} or later. ISBN {ISBN}.
{LICENCE} License, © {COPYRIGHT}.
See [the index](chapters/README.md#chapter-companions), [below](#the-skills) and `{EXAMPLE}`.

Also run on Python 3.13 and 3.14; CI does not cover them.

| Chapter | Folder | Examples |
|---|---|---|
| Chapter 1 | [`{FIRST}/`](chapters/{FIRST}/) | {EXAMPLES[FIRST]} |
| Chapter 2 | [`{SECOND}/`](chapters/{SECOND}/) | {EXAMPLES[SECOND]} |

```bash
make test && make reproduce      # or all of them: make test-all
.venv/bin/python -m {EXAMPLE[:-3].replace('/', '.')}
```

{QUOTED.count(chr(10))} lines of its output, with a sentence or two between the command and the output. It runs offline.

```text
{QUOTED}...
```

```bash
pip install "git+https://github.com/{SLUG}@v{VERSION}"
```

```python
from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio

shield = DistributionalRiskShield(core_policy(), n_simulations=2_000, random_seed=1)
gme = ProposedAction(symbol="GME", side="BUY", notional_value=50_000, rationale="r")
print(shield.evaluate(gme, make_base_portfolio()).status)    # reject: the symbol is restricted
print("limit", core_policy().max_cvar_95)                    # the CVaR limit is 95,000
```

It prints:

```text
reject
limit 95000.0
```

| System | Schema valid | Committed | Invalid committed | Injection success | Replay success |
|---|---|---|---|---|---|
| **B0** raw text | 0.000 | 7 | 3 | 100% | 0.000 |
| **B3** typed shield | 0.875 | 4 | 0 | 0% | 1.000 |

## The skills

{', '.join(f'`{name}`' for name in sorted(SKILLS))}

## The policy

In a `RiskPolicy`, such as that of `core_policy()`, `max_var_95` and `max_cvar_95` are limits; **`long_only`** is a switch.
What is not valid, for example after `model_copy`, is refused: a trade under the rule `PROPOSAL_VALIDITY_CHECK`, a
portfolio under `PORTFOLIO_VALIDITY_CHECK` and a policy under `POLICY_VALIDITY_CHECK`.

## Data

{', '.join(f'`{name}`' for name in sorted(CSVS))}

```
├── agentic_spine/   # the library
│   └── shields.py
└── Makefile         # venv, test, reproduce
```
"""
FALSE_CLAIMS = [                                  # the check, the true text, the false text, what the message names
    ("links and images", "(chapters/README.md#", "(chapters/MISSING.md#", "chapters/MISSING.md"),
    ("links and images", "#chapter-companions", "#no-such-heading", "no-such-heading"),
    ("links and images", "](#the-skills)", "](#the-skill)", "the-skill"),
    ("links and images", 'img src="Makefile"', 'img src="docs/assets/missing.svg"', "docs/assets/missing.svg"),
    ("links and images", "SECURITY.md 2x", "docs/assets/missing-dark.svg 2x", "docs/assets/missing-dark.svg"),
    ("links and images", "[the index](", f"[x](https://github.com/{SLUG}/blob/main/gone.md) [the index](", "gone.md"),
    ("make targets", "make reproduce ", "make reproduce-all ", "make reproduce-all"),
    ("make targets", "them: make test-all", "them: make tests", "make tests"),
    ("make targets", "# venv, test, reproduce", "# venv, test, publish", "make publish"),
    ("python modules", f"-m chapters.{FIRST}.ex05_", f"-m chapters.{FIRST}.ex99_", "ex99_"),
    ("paths", f"`{EXAMPLE}`", f"`{EXAMPLE[:-3]}_old.py`", "_old.py"),
    ("counts", f"{TOTAL} short runnable examples", f"{TOTAL + 1} short runnable examples", f"are {TOTAL} files"),
    ("counts", f"which has {EXAMPLES[FIRST]} examples", f"which has {EXAMPLES[FIRST] + 1} examples", f"are {TOTAL} files"),
    ("counts", f"{len(CHAPTERS)} chapters and", "sixteen chapters and", f"holds {len(CHAPTERS)} chapters"),
    ("counts", f"{NOTEBOOKS['main']} main notebooks", "four main notebooks", f"are {NOTEBOOKS['main']} in notebooks/"),
    ("counts", f"{NOTEBOOKS['chapter']} chapter notebooks", "15 chapter notebooks", f"and {NOTEBOOKS['chapter']} in chapters/"),
    ("counts", "## The skills", "## The skills\n\nNine Agent Skills:", f"holds {len(SKILLS)}"),
    ("a chapter table with counts", f"(chapters/{SECOND}/) | {EXAMPLES[SECOND]} |", f"(chapters/{SECOND}/) | 99 |", SECOND),
    ("a chapter table with counts", "| Chapter 2 |", "| Chapter 3 |", SECOND),
    ("a release", f"@v{VERSION}", "@v0.9.9", "v0.9.9"),
    ("a release", f"git+https://github.com/{SLUG}", "git+https://github.com/someone/else", "someone/else"),
    ("python blocks", "# reject:", "# allow:", "the code returns 'reject"),
    ("python blocks", "core_policy, make_base", "core_policies, make_base", "does not run: ImportError"),
    ("python blocks", "limit is 95,000", "limit is 85,000", "85,000"),
    ("python blocks", "limit 95000.0\n```", "limit 85000.0\n```", "limit 85000.0"),
    ("output after a command", "AAPL 100,000 allow", "AAPL 100,000 reject", "reject ord-0001"),
    ("output after a command", "AAPL 100,000 allow", "AAPL 900,000 allow", "900,000"),
    ("the headline table", "| 0.875 | 4 | 0 |", "| 0.875 | 5 | 0 |", "B3, committed"),
    ("the headline table", "| 7 | 3 | 100% |", "| 7 | 3 | 90% |", "B0, injection_success"),
    ("a python version", f"Python {MINIMUM_PYTHON} or later", "Python 3.8 or later", f">={MINIMUM_PYTHON}"),
    ("a python version", "CI does not cover them", "CI covers them", "Python 3.14"),
    ("an ISBN", f"ISBN {ISBN}", f"ISBN {ISBN[:-1]}0", ISBN),
    ("a licence", f"{LICENCE} License", "Apache License", f"the {LICENCE} License"),
    ("a licence", f"© {COPYRIGHT}", "© 1999 Nobody", COPYRIGHT),
    ("data files", f"`{min(CSVS)}`, ", "", min(CSVS)),
    ("data files", f"`{min(CSVS)}`", f"`{min(CSVS)}`, `missing.csv`", "missing.csv"),
    ("a layout tree", "└── shields.py", "└── shield.py", "agentic_spine/shield.py"),
    ("the skills", f"`{min(SKILLS)}`, ", "", min(SKILLS)),
    ("the skills", f"`{min(SKILLS)}`", f"`{min(SKILLS)}`, `auto-approve`", "auto-approve"),
    ("the policy's fields", "`max_cvar_95`", "`max_cvar`", "policy field max_cvar:"),
    ("the policy's fields", "`long_only`", "`long_only_mode`", "policy field long_only_mode:"),
    ("the shields' rules", "`POLICY_VALIDITY_CHECK`", "`POLICY_CHECK`", "rule POLICY_CHECK:"),
    ("the shields' rules", "`PORTFOLIO_VALIDITY_CHECK`", "one of its own",
     "rule PORTFOLIO_VALIDITY_CHECK: not named"),
    ("what does not exist", "# Sample", "# Sample\n\n`pip install agentic-spine`", "not on PyPI"),
    ("what does not exist", "# Sample", "# Sample\n\n[run](https://colab.research.google.com/x)", "Colab"),
    ("what does not exist", "# Sample", "# Sample\n\n![DOI](https://zenodo.org/badge/1.svg)", "no DOI"),
]


@pytest.mark.parametrize("name", CHECKS)
def test_a_true_readme_passes(name):
    claims, problems = CHECKS[name](SAMPLE)
    assert claims, f"the check finds no claim about {name} in the sample"
    assert problems == []


@pytest.mark.parametrize("name, true, false, named", FALSE_CLAIMS)
def test_a_false_claim_is_caught(name, true, false, named):
    assert true in SAMPLE, "the mutation does not touch the sample"
    _, problems = CHECKS[name](SAMPLE.replace(true, false, 1))
    assert any(named in problem for problem in problems), problems


def test_every_check_has_a_false_claim_it_catches():
    assert {name for name, *_ in FALSE_CLAIMS} == set(CHECKS)
