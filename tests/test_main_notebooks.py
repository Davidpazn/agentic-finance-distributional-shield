"""The guide of the three main notebooks is what make_guide.py gives today, and nothing else in them has changed.

Image bytes are not compared, because they depend on the version of matplotlib and the fonts. Each picture carries the
text drawn on it, so a picture that says something else than today's data fails here.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import struct
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GUIDE = REPO / "notebooks" / "guide"
spec = importlib.util.spec_from_file_location("make_guide", GUIDE / "make_guide.py")
make_guide = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_guide)

ALL, NEGOTIATOR, RAG = make_guide.FILES
AGAIN = "run `python notebooks/guide/make_guide.py` and look at the result"

# SHA-256 of the notebooks of release v1.0.1, before they had a guide. The book cites their sections and outputs.
# A notebook that is executed again on purpose gets a new hash here, together with its logs in data/.
RELEASED = {
    ALL: "34816f461270402e9c8160bde797028eb21450deddab91f360882de6f24281b1",
    NEGOTIATOR: "51f00ca4fbf6c7303ef380b51664b1e099171fd9215515880aee90d4704fc197",
    RAG: "f610f2ae04c1577b312868d0465413560baade2470691b1bb65d3e15025d5a07",
}


def text(cell: dict) -> str:
    return "".join(cell["source"])


@pytest.mark.parametrize("key", make_guide.FILES)
def test_the_guide_is_what_the_script_gives_today(key: str):
    notebook = make_guide.read_notebook(key)
    expected = make_guide.with_guide(key, notebook)
    assert [cell["id"] for cell in notebook["cells"]] == [cell["id"] for cell in expected["cells"]], AGAIN
    for cell, today in zip(notebook["cells"], expected["cells"]):
        assert text(cell) == text(today), f"{cell['id']}: {AGAIN}"
    assert (make_guide.NOTEBOOKS / make_guide.FILES[key]).read_bytes() == make_guide.serialise(expected), AGAIN


@pytest.mark.parametrize("key", make_guide.FILES)
def test_without_its_guide_a_notebook_is_the_released_file(key: str):
    original = make_guide.serialise(make_guide.without_guide(make_guide.read_notebook(key)))
    assert hashlib.sha256(original).hexdigest() == RELEASED[key], "a cell that is not part of the guide has changed"


def test_sections_1_to_23_are_the_same_in_both_large_notebooks():
    """The outputs too, apart from the ids that the notebooks draw at random."""
    def sections_1_to_23(key: str) -> list:
        cells = make_guide.read_notebook(key)["cells"]
        ids = [cell["id"] for cell in cells]
        end = ids.index("guide-close" if key == ALL else "guide-part-h")
        return cells[ids.index("guide-part-a"):end]

    def without_random_ids(cell: dict) -> str:
        return re.sub(r"\b[0-9a-f]{8}\b", "<id>", json.dumps(cell.get("outputs")))

    first, second = sections_1_to_23(ALL), sections_1_to_23(NEGOTIATOR)
    assert [(cell["cell_type"], cell["id"]) for cell in first] == [(cell["cell_type"], cell["id"]) for cell in second]
    for one, other in zip(first, second):
        assert text(one) == text(other), one["id"]
        assert without_random_ids(one) == without_random_ids(other), one["id"]


def agree(shown: str, logged: str) -> bool:
    """A cell of a stored table and the same cell in the log: pandas shortens text and rounds numbers."""
    if shown == (logged or "NaN"):
        return True
    if shown.endswith("..."):
        return logged.startswith(shown[:-3])
    try:
        return abs(float(shown.replace(",", "")) - float(logged)) <= 0.00005001
    except ValueError:
        return False


@pytest.mark.parametrize("key, section, names", [
    (ALL, 20, ["audit"]), (NEGOTIATOR, 20, ["audit"]),
    (ALL, 21, ["committee", "votes"]), (NEGOTIATOR, 21, ["committee", "votes"]),
    (NEGOTIATOR, 24, ["negotiated", "offers"]), (RAG, 5, ["agentic_rag_answer_log"]),
])
def test_the_logs_in_data_are_the_tables_the_notebook_shows(key: str, section: int, names: list):
    """The guide quotes the logs, so they have to be the decisions a reader sees in the notebook."""
    tables = make_guide.displayed(make_guide.read_notebook(key), section)
    assert len(tables) == len(names)
    for name, table in zip(names, tables):
        logged = make_guide.log(name)
        assert len(table) == len(logged), name
        for shown, row in zip(table, logged):
            for column, value in shown.items():
                # The ids in data/ are those of the run of Agent negotiator.
                if key != ALL or column not in ("audit_id", "committee_id", "shield_audit_id"):
                    assert agree(value, row[column]), (name, column, value, row[column])


@pytest.mark.parametrize("key, name, row, change", [
    (ALL, "audit", {"scenario_set": "core_examples", "symbol": "TSLA", "notional_value": "800000.0"},
     {"Max_symbol_weight_after": "0.6"}),
    (ALL, "audit", {"scenario_set": "soft_escalation_policy"}, {"reason": "Trade consumes 25.00% of ADV."}),
    (ALL, "audit", {"scenario_set": "institutional_checks", "symbol": "AAPL"}, {"status": "escalate"}),
    (ALL, "audit", {"regime": "student_t_df4"}, {"status": "reject"}),
    (ALL, "committee", {"symbol": "GME"}, {"final_status": "allow"}),
    (NEGOTIATOR, "negotiated", {"symbol": "GME"}, {"negotiated_notional_value": "40000.0"}),
    (NEGOTIATOR, "negotiated", {"symbol": "HY_CDS"}, {"negotiated_notional_value": "5000000.0"}),
    (NEGOTIATOR, "negotiated", {"symbol": "MSFT"}, {"final_status": "escalate"}),
    (RAG, "agentic_rag_answer_log", {"query_id": "Q001"},
     {"final_status": "escalate", "risk_status": "contradictory_evidence"}),
    (RAG, "agentic_rag_answer_log", {"query_id": "Q003"}, {"final_status": "escalate", "risk_status": "evidence_gap"}),
    (RAG, "agentic_rag_answer_log", {"query_id": "Q005"}, {"risk_status": "informational"}),
])
def test_the_script_stops_when_a_decision_it_describes_went_another_way(monkeypatch, key, name, row, change):
    logged, changed = make_guide.log, []

    def log(asked: str) -> list:
        rows = logged(asked)
        for line in rows:
            if asked == name and all(line[column] == value for column, value in row.items()):
                assert any(line[column] != value for column, value in change.items())
                line.update(change)
                changed.append(line)
        return rows

    monkeypatch.setattr(make_guide, "log", log)
    with pytest.raises(ValueError, match="the guide says what no longer holds"):
        make_guide.with_guide(key, make_guide.read_notebook(key))
    assert changed


def png_facts(path: Path) -> tuple[tuple[int, int], list[str]]:
    """The size and the text drawn on a picture, from its header and its Description, without an image library."""
    data, facts, position = path.read_bytes(), {}, 8
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    while position < len(data):
        length, kind = struct.unpack(">I4s", data[position:position + 8])
        content = data[position + 8:position + 8 + length]
        if kind == b"IHDR":
            facts["size"] = struct.unpack(">II", content[:8])
        elif kind == b"tEXt" and content.startswith(b"Description\0"):
            facts["texts"] = json.loads(content.split(b"\0", 1)[1].decode("latin-1"))
        position += 12 + length
    return facts["size"], facts["texts"]


def test_the_pictures_show_what_the_script_draws_today():
    drawings = make_guide.draw_all()
    assert sorted(path.name for path in GUIDE.glob("*.png")) == sorted(drawings), AGAIN
    for name, canvas in drawings.items():
        size, texts = png_facts(GUIDE / name)
        assert texts == canvas.texts, f"{name}: {AGAIN}"
        expected = canvas.figure.get_size_inches() * 100 * make_guide.pictures.SCALE
        assert all(abs(one - other) <= 1 for one, other in zip(size, expected)), f"{name}: {AGAIN}"


@pytest.mark.parametrize("key", make_guide.FILES)
def test_the_links_and_pictures_of_the_guide_are_files(key: str):
    """No link to a heading: GitHub gives the headings of a notebook no id, so such a link does not land on it."""
    links = [link for cell in make_guide.read_notebook(key)["cells"] if cell["id"].startswith("guide-")
             for pair in re.findall(r'\]\(([^)]+)\)|(?:src|href)="([^"]+)"', text(cell)) for link in pair if link]
    assert any(link.startswith("guide/") and link.endswith(".png") for link in links)
    for link in links:
        assert "#" not in link and (make_guide.NOTEBOOKS / link).exists(), link


@pytest.mark.parametrize("key", make_guide.FILES)
def test_the_guide_has_no_dollar_sign(key: str):
    """Jupyter and GitHub read the text between two of them as mathematics."""
    for cell in make_guide.read_notebook(key)["cells"]:
        assert not cell["id"].startswith("guide-") or "$" not in text(cell), cell["id"]
