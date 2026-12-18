"""The model card's tables keep one row per fact, lesson and version, whatever the text holds."""

from tensorfold_web import living, living_cards


def _card(monkeypatch, *, facts, versions=(), lessons=()):
    monkeypatch.setattr(living, "_read", lambda path, default: {"base": "TensorFold/x", "created": 0})
    monkeypatch.setattr(living, "lessons", lambda name: list(lessons))
    return living_cards.card("eden", graph={"facts": facts}, versions=list(versions), runs=[], engine=None)


def _table(card: str, heading: str) -> list[str]:
    lines = card.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(heading)) + 2
    rows = []
    for line in lines[start:]:
        if not line:
            break
        rows.append(line)
    return rows


def test_a_fact_with_a_bar_or_a_line_break_stays_one_row_of_four_cells(monkeypatch):
    facts = [{"id": 1, "text": "I drink tea | coffee\nevery day", "state": "learned", "source": "chat\n2 | 3"},
             {"id": 2, "text": "My cat is called Pixel.", "state": "learned"}]
    rows = _table(_card(monkeypatch, facts=facts), "## Facts")
    assert rows[:2] == ["| Fact | State | Source | Neurons |", "|---|---|---|---|"]
    assert rows[2:] == ["| I drink tea / coffee every day | learned | chat 2 / 3 | 0 |",
                        "| My cat is called Pixel. | learned | — | 0 |"]
    assert all(row.count("|") == 5 for row in rows)


def test_a_version_label_with_a_bar_or_a_line_break_stays_one_row(monkeypatch):
    versions = [{"at": 0, "label": "before | after\nthe trip", "kept": 3}]
    rows = _table(_card(monkeypatch, facts=[], versions=versions), "## Versions")
    assert rows[2:] == ["| — | before / after the trip | 3 |"]


def test_a_long_fact_is_kept_whole_while_a_lesson_is_still_clipped(monkeypatch):
    long = " ".join(["word"] * 40)
    lessons = [{"fact": long, "outcome": "kept", "at": 0}]
    card = _card(monkeypatch, facts=[{"id": 1, "text": long, "state": "learned"}], lessons=lessons)
    assert _table(card, "## Facts")[2] == f"| {long} | learned | — | 0 |"
    assert _table(card, "## Lessons")[2].split(" | ")[1] == long[:80]
