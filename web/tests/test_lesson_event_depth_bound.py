import json
from contextlib import closing

import httpx
import pytest

from tensorfold_web import living_cards
from tensorfold_web.living import Item


@pytest.mark.parametrize("depth", [128, 129, 2048])
@pytest.mark.parametrize("kind", ["fact", "learning", "learned", "failed"])
def test_lesson_events_check_ignored_extensions_before_decoding(depth, kind, monkeypatch):
    raw = ('{"id":1,"text":"I drink tea.","recalled":true,"steps":2,"future":' +
           "[" * (depth - 1) + "0" + "]" * (depth - 1) + "}")
    tail = 'event: fact\ndata: {"id":2,"text":"I drink tea."}\n\n'
    stream = f"event: {kind}\ndata: {raw}\n\n" + tail
    item = Item(id="lesson", fact="I drink tea.")
    if kind == "learning":
        item.found.append({"id": 1, "text": item.fact, "outcome": "found"})
    decoded = []
    loads = json.loads
    def tracked(text):
        decoded.append(text)
        return loads(text)
    monkeypatch.setattr(living_cards.json, "loads", tracked)
    with closing(httpx.Response(200, text=stream)) as response:
        assert living_cards._read_events(response, item) is False
    assert (raw in decoded) == (depth == 128)
    assert len(decoded) == (2 if depth == 128 else 1)
    assert item.found[-1]["id"] == 2
    assert item.steps == (2 if depth == 128 and kind != "fact" else None)


def test_quoted_json_structure_in_a_fact_remains_text():
    text = '[{\\"' * 2000
    raw = json.dumps({"id": 1, "text": text})
    item = Item(id="lesson", fact=text)
    with closing(httpx.Response(200, text="event: fact\ndata: " + raw + "\n\n")) as response:
        assert living_cards._read_events(response, item) is False
    assert item.found == [{"id": 1, "text": text, "outcome": "found"}]


@pytest.mark.parametrize("raw", ["{", "[]", "null", "42", '"keep-alive"'])
def test_malformed_and_non_object_events_do_not_hide_the_next_fact(raw):
    item = Item(id="lesson", fact="I drink tea.")
    stream = ('event: fact\ndata: ' + raw + '\n\n' +
              'event: fact\ndata: {"id":2,"text":"I drink tea."}\n\n')
    with closing(httpx.Response(200, text=stream)) as response:
        assert living_cards._read_events(response, item) is False
    assert len(item.found) == 1 and item.found[0]["id"] == 2
