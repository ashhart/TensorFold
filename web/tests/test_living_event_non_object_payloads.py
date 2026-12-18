import json
from contextlib import closing

import httpx
import pytest

from tensorfold_web.living import Item
from tensorfold_web.living_cards import _read_events


@pytest.mark.parametrize("payload", [None, True, 7, "keep-alive", ["recalled"], []])
@pytest.mark.parametrize("kind", ["fact", "learning", "learned", "failed"])
def test_optional_non_object_events_do_not_hide_the_completed_lesson(kind, payload):
    stream = (f"event: {kind}\ndata: {json.dumps(payload)}\n\n"
              'event: fact\ndata: {"id":1,"text":"I drink tea."}\n\n'
              'event: learned\ndata: {"id":1,"recalled":true,"steps":2}\n\n')
    item = Item(id="lesson", fact="I drink tea.")
    with closing(httpx.Response(200, text=stream)) as response:
        assert _read_events(response, item) is False
    assert item.steps == 2 and item.message is None
    assert item.found == [{"id": 1, "text": "I drink tea.", "outcome": "kept", "message": None}]


def test_valid_learning_event_still_refuses_an_unapproved_fact():
    item = Item(id="lesson", fact="I drink tea.")
    with closing(httpx.Response(200, text='event: learning\ndata: {"id":2}\n\n')) as response:
        assert _read_events(response, item) is True
    assert item.state == "refused"
