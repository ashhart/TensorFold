import json

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import living
from tensorfold_web import living_checks as lc
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


@pytest.fixture
def eden(home):
    (living.root() / "eden").mkdir(parents=True)
    (living.root() / "eden" / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}))
    return "eden"


def _undone(expect):
    return {"q": "What is the cat called?", "kind": "undone", "fact": "My cat is called Pixel.", "expect": expect}


@pytest.mark.parametrize(("given", "kept"), [(["pixel"], ["pixel"]), ("pixel", ["pixel"]), (5, []), (None, []),
                                             (["pixel", " ", 7], ["pixel", "7"])])
def test_an_undone_question_keeps_whole_words(eden, given, kept):
    assert lc.set_own(eden, [_undone(given)])["own"][0]["expect"] == kept


def test_unrelated_questions_that_are_not_text_are_left_out(eden):
    assert lc.set_own(eden, [], ["What is 2 + 2?", 1, None, "  "])["unrelated"] == ["What is 2 + 2?"]


def test_the_route_saves_such_a_set_instead_of_failing(eden):
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=False)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    c = TestClient(create_app(settings=s, engine=Engine(s), catalog=cat))
    r = c.put("/api/living/copies/eden/checks", json={"questions": [_undone(5)], "unrelated": ["Why?", 1]})
    assert r.status_code == 200 and r.json()["own"][0]["expect"] == [] and r.json()["unrelated"] == ["Why?"]
