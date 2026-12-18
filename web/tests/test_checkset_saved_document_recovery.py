import json

import pytest

from tensorfold_web import living_checks as checks


@pytest.fixture
def saved(tmp_path, monkeypatch):
    path = tmp_path / "checkset.json"
    monkeypatch.setattr(checks, "_set_path", lambda _: path)
    monkeypatch.setattr(checks.living, "lessons", lambda _: [
        {"outcome": "kept", "fact": "The colour is blue.", "question": "What is the colour?"}])
    return path


@pytest.mark.parametrize("raw", ["{", "null", "[]", "false", '"text"', "{}",
                                  '{"questions":null}', '{"questions":42}',
                                  '{"extension":' + "[" * 128 + "0" + "]" * 128 + "}",
                                  '{"extension":' + "[" * 2000 + "0" + "]" * 2000 + "}"])
def test_unreadable_saved_questions_fall_back_to_facts_and_defaults(saved, raw):
    saved.write_text(raw)
    doc = checks.check_set("garden")
    assert doc["facts"][0]["expect"] == ["blue"]
    assert doc["own"] == []
    assert doc["unrelated"] == checks.UNRELATED
    assert saved.read_text() == raw


def test_bad_question_rows_are_filtered_and_good_rows_survive(saved):
    saved.write_text(json.dumps({"questions": [None, 4, [], {}, {"q": 3}, {"q": " "},
        {"q": "bad kind", "kind": []}, {"q": "missing fact", "kind": "undone"},
        {"q": "bad expected words", "kind": "undone", "fact": "a", "expect": [3]},
        {"q": "A question?"}, {"q": "Near?", "kind": "near"},
        {"q": "Gone?", "kind": "undone", "fact": "a", "expect": ["a"]}],
        "unrelated": [None, 5, "", " ", "A control?"]}))
    doc = checks.check_set("garden")
    assert [row["kind"] for row in doc["own"]] == ["own", "near", "undone"]
    assert doc["unrelated"] == ["A control?"]


@pytest.mark.parametrize("unrelated", [None, 3, "text", {}, []])
def test_invalid_unrelated_container_recovers_and_empty_list_stays_empty(saved, unrelated):
    saved.write_text(json.dumps({"questions": [], "unrelated": unrelated}))
    assert checks.check_set("garden")["unrelated"] == ([] if unrelated == [] else checks.UNRELATED)


def test_limit_and_escaped_brackets_preserve_saved_questions(saved):
    question = '[{' * 200 + ' quote " and slash \\ end'
    saved.write_text('{"questions":[{"q":' + json.dumps(question) +
                     '}],"extension":' + "[" * 127 + "0" + "]" * 127 + "}")
    assert checks.check_set("garden")["own"] == [{"q": question, "kind": "own"}]


def test_excessive_ignored_extension_is_rejected_before_decode(saved, monkeypatch):
    saved.write_text('{"questions":[],"extension":' + "[" * 128 + "0" + "]" * 128 + "}")

    def forbidden(*_args, **_kwargs):
        pytest.fail("the decoder received excessive nesting")

    monkeypatch.setattr(checks.json, "loads", forbidden)
    assert checks.check_set("garden")["own"] == []


def test_invalid_text_encoding_recovers(saved):
    saved.write_bytes(b"\xff")
    assert checks.check_set("garden")["own"] == []
