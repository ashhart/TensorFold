import pytest

from tensorfold_web import suites


def document(system):
    return {"name": "System message", "prompts": [{"user": "Name a river.", "system": system}]}


@pytest.mark.parametrize("system", [False, 0, 0.0, [], {}], ids=["false", "integer", "float", "array", "object"])
def test_falsey_non_text_system_messages_are_not_saved(tmp_path, system):
    store = suites.CustomSuites(tmp_path / "bench.sqlite")
    saved = store.save(document("Answer briefly."))
    with pytest.raises(ValueError, match="system message must be text"):
        store.save(document(system), sid=saved["id"])
    assert store.get(saved["id"]) == saved
    assert store.list() == [saved]


@pytest.mark.parametrize(("system", "expected"), [(None, None), ("", None), (" \n\t", None),
                                                 ("  Answer briefly.  ", "Answer briefly.")])
def test_optional_text_system_messages_keep_their_sent_value(system, expected):
    kept = {**suites.validate(document(system)), "id": "custom-system"}
    assert kept["prompts"][0]["system"] == expected
    messages = suites.as_bench(kept)["prompts"][0]["messages"]
    assert messages == ([{"role": "system", "content": expected}] if expected else []) + [
        {"role": "user", "content": "Name a river."}]
    assert suites.digest(suites.validate(suites.export(kept))) == suites.digest(kept)
