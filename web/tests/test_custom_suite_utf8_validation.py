import pytest

from tensorfold_web import suites


@pytest.mark.parametrize("field", ["name", "about", "user", "system", "history"])
@pytest.mark.parametrize("codepoint", [0xD800, 0xDFFF])
def test_suite_refuses_text_that_cannot_be_sent_as_utf8(tmp_path, field, codepoint):
    surrogate = chr(codepoint)
    prompt = {"user": "A question"}
    doc = {"name": "Example", "prompts": [prompt]}
    if field in ("name", "about"):
        doc[field] = "Example" + surrogate
    elif field == "history":
        prompt[field] = [{"role": "user", "content": "Earlier" + surrogate}]
    else:
        prompt[field] = "text" + surrogate
    store = suites.CustomSuites(tmp_path / "bench.sqlite")
    with pytest.raises(ValueError, match="UTF-8"):
        store.save(doc)
    assert store.list() == []


def test_unicode_suite_survives_storage_export_and_benchmark(tmp_path):
    store = suites.CustomSuites(tmp_path / "bench.sqlite")
    saved = store.save({"name": "日本語 🌊", "about": "Français", "prompts": [{"user": "你好 🌊",
                       "system": "日本語", "history": [{"role": "assistant", "content": "Olá"}]}]})
    exported = suites.export(saved)
    assert suites.digest(suites.validate(exported)) == suites.digest(saved)
    messages = suites.as_bench(store.get(saved["id"]))["prompts"][0]["messages"]
    assert [m["content"] for m in messages] == ["日本語", "Olá", "你好 🌊"]
