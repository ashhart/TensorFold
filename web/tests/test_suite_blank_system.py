"""A blank system message is none: it is not sent, so it changes no digest and is not exported."""

from tensorfold_web import suites as custom

ONE = {"name": "Blank system", "prompts": [{"user": "Name three rivers.", "max_tokens": 64}]}


def _with_system(system):
    return {**ONE, "prompts": [{**ONE["prompts"][0], "system": system}]}


def test_a_blank_system_message_is_kept_as_none():
    for blank in ("", "   ", "\n\t", None):
        kept = custom.validate(_with_system(blank))
        assert kept["prompts"][0]["system"] is None
        assert custom.digest(kept) == custom.digest(custom.validate(ONE))


def test_export_and_import_keep_the_digest_of_a_suite_with_a_blank_system_message():
    kept = {**custom.validate(_with_system("  ")), "id": "custom-blank"}
    exported = custom.export(kept)
    assert "system" not in exported["prompts"][0]
    again = custom.validate(exported)
    assert custom.digest(again) == custom.digest(kept) == exported["digest"]


def test_a_real_system_message_is_still_trimmed_sent_and_digested():
    kept = {**custom.validate(_with_system("  You answer in French. ")), "id": "custom-fr"}
    assert kept["prompts"][0]["system"] == "You answer in French."
    assert custom.as_bench(kept)["prompts"][0]["messages"][0] == {"role": "system", "content": "You answer in French."}
    assert custom.digest(kept) != custom.digest(custom.validate(ONE))
    assert custom.digest(custom.validate(custom.export(kept))) == custom.digest(kept)
