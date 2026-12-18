import json

import pytest

from tensorfold_web import native

MODEL = "owner/model"
VERSION = "1.0.2"
REASON = "QualificationRequired"


@pytest.fixture
def saved(tmp_path, monkeypatch):
    path = tmp_path / "native-refusals.json"
    monkeypatch.setattr(native, "_refusals_path", lambda: path)
    monkeypatch.setattr(native, "version_of", lambda binary: VERSION)
    return path


@pytest.mark.parametrize("doc", [None, [], [VERSION], "text", 7, True])
def test_invalid_root_shapes_do_not_block_lookup_or_recording(saved, doc):
    saved.write_text(json.dumps(doc), encoding="utf-8")
    before = saved.read_bytes()
    assert native.refused("engine", MODEL) is None
    assert saved.read_bytes() == before
    native.remember_refusal("engine", MODEL, REASON)
    assert native.refused("engine", MODEL) == REASON
    assert json.loads(saved.read_text()) == {VERSION: {MODEL: REASON}}


@pytest.mark.parametrize("models", [None, [], [MODEL], MODEL, 7, True])
def test_bad_version_entries_are_replaced_without_losing_other_versions(saved, models):
    other = {"owner/other": "OtherQualificationRequired"}
    saved.write_text(json.dumps({VERSION: models, "1.0.1": other}), encoding="utf-8")
    assert native.refused("engine", MODEL) is None
    native.remember_refusal("engine", MODEL, REASON)
    assert json.loads(saved.read_text()) == {VERSION: {MODEL: REASON}, "1.0.1": other}


@pytest.mark.parametrize("reason", [None, [], {}, 7, True])
def test_nontext_reasons_are_ignored_while_valid_reasons_survive(saved, reason):
    saved.write_text(json.dumps({VERSION: {MODEL: reason, "owner/other": REASON}}), encoding="utf-8")
    assert native.refused("engine", MODEL) is None
    assert native.refused("engine", "owner/other") == REASON
    native.remember_refusal("engine", MODEL, REASON)
    assert json.loads(saved.read_text())[VERSION] == {MODEL: REASON, "owner/other": REASON}


@pytest.mark.parametrize("text", [None, "", "{", "{}", '{"1.0.2": {}}'])
def test_missing_empty_and_malformed_file_controls_allow_a_new_record(saved, text):
    if text is not None:
        saved.write_text(text, encoding="utf-8")
    assert native.refused("engine", MODEL) is None
    native.remember_refusal("engine", MODEL, REASON)
    assert native.refused("engine", MODEL) == REASON


def test_well_formed_records_are_read_without_writing_and_accumulate(saved):
    doc = {VERSION: {MODEL: REASON}, "1.0.1": {"owner/old": "OldQualificationRequired"}}
    saved.write_text(json.dumps(doc), encoding="utf-8")
    before = saved.read_bytes()
    assert native.refused("engine", MODEL) == REASON
    assert native.refused("engine", "owner/missing") is None
    assert saved.read_bytes() == before
    native.remember_refusal("engine", "owner/new", "NewQualificationRequired")
    doc[VERSION]["owner/new"] = "NewQualificationRequired"
    assert json.loads(saved.read_text()) == doc



@pytest.mark.parametrize("extra", [0, 1, 1000])
@pytest.mark.parametrize("location", ["root", "version", "reason"])
@pytest.mark.parametrize("operation", ["lookup", "record"])
def test_refusal_depth_preflight_covers_ignored_data(saved, monkeypatch, extra, location, operation):
    kept = json.dumps({VERSION: {MODEL: REASON}})
    if location == "root":
        text = kept[:-1] + ', "future": ' + '[' * (127 + extra) + '0' + ']' * (127 + extra) + '}'
    elif location == "version":
        text = kept[:-1] + ', "future": {"ignored": ' + '[' * (126 + extra) + '0' + ']' * (126 + extra) + '}}'
    else:
        text = '{"' + VERSION + '": {"' + MODEL + '": "' + REASON + '", "ignored": '
        text += '[' * (126 + extra) + '0' + ']' * (126 + extra) + '}}'
    saved.write_text(text, encoding="utf-8")
    original = saved.read_bytes()
    decode = native.json.loads
    calls = []

    def tracked(value):
        calls.append(value)
        return decode(value)

    monkeypatch.setattr(native.json, "loads", tracked)
    if operation == "lookup":
        assert native.refused("engine", MODEL) == (REASON if extra == 0 else None)
        assert saved.read_bytes() == original
    else:
        native.remember_refusal("engine", "owner/new", "NewQualificationRequired")
        doc = decode(saved.read_text())
        assert doc[VERSION]["owner/new"] == "NewQualificationRequired"
        assert (MODEL in doc[VERSION]) == (extra == 0)
    assert len(calls) == (1 if extra == 0 else 0)


@pytest.mark.parametrize("reason", ['[{' * 200, '\\"}][{' * 200, '\\\\[{}]' * 200])
def test_quoted_refusal_controls_survive_lookup_and_recording(saved, reason):
    leaf = json.dumps(reason)
    text = '{"' + VERSION + '": {"' + MODEL + '": ' + leaf + '}, "ignored": '
    text += '[' * 127 + leaf + ']' * 127 + '}'
    saved.write_text(text, encoding="utf-8")
    assert native.refused("engine", MODEL) == reason
    native.remember_refusal("engine", "owner/new", REASON)
    assert native.refused("engine", MODEL) == reason
    assert native.refused("engine", "owner/new") == REASON
