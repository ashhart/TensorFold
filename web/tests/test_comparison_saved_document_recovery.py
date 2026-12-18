import json
import sqlite3

import pytest

from tensorfold_web import series


def _open(path):
    return series.Series(path, None, lambda *_: {}, dict, lambda: None)


def _put(path, raw):
    with sqlite3.connect(path) as db:
        db.execute("insert or replace into series values ('broken', 2, ?)", (raw,))


BAD = ["{", "[]", "null", "true", "42", '"text"', 7, b"\xff",
       '{"extension":' + "[" * 128 + "0" + "]" * 128 + "}",
       '{"extension":' + "[" * 2000 + "0" + "]" * 2000 + "}"]


@pytest.mark.parametrize("raw", BAD)
@pytest.mark.parametrize("operation", ["restart", "get", "list"])
def test_bad_saved_comparison_does_not_hide_good_records(tmp_path, raw, operation):
    path = tmp_path / "bench.sqlite"
    store = _open(path)
    with sqlite3.connect(path) as db:
        db.execute("insert into series values ('good', 1, ?)",
                   (json.dumps({"id": "good", "status": "running"}),))
    _put(path, raw)
    with sqlite3.connect(path) as db:
        original = db.execute("select doc from series where id='broken'").fetchone()[0]
    if operation == "restart":
        store = _open(path)
        assert store.get("good")["status"] == "interrupted"
    elif operation == "get":
        assert store.get("broken") is None
    else:
        assert store.list() == [{"id": "good", "status": "running"}]
    with sqlite3.connect(path) as db:
        assert db.execute("select doc from series where id='broken'").fetchone()[0] == original


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-32"])
def test_limit_document_and_quoted_brackets_remain_readable(tmp_path, encoding):
    path = tmp_path / "bench.sqlite"
    store = _open(path)
    text = '{"id":"broken","extension":' + "[" * 127 + "0" + "]" * 127 + ',"label":' + json.dumps(
        '[{' * 200 + ' escaped quote " and backslash \\ end') + "}"
    _put(path, text.encode(encoding))
    assert store.get("broken")["label"].endswith("end")
    assert store.list()[0]["id"] == "broken"


@pytest.mark.parametrize("operation", ["restart", "get", "list"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-32"])
def test_excessive_depth_is_rejected_before_decoder(tmp_path, monkeypatch, operation, encoding):
    path = tmp_path / "bench.sqlite"
    store = _open(path)
    raw = '{"extension":' + "[" * 128 + "0" + "]" * 128 + "}"
    _put(path, raw.encode(encoding))

    def forbidden(*_args, **_kwargs):
        pytest.fail("the decoder received excessive nesting")

    monkeypatch.setattr(series.json, "loads", forbidden)
    if operation == "restart":
        _open(path)
    elif operation == "get":
        assert store.get("broken") is None
    else:
        assert store.list() == []
