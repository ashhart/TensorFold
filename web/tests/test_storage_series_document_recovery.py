import json
import sqlite3

import pytest

from tensorfold_web import storage


def _database(tmp_path, bad):
    path = tmp_path / "bench.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("create table runs (id text primary key, created real, status text);"
                         "create table series (id text primary key, doc text);")
        db.execute("insert into runs values ('old', 1, 'done')")
        db.execute("insert into runs values ('new', 1000000, 'done')")
        db.execute("insert into series values ('bad', ?)", (bad,))
        db.execute("insert into series values ('finished', ?)", (json.dumps({"runs": ["old", None]}),))
        db.execute("insert into series values ('mixed', ?)", (json.dumps({"runs": ["old", "new"]}),))
    return path


BAD = ["{", "null", "[]", "true", 9, b"\xff", '{"runs":3}', '{"runs":"old"}',
       '{"runs":[{}]}', '{"runs":[["old"]]}', '{"runs":[true]}',
       '{"runs":["old"],"extension":' + "[" * 128 + "0" + "]" * 128 + "}",
       '{"runs":["old"],"extension":' + "[" * 2000 + "0" + "]" * 2000 + "}"]


@pytest.mark.parametrize("bad", BAD)
def test_unreadable_series_does_not_roll_back_age_cleanup(tmp_path, bad):
    path = _database(tmp_path, bad)
    with sqlite3.connect(path) as db:
        original = db.execute("select doc from series where id='bad'").fetchone()[0]
    assert storage.clean(tmp_path, "bench", 1, dry_run=False, now=100000)["removed"] == 1
    with sqlite3.connect(path) as db:
        assert db.execute("select id from runs").fetchall() == [("new",)]
        assert set(db.execute("select id from series")) == {("bad",), ("mixed",)}
        assert db.execute("select doc from series where id='bad'").fetchone()[0] == original


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-32"])
def test_limit_document_is_cleaned_despite_quoted_brackets(tmp_path, encoding):
    raw = '{"runs":["old"],"quoted":' + json.dumps('[{' * 200 + ' quote " slash \\')
    raw += ',"extension":' + "[" * 127 + "0" + "]" * 127 + "}"
    path = _database(tmp_path, raw.encode(encoding))
    assert storage.clean(tmp_path, "bench", 1, dry_run=False, now=100000)["removed"] == 1
    with sqlite3.connect(path) as db:
        assert db.execute("select id from series").fetchall() == [("mixed",)]


def test_excessive_metadata_is_rejected_before_decode(tmp_path, monkeypatch):
    raw = '{"runs":["old"],"extension":' + "[" * 128 + "0" + "]" * 128 + "}"
    path = _database(tmp_path, raw)
    with sqlite3.connect(path) as db:
        db.execute("delete from series where id != 'bad'")

    def forbidden(*_args, **_kwargs):
        pytest.fail("the decoder received excessive nesting")

    monkeypatch.setattr(storage.json, "loads", forbidden)
    assert storage.clean(tmp_path, "bench", 1, dry_run=False, now=100000)["removed"] == 1


def test_dry_run_keeps_every_saved_row(tmp_path):
    path = _database(tmp_path, "{")
    assert storage.clean(tmp_path, "bench", 1, dry_run=True, now=100000)["removed"] == 0
    with sqlite3.connect(path) as db:
        assert db.execute("select count(*) from runs").fetchone()[0] == 2
        assert db.execute("select count(*) from series").fetchone()[0] == 3
