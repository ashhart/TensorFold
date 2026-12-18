import json
import sqlite3

import pytest

from tensorfold_web import history


@pytest.mark.parametrize("depth", [128, 129, 2048])
def test_serialized_reading_depth_precedes_decoder(depth, monkeypatch):
    raw = '{"status":"running","decode_tps":12,"extension":' + '[' * (depth - 1) + '0' + ']' * (depth - 1) + '}'
    loads, calls = json.loads, []

    def decode(text):
        assert depth <= 128
        calls.append(text)
        return loads(text)

    monkeypatch.setattr(history.json, "loads", decode)
    assert history.row_of(raw)["decode_tps"] == (12 if depth == 128 else None)
    assert len(calls) == (1 if depth == 128 else 0)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-32"])
def test_serialized_strings_ignore_escaped_delimiters(encoding):
    raw = json.dumps({"status": "running", "decode_tps": 12, "extension": '[]{}\\"' * 256})
    assert history.row_of(raw.encode(encoding))["decode_tps"] == 12


@pytest.mark.parametrize("info", [None, [], True, 3, "{broken", b"\xff", "[]", "null"])
def test_malformed_reading_is_a_gap(info):
    assert history.row_of(info) == dict.fromkeys(history.FIELDS)


@pytest.mark.parametrize("bad", [True, False, float("nan"), float("inf"), -1, "2", [], {}, 10**400])
def test_invalid_numbers_and_nested_records_are_gaps(bad):
    row = history.row_of({"status": "running", "decode_tps": bad, "connections": bad, "kv_fill": bad,
                          "memory": bad, "machine_memory": bad, "prefill_tps": 42})
    assert row == {**dict.fromkeys(history.FIELDS), "prefill_tps": 42}


def test_bad_active_memory_falls_through_to_footprint():
    row = history.row_of({"status": "running", "memory": {"active": -1, "footprint": 20},
                          "connections": 1.5, "kv_fill": 1.1})
    assert row["engine_bytes"] == 20
    assert row["connections"] is None and row["kv_fill"] is None


@pytest.mark.parametrize("bad", [True, float("inf"), float("nan"), -1, "2", 10**400])
def test_bad_timestamp_is_rejected_before_pruning(tmp_path, bad):
    store = history.History(tmp_path / "history.sqlite", dict)
    store.add({"status": "running", "decode_tps": 7}, 100)
    with pytest.raises(ValueError):
        store.add({}, bad)
    with sqlite3.connect(store.path) as db:
        assert db.execute("select count(*) from history").fetchone()[0] == 1


def test_saved_malformed_columns_do_not_poison_charts(tmp_path, monkeypatch):
    store = history.History(tmp_path / "history.sqlite", dict)
    with sqlite3.connect(store.path) as db:
        db.execute("insert into history(t, decode_tps, connections, kv_fill) values (100, 'bad', -2, 2)")
        db.execute("insert into history(t, decode_tps) values ('bad', 10)")
        db.execute("insert into history(t, decode_tps) values (?, 10)", (float("inf"),))
    monkeypatch.setattr(history.time, "time", lambda: 110)
    got = store.since(20)
    assert got["t"] == [100]
    assert got["decode_tps"] == got["connections"] == got["kv_fill"] == [None]


def test_corrupt_database_is_preserved_and_sampling_recovers(tmp_path):
    path = tmp_path / "history.sqlite"
    damaged = b'{"bad": [}'
    path.write_bytes(damaged)
    store = history.History(path, dict)
    assert [p.read_bytes() for p in tmp_path.glob("history.sqlite.corrupt-*")] == [damaged]
    store.add({"status": "running", "decode_tps": 5})
    assert store.since(60)["decode_tps"] == [5]


@pytest.mark.parametrize("key", ["every", "keep"])
@pytest.mark.parametrize("bad", [True, 0, -1, float("inf"), float("nan"), "2"])
def test_invalid_sampling_intervals_fail_cleanly(tmp_path, key, bad):
    with pytest.raises(ValueError):
        history.History(tmp_path / "history.sqlite", dict, **{key: bad})
