import json

import pytest

from tensorfold_web.history import History, row_of


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 10**400, True, "fast", [3], {}])
@pytest.mark.parametrize("field", ["decode_tps", "connections", "kv_fill"])
def test_bad_optional_reading_becomes_a_gap_without_losing_its_neighbors(tmp_path, field, bad):
    history = History(tmp_path / "history.sqlite", dict)
    info = {"status": "running", "decode_tps": 12.5, "prefill_tps": 100.0, "connections": 2, field: bad}
    row = row_of(info)
    assert row[field] is None and row["prefill_tps"] == 100.0
    history.add(info, t=100.0)
    with history._db() as db:
        assert db.execute("select count(*) from history").fetchone()[0] == 1
        assert db.execute(f"select {field}, prefill_tps from history").fetchone() == (None, 100.0)
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("memory", ["unknown", [1], 7, True])
def test_non_object_memory_does_not_hide_throughput(memory):
    row = row_of({"status": "running", "decode_tps": 12.5, "memory": memory, "machine_memory": memory})
    assert row["decode_tps"] == 12.5 and row["engine_bytes"] is None and row["available_bytes"] is None


def test_invalid_active_memory_falls_back_to_a_valid_footprint():
    row = row_of({"status": "running", "memory": {"active": float("inf"), "footprint": 1024},
                  "machine_memory": {"available": float("nan")}})
    assert row["engine_bytes"] == 1024 and row["available_bytes"] is None


def test_large_finite_integer_is_saved_in_the_real_column(tmp_path):
    history = History(tmp_path / "history.sqlite", dict)
    history.add({"status": "running", "decode_tps": 10**30}, t=100.0)
    with history._db() as db:
        assert db.execute("select decode_tps from history").fetchone()[0] == 1e30


def test_supported_readings_and_stopped_gaps_keep_their_values():
    row = row_of({"status": "running", "decode_tps": 12.5, "connections": 0,
                  "memory": {"active": 0, "footprint": 1024}, "machine_memory": {"available": 2048}})
    assert row["decode_tps"] == 12.5 and row["connections"] == 0 and row["engine_bytes"] == 0
    assert row["available_bytes"] == 2048
    assert all(value is None for value in row_of({"status": "stopped", "decode_tps": 12.5}).values())
