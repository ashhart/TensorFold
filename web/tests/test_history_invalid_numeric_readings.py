import json

import pytest

from tensorfold_web import history

NOW = 1_791_600_000
READING = {"status":"running", "decode_tps":31.5, "prefill_tps":900, "connections":1, "kv_fill":0.1,
           "memory":{"active":1024}, "machine_memory":{"available":2048}}


@pytest.mark.parametrize("field", history.FIELDS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 10**400, -(10**400),
                                  True, False, "42", {}, []])
def test_invalid_figures_become_individual_gaps_in_stored_charts(field, value, tmp_path, monkeypatch):
    info = {**READING, "memory":dict(READING["memory"]), "machine_memory":dict(READING["machine_memory"])}
    if field == "engine_bytes":
        info["memory"]["active"] = value
    elif field == "available_bytes":
        info["machine_memory"]["available"] = value
    else:
        info[field] = value
    row = history.row_of(info)
    assert row[field] is None
    for other in history.FIELDS:
        if other != field:
            assert row[other] == history.row_of(READING)[other]
    store = history.History(tmp_path / "history.sqlite", lambda: info)
    store.add(info, NOW)
    monkeypatch.setattr(history.time, "time", lambda: NOW + 1)
    chart = store.since(60)
    assert chart[field] == [None] and chart["t"] == [NOW]
    json.dumps(chart, allow_nan=False)


@pytest.mark.parametrize("active", [float("nan"), float("inf"), 10**400, True, "42"])
def test_invalid_memory_alias_uses_the_next_finite_reading(active):
    info = {**READING, "memory":{"active":active, "footprint":4096}}
    assert history.row_of(info)["engine_bytes"] == 4096
    info["memory"] = {"active":active}
    info["machine_memory"] = {"engine":8192}
    assert history.row_of(info)["engine_bytes"] == 8192


def test_large_finite_integer_is_stored_as_a_real_without_sqlite_integer_overflow(tmp_path, monkeypatch):
    info = {**READING, "memory":{"active":10**100}}
    store = history.History(tmp_path / "history.sqlite", lambda: info)
    store.add(info, NOW)
    monkeypatch.setattr(history.time, "time", lambda: NOW + 1)
    assert store.since(60)["engine_bytes"] == [1e100]
    assert history.row_of({"status":"stopped"}) == dict.fromkeys(history.FIELDS)
    assert history.row_of({"status":"running", **dict.fromkeys(history.FIELDS, 0)})["connections"] == 0
