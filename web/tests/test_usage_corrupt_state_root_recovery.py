import json
import sqlite3

import pytest

from tensorfold_web.usage import HOUR, Usage

NOW = 1800000000 // HOUR * HOUR
BAD_STATE = ["{", "not JSON", "[]", '"old state"', "42", "true", "null"]


def corrupt(usage, key, value):
    with sqlite3.connect(usage.path) as db:
        db.execute("insert or replace into state (k, v) values (?, ?)", (key, value))


def reading(completion):
    return {"status": "running", "model": "m", "engine_url": "http://engine.example:8080",
            "totals": {"completion": completion, "requests": completion // 10}}


@pytest.mark.parametrize("raw", BAD_STATE)
def test_corrupt_last_served_does_not_hide_recorded_usage(tmp_path, raw):
    usage = Usage(tmp_path / "usage.sqlite")
    usage.record(reading(10), NOW)
    usage.record(reading(30), NOW + 1)
    corrupt(usage, "last_served", raw)
    assert usage.last_served() is None
    summary = usage.summary(now=NOW + 2)
    assert summary["last_served"] is None
    assert summary["models"][0]["completion"] == 20


@pytest.mark.parametrize("raw", BAD_STATE)
@pytest.mark.parametrize("key", ["totals", "totals@http://engine.example:8080"])
def test_corrupt_baseline_is_replaced_before_counting_growth(tmp_path, raw, key):
    usage = Usage(tmp_path / "usage.sqlite")
    corrupt(usage, key, raw)
    usage.record(reading(100), NOW)
    usage.record(reading(120), NOW + 1)
    assert usage.summary(now=NOW + 2)["models"][0]["completion"] == 20
    with sqlite3.connect(usage.path) as db:
        value = db.execute("select v from state where k = ?", ("totals@http://engine.example:8080",)).fetchone()[0]
    assert json.loads(value)["totals"]["completion"] == 120


def test_valid_saved_last_served_is_preserved_without_mutation(tmp_path):
    usage = Usage(tmp_path / "usage.sqlite")
    value = {"t": NOW, "model": "m"}
    corrupt(usage, "last_served", json.dumps(value))
    assert usage.last_served() == value
    assert usage.summary(now=NOW + 2)["last_served"] == value
