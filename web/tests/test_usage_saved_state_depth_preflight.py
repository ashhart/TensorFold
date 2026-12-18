import json
import sqlite3

import pytest

from tensorfold_web import usage

NOW = 1_791_600_000


def _save(store, key, raw):
    with sqlite3.connect(store.path) as db:
        db.execute("insert or replace into state values (?, ?)", (key, raw))


def _nested(count, shape, value="0"):
    return '[' * count + value + ']' * count if shape == "array" else '{"x":' * count + value + '}' * count


@pytest.mark.parametrize("depth", [128, 129, 2000])
@pytest.mark.parametrize("shape", ["array", "object"])
@pytest.mark.parametrize("location", ["root", "extension"])
def test_last_served_depth_recovers_without_hiding_usage(depth, shape, location, tmp_path, monkeypatch):
    store = usage.Usage(tmp_path / "usage.sqlite")
    store.record({"status": "running", "model": "sample"}, NOW)
    raw = (_nested(depth, shape) if location == "root" else
           '{"t":1,"model":"sample","extra":' + _nested(depth - 1, shape) + '}')
    _save(store, "last_served", raw)
    original = json.loads
    decoded = []

    def decode(text, *args, **kwargs):
        if text == raw:
            decoded.append(text)
        return original(text, *args, **kwargs)

    monkeypatch.setattr(usage.json, "loads", decode)
    last = store.last_served()
    assert bool(last and last.get("model") == "sample") is (depth == 128 and location == "extension")
    assert decoded == ([raw] if depth == 128 else [])
    result = store.summary(now=NOW + 60)
    assert result["models"][0]["model"] == "sample"
    assert result["last_served"] == last


@pytest.mark.parametrize("depth", [128, 129, 2000])
@pytest.mark.parametrize("shape", ["array", "object"])
@pytest.mark.parametrize("url", [None, "http://engine.example:8080"])
def test_deep_baselines_recover_and_resume_growth(depth, shape, url, tmp_path, monkeypatch):
    store = usage.Usage(tmp_path / "usage.sqlite")
    key = "totals@" + url if url else "totals"
    raw = ('{"model":"sample","totals":{"prompt":10},"extra":' + _nested(depth - 1, shape) + '}')
    _save(store, key, raw)
    original = json.loads
    decoded = []

    def decode(text, *args, **kwargs):
        if text == raw:
            decoded.append(text)
        return original(text, *args, **kwargs)

    monkeypatch.setattr(usage.json, "loads", decode)
    info = {"status":"running", "model":"sample", "engine_url":url, "totals":{"prompt":20}}
    store.record(info, NOW)
    assert decoded == ([raw] if depth == 128 else [])
    assert store.summary(now=NOW + 60)["models"][0]["prompt"] == (10 if depth == 128 else 0)
    store.record({**info, "totals":{"prompt":25}}, NOW + 5)
    assert store.summary(now=NOW + 60)["models"][0]["prompt"] == (15 if depth == 128 else 5)


def test_usage_boundary_ignores_quotes_backslashes_and_brackets(tmp_path):
    store = usage.Usage(tmp_path / "usage.sqlite")
    text = '[{\\"' * 300
    raw = '{"t":1,"model":"sample","extra":' + _nested(127, "array", json.dumps(text)) + '}'
    _save(store, "last_served", raw)
    assert store.last_served()["model"] == "sample"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"])
@pytest.mark.parametrize("depth", [128, 129])
def test_encoded_sqlite_json_keeps_encoding_detection_and_depth_limit(encoding, depth, tmp_path):
    store = usage.Usage(tmp_path / "usage.sqlite")
    raw = '{"model":"sample","extra":' + _nested(depth - 1, "array") + '}'
    _save(store, "last_served", raw.encode(encoding))
    last = store.last_served()
    assert (last is not None) is (depth == 128)
    if last is not None:
        assert last["model"] == "sample"


@pytest.mark.parametrize("value", [None, 7, 1.5])
def test_nontext_saved_cells_are_unavailable(value, tmp_path):
    store = usage.Usage(tmp_path / "usage.sqlite")
    _save(store, "last_served", value)
    assert store.last_served() is None
