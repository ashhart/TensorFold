import json
from types import SimpleNamespace

import pytest

from tensorfold_web import bench


def _suites(monkeypatch, text):
    file = SimpleNamespace(read_text=lambda **kwargs: text)
    monkeypatch.setattr(bench.resources, "files", lambda _name: SimpleNamespace(joinpath=lambda _path: file))


@pytest.mark.parametrize("depth", [128, 129, 2048])
def test_suite_extension_depth_is_checked_before_decoding(monkeypatch, depth):
    text = '{"suites":[],"extension":' + '[' * (depth - 1) + '0' + ']' * (depth - 1) + '}'
    _suites(monkeypatch, text)
    loads = json.loads
    calls = []

    def decode(raw, *args, **kwargs):
        assert depth <= 128, "overdeep suites reached the decoder"
        calls.append(raw)
        return loads(raw, *args, **kwargs)

    monkeypatch.setattr(bench.json, "loads", decode)
    if depth > 128:
        with pytest.raises(ValueError, match="nesting"):
            bench.load_suites()
        assert not calls
    else:
        assert bench.load_suites()["suites"] == []
        assert len(calls) == 1


def test_suite_strings_preserve_escaped_quotes_and_delimiters(monkeypatch):
    payload = {"suites": [], "extension": ('[]{}\\\"' * 256) + '\\\\'}
    _suites(monkeypatch, json.dumps(payload))
    assert bench.load_suites()["extension"] == payload["extension"]


@pytest.mark.parametrize("name", ["max_context", "max_concurrency", "kl_load"])
@pytest.mark.parametrize("value", [True, False, -1, 1.5, "4", [], {}, float("nan"), float("inf"), -float("inf")])
def test_invalid_limits_refuse_start_without_side_effects(tmp_path, monkeypatch, name, value):
    runner = bench.Bench(bench.Store(tmp_path / "bench.sqlite"), lambda: ("http://127.0.0.1:9", None, "test-model"))
    runner._kl_reference = "previous"
    monkeypatch.setattr(bench.threading.Thread, "start", lambda self: None)
    with pytest.raises(ValueError, match=name):
        runner.start("load", **{name: value})
    assert runner.current is None
    assert runner.store.runs() == []
    assert runner._kl_reference == "previous"


@pytest.mark.parametrize("name,value", [("max_context", 0), ("max_concurrency", 0),
                                       ("max_concurrency", 33), ("kl_load", 33)])
def test_out_of_range_limits_refuse_start(tmp_path, monkeypatch, name, value):
    runner = bench.Bench(bench.Store(tmp_path / "bench.sqlite"), lambda: ("http://127.0.0.1:9", None, "test-model"))
    monkeypatch.setattr(bench.threading.Thread, "start", lambda self: None)
    with pytest.raises(ValueError, match=name):
        runner.start("load", **{name: value})
    assert runner.store.runs() == []


@pytest.mark.parametrize("limit", [1, 4, 32])
def test_valid_load_limits_keep_intended_work(tmp_path, monkeypatch, limit):
    runner = bench.Bench(bench.Store(tmp_path / "bench.sqlite"), lambda: ("http://127.0.0.1:9", None, "test-model"))
    monkeypatch.setattr(bench.threading.Thread, "start", lambda self: None)
    run = runner.start("load", max_concurrency=limit, kl_load=0)
    assert run["max_concurrency"] == limit
    assert run["progress"]["total"] == len([n for n in bench.LEVELS if n <= limit])


@pytest.mark.parametrize("name,value", [("mode", []), ("mode", {}), ("mode", True),
                                       ("suites", "code"), ("suites", {}), ("suites", [True]),
                                       ("exactness", "false"), ("drafts", 1), ("full", None), ("kl_load", None)])
def test_invalid_start_schema_refuses_before_side_effects(tmp_path, monkeypatch, name, value):
    runner = bench.Bench(bench.Store(tmp_path / "bench.sqlite"), lambda: ("http://127.0.0.1:9", None, "test-model"))
    monkeypatch.setattr(bench.threading.Thread, "start", lambda self: None)
    with pytest.raises(ValueError, match=name):
        runner.start(**{name: value})
    assert runner.current is None
    assert runner.store.runs() == []
