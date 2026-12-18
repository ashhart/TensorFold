import json

import httpx
import pytest

from tensorfold_web import bench_modes


def _probe(content):
    runner = bench_modes.BenchModes()
    runner.suites = {"passages": {"water": "A short report."}}
    run = {"model": "test-model", "notes": [], "progress": {}}
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, content=content))
    with httpx.Client(transport=transport) as client:
        runner._prefill(run, [], client, "http://127.0.0.1:9", {}, [], {})
    return run


@pytest.mark.parametrize("value", [True, False, -1, 0, 1.5, "4", [], {}, float("nan"), float("inf"), None])
def test_bad_token_count_uses_estimate(value):
    run = _probe(json.dumps({"count": value}).encode())
    assert any("estimated" in note for note in run["notes"])


@pytest.mark.parametrize("value", [True, False, -1, 0, 1.5, "4096", [], {}, None])
def test_bad_window_does_not_crop_sweep(value):
    run = _probe(json.dumps({"count": 4, "max_model_len": value}).encode())
    assert "window" not in run
    assert not run["notes"]


@pytest.mark.parametrize("text", ["[]", "null", "true", "7", '"text"', "{broken", ""])
def test_non_object_or_malformed_tokenize_response_falls_back(text):
    assert any("estimated" in note for note in _probe(text.encode())["notes"])


@pytest.mark.parametrize("depth", [128, 129, 2048])
def test_tokenize_json_depth_precedes_decode(monkeypatch, depth):
    text = '{"count":4,"max_model_len":4096,"extension":' + '[' * (depth - 1) + '0' + ']' * (depth - 1) + '}'
    loads = json.loads
    calls = []

    def decode(raw, *args, **kwargs):
        assert depth <= 128, "overdeep tokenization reached decoder"
        calls.append(raw)
        return loads(raw, *args, **kwargs)

    monkeypatch.setattr(bench_modes.json, "loads", decode)
    run = _probe(text.encode())
    if depth > 128:
        assert not calls
        assert any("estimated" in note for note in run["notes"])
    else:
        assert len(calls) == 1
        assert run["window"] == 4096


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32"])
def test_valid_tokenize_json_encodings_and_strings(encoding):
    text = json.dumps({"count": 4, "max_model_len": 4096, "extension": '[]{}\\\"' * 256})
    run = _probe(text.encode(encoding))
    assert run["window"] == 4096
    assert not run["notes"]
