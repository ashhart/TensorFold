import threading
from types import SimpleNamespace

import pytest

from tensorfold_web import bench_modes
from tensorfold_web.bench_store import Store
from tensorfold_web.bench_stream import Reply, measure


@pytest.mark.parametrize("details", ["unknown", [1], True, 3, None, {}, [], False, 0])
@pytest.mark.parametrize("field", ["prompt_tokens_details", "completion_tokens_details"])
def test_measure_keeps_core_counts_with_optional_non_objects(field, details):
    reply = Reply(usage={"prompt_tokens": 7, "completion_tokens": 10, field: details},
                  sent_at=10.0, first_at=11.0, end_at=13.0)
    got = measure(reply)
    assert (got["prompt_tokens"], got["tokens"], got["tps"], got["ttft"]) == (7, 10, 5.0, 1.0)
    assert got["cached_tokens"] is None and got["reasoning_tokens"] is None


@pytest.mark.parametrize("details", ["unknown", [1], True, 3, None, {}, {"cached_tokens": 4}])
@pytest.mark.parametrize("exactness", [False, True])
def test_sweep_saves_completed_replies_with_optional_breakdowns(tmp_path, monkeypatch, details, exactness):
    def respond(_client, _url, _headers, body, _cancel):
        return Reply(text="hello", finish="stop", sent_at=10.0, first_at=11.0, end_at=13.0,
                     usage={"prompt_tokens": 7, "completion_tokens": 10, "prompt_tokens_details": details},
                     runtime={"drafts": body.get("draft", True)})

    monkeypatch.setattr(bench_modes, "stream_once", respond)
    store = Store(tmp_path / "bench.sqlite")
    runner = SimpleNamespace(_cancel=threading.Event(), store=store)
    run = {"id": "run", "created": 1.0, "mode": "quick", "status": "running", "model": "model",
           "exactness": exactness, "notes": [], "progress": {"done": 0}}
    results = []
    bench_modes.BenchModes._sweep(runner, run, [({"id": "suite", "name": "Suite"},
                                 {"id": "prompt", "messages": [{"role": "user", "content": "Hello"}]})],
                                 None, "http://localhost/v1/chat/completions", {}, results, {})
    saved = store.run("run")["results"]
    assert saved == results and len(saved) == (2 if exactness else 1)
    assert run["progress"]["done"] == len(saved)
    assert run["summary"]["overall"]["tokens"] == 10
    assert all(r["m"]["prompt_tokens"] == 7 and r["m"]["tokens"] == 10 and not r["error"] for r in saved)
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    assert all(r["m"]["cached_tokens"] == cached for r in saved)
    assert bool(run["notes"]) == bool(exactness and cached)


def test_measure_retains_supported_breakdown_counts():
    got = measure(Reply(usage={"prompt_tokens_details": {"cached_tokens": 4},
                               "completion_tokens_details": {"reasoning_tokens": 3}}))
    assert got["cached_tokens"] == 4 and got["reasoning_tokens"] == 3
