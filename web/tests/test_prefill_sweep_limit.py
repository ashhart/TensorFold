"""A prefill sweep stops before a size would take it past its time limit, every try of the last size counted."""

import threading
from types import SimpleNamespace

import httpx
import pytest

from tensorfold_web import bench, bench_modes
from tensorfold_web.bench_modes import BenchModes
from tensorfold_web.bench_stream import Reply

WALL_S = {1024: 50.0, 2048: 100.0, 4096: 200.0}      # seconds one try of each size takes


def _sweep(monkeypatch, engine_prefill: bool) -> tuple[dict, list[dict]]:
    run = {"id": "sweep", "model": "example/model", "notes": [], "progress": {}}

    def stream_once(client, url, headers, body, cancel, on_text=None):
        size = int(run["progress"]["current"].split()[0].replace(",", ""))
        wall = WALL_S[size]
        runtime = {"prefill_seconds": wall * 0.9} if engine_prefill else {}
        return Reply(text="Harlow", finish="stop", usage={"prompt_tokens": size - 64, "completion_tokens": 2},
                     runtime=runtime, sent_at=0.0, first_at=wall * 0.95, end_at=wall, events=2)

    monkeypatch.setattr(bench_modes, "stream_once", stream_once)
    runner = SimpleNamespace(suites=bench.load_suites(), _cancel=threading.Event(),
                             store=SimpleNamespace(save_run=lambda run: None, add_result=lambda *a: None),
                             _overhead=lambda run, *a: run.setdefault("prefill_overhead_s", 0.1))
    results: list[dict] = []
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))) as client:
        BenchModes._prefill(runner, run, list(WALL_S), client, "http://engine.example", {}, results, {})
    return run, results


def test_a_sweep_with_estimated_prefill_stays_within_its_limit(monkeypatch):
    run, results = _sweep(monkeypatch, engine_prefill=False)
    spent = sum(r["m"].get("tries_wall_s") or r["m"]["wall_s"] for r in results)
    assert all(r["m"]["repeats"] == 3 for r in results)                 # three tries a size: 150 s, then 300 s
    assert spent <= bench.SWEEP_LIMIT_S
    assert [r["size"] for r in results] == [1024, 2048]
    assert any(n.startswith("stopped before 4,096 tokens") for n in run["notes"])


def test_a_sweep_with_the_engines_prefill_time_still_runs_every_size(monkeypatch):
    run, results = _sweep(monkeypatch, engine_prefill=True)
    assert [r["size"] for r in results] == [1024, 2048, 4096]           # one try a size: 50 s, 100 s, then 200 s
    assert sum(r["m"]["wall_s"] for r in results) == pytest.approx(350.0)
    assert not any(n.startswith("stopped before") for n in run["notes"])
