import pytest

from tensorfold_web import bench


@pytest.mark.parametrize("failed_tokens", [None, 0, 5])
@pytest.mark.parametrize("error", ["the engine stopped", None])
def test_energy_needs_all_measured_requests_counted(tmp_path, monkeypatch, failed_tokens, error):
    class Sampler:
        engine_peak = None
        system_peak = 0
        samples = 2

        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def measuring(self):
            pass

        def report(self, tokens):
            return {"energy_j": 100.0, "output_tokens": tokens,
                    "j_per_token": 100.0 / tokens if tokens else None}

    monkeypatch.setattr(bench, "Sampler", Sampler)
    runner = bench.Bench(bench.Store(tmp_path / "bench.sqlite"), lambda: ("http://localhost:8080", None, "model"))
    runner.power = False
    monkeypatch.setattr(runner, "_warm", lambda *_args: {})

    def sweep(run, _work, _client, _url, _headers, results, _off):
        for index, (tokens, failure) in enumerate([(20, None), (failed_tokens, error)]):
            row = {"suite": "s", "prompt": str(index), "draft": True, "error": failure,
                   "m": {"tokens": tokens, "tps": 10.0}}
            results.append(row)
            runner.store.add_result(run["id"], index, row)

    monkeypatch.setattr(runner, "_sweep", sweep)
    run = {"id": "run", "created": 1.0, "model": "model", "mode": "quick", "status": "running",
           "progress": {}, "notes": []}
    runner.store.save_run(run)
    runner._go(run, [], "http://localhost:8080", None, [])
    assert run["status"] == "done", run.get("error")
    hardware = runner.store.run("run")["hardware"]
    expected = None if error or failed_tokens is None else 20 + failed_tokens
    assert hardware["output_tokens"] == expected
    assert hardware["j_per_token"] == (100.0 / expected if expected else None)
    assert hardware["energy_j"] == 100.0
