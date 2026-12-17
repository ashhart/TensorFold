import threading
from types import SimpleNamespace

import pytest

from tensorfold_web import bench_modes


@pytest.mark.parametrize("drafts", [False, True, None])
def test_overhead_probe_uses_the_measured_prefill_draft_setting(monkeypatch, drafts):
    sent = []

    def stream(client, url, headers, body, cancel):
        sent.append(body)
        delay = 0.1 if body.get("draft") is False else 0.8
        return SimpleNamespace(error=None, first_at=1 + delay, sent_at=1)

    monkeypatch.setattr(bench_modes, "stream_once", stream)
    runner = bench_modes.BenchModes()
    runner._cancel = threading.Event()
    run = {"model": "example/model", "notes": [], **({"drafts": drafts} if drafts is not None else {})}
    overhead = runner._overhead(run, None, "http://example.com/v1/chat/completions", {}, {"think": False})
    assert len(sent) == 3 and all(body["think"] is False for body in sent)
    assert all((body.get("draft") is False) == (drafts is False) for body in sent)
    assert overhead == pytest.approx(0.1 if drafts is False else 0.8)
    assert run["prefill_overhead_s"] == overhead
