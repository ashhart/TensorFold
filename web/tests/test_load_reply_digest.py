import threading
import time

from tensorfold_web import bench, bench_modes, compare
from tensorfold_web.bench_stream import Reply, text_digest

OPENING = "Once upon a time " * 20          # 340 characters: replies that differ only past the stored cut


class _Store:
    def save_run(self, run):
        pass

    def add_result(self, *a):
        pass


def _load_run(monkeypatch, ending: str) -> dict:
    def fake(client, url, headers, body, cancel, on_text=None):
        t = time.perf_counter()
        return Reply(text=OPENING + ending, finish="length", usage={"completion_tokens": 200, "prompt_tokens": 20},
                     sent_at=t, first_at=t + 0.01, answer_at=t + 0.01, end_at=t + 1.0)

    monkeypatch.setattr(bench_modes, "stream_once", fake)
    modes = bench_modes.BenchModes()
    modes._cancel, modes.store = threading.Event(), _Store()
    suites = bench.load_suites()
    run = {"id": "r-" + ending, "mode": "load", "model": "M", "notes": [], "progress": {"done": 0}, "drafts": True,
           "suites": [s["id"] for s in suites["suites"]], "status": "done",
           "suites_version": {"version": 1, "digest": suites["digest"]}, "machine": {"chip": "x"}}
    results: list[dict] = []
    modes._load(run, [1, 2], bench.pick(suites, "profile"), None, "u", {}, results, {})
    run["results"] = results
    return run


def test_a_load_reply_keeps_the_digest_of_its_whole_text(monkeypatch):
    run = _load_run(monkeypatch, "and they lived happily.")
    assert run["results"]
    for r in run["results"]:
        assert len(r["text"]) == 200
        assert r["text_sha"] == text_digest(OPENING + "and they lived happily.")


def test_two_load_sweeps_that_answer_differently_are_not_called_the_same(monkeypatch):
    a = _load_run(monkeypatch, "and they lived happily.")
    b = _load_run(monkeypatch, "and the dragon ate them all.")
    c = compare.compare(a, b)
    assert c["pairs"] and c["same_text"] == 0
    same = _load_run(monkeypatch, "and they lived happily.")
    assert compare.compare(a, same)["same_text"] == len(c["pairs"])
