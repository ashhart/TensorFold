import json
import sqlite3

import pytest

from tensorfold_web import bench_store


def _run(name="saved", mode="prefill", status="done", **extra):
    return {"id": name, "created": 1, "mode": mode, "status": status, **extra}


def _replace(store, text, status="done", mode="prefill"):
    with sqlite3.connect(store.path) as db:
        db.execute("update runs set doc=?, status=?, mode=? where id='saved'", (text, status, mode))


@pytest.mark.parametrize("text", ["[]", "null", "true", "7", '"text"', "{broken", ""])
@pytest.mark.parametrize("operation", ["startup", "list", "receipt", "migration"])
def test_corrupt_saved_run_does_not_block_other_runs(tmp_path, text, operation):
    store = bench_store.Store(tmp_path / "bench.sqlite")
    store.save_run(_run())
    store.save_run(_run("healthy"))
    _replace(store, text, status="running" if operation == "startup" else "done",
             mode="quick" if operation == "migration" else "prefill")
    if operation in ("startup", "migration"):
        store = bench_store.Store(store.path)
    elif operation == "receipt":
        assert store.run("saved") is None
    assert [run["id"] for run in store.runs()] == ["healthy"]
    assert store.run("healthy")["id"] == "healthy"
    with sqlite3.connect(store.path) as db:
        assert db.execute("select doc from runs where id='saved'").fetchone()[0] == text


@pytest.mark.parametrize("operation", ["startup", "list", "receipt", "migration", "result", "migration-result"])
@pytest.mark.parametrize("depth", [128, 129, 2048])
def test_saved_document_depth_precedes_decoder(tmp_path, monkeypatch, operation, depth):
    store = bench_store.Store(tmp_path / "bench.sqlite")
    extra = {"summary": {"overall": {}, "suites": {}}} if "migration" in operation else {}
    store.save_run(_run(mode="quick" if "migration" in operation else "prefill", **extra))
    extension = '[' * (depth - 1) + '0' + ']' * (depth - 1)
    if "result" in operation:
        text = '{"suite":"TFQ","prompt":"p","draft":true,"m":{},"extension":' + extension + '}'
        with sqlite3.connect(store.path) as db:
            db.execute("insert into results values ('saved',0,'suite','prompt',1,?)", (text,))
    else:
        text = json.dumps(_run(**extra))[:-1] + ',"extension":' + extension + '}'
        _replace(store, text, status="running" if operation == "startup" else "done",
                 mode="quick" if operation == "migration" else "prefill")
    loads = json.loads
    calls = []

    def decode(raw, *args, **kwargs):
        if '"extension"' in raw:
            assert depth <= 128, "overdeep saved document reached decoder"
            calls.append(raw)
        return loads(raw, *args, **kwargs)

    monkeypatch.setattr(bench_store.json, "loads", decode)
    if operation in ("startup", "migration", "migration-result"):
        bench_store.Store(store.path)
    elif operation == "list":
        assert len(store.runs()) == (1 if depth <= 128 else 0)
    else:
        assert (store.run("saved") is not None) == (depth <= 128)
    assert bool(calls) == (depth <= 128)


@pytest.mark.parametrize("text", ["[]", "null", "{broken"])
def test_corrupt_result_prevents_partial_receipt(tmp_path, text):
    store = bench_store.Store(tmp_path / "bench.sqlite")
    store.save_run(_run())
    with sqlite3.connect(store.path) as db:
        db.execute("insert into results values ('saved',0,'suite','prompt',1,?)", (text,))
    assert store.run("saved") is None


def test_quoted_extension_and_interrupted_run_are_preserved(tmp_path):
    store = bench_store.Store(tmp_path / "bench.sqlite")
    run = _run(status="running", extension='[]{}\\\"' * 256)
    store.save_run(run)
    reopened = bench_store.Store(store.path)
    receipt = reopened.run("saved")
    assert receipt["extension"] == run["extension"]
    assert receipt["status"] == "interrupted"
    assert receipt["progress"] is None


@pytest.mark.parametrize("value", [[], [1], "text", 3, True])
def test_non_object_kl_summary_does_not_break_listing(tmp_path, value):
    store = bench_store.Store(tmp_path / "bench.sqlite")
    store.save_run(_run(kl=value))
    assert store.runs()[0]["id"] == "saved"


def _legacy(store, name, **extra):
    store.save_run(_run(name, mode="quick", summary={"overall": {}, "suites": {"TFQ": {}}}, **extra))
    store.add_result(name, 0, {"suite": "TFQ", "prompt": "p", "draft": True,
                              "m": {"tps": 12, "tokens": 3, "runtime": {"drafts": True, "acceptance_rate": 0.5}}})
    store.add_result(name, 1, {"suite": "TFQ", "prompt": "p", "draft": False, "same": True,
                              "m": {"tps": 6, "tokens": 3, "runtime": {"drafts": False}}})


@pytest.mark.parametrize("metrics", [None, [], [1], "bad", 2, True, {"runtime": [1]}, {"runtime": "bad"},
                                     {"tps": True}, {"tps": float("nan")}, {"tokens": 1.5},
                                     {"runtime": {"acceptance_rate": float("inf")}}])
def test_nested_result_damage_keeps_bytes_and_migrates_healthy_run(tmp_path, metrics):
    store = bench_store.Store(tmp_path / "bench.sqlite")
    _legacy(store, "saved")
    _legacy(store, "healthy")
    damaged = json.dumps({"suite": "TFQ", "prompt": "p", "draft": True, "m": metrics})
    with sqlite3.connect(store.path) as db:
        db.execute("update results set doc=? where run_id='saved'", (damaged,))
        before = db.execute("select doc from runs where id='saved'").fetchone()[0]
    reopened = bench_store.Store(store.path)
    assert reopened.run("saved") is None
    healthy = reopened.run("healthy")["summary"]
    assert healthy["overall"]["gain_pairs"] == 1 and healthy["overall"]["gain"] == 1
    assert healthy["suites"]["TFQ"]["gain_pairs"] == 1
    with sqlite3.connect(store.path) as db:
        assert db.execute("select doc from results where run_id='saved'").fetchone()[0] == damaged
        assert db.execute("select doc from runs where id='saved'").fetchone()[0] == before


@pytest.mark.parametrize("summary", [[], {"overall": []}, {"overall": {"checked": 1.5}},
                                     {"overall": {"tps": True}}, {"overall": {"gain_pairs": []}}])
def test_invalid_summary_isolated_from_healthy_migration(tmp_path, summary):
    store = bench_store.Store(tmp_path / "bench.sqlite")
    store.save_run(_run(mode="quick", summary=summary))
    _legacy(store, "healthy")
    assert bench_store.Store(store.path).run("healthy")["summary"]["overall"]["gain_pairs"] == 1
    assert store.run("saved") is None


def test_attribute_error_boundary_is_per_legacy_run(tmp_path, monkeypatch):
    from tensorfold_web import bench_sampling

    store = bench_store.Store(tmp_path / "bench.sqlite")
    _legacy(store, "saved")
    _legacy(store, "healthy")
    summarize = bench_sampling.summarize
    calls = []

    def damaged_nested_field(rows):
        calls.append(rows)
        if len(calls) == 1:
            raise AttributeError("malformed legacy nested object")
        return summarize(rows)

    monkeypatch.setattr(bench_sampling, "summarize", damaged_nested_field)
    reopened = bench_store.Store(store.path)
    assert len(calls) == 2
    assert "gain_pairs" not in reopened.run("saved")["summary"]["overall"]
    assert reopened.run("healthy")["summary"]["overall"]["gain_pairs"] == 1
