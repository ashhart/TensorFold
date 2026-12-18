import pytest

from tensorfold_web.bench_store import Store


@pytest.mark.parametrize("suites", [[1], "unknown", 7, True])
def test_non_object_legacy_suite_summary_does_not_prevent_store_startup(tmp_path, suites):
    _migrate(tmp_path, suites)


@pytest.mark.parametrize("block", [None, [], [1], "unknown", 7, True])
def test_bad_suite_block_does_not_prevent_other_legacy_speeds_being_recovered(tmp_path, block):
    _migrate(tmp_path, {"bad": block, "suite": {"tps": 20.0}})


def test_supported_legacy_suite_blocks_keep_their_fields(tmp_path):
    _migrate(tmp_path, {"suite": {"tps": 20.0}})


def _migrate(tmp_path, suites):
    path = tmp_path / "bench.sqlite"
    store = Store(path)
    run = {"id": "run", "created": 1.0, "mode": "quick", "status": "done", "model": "model",
           "summary": {"overall": {"tps": 20.0}, "suites": suites}}
    store.save_run(run)
    for seq, draft in enumerate((True, False)):
        store.add_result("run", seq, {"suite": "suite", "prompt": "prompt", "draft": draft,
                         "same": True, "m": {"tps": 20.0 if draft else 10.0, "tokens": 2,
                                              "runtime": {"drafts": draft}}})
    reopened = Store(path)
    got = reopened.run("run")
    overall = got["summary"]["overall"]
    assert overall["gain_pairs"] == 1 and overall["gain"] == 1.0 and overall["tps"] == 20.0
    assert len(got["results"]) == 2 and reopened.runs()[0]["id"] == "run"
    if isinstance(suites, dict):
        assert got["summary"]["suites"]["suite"]["gain_pairs"] == 1
        assert got["summary"]["suites"]["suite"]["tps"] == 20.0
        if "bad" in suites:
            assert got["summary"]["suites"]["bad"] == suites["bad"]
