"""A quality run where every request failed says so, without an empty category list or score."""

from tensorfold_web import bench, report

M = {"tps": None, "tokens": None, "ttft": None, "ttft_answer": None, "prefill_s": None, "gap_p50": None,
     "gap_p95": None, "runtime": {}}


def _run(passed: list[bool | None]) -> dict:
    results = [{"suite": "gsm8k", "prompt": str(i), "draft": True, "m": M, "error": None if p is not None else "503",
                "passed": p, "category": "gsm8k"} for i, p in enumerate(passed)]
    return {"mode": "quality", "status": "done", "model": "example/model", "summary": bench.summarize(results),
            "results": results, "suite_names": {"gsm8k": "Arithmetic"}}


def test_a_quality_run_with_nothing_graded_lists_no_categories():
    run = _run([None, None, None])
    lines = report.findings(run)
    assert any(x.startswith("3 items got no answer") for x in lines)
    assert not any(x.startswith("By category") for x in lines)
    share = report.share_text(run)
    assert "0/0 right" not in share and not any(x.rstrip().endswith("·") for x in share.splitlines())
    assert "no item graded: 3 got no answer (the request failed)" in share.splitlines()


def test_a_graded_quality_run_still_lists_its_categories():
    run = _run([True, False, None])
    assert any(x.startswith("By category: ") and "1/2" in x for x in report.findings(run))
    assert "1/2 right · Arithmetic 1/2" in report.share_text(run).splitlines()
