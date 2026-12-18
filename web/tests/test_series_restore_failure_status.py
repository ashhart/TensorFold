from types import SimpleNamespace

import pytest

from tensorfold_web.series import Series


@pytest.mark.parametrize("restore_fails", [True, False])
def test_restoration_is_part_of_comparison_success(tmp_path, restore_fails):
    before = {"model": "example/original"}
    calls = []

    def switch(config, cancelled=None):
        calls.append(config["model"])
        if config == before and restore_fails:
            raise RuntimeError("original model could not reload")
        return dict(config)

    runs = iter(("first", "second"))
    bench = SimpleNamespace(start=lambda *a, **kw: {"id": next(runs)}, busy=lambda: False)
    series = Series(tmp_path / "series.sqlite", bench, switch, lambda: before, lambda: "TensorFold")
    series.doc = {"id": "comparison", "created": 1, "status": "running", "mode": "quick", "suites": None,
                  "exactness": False, "configs": [{"model": "example/a", "drafts": True},
                                                  {"model": "example/b", "drafts": True}],
                  "runs": [None, None], "served": [None, None], "errors": [None, None]}
    series._run()
    saved = series.get("comparison")
    assert calls == ["example/a", "example/b", "example/original"]
    assert saved["runs"] == ["first", "second"]
    assert saved["status"] == ("failed" if restore_fails else "done")
    assert saved["progress"] is None and saved["finished"]
    if restore_fails:
        assert "could not reload" in saved["restore_error"]
    else:
        assert saved["restored"] == before
