"""A comparison cancelled while its last configuration is measured is saved as cancelled, not done."""

from __future__ import annotations

import threading
import time

from tensorfold_web import series


class _Bench:
    """Each run measures until it is cancelled, or at once when ``quick``."""

    def __init__(self, quick: set[int]) -> None:
        self.quick, self.started, self._stop = quick, 0, threading.Event()
        self._stop.set()

    def start(self, mode, **kw) -> dict:
        self.started += 1
        self._stop.clear()
        if self.started in self.quick:
            self._stop.set()
        return {"id": f"run{self.started}"}

    def busy(self) -> bool:
        return not self._stop.is_set()

    def cancel(self) -> None:
        self._stop.set()


def _series(tmp_path, bench) -> series.Series:
    def switch(c, cancelled=lambda: False):
        return {"model": c.get("model")}

    before = {"model": "Org/Running", "context": None, "budget_fraction": None}
    return series.Series(tmp_path / "series.sqlite", bench, switch, lambda: dict(before), lambda: "TensorFold")


def _finish(s: series.Series, cancel_at: int | None) -> dict:
    end = time.time() + 20
    while s.busy() and time.time() < end:
        if cancel_at is not None and (s.doc.get("progress") or {}).get("index") == cancel_at and \
                s.doc["progress"]["phase"] == "measuring":
            assert s.cancel()
            cancel_at = None
        time.sleep(0.01)
    assert not s.busy()
    return s.get(s.doc["id"])


def test_a_cancel_during_the_last_configuration_is_cancelled(tmp_path):
    s = _series(tmp_path, _Bench(quick={1}))
    s.start([{"model": "Org/A"}, {"model": "Org/B"}], mode="quick")
    got = _finish(s, cancel_at=1)
    assert got["status"] == "cancelled" and got["runs"] == ["run1", "run2"]
    assert got["restored"]["model"] == "Org/Running"


def test_a_cancel_during_an_earlier_configuration_is_cancelled(tmp_path):
    s = _series(tmp_path, _Bench(quick=set()))
    s.start([{"model": "Org/A"}, {"model": "Org/B"}], mode="quick")
    got = _finish(s, cancel_at=0)
    assert got["status"] == "cancelled" and got["runs"] == ["run1", None]


def test_a_comparison_left_to_finish_is_done(tmp_path):
    s = _series(tmp_path, _Bench(quick={1, 2}))
    s.start([{"model": "Org/A"}, {"model": "Org/B"}], mode="quick")
    got = _finish(s, cancel_at=None)
    assert got["status"] == "done" and got["runs"] == ["run1", "run2"]
