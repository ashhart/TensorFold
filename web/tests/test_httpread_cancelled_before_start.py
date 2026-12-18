import threading

import pytest

from tensorfold_web import httpread


@pytest.mark.parametrize("fails", [False, True], ids=["completes", "raises"])
def test_pre_cancelled_work_never_starts(fails):
    cancel = threading.Event()
    cancel.set()
    calls = []

    def work():
        calls.append("work")
        if fails:
            raise ValueError("worker error")

    with pytest.raises(InterruptedError, match="cancelled"):
        httpread.until_cancelled(work, cancel, close=lambda: calls.append("close"))
    assert calls == []


@pytest.mark.parametrize("cancel", [None, threading.Event()], ids=["no-event", "clear-event"])
def test_uncancelled_work_completes_once(cancel):
    calls = []
    httpread.until_cancelled(lambda: calls.append("work"), cancel, close=lambda: calls.append("close"))
    assert calls == ["work"]


def test_worker_failure_reaches_the_caller():
    error = ValueError("worker error")

    def work():
        raise error

    with pytest.raises(ValueError) as raised:
        httpread.until_cancelled(work, threading.Event())
    assert raised.value is error
