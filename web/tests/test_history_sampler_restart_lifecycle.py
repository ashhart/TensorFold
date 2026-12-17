import threading

import pytest

from tensorfold_web.history import History


@pytest.mark.parametrize("wait_for_stop", [True, False])
def test_stopped_history_can_collect_after_the_next_application_start(tmp_path, wait_for_stop):
    read = threading.Event()
    history = History(tmp_path / "history.sqlite", lambda: {"status": "stopped"}, every=0.01,
                      then=lambda info: read.set())
    try:
        history.start()
        assert read.wait(2)
        history.stop()
        first = history._thread
        if wait_for_stop and first is not None:
            first.join(2)
            assert not first.is_alive()
        read.clear()
        history.start()
        assert read.wait(2), "the next application lifespan must resume Monitor history"
        assert len(history.since(60)["t"]) >= 2
        assert history._thread is not first
        active = history._thread
        history.start()
        assert history._thread is active
    finally:
        history.stop()
        if history._thread is not None:
            history._thread.join(2)
