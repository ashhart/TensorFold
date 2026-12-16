from pathlib import Path

import httpx
import pytest

from tensorfold_web import myelin_hive_daemon
from tensorfold_web.myelin_hive import MyelinHive

SKIPPED = {"ok": True, "skipped": "engine_unavailable"}


def _hive(tmp_path: Path, monkeypatch, status: bytes) -> MyelinHive:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/myelin/status":
            return httpx.Response(200, content=status, headers={"content-type": "application/json"})
        return httpx.Response(200, json={"running": 1, "waiting": 0})

    real = httpx.Client
    mock = httpx.MockTransport(answer)
    monkeypatch.setattr(myelin_hive_daemon.httpx, "Client", lambda **kw: real(transport=mock, **kw))
    return MyelinHive(tmp_path / "hive.json", lambda: "http://127.0.0.1:18080", lambda: None, enabled=lambda: True)


@pytest.mark.parametrize("status", [b"<html>a page</html>", b"\xff\xfe\xfa", b"[1, 2]", b'"ready"', b"null", b"7"])
def test_a_status_that_is_no_json_object_skips_the_tick_instead_of_raising(tmp_path, monkeypatch, status):
    hive = _hive(tmp_path, monkeypatch, status)
    assert hive.run_daemon_tick() == SKIPPED
    assert hive.status()["daemon"]["ticks"] == 0


def test_an_engine_status_still_runs_the_tick(tmp_path, monkeypatch):
    hive = _hive(tmp_path, monkeypatch, b'{"chip": "Apple M5 Max", "backend": "metal", "shapes": []}')
    out = hive.run_daemon_tick()
    assert out["ok"] is True and out["idle"] is False and out["backend"] == "metal"
    assert hive.status()["daemon"]["ticks"] == 1
