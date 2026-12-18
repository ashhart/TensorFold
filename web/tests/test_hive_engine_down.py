"""Publishing or activating a genome while the engine is down or answers no JSON is a refusal, not a server error."""

from pathlib import Path

import httpx
import pytest

from tensorfold_web import myelin_hive
from tensorfold_web.myelin_hive import MyelinHive

PAGE = b"<!doctype html><html><body>Welcome</body></html>"
LIVE = {"chip": "Apple M5 Max", "backend": "metal", "shapes": [{"id": 3, "n": 0, "k": 0, "bits": 0, "group": 0,
                                                                 "phase": "", "promotions": 1, "bit_exact": True}]}
GENOME = {"genome_id": "g1", "hardware": {"chip_norm": "apple-m5-max", "backend": "metal"},
          "target": {"kind": "matmul"}, "payload": {"source": "kernel"}}


def _hive(tmp_path: Path, monkeypatch, answer) -> MyelinHive:
    real = httpx.Client
    monkeypatch.setattr(myelin_hive.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(answer), **kw))
    monkeypatch.setattr(myelin_hive, "verify_pckg", lambda *a: (True, ""))
    hive = MyelinHive(tmp_path / "hive.json", lambda: "http://127.0.0.1:18080", lambda: None, list,
                      enabled=lambda: True)
    hive._genomes["g1"] = dict(GENOME)
    return hive


def _down(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def _page(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=PAGE, headers={"content-type": "text/html"})


def _list(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=[1, 2])


@pytest.mark.parametrize("answer", [_down, _page, _list], ids=["down", "page", "list"])
def test_publish_and_activate_refuse_when_the_engine_gives_no_answer(tmp_path, monkeypatch, answer):
    hive = _hive(tmp_path, monkeypatch, answer)
    assert hive.publish_from_engine(shape_id=3) == {"ok": False, "error": "engine unavailable"}
    assert hive.publish_all_winners() == {"ok": False, "error": "engine status unavailable"}
    assert hive.verify_and_activate("g1") == {"ok": False, "error": "engine unavailable"}


@pytest.mark.parametrize("install", [_down, _page, _list], ids=["down", "page", "list"])
def test_an_install_with_no_answer_is_refused_and_records_nothing(tmp_path, monkeypatch, install):
    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=LIVE) if request.url.path == "/v1/myelin/status" else install(request)

    hive = _hive(tmp_path, monkeypatch, answer)
    assert hive.verify_and_activate("g1") == {"ok": False, "error": "the engine did not answer the install"}
    assert hive._verifications == []


def test_an_engine_that_answers_still_installs(tmp_path, monkeypatch):
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/myelin/status":
            return httpx.Response(200, json=LIVE)
        return httpx.Response(200, json={"installed": True, "bit_exact": False, "total_ms": 12.5})

    out = _hive(tmp_path, monkeypatch, answer).verify_and_activate("g1")
    assert out["ok"] is True and out["verification"]["installed"] is True and out["verification"]["target_id"] == 3
