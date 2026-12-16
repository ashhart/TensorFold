"""The Myelin synthesizer's routes answer a body they cannot read with a 400, not a server error."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tensorfold_web.server import create_app
from tensorfold_web.settings import Settings

LOCAL = {"client": ("127.0.0.1", 50000), "base_url": "http://localhost", "raise_server_exceptions": False}


def _owner() -> TestClient:
    return TestClient(create_app(settings=Settings(engine_url="http://127.0.0.1:18080"), token=None), **LOCAL)


@pytest.mark.parametrize("route", ["config", "step"])
@pytest.mark.parametrize("raw", [b"{not json", b"\xff\xfe", b'{"enabled": tru'], ids=["broken", "not-utf8", "cut"])
def test_a_body_that_is_not_json_is_a_400(home, route, raw) -> None:
    r = _owner().post(f"/api/myelin/synth/{route}", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert r.json()["detail"] == "the body is not JSON"


def test_an_empty_config_body_still_answers_the_current_config(home) -> None:
    r = _owner().post("/api/myelin/synth/config")
    assert r.status_code == 200
    assert r.json()["config"]["enabled"] is False


def test_a_body_that_is_not_json_is_refused_before_anything_changes(home) -> None:
    c = _owner()
    before = c.get("/api/myelin/synth/status").json()["config"]
    r = c.post("/api/myelin/synth/config", content=b"{oops", headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert c.get("/api/myelin/synth/status").json()["config"] == before
