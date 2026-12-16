"""Myelin Hive routes answer a body they cannot read with a refusal, not a server error."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tensorfold_web.server import create_app
from tensorfold_web.settings import Settings

LOCAL = {"client": ("127.0.0.1", 50000), "base_url": "http://localhost", "raise_server_exceptions": False}
ROUTES = ("config", "publish", "ingest", "verify", "sync", "tick")


def _owner() -> TestClient:
    return TestClient(create_app(settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=True), token=None),
                      **LOCAL)


@pytest.mark.parametrize("route", ROUTES)
def test_a_body_that_is_not_json_is_a_400(home, route) -> None:
    for raw in (b"{not json", b"\xff\xfe"):
        r = _owner().post(f"/api/myelin/hive/{route}", content=raw, headers={"content-type": "application/json"})
        assert r.status_code == 400 and r.json()["detail"] == "the body is not JSON"


@pytest.mark.parametrize("field", ["shape_id", "open_id"])
@pytest.mark.parametrize("value", ['"abc"', '"1.5"', "[1]", '{"id": 1}', "1e400"])
def test_a_kernel_id_that_is_not_a_whole_number_is_refused(home, field, value) -> None:
    body = f'{{"{field}": {value}}}'.encode()
    r = _owner().post("/api/myelin/hive/publish", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 200
    assert r.json() == {"ok": False, "error": "shape_id and open_id must be whole numbers"}


def test_an_empty_publish_still_asks_for_a_kernel(home) -> None:
    r = _owner().post("/api/myelin/hive/publish", json={"shape_id": 0})
    assert r.json() == {"ok": False, "error": "expected shape_id, open_id, or all=true"}
