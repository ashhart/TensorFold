import pytest
from fastapi.testclient import TestClient

from tensorfold_web.myelin_hive import SCHEMA
from tensorfold_web.myelin_hive_registry import create_registry_app

JSON = {"content-type": "application/json"}
NOT_JSON = {"ok": False, "error": "the body is not JSON"}


def _client() -> TestClient:
    return TestClient(create_registry_app(None, ["a" * 64]), raise_server_exceptions=False)


@pytest.mark.parametrize("path", ["/v1/genomes", "/v1/votes"])
@pytest.mark.parametrize("raw", [b"", b"not json", b'{"schema": ', b"\xff\xfe{}", b"{'genome_id': 'x'}"])
def test_a_body_that_is_not_json_is_a_400_with_a_reason(path, raw):
    r = _client().post(path, content=raw, headers=JSON)
    assert r.status_code == 400 and r.json() == NOT_JSON


@pytest.mark.parametrize("path", ["/v1/genomes", "/v1/votes"])
def test_no_body_at_all_is_a_400_too(path):
    r = _client().post(path)
    assert r.status_code == 400 and r.json() == NOT_JSON


def test_json_that_is_not_an_object_is_still_the_store_s_answer():
    c = _client()
    for raw in (b"[1, 2]", b"null", b'"text"', b"7"):
        assert c.post("/v1/votes", content=raw, headers=JSON).json() == {"ok": False, "error": "missing vote fields"}
        r = c.post("/v1/genomes", content=raw, headers=JSON)
        assert r.status_code == 400 and r.json()["ok"] is False and r.json() != NOT_JSON


def test_a_json_object_reaches_the_store_as_before():
    c = _client()
    r = c.post("/v1/genomes", json={"schema": SCHEMA})
    assert r.status_code == 400 and r.json()["ok"] is False and r.json() != NOT_JSON
    assert c.post("/v1/votes", json={}).json() == {"ok": False, "error": "missing vote fields"}
    assert c.get("/v1/stats").status_code == 200
