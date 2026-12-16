from pathlib import Path

import httpx
import pytest

from tensorfold_web import myelin_hive
from tensorfold_web.myelin_hive import MyelinHive

PAGE = b"<!doctype html><html><body>Welcome</body></html>"
HARDWARE = {"chip_norm": "apple-m5-max", "backend": "metal"}
GENOME = {"genome_id": "g1", "hardware": HARDWARE, "target": {"kind": "matmul"}}


def _hive(tmp_path: Path, monkeypatch, *, registry: bytes, status: bytes) -> MyelinHive:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host == "hive.test":
            return httpx.Response(200, content=registry, headers={"content-type": "text/html"})
        if request.url.path == "/v1/myelin/status":
            return httpx.Response(200, content=status, headers={"content-type": "application/json"})
        return httpx.Response(200, json={"genomes": []})

    real = httpx.Client
    mock = httpx.MockTransport(answer)

    def get(url: str, **kw):
        with real(transport=mock) as client:
            return client.get(url, headers=kw.get("headers"))

    monkeypatch.setattr(myelin_hive.httpx, "Client", lambda **kw: real(transport=mock, **kw))
    monkeypatch.setattr(myelin_hive.httpx, "get", get)
    peers = [{"name": "desk", "url": "http://127.0.0.1:18091"}]
    hive = MyelinHive(tmp_path / "hive.json", lambda: "http://127.0.0.1:18080", lambda: None, lambda: peers,
                      enabled=lambda: True)
    assert hive.configure({"registry_url": "https://hive.test"})["config"]["registry_url"] == "https://hive.test"
    return hive


@pytest.mark.parametrize("registry", [PAGE, b"\xff\xfe\xfa", b"{"])
def test_a_source_answering_no_json_is_skipped_and_the_others_still_read(tmp_path, monkeypatch, registry):
    out = _hive(tmp_path, monkeypatch, registry=registry, status=b"{}").sync_fleet_and_registry()
    assert out == {"ok": True, "sources_checked": ["registry", "peer:desk"], "imported": 0, "rejected_tampered": 0}


@pytest.mark.parametrize("status", [PAGE, b"\xff\xfe\xfa", b"[1, 2]", b'"ready"'])
def test_an_engine_status_that_is_no_json_object_matches_nothing(tmp_path, monkeypatch, status):
    hive = _hive(tmp_path, monkeypatch, registry=b"[]", status=status)
    hive._genomes["g1"] = dict(GENOME)
    out = hive.status()
    assert out["enabled"] is True and out["total_genomes"] == 1 and out["matched_genomes"] == 0
    assert out["genomes"][0]["matches_live"] is False


def test_an_engine_status_still_matches_its_genome(tmp_path, monkeypatch):
    status = (b'{"chip": "Apple M5 Max", "backend": "metal", "shapes": '
              b'[{"id": 3, "n": 0, "k": 0, "bits": 0, "group": 0, "phase": ""}]}')
    hive = _hive(tmp_path, monkeypatch, registry=b"[]", status=status)
    hive._genomes["g1"] = dict(GENOME)
    out = hive.status()
    assert out["matched_genomes"] == 1 and out["genomes"][0]["live_target"] == {"kind": "matmul", "id": 3}
