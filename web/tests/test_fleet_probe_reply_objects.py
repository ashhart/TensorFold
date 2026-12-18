import json

import httpx
import pytest

from tensorfold_web import fleet


@pytest.mark.parametrize("endpoint", ["/api/machine", "/api/engine"])
@pytest.mark.parametrize("body", [None, [], ["studio_version"], "running", 7, False])
def test_probe_marks_nonobject_json_as_unreachable(monkeypatch, endpoint, body):
    def respond(request):
        answer = body if request.url.path == endpoint else {"status": "running", "studio_version": "1"}
        return httpx.Response(200, content=json.dumps(answer).encode())

    monkeypatch.setattr(fleet, "client", lambda: httpx.Client(transport=httpx.MockTransport(respond)))
    result = fleet.probe({"id": "peer", "name": "Peer", "url": "https://example.com"})
    assert result["reachable"] is False
    assert result["error"] == "not reachable: ValueError"
    assert result["ms"] is not None


def test_one_invalid_peer_does_not_discard_other_fleet_readings(monkeypatch):
    def respond(request):
        answer = ["invalid"] if request.url.host == "bad.example" else {
            "hostname": "localhost", "status": "running", "model": "model",
        }
        return httpx.Response(200, json=answer)

    monkeypatch.setattr(fleet, "client", lambda: httpx.Client(transport=httpx.MockTransport(respond)))
    peers = [{"id": host, "name": host, "url": "https://" + host} for host in ("bad.example", "example.com")]
    bad, good = fleet.probe_all(peers)
    assert not bad["reachable"] and good["reachable"]
    assert good["engine"]["model"] == "model"
