"""A peer whose machine or engine answer is JSON but not an object fails that check instead of crashing the test."""

import json

import httpx
import pytest

from tensorfold_web import fleet
from tensorfold_web import settings as settings_mod

MACHINE = {"hostname": "peer", "chip": "x", "studio_version": "9"}


def _peer(monkeypatch, tmp_path, machine: object, engine: object) -> None:
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/machine":
            return httpx.Response(200, content=json.dumps(machine).encode())
        return httpx.Response(200, content=json.dumps(engine).encode())
    monkeypatch.setattr(fleet, "client", lambda: httpx.Client(transport=httpx.MockTransport(handler)))


@pytest.mark.parametrize("engine", [[], ["running"], "running", 7, None])
def test_an_engine_answer_that_is_not_an_object_fails_its_check(monkeypatch, tmp_path, engine):
    _peer(monkeypatch, tmp_path, MACHINE, engine)
    r = fleet.test("http://peer.example:8090", None, own_hostname="here", own_version="9")
    by = {c["id"]: c["status"] for c in r["checks"]}
    assert not r["ok"] and by["other"] == "pass" and by["engine"] == "fail"


@pytest.mark.parametrize("machine", [["studio_version"], "studio_version"])
def test_a_machine_answer_that_is_not_an_object_fails_the_token_check(monkeypatch, tmp_path, machine):
    _peer(monkeypatch, tmp_path, machine, {"status": "running", "model": "m"})
    r = fleet.test("http://peer.example:8090", None, own_hostname="here", own_version="9")
    by = {c["id"]: c["status"] for c in r["checks"]}
    assert not r["ok"] and by["studio"] == "pass" and by["token"] == "fail" and by["engine"] == "skip"


def test_a_well_formed_peer_still_passes(monkeypatch, tmp_path):
    _peer(monkeypatch, tmp_path, MACHINE, {"status": "running", "model": "m"})
    assert fleet.test("http://peer.example:8090", None, own_hostname="here", own_version="9")["ok"]
