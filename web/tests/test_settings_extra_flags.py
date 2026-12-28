"""Extra engine flags meet an engine that cannot describe its flags with a 502, not a server error."""

from __future__ import annotations

import json
import subprocess

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import native
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


def _client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    app = create_app(settings=s, engine=Engine(s), catalog=cat)
    owner = TestClient(app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1", raise_server_exceptions=False)
    return owner, s


def _raises(exc):
    def serve_flags(_binary):
        raise exc
    return serve_flags


@pytest.mark.parametrize("exc", [
    RuntimeError("`engine capabilities --json` failed: no such command"),
    PermissionError(13, "Permission denied"),
    subprocess.TimeoutExpired(["engine", "capabilities", "--json"], 20),
    json.JSONDecodeError("Expecting value", "", 0),
], ids=["fails", "not-runnable", "hangs", "not-json"])
def test_flags_the_engine_cannot_describe_are_a_502_and_nothing_is_saved(tmp_path, monkeypatch, exc):
    client, s = _client(tmp_path, monkeypatch)
    monkeypatch.setattr(native, "find_binary", lambda: "/opt/engine/tensorfold")
    monkeypatch.setattr(native, "serve_flags", _raises(exc))
    r = client.put("/api/settings", json={"extra_args": ["--keep-warm", "600"]})
    assert r.status_code == 502
    assert r.json()["detail"].startswith("the engine did not describe its flags, so extra_args cannot be checked")
    assert s.extra_args == []


def test_flags_the_engine_describes_are_still_checked(tmp_path, monkeypatch):
    client, s = _client(tmp_path, monkeypatch)
    monkeypatch.setattr(native, "find_binary", lambda: "/opt/engine/tensorfold")
    flags = {"--keep-warm": {"value": True, "choices": None, "managed": None}}
    monkeypatch.setattr(native, "serve_flags", lambda _binary: flags)
    assert client.put("/api/settings", json={"extra_args": ["--nope"]}).status_code == 400
    assert s.extra_args == []
    r = client.put("/api/settings", json={"extra_args": ["--keep-warm", "600"]})
    assert r.status_code == 200 and s.extra_args == ["--keep-warm", "600"]
