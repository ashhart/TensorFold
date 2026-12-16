"""Settings' flag list meets an engine that hangs describing itself with a 502, not a server error."""

from __future__ import annotations

import os
import stat

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import native
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the stand-in engine is a shell script")


def _client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat), raise_server_exceptions=False)


def _engine(tmp_path, script: str) -> str:
    path = tmp_path / "bin" / "tensorfold"
    path.parent.mkdir()
    path.write_text("#!/bin/sh\n" + script)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_an_engine_that_hangs_describing_its_flags_is_a_502(tmp_path, monkeypatch):
    binary = _engine(tmp_path, 'case "$1" in --version) echo "tensorfold-native 1.0.2";; *) exec sleep 5;; esac\n')
    monkeypatch.setattr(native, "TIMEOUT", 0.3)
    monkeypatch.setattr(native, "find_binary", lambda: binary)
    r = _client(tmp_path, monkeypatch).get("/api/engine/flags")
    assert r.status_code == 502
    assert r.json()["detail"].startswith("the engine did not describe its flags")


def test_an_engine_that_describes_its_flags_still_lists_them(tmp_path, monkeypatch):
    caps = '{"serve": {"flags": {"--keep-warm": {}}}}'
    binary = _engine(tmp_path, f'case "$1" in --version) echo "tensorfold-native 1.0.2";;'
                               f" capabilities) echo '{caps}';; *) echo 'usage: serve [--keep-warm SECONDS]';; esac\n")
    monkeypatch.setattr(native, "find_binary", lambda: binary)
    r = _client(tmp_path, monkeypatch).get("/api/engine/flags")
    assert r.status_code == 200
    assert r.json()["version"] == "1.0.2" and list(r.json()["flags"]) == ["--keep-warm"]
