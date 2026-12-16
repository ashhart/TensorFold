"""Asking how a download stands adds nothing to the list of downloads."""

import sys

from fastapi.testclient import TestClient

from tensorfold_web import pull
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


def test_a_status_read_lists_no_job_and_still_counts_the_bytes_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(pull, "cache_root", lambda: tmp_path)
    blobs = pull.blobs_dir("org/kept")
    blobs.mkdir(parents=True)
    (blobs / "part").write_bytes(b"x" * 7)
    dl = pull.Downloads()
    job = dl.get("org/kept")
    assert job.state == "idle" and job.done_bytes == 7
    assert dl.get("org/never").to_dict()["done_bytes"] == 0
    assert dl.list() == [] and dl.jobs == {}


def test_a_job_that_ran_is_still_the_one_read(tmp_path, monkeypatch):
    monkeypatch.setattr(pull, "cache_root", lambda: tmp_path)
    sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
    monkeypatch.setattr(pull, "command", lambda repo, revision: sleeper)
    dl = pull.Downloads()
    job = dl.start("org/name", resolved=("a" * 40, 10), total_bytes=10)      # resolved here: no hub round-trip
    try:
        assert dl.get("org/name") is job and job.state == "running"
    finally:
        dl.cancel("org/name")
    assert dl.get("org/name") is job and job.state == "cancelled"
    assert [j["repo"] for j in dl.list()] == ["org/name"]


def test_status_reads_through_the_api_leave_the_list_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path / "conf")
    monkeypatch.setattr(pull, "cache_root", lambda: tmp_path / "hub")
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=False)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    c = TestClient(create_app(settings=s, engine=Engine(s), catalog=cat))
    for i in range(3):
        r = c.get(f"/api/pull/nobody/not-a-model-{i}")
        assert r.status_code == 200 and r.json()["state"] == "idle"
    assert c.get("/api/pull").json() == {"jobs": []}
    assert c.get("/api/pull/nobody/bad name").status_code == 400
