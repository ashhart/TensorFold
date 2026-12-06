from types import SimpleNamespace

import huggingface_hub
import pytest
from fastapi.testclient import TestClient

from tensorfold_web import pull, settings
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

SHA = "a" * 40


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "config_dir", lambda: tmp_path)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    calls = []
    monkeypatch.setattr(pull.Downloads, "start", lambda self, repo, **kw: calls.append(repo) or pull.Progress(repo))
    monkeypatch.setattr(pull, "_snapshot", lambda repo: (SHA, 0))  # the route resolves before start: never the hub

    def client(token=None):
        s = settings.Settings(remote=True, engine_url="http://127.0.0.1:9")
        return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat, token=token))

    return client, cat, calls


def test_pull_uses_the_shared_token_and_origin_boundary(local):
    make, cat, calls = local
    repo = cat.entries[0].id
    client = make("test-token")
    assert client.post("/api/pull", json={"repo": repo}).status_code == 401
    assert client.post("/api/pull?token=test-token", json={"repo": repo}).status_code == 401
    for origin in ("https://untrusted.example", "null"):
        assert client.post("/api/pull", json={"repo": repo}, headers={"Origin": origin}).status_code in (401, 403)
    assert client.post("/api/pull", json={"repo": repo}, headers={"x-studio-token": "test-token",
                       "Origin": "https://untrusted.example"}).status_code == 403
    assert client.post("/api/pull", json={"repo": repo}, headers={"x-studio-token": "test-token"}).status_code == 200
    local_client = make()
    assert local_client.post("/api/pull", json={"repo": repo}).status_code == 200
    assert local_client.post("/api/pull", json={"repo": repo}, headers={"Origin": "http://testserver"}).status_code == 200
    for headers in ({"Origin": "https://untrusted.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}):
        assert local_client.post("/api/pull", json={"repo": repo}, headers=headers).status_code == 403
    assert calls == [repo] * 3


def test_pull_refuses_non_catalog_repos_even_for_an_authenticated_local_caller(local):
    make, _, calls = local
    client = make("test-token")
    response = client.post("/api/pull", json={"repo": "unlisted/checkpoint"},
                           headers={"x-studio-token": "test-token", "Origin": "http://testserver"})
    assert response.status_code == 403
    assert calls == []


def test_catalog_drafters_are_downloadable(local):
    make, cat, calls = local
    client = make()
    repos = {repo for e in cat.entries for repo in (e.id, e.drafter, e.drafter_optional) if repo}
    for repo in sorted(repos):
        assert client.post("/api/pull", json={"repo": repo}).status_code == 200, repo
    assert set(calls) == repos


@pytest.mark.parametrize("repo", ["../model", "owner/..", "owner/name/extra", "owner/.hidden", "owner/name-",
                                  "owner/na--me", "owner/na..me", "owner/name\\x", "owner/name\x00", "é/name",
                                  "owner/" + "x" * 97, " owner/name", "owner/name "])
def test_invalid_repo_never_reaches_the_download_or_cache(local, tmp_path, monkeypatch, repo):
    make, _, calls = local
    assert make().post("/api/pull", json={"repo": repo}).status_code == 400
    monkeypatch.setattr(pull, "cache_root", lambda: pytest.fail("invalid repo reached the cache"))
    with pytest.raises(ValueError, match="owner/name"):
        pull.blobs_dir(repo)
    assert calls == []


def test_invalid_status_and_cancel_names_never_touch_the_cache(local, monkeypatch):
    make, _, _ = local
    client = make()
    monkeypatch.setattr(pull, "cache_root", lambda: pytest.fail("invalid repo reached the cache"))
    for method in (client.get, client.delete):
        assert method("/api/pull/owner/na--me").status_code == 400


@pytest.mark.parametrize("repo", ["a/b", "Owner/Model.v1_2", "x" * 96 + "/" + "y" * 96])
def test_valid_engine_repo_components_remain_accepted(tmp_path, monkeypatch, repo):
    monkeypatch.setattr(pull, "cache_root", lambda: tmp_path)
    assert pull.blobs_dir(repo) == tmp_path / ("models--" + repo.replace("/", "--")) / "blobs"


def test_unavailable_snapshot_is_a_retryable_http_error(local, monkeypatch):
    make, cat, calls = local

    def unavailable(repo):
        raise pull.SnapshotUnavailable("metadata unavailable")

    monkeypatch.setattr(pull, "_snapshot", unavailable)
    response = make().post("/api/pull", json={"repo": cat.entries[0].id})
    assert response.status_code == 502 and response.json()["detail"] == "metadata unavailable"
    assert calls == []  # a first start with no hub stays a 502, and no job is published


def test_the_hub_round_trip_never_holds_the_engine_gate(local, monkeypatch):
    make, cat, _ = local
    client = make()
    gate = client.app.state.gate
    repo = cat.entries[0].id
    hub, started = [], []
    # pull._snapshot is what the route's own call reaches (Downloads.resolve looks it up at call time)
    monkeypatch.setattr(pull, "_snapshot", lambda r: hub.append((r, gate.holder)) or (SHA, 100))
    monkeypatch.setattr(pull.Downloads, "start",
                        lambda self, r, **kw: started.append((r, gate.holder, kw)) or pull.Progress(r))
    assert client.post("/api/pull", json={"repo": repo}).status_code == 200
    assert hub == [(repo, None)]  # the PR head: no route call, the hub was asked inside start under the gate
    assert [(r, holder, kw["resolved"]) for r, holder, kw in started] == [(repo, "a download's start", (SHA, 100))]
    assert gate.holder is None


def test_refused_pulls_never_reach_the_hub(local, monkeypatch):
    make, cat, calls = local
    client = make()
    monkeypatch.setattr(pull, "_snapshot", lambda repo: pytest.fail("a refused pull reached the hub"))
    assert client.post("/api/pull", json={"repo": "unlisted/checkpoint"}).status_code == 403
    client.app.state.gate.take("a comparison of configurations")
    try:
        response = client.post("/api/pull", json={"repo": cat.entries[0].id})
        assert response.status_code == 409 and "comparison" in response.json()["detail"]
    finally:
        client.app.state.gate.give()
    assert calls == []


def test_a_start_given_the_resolved_snapshot_asks_no_hub(downloader):
    dl, _, asked, started = downloader
    job = dl.start("org/name", resolved=("b" * 40, 50))
    assert asked == [] and job.revision == "b" * 40 and job.total_bytes == 50 and len(started) == 1


@pytest.fixture
def downloader(tmp_path, monkeypatch):
    metadata = SimpleNamespace(sha=SHA, siblings=[SimpleNamespace(size=100)])
    asked, started = [], []
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info",
                        lambda self, repo, **kw: asked.append((repo, kw)) or metadata)
    monkeypatch.setattr(pull, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(pull, "free_bytes", lambda: 10 * 1024**3)
    monkeypatch.setattr(pull.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(pull.subprocess, "Popen", lambda argv, **kw: started.append(argv) or SimpleNamespace())
    return pull.Downloads(), metadata, asked, started


def test_start_requires_pre_resolved_snapshot(downloader):
    dl, _, asked, started = downloader
    with pytest.raises(TypeError):
        dl.start("org/name")  # type: ignore[call-arg]
    assert asked == [] and started == []


def test_resolved_commit_and_its_size_are_used_by_the_child(downloader, monkeypatch):
    dl, metadata, asked, started = downloader
    resolved = dl.resolve("org/name")
    job = dl.start("org/name", resolved=resolved, total_bytes=1)
    assert asked and asked[0][1]["files_metadata"] is True
    assert job.total_bytes == 100
    assert getattr(job, "revision", None) == SHA
    metadata.sha = "b" * 40
    captured = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: captured.append((repo, kw)) or "snapshot")
    monkeypatch.setattr(pull.sys, "argv", ["-c", *started[0][3:]])
    exec(compile(started[0][2], "download-child", "exec"), {})  # noqa: S102
    assert captured == [("org/name", {"revision": SHA})]
    # Running job wins even when a concurrent caller supplies a different resolved revision.
    assert dl.start("org/name", resolved=("b" * 40, 200)) is job
    assert job.revision == SHA
    assert len(asked) == len(started) == 1


@pytest.mark.parametrize("sha,sizes", [(None, [100]), ("main", [100]), ("../bad", [100]),
                                       (SHA, [None]), (SHA, [-1])])
def test_unresolved_or_incomplete_snapshot_never_starts(downloader, sha, sizes):
    dl, metadata, _, started = downloader
    metadata.sha, metadata.siblings = sha, [SimpleNamespace(size=n) for n in sizes]
    with pytest.raises(pull.SnapshotUnavailable):
        dl.resolve("org/name")
    assert started == [] and dl.list() == []


def test_pinned_size_cannot_bypass_the_room_check(downloader, monkeypatch):
    dl, metadata, _, started = downloader
    metadata.siblings[0].size = 12 * 1024**3
    resolved = dl.resolve("org/name")
    with pytest.raises(pull.NoRoom):
        dl.start("org/name", resolved=resolved, total_bytes=1)
    assert started == [] and dl.list() == []


def _real_pull_client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(pull, "cache_root", lambda: tmp_path)
    monkeypatch.setattr(pull, "free_bytes", lambda: 10 * 1024**3)
    monkeypatch.setattr(pull.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: None))
    started = []

    class FakeProc:
        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(pull.subprocess, "Popen", lambda argv, **kw: started.append(argv) or FakeProc())
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    s = settings.Settings(remote=True, engine_url="http://127.0.0.1:9")
    return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat)), cat, started


def test_running_pull_returns_without_hub_round_trip(tmp_path, monkeypatch):
    client, cat, started = _real_pull_client(tmp_path, monkeypatch)
    repo = cat.entries[0].id
    monkeypatch.setattr(pull, "_snapshot", lambda r: (SHA, 100))
    first = client.post("/api/pull", json={"repo": repo})
    assert first.status_code == 200 and first.json()["revision"] == SHA and len(started) == 1
    monkeypatch.setattr(pull, "_snapshot", lambda r: pytest.fail("already-running pull should not query the hub"))
    second = client.post("/api/pull", json={"repo": repo})
    assert second.status_code == 200 and second.json()["revision"] == SHA and len(started) == 1


def test_stale_resolve_after_cancel_and_restart_is_refused(tmp_path, monkeypatch):
    client, cat, started = _real_pull_client(tmp_path, monkeypatch)
    repo = cat.entries[0].id
    owner, name = repo.split("/")
    intervened = [False]

    def resolve_with_intervening_cancel(r):
        if not intervened[0]:
            intervened[0] = True
            # Another caller starts and cancels a download while this request is outside the gate.
            assert client.post("/api/pull", json={"repo": r}).status_code == 200
            assert client.delete(f"/api/pull/{owner}/{name}").status_code == 200
            return (SHA, 100)
        return ("b" * 40, 100)

    monkeypatch.setattr(pull, "_snapshot", resolve_with_intervening_cancel)
    response = client.post("/api/pull", json={"repo": repo})
    assert response.status_code == 502 and "changed while resolving" in response.json()["detail"]
    assert len(started) == 1  # only the intervening attempt started; stale SHA was never launched


def test_catalog_rechecked_atomically_on_second_gate_hold(local, monkeypatch):
    make, cat, calls = local
    client = make()
    repo = cat.entries[0].id
    allowed = [True]
    monkeypatch.setattr(cat, "allows_pull", lambda r: allowed[0])

    def revoke_during_resolve(r):
        allowed[0] = False
        return (SHA, 100)

    monkeypatch.setattr(pull, "_snapshot", revoke_during_resolve)
    response = client.post("/api/pull", json={"repo": repo})
    assert response.status_code == 403 and calls == []
