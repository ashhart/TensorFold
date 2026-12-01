"""Regression tests for Cluster Studio review hardening (loopback auth, native gating, SSH, SHA-256 sync, paths)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import cli as cli_mod
from tensorfold_web import cluster_ops, cluster_plan, cluster_rank, cluster_ssh
from tensorfold_web import slave as slave_mod
from tensorfold_web.cluster_studio import ClusterStudio
from tensorfold_web.slave import build_slave_server, create_slave_app


def _node(nid: str, name: str, role: str, ram_gb: int, *, home_dir: str, rdma: list[dict], models: list[dict] | None = None) -> dict:
    return {
        "id": nid,
        "name": name,
        "hostname": name,
        "home_dir": home_dir,
        "role": role,
        "online": True,
        "ping_ms": 0.2,
        "error": None,
        "enabled": True,
        "weight": 1.0,
        "color": "#3d6bff",
        "hardware": {
            "chip": "Apple M3 Ultra",
            "gpu_cores": 80,
            "ram_total_bytes": ram_gb * (1024**3),
            "memory_bandwidth_gbs": 800.0,
            "peak_tflops_fp16": 54.0,
        },
        "memory": {
            "total_bytes": ram_gb * (1024**3),
            "used_bytes": 16 * (1024**3),
            "available_bytes": (ram_gb - 16) * (1024**3),
            "pressure_pct": 4.0,
        },
        "gpu": {"util_pct": 0.0, "alloc_bytes": 0, "in_use_bytes": 0},
        "cpu": {"util_pct": 1.0, "load_1m": 0.5},
        "rdma": rdma,
        "network": [{"iface": "en0", "ip": "198.51.100.10", "kind": "lan"}],
        "models": models or [],
        "rank": {"state": "idle"},
    }


def _model_dir(root: Path, name: str = "GLM-5.3") -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(
        json.dumps({"model_type": "glm_moe_dsa", "num_hidden_layers": 78, "num_attention_heads": 64, "moe_intermediate_size": 2048, "intermediate_size": 12288, "vocab_size": 154880, "revision": "rev-abc"}),
        encoding="utf-8",
    )
    (d / "model-00001.safetensors").write_bytes(b"0123456789abcdef")
    return d


def test_loopback_slave_requires_token_and_blocks_cross_origin(tmp_path: Path):
    with pytest.raises(ValueError, match="token"):
        create_slave_app(token=None)
    with pytest.raises(ValueError, match="token"):
        build_slave_server(host="127.0.0.1", port=0, token=None)
    with pytest.raises(SystemExit):
        slave_mod.main(["--host", "127.0.0.1", "--port", "8091"])
    with pytest.raises(SystemExit):
        cli_mod.main(["--slave", "--host", "127.0.0.1", "--port", "8091"])

    app = create_slave_app(token="loopback-secret", rank_manager=cluster_rank.RankManager(tmp_path / "fa"))
    c = TestClient(app)
    assert c.post("/api/slave/rank/stop").status_code == 401
    assert c.post("/api/slave/rank/stop", headers={"X-TensorFold-Token": "loopback-secret", "Origin": "https://evil.example"}).status_code == 403
    assert c.post("/api/slave/rank/stop", headers={"X-TensorFold-Token": "loopback-secret", "Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert c.post("/api/slave/rank/stop", headers={"X-TensorFold-Token": "loopback-secret"}).status_code == 200

    srv, mgr = build_slave_server(host="127.0.0.1", port=0, token="loopback-secret", rank_manager=cluster_rank.RankManager(tmp_path / "std"))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        import httpx
        base = f"http://127.0.0.1:{port}"
        assert httpx.post(f"{base}/api/slave/rank/stop", trust_env=False).status_code == 401
        assert httpx.post(f"{base}/api/slave/rank/stop", headers={"X-TensorFold-Token": "loopback-secret", "Origin": "https://evil.example"}, trust_env=False).status_code == 403
        assert httpx.post(f"{base}/api/slave/rank/stop", headers={"X-TensorFold-Token": "loopback-secret"}, trust_env=False).status_code == 200
    finally:
        srv.shutdown()
        mgr.stop()
        srv.server_close()


def test_unsupported_native_plans_rejected_before_stopping_cluster(tmp_path: Path, monkeypatch):
    studio = ClusterStudio(state_dir=tmp_path / "state")
    md = _model_dir(tmp_path)
    nodes = [
        _node("master", "s1", "master", 512, home_dir="/Users/alice", rdma=[{"device": "rdma_en5", "iface": "en5", "state": "PORT_ACTIVE", "mtu": 4096, "speed_gbps": 80, "ip": "10.10.12.1", "subnet": "10.10.12.0/30", "peer_ip": "10.10.12.2"}]),
        _node("n2", "s2", "slave", 512, home_dir="/Users/bob", rdma=[{"device": "rdma_en5", "iface": "en5", "state": "PORT_ACTIVE", "mtu": 4096, "speed_gbps": 80, "ip": "10.10.12.2", "subnet": "10.10.12.0/30", "peer_ip": "10.10.12.1"}]),
        _node("n3", "s3", "slave", 512, home_dir="/Users/carol", rdma=[]),
        _node("n4", "s4", "slave", 512, home_dir="/Users/dave", rdma=[]),
    ]
    monkeypatch.setattr(studio, "state", lambda: {"nodes": nodes, "links": studio._build_mesh_links(nodes), "models": []})

    stops = 0

    def fail_if_stopped():
        nonlocal stops
        stops += 1
        return {"stopped": True}

    monkeypatch.setattr(studio, "stop_cluster", fail_if_stopped)

    # TP4, PP2, and weighted 2:1 splits must all be refused BEFORE stop_cluster() runs
    with pytest.raises(ValueError, match="Unsupported native cluster plan"):
        studio.deploy_cluster(model_path=str(md), mode="tp")
    with pytest.raises(ValueError, match="Unsupported native cluster plan"):
        studio.deploy_cluster(node_ids=["master", "n2"], model_path=str(md), mode="pp")
    with pytest.raises(ValueError, match="Unsupported native cluster plan"):
        studio.deploy_cluster(node_ids=["master", "n2"], model_path=str(md), mode="tp", custom_weights={"master": 2.0, "n2": 1.0})
    assert stops == 0

    # Equal 2-node TP2 is supported and resolves per-worker model paths
    p2 = studio.plan_cluster(node_ids=["master", "n2"], model_path=str(md), mode="auto")
    assert p2["native_supported"] is True and p2["unsupported_reasons"] == []
    assert p2["ranks"][0]["model_path"] == str(md)
    assert p2["ranks"][1]["model_path"].startswith("/Users/bob/")


def test_benchmark_binds_stored_key_to_default_origin_only(tmp_path: Path, monkeypatch):
    studio = ClusterStudio(state_dir=tmp_path / "state", get_api_key=lambda: "sk-stored-secret")
    captured: list[tuple[str, dict]] = []

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"id": "GLM-5.3"}]}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":10,"completion_tokens":4}}'
            yield "data: [DONE]"

    monkeypatch.setattr(cluster_ops.httpx, "get", lambda url, headers=None, **kw: (captured.append((url, dict(headers or {}))), _Resp())[1])
    monkeypatch.setattr(cluster_ops.httpx, "stream", lambda method, url, headers=None, **kw: (captured.append((url, dict(headers or {}))), _Resp())[1])

    def wait_done(job: dict) -> None:
        deadline = time.time() + 5.0
        while job["state"] == "running" and time.time() < deadline:
            time.sleep(0.02)
        assert job["state"] == "done", job.get("error")

    # 1. External override URL must NEVER receive the stored engine key
    job_ext = studio.run_benchmark(prompt_tokens=[64], decode_tokens=16, engine_url="http://198.51.100.50:8080")
    wait_done(job_ext)
    assert all("Authorization" not in hdrs for _, hdrs in captured)

    # 2. Explicit api_key over unencrypted non-loopback http:// is refused
    with pytest.raises(ValueError, match="unencrypted http://"):
        studio.run_benchmark(prompt_tokens=[64], engine_url="http://198.51.100.50:8080", api_key="sk-other")

    # 3. Explicit api_key over HTTPS external URL uses ONLY the explicit key
    captured.clear()
    job_https = studio.run_benchmark(prompt_tokens=[64], decode_tokens=16, engine_url="https://198.51.100.50:8443", api_key="sk-other")
    wait_done(job_https)
    assert captured and all(hdrs.get("Authorization") == "Bearer sk-other" for _, hdrs in captured)

    # 4. Default cluster origin attaches the stored engine key
    captured.clear()
    job_local = studio.run_benchmark(prompt_tokens=[64], decode_tokens=16)
    wait_done(job_local)
    assert captured and all(hdrs.get("Authorization") == "Bearer sk-stored-secret" for _, hdrs in captured)


def test_discover_is_passive_until_probed_and_enforces_strict_host_key(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    (ssh_dir / "config").write_text("Host prod-db\n  HostName 198.51.100.20\nHost worker-2\n  HostName 10.10.12.2\n", encoding="utf-8")
    studio = ClusterStudio(state_dir=tmp_path / "state")
    monkeypatch.setattr(cluster_ssh, "collect_local_telemetry", lambda *a, **kw: {"hostname": "master-mac", "rdma": []})

    calls: list[list[str]] = []
    monkeypatch.setattr(cluster_ssh.subprocess, "run", lambda cmd, *a, **kw: (calls.append(list(cmd)), subprocess.CompletedProcess(cmd, 0, stdout="worker-2\nApple M3 Ultra\n549755813888\n", stderr=""))[1])
    monkeypatch.setattr(cluster_ssh.httpx, "get", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected HTTP probe")))

    # Passive discovery must make ZERO SSH or HTTP calls
    passive = studio.discover_peers()
    assert {c["ssh_host"] for c in passive} == {"prod-db", "worker-2"}
    assert all(c["probed"] is False for c in passive)
    assert calls == []

    # Probing only worker-2 must never touch prod-db and must enforce StrictHostKeyChecking=yes
    monkeypatch.setattr(cluster_ssh.httpx, "get", lambda *a, **kw: type("R", (), {"status_code": 404})())
    probed = studio.discover_peers(probe_hosts=["worker-2"])
    by_host = {c["ssh_host"]: c for c in probed}
    assert by_host["worker-2"]["probed"] is True and by_host["worker-2"]["ssh_reachable"] is True
    assert by_host["prod-db"]["probed"] is False
    assert len(calls) == 1
    assert "StrictHostKeyChecking=yes" in calls[0]
    assert "StrictHostKeyChecking=accept-new" not in calls[0]
    assert "worker-2" in calls[0] and "prod-db" not in " ".join(calls[0])


def test_sync_verifies_sha256_on_equal_size_files_and_resolves_worker_paths(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    md = _model_dir(tmp_path / "models", "GLM-5.3")
    studio = ClusterStudio(state_dir=tmp_path / "state")
    studio.register_node(name="bob-mac", slave_url="https://10.10.12.2:8091", ssh_host="bob-mac", ssh_user="bob", token="tok-1")
    node_id = studio._data["nodes"][0]["id"]
    slave_tele = _node(node_id, "bob-mac", "slave", 512, home_dir="/Users/bob", rdma=[], models=[{"name": "GLM-5.3", "path": "/Volumes/FastSSD/GLM-5.3"}])
    monkeypatch.setattr(studio, "state", lambda: {"nodes": [slave_tele], "links": [], "models": []})

    assert cluster_plan.resolve_worker_model_path(slave_tele, str(md)) == "/Volumes/FastSSD/GLM-5.3"
    slave_no_copy = _node(node_id, "bob-mac", "slave", 512, home_dir="/Users/bob", rdma=[])
    assert cluster_plan.resolve_worker_model_path(slave_no_copy, str(md)) == "/Users/bob/models/GLM-5.3"

    # Remote reports same byte lengths as Master, but a DIFFERENT sha256 on model-00001.safetensors
    cfg_sha = hashlib.sha256((md / "config.json").read_bytes()).hexdigest()
    cfg_sz = (md / "config.json").stat().st_size
    transferred: list[str] = []

    def fake_run(cmd, *a, **kw):
        joined = " ".join(str(x) for x in cmd)
        assert "StrictHostKeyChecking=yes" in joined
        assert str(md) not in joined  # Never sends Master's path!
        assert "/Volumes/FastSSD/GLM-5.3" in joined
        if "p.iterdir()" in joined:
            payload = {"dir": "/Volumes/FastSSD/GLM-5.3", "files": {"config.json": {"size": cfg_sz, "sha256": cfg_sha}, "model-00001.safetensors": {"size": 16, "sha256": "0" * 64}}}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
        transferred.append(joined)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cluster_ssh.subprocess, "run", fake_run)
    res = studio.sync_model_to_slaves(str(md))
    job = res["jobs"][node_id]
    deadline = time.time() + 5.0
    while job["state"] == "running" and time.time() < deadline:
        time.sleep(0.02)
    assert job["state"] == "done", job.get("error")
    assert job["verified_sha256"] is True
    assert job["remote_path"] == "/Volumes/FastSSD/GLM-5.3"
    # Equal-size corrupt shard WAS repaired, while hash-matched config.json was skipped
    assert len(transferred) == 1
    assert "model-00001.safetensors" in transferred[0]
    assert hashlib.sha256(b"0123456789abcdef").hexdigest() in transferred[0]
