"""HTTP route tests for live hardware capacity estimator endpoints in TensorFold Web."""

from __future__ import annotations

import types

from fastapi.testclient import TestClient
from server_fixtures import _client, _mock

from tensorfold_web import hardware_estimator, server_http, server_system
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

GIB = 1024**3


def _app_client(tmp_path, monkeypatch, *, token: str | None = None):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    app = create_app(settings=s, engine=Engine(s), catalog=cat, token=token)
    return TestClient(app)


def test_hardware_estimator_presets_endpoint_returns_authentic_presets(tmp_path, monkeypatch):
    client = _app_client(tmp_path, monkeypatch)
    r = client.get("/api/hardware/estimator/presets")
    assert r.status_code == 200
    body = r.json()
    preset_ids = [p["id"] for p in body["presets"]]
    assert "apple-laptop-16gb" in preset_ids
    assert "rtx-4090-24gb" in preset_ids
    assert "dgx-spark-2x-256gb" in preset_ids
    assert "radeon-32gb-rocm" in preset_ids
    assert len(preset_ids) == len(hardware_estimator.HARDWARE_PRESETS)
    assert body["default_context_tokens"] == hardware_estimator.DEFAULT_CONTEXT_TOKENS
    assert body["vulkan_max_context"] == hardware_estimator.VULKAN_MAX_CONTEXT
    assert set(body["backends"]) == hardware_estimator.SUPPORTED_BACKENDS


def test_hardware_estimator_get_supports_presets_custom_queries_and_validation(tmp_path, monkeypatch):
    client = _app_client(tmp_path, monkeypatch)

    preset = client.get("/api/hardware/estimator", params={"preset_id": "apple-laptop-16gb", "context_tokens": 8192})
    assert preset.status_code == 200
    data = preset.json()
    assert data["hardware"]["preset_id"] == "apple-laptop-16gb"
    assert data["hardware"]["backend"] == "metal"
    assert data["recommended"] is not None
    assert "--context 8192" in data["recommended"]["serve_command"]
    assert "TFQ" in data["recommended"]["quant_label"]

    hip = client.get("/api/hardware/estimator", params={"backend": "hip", "memory_gb": 32, "gpu_count": 2})
    assert hip.status_code == 200
    hip_data = hip.json()
    assert hip_data["hardware"]["backend"] == "hip"
    assert all(item["family"] != "gemma4" for item in hip_data["fitting"])

    vk = client.get("/api/hardware/estimator", params={"backend": "vulkan", "memory_gb": 16, "context_tokens": 16384})
    assert vk.status_code == 200
    vk_data = vk.json()
    assert vk_data["recommended"]["model_id"] == "mlx-community/Qwen3.5-2B-MLX-4bit"
    assert vk_data["recommended"]["effective_context_tokens"] == 8192
    assert vk_data["recommended"]["cost_basis"] == "native_state_lower_bound"

    assert client.get("/api/hardware/estimator", params={"preset_id": "apple-laptop-16gb", "backend": "cuda"}).status_code == 400
    assert client.get("/api/hardware/estimator", params={"backend": "cuda"}).status_code == 400
    assert client.get("/api/hardware/estimator", params={"preset_id": "no-such-preset"}).status_code == 400
    assert client.get("/api/hardware/estimator", params={"backend": "cuda", "memory_gb": "nan"}).status_code == 400
    assert client.get("/api/hardware/estimator", params={"backend": "cuda", "memory_gb": 24, "context_tokens": 64}).status_code == 400


def test_hardware_estimator_get_auto_detects_local_machine_across_backends(tmp_path, monkeypatch):
    client = _app_client(tmp_path, monkeypatch)

    fake_mac = types.SimpleNamespace(
        os="macOS", chip="Apple M5 Max", ram_bytes=128 * GIB, unified_memory=True, backend="mlx", gpus=[]
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_mac)
    r_mac = client.get("/api/hardware/estimator", params={"context_tokens": 8192})
    assert r_mac.status_code == 200
    assert r_mac.json()["hardware"]["backend"] == "metal"
    assert r_mac.json()["hardware"]["memory_per_gpu_gb"] == 128.0
    assert r_mac.json()["hardware"]["label"] == "Apple M5 Max"

    fake_cuda = types.SimpleNamespace(
        os="Linux", chip="x86_64", ram_bytes=128 * GIB, unified_memory=False, backend="cuda",
        gpus=[types.SimpleNamespace(name="RTX 4090", memory_bytes=24 * GIB),
              types.SimpleNamespace(name="RTX 4080", memory_bytes=16 * GIB)],
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_cuda)
    r_cuda = client.get("/api/hardware/estimator")
    assert r_cuda.status_code == 200
    assert r_cuda.json()["hardware"]["backend"] == "cuda"
    assert r_cuda.json()["hardware"]["gpu_count"] == 2
    assert r_cuda.json()["hardware"]["memory_per_gpu_gb"] == 16.0

    fake_gb10 = types.SimpleNamespace(
        os="Linux", chip="NVIDIA GB10", ram_bytes=128 * GIB, unified_memory=True, backend="cuda",
        gpus=[types.SimpleNamespace(name="NVIDIA GB10", memory_bytes=None)],
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_gb10)
    r_gb10 = client.get("/api/hardware/estimator")
    assert r_gb10.status_code == 200
    assert r_gb10.json()["hardware"]["backend"] == "cuda"
    assert r_gb10.json()["hardware"]["unified_memory"] is True
    assert r_gb10.json()["hardware"]["memory_per_gpu_gb"] == 128.0

    fake_hip = types.SimpleNamespace(
        os="Linux", chip="x86_64", ram_bytes=64 * GIB, unified_memory=False, backend="hip",
        gpus=[types.SimpleNamespace(name="Radeon Pro", memory_bytes=32 * GIB)],
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_hip)
    r_hip = client.get("/api/hardware/estimator")
    assert r_hip.status_code == 200
    assert r_hip.json()["hardware"]["backend"] == "hip"
    assert all(item["family"] != "gemma4" for item in r_hip.json()["fitting"])

    fake_cpu = types.SimpleNamespace(
        os="Linux", chip="Generic x86_64", ram_bytes=16 * GIB, unified_memory=False, backend="none", gpus=[]
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_cpu)
    r_cpu = client.get("/api/hardware/estimator")
    assert r_cpu.status_code == 200
    cpu_data = r_cpu.json()
    assert cpu_data["hardware"]["backend"] == "cpu"
    assert cpu_data["recommended"]["model_id"] == "mlx-community/Qwen3.5-2B-MLX-4bit"
    assert cpu_data["recommended"]["cost_basis"] == "native_formula"

    fake_unknown_vram = types.SimpleNamespace(
        os="Linux", chip="x86_64", ram_bytes=64 * GIB, unified_memory=False, backend="cuda",
        gpus=[types.SimpleNamespace(name="Unknown GPU", memory_bytes=None)],
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_unknown_vram)
    assert client.get("/api/hardware/estimator").status_code == 409

    fake_partial_vram = types.SimpleNamespace(
        os="Linux", chip="x86_64", ram_bytes=64 * GIB, unified_memory=False, backend="cuda",
        gpus=[types.SimpleNamespace(name="RTX 4090", memory_bytes=24 * GIB),
              types.SimpleNamespace(name="Unknown GPU", memory_bytes=None)],
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_partial_vram)
    assert client.get("/api/hardware/estimator").status_code == 409

    fake_zero_ram = types.SimpleNamespace(
        os="Linux", chip="x86_64", ram_bytes=0, unified_memory=False, backend="none", gpus=[]
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_zero_ram)
    assert client.get("/api/hardware/estimator").status_code == 409


def test_hardware_estimator_get_auto_detects_vulkan_and_fails_closed_on_incomplete_vram(tmp_path, monkeypatch):
    client = _app_client(tmp_path, monkeypatch)

    fake_vk_complete = types.SimpleNamespace(
        os="Linux", chip="x86_64", ram_bytes=64 * GIB, unified_memory=False, backend="vulkan",
        gpus=[
            types.SimpleNamespace(name="Vulkan Card A", memory_bytes=24 * GIB),
            types.SimpleNamespace(name="Vulkan Card B", memory_bytes=16 * GIB),
        ],
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_vk_complete)
    r_ok = client.get("/api/hardware/estimator", params={"context_tokens": 16384})
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["hardware"]["backend"] == "vulkan"
    assert data["hardware"]["memory_per_gpu_gb"] == 16.0
    assert data["hardware"]["label"] == "Vulkan Card B"
    assert data["recommended"]["model_id"] == "mlx-community/Qwen3.5-2B-MLX-4bit"
    assert data["recommended"]["effective_context_tokens"] == 8192
    assert data["recommended"]["cost_basis"] == "native_state_lower_bound"

    fake_vk_unknown = types.SimpleNamespace(
        os="Linux", chip="x86_64", ram_bytes=64 * GIB, unified_memory=False, backend="vulkan",
        gpus=[types.SimpleNamespace(name="Unknown Vulkan GPU", memory_bytes=None)],
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_vk_unknown)
    assert client.get("/api/hardware/estimator").status_code == 409

    fake_vk_partial = types.SimpleNamespace(
        os="Linux", chip="x86_64", ram_bytes=64 * GIB, unified_memory=False, backend="vulkan",
        gpus=[
            types.SimpleNamespace(name="Unknown First GPU", memory_bytes=None),
            types.SimpleNamespace(name="Known Second GPU", memory_bytes=16 * GIB),
        ],
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_vk_partial)
    assert client.get("/api/hardware/estimator").status_code == 409

    fake_vk_unified_ok = types.SimpleNamespace(
        os="Linux", chip="Unified APU", ram_bytes=32 * GIB, unified_memory=True, backend="vulkan", gpus=[]
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_vk_unified_ok)
    r_uni = client.get("/api/hardware/estimator")
    assert r_uni.status_code == 200
    assert r_uni.json()["hardware"]["backend"] == "vulkan"
    assert r_uni.json()["hardware"]["memory_per_gpu_gb"] == 32.0

    fake_vk_unified_unknown = types.SimpleNamespace(
        os="Linux", chip="Unified APU", ram_bytes=0, unified_memory=True, backend="vulkan", gpus=[]
    )
    monkeypatch.setattr(server_system, "detect", lambda: fake_vk_unified_unknown)
    assert client.get("/api/hardware/estimator").status_code == 409


def test_hardware_estimator_post_enforces_iterative_json_depth_numeric_and_size_bounds(tmp_path, monkeypatch):
    client = _app_client(tmp_path, monkeypatch)

    ok_preset = client.post("/api/hardware/estimator", json={"preset_id": "rtx-5090-32gb", "context_tokens": 16384})
    assert ok_preset.status_code == 200
    assert ok_preset.json()["hardware"]["backend"] == "cuda"
    assert ok_preset.json()["hardware"]["memory_per_gpu_gb"] == 32.0

    escaped_ok = '{"backend": "cuda", "memory_gb": 24, "label": "ok\\"' + ("[" * 25) + '"}'
    r_esc = client.post("/api/hardware/estimator", content=escaped_ok, headers={"content-type": "application/json"})
    assert r_esc.status_code == 200
    assert "[" * 25 in r_esc.json()["hardware"]["label"]

    custom_cpu = {
        "backend": "cpu",
        "memory_gb": 5.5,
        "context_tokens": 32768,
        "catalog": [{
            "model_id": "mlx-community/Qwen3.5-2B-MLX-4bit",
            "revision": "93760be4f1f69842a46bc13dbdc0f19e291392a3",
            "family": "qwen3_5",
            "resident_gb": 1.6,
            "bytes_per_token": 1,
            "max_context": 32768,
            "backends": ["cpu"],
        }],
    }
    r_custom = client.post("/api/hardware/estimator", json=custom_cpu)
    assert r_custom.status_code == 200
    item = r_custom.json()["ranked"][0]
    assert item["cost_basis"] == "native_formula"
    assert item["context_kv_gb"] == 0.375
    assert item["fit_level"] == "needs_more_memory"

    too_deep = "[" * 25 + "1" + "]" * 25
    assert client.post("/api/hardware/estimator", content=too_deep, headers={"content-type": "application/json"}).status_code == 400
    assert client.post("/api/hardware/estimator", content='{"backend": "cuda", "memory_gb": NaN}', headers={"content-type": "application/json"}).status_code == 400
    assert client.post("/api/hardware/estimator", content='{"backend": "cuda", "memory_gb": ' + ("9" * 500) + "}", headers={"content-type": "application/json"}).status_code == 400
    assert client.post("/api/hardware/estimator", content=b"\xff\xfe", headers={"content-type": "application/json"}).status_code == 400
    assert client.post("/api/hardware/estimator", content="[1, 2]", headers={"content-type": "application/json"}).status_code == 400

    oversized = b'{"backend":"cuda","memory_gb":24,"label":"' + (b"x" * (hardware_estimator.MAX_JSON_BYTES + 16)) + b'"}'
    assert client.post("/api/hardware/estimator", content=oversized, headers={"content-type": "application/json"}).status_code == 413


def test_hardware_estimator_routes_respect_origin_and_token_security_gates(tmp_path, monkeypatch):
    server, port = _mock()
    try:
        client, _ = _client(tmp_path, monkeypatch, port)
        cross_origin = {"origin": "https://attacker.example.com"}
        assert client.get("/api/hardware/estimator", params={"preset_id": "rtx-4090-24gb"}, headers=cross_origin).status_code == 403
        assert client.post("/api/hardware/estimator", json={"preset_id": "rtx-4090-24gb"}, headers=cross_origin).status_code == 403
    finally:
        server.shutdown()

    tok = "synthetic-test-token-value"
    authed = _app_client(tmp_path, monkeypatch, token=tok)
    assert authed.get("/api/hardware/estimator/presets").status_code == 401
    assert authed.get("/api/hardware/estimator", params={"preset_id": "rtx-4090-24gb"}).status_code == 401
    assert authed.post("/api/hardware/estimator", json={"preset_id": "rtx-4090-24gb"}).status_code == 401
    hdr = {server_http.TOKEN_HEADER: tok}
    assert authed.get("/api/hardware/estimator/presets", headers=hdr).status_code == 200
    assert authed.get("/api/hardware/estimator", params={"preset_id": "rtx-4090-24gb"}, headers=hdr).status_code == 200
    assert authed.post("/api/hardware/estimator", json={"preset_id": "rtx-4090-24gb"}, headers=hdr).status_code == 200


def test_hardware_estimator_routes_accept_and_validate_cuda_sm(tmp_path, monkeypatch):
    client = _app_client(tmp_path, monkeypatch)

    presets = client.get("/api/hardware/estimator/presets")
    assert presets.status_code == 200
    assert presets.json()["cuda_release_sms"] == [80, 86, 110, 120, 121]

    get_ok = client.get("/api/hardware/estimator", params={"backend": "cuda", "memory_gb": 48, "cuda_sm": 86})
    assert get_ok.status_code == 200
    assert get_ok.json()["hardware"]["cuda_sm"] == 86

    assert client.get("/api/hardware/estimator", params={"preset_id": "rtx-a6000-48gb", "cuda_sm": 86}).status_code == 400
    assert client.get("/api/hardware/estimator", params={"backend": "metal", "memory_gb": 64, "cuda_sm": 86}).status_code == 400

    post_ok = client.post("/api/hardware/estimator", json={"backend": "cuda", "memory_gb": 48, "cuda_sm": 86})
    assert post_ok.status_code == 200
    assert post_ok.json()["hardware"]["cuda_sm"] == 86

    post_bad = client.post("/api/hardware/estimator", json={"backend": "cuda", "memory_gb": 48, "cuda_sm": 69})
    assert post_bad.status_code == 400


def test_estimator_preset_rejects_custom_fields_for_both_methods(tmp_path, monkeypatch):
    client = _app_client(tmp_path, monkeypatch)
    url = "/api/hardware/estimator"
    for preset in ("apple-laptop-16gb", "rtx-a6000-48gb"):
        for field in ({"cuda_sm": 75}, {"backend": "cuda"}, {"memory_gb": 48}, {"gpu_count": 1}, {"unified_memory": False}):
            query = {"preset_id": preset, **field}
            get, post = client.get(url, params=query), client.post(url, json=query)
            assert get.status_code == post.status_code == 400
            assert get.json()["detail"] == post.json()["detail"]
