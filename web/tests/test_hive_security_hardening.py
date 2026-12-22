"""Regression tests for Hive registry caps/host checks, recipe quoting, target matching, and daemon serialization."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from test_myelin_hive import PUB_A, SEED_A, FakeCrypto, _genome, _signed

from tensorfold_web import myelin_hive, myelin_hive_daemon, recipes
from tensorfold_web.myelin_hive import MyelinHive, signing_message
from tensorfold_web.myelin_hive_match import target_matches_live
from tensorfold_web.myelin_hive_registry import (
    MAX_GENOME_BODY_BYTES,
    MAX_VOTE_BODY_BYTES,
    HiveRegistryStore,
    _body,
    _BodyTooLarge,
    create_registry_app,
    is_loopback_host,
    main,
    validate_bind_host,
)


def test_registry_streaming_body_cap_rejects_oversized_before_buffering() -> None:
    class OversizedChunk:
        def __init__(self, size: int) -> None:
            self._size = size

        def __len__(self) -> int:
            return self._size

        def __radd__(self, _other: object) -> Any:
            raise AssertionError("registry _body concatenated an oversized chunk past max_bytes")

    class FakeStreamRequest:
        def __init__(self, chunks: list[Any], headers: dict[str, str] | None = None) -> None:
            self._chunks = chunks
            self.headers = headers or {}
            self.scope: dict[str, Any] = {"type": "http", "headers": []}
            self.yielded = 0

        async def stream(self):
            for chunk in self._chunks:
                self.yielded += 1
                yield chunk

    for cap in (MAX_VOTE_BODY_BYTES, MAX_GENOME_BODY_BYTES):
        req = FakeStreamRequest([b"a" * 64, OversizedChunk(cap - 63), b"never-read"])
        with pytest.raises(_BodyTooLarge):
            asyncio.run(_body(req, cap))
        assert req.yielded == 2

    # HTTP routes reject oversized bodies with 413 even when Content-Length is spoofed small.
    client = TestClient(create_registry_app(None, [PUB_A], FakeCrypto), raise_server_exceptions=False)
    big_genome = b'{"x":"' + b"a" * (MAX_GENOME_BODY_BYTES + 64) + b'"}'
    big_vote = b'{"x":"' + b"a" * (MAX_VOTE_BODY_BYTES + 64) + b'"}'
    for path, payload in (("/v1/genomes", big_genome), ("/v1/votes", big_vote)):
        r = client.post(path, content=iter([payload[:1024], payload[1024:]]),
                        headers={"content-type": "application/json", "content-length": "16"})
        assert r.status_code == 413 and r.json()["ok"] is False


def test_registry_rejects_non_finite_json_and_overflow_with_400() -> None:
    client = TestClient(create_registry_app(None, [PUB_A], FakeCrypto), raise_server_exceptions=False)
    for path in ("/v1/genomes", "/v1/votes"):
        for raw in (b'{"gain_pct": NaN}', b'{"gain_pct": Infinity}', b'{"gain_pct": -Infinity}', b'{"gain_pct": 1e400}'):
            r = client.post(path, content=raw, headers={"content-type": "application/json"})
            assert r.status_code == 400 and r.json()["ok"] is False, (path, raw)

    store = HiveRegistryStore(None, [PUB_A], FakeCrypto)
    code, body = store.vote({
        "genome_id": "abc123def456789012345678",
        "code_sha256": "a" * 64,
        "chip_norm": 10 ** 400,
        "gain_pct": 5.0,
        "voter_pubkey": PUB_A,
        "signature": "00" * 64,
    })
    assert code == 400 and body["ok"] is False


def test_registry_refuses_non_loopback_host_without_explicit_opt_in() -> None:
    for ok_host in ("127.0.0.1", "localhost", "::1", "[::1]"):
        assert is_loopback_host(ok_host)
        assert validate_bind_host(ok_host) == ok_host
    for bad_host in ("0.0.0.0", "::", "192.0.2.10", "hive.example.org"):
        assert not is_loopback_host(bad_host)
        with pytest.raises(ValueError, match="allow-non-loopback"):
            validate_bind_host(bad_host)
        assert validate_bind_host(bad_host, allow_non_loopback=True) == bad_host
    with pytest.raises(SystemExit) as exc:
        main(["--host", "0.0.0.0"])
    assert exc.value.code == 2


@pytest.mark.parametrize("evil_model", [
    "m\nDISABLE_TELEMETRY=false",
    "m\nBase URL   http://evil.test/v1",
    'm", "evil": true, "x": "',
    "m\n  base_url: http://evil.test/v1",
    "m $(id)",
    "m # trailing comment",
])
def test_recipes_quote_model_against_injection(evil_model: str) -> None:
    ctx = recipes.Ctx(base="http://127.0.0.1:8080", key="tf-k", model=evil_model)

    anything = recipes.SNIPPETS["anythingllm"](ctx)
    assert not any(ln == "DISABLE_TELEMETRY=false" for ln in anything.splitlines())
    assert f"GENERIC_OPEN_AI_MODEL_PREF={json.dumps(evil_model)}" in anything

    jan = recipes.SNIPPETS["jan"](ctx)
    assert len(jan.splitlines()) == 4
    assert f"Model      {json.dumps(evil_model)}" in jan

    cline = recipes.SNIPPETS["cline"](ctx)
    assert len(cline.splitlines()) == 5
    assert f"Model ID         {json.dumps(evil_model)}" in cline

    openclaw = recipes.SNIPPETS["openclaw"](ctx)
    assert f"primary: {json.dumps('tensorfold/' + evil_model)}" in openclaw
    assert f"id: {json.dumps(evil_model)}" in openclaw

    hermes = recipes.SNIPPETS["hermes"](ctx)
    assert not any(ln.strip() == "base_url: http://evil.test/v1" for ln in hermes.splitlines())
    assert f"default: {json.dumps(evil_model)}" in hermes


def test_recipes_quote_yaml_reserved_model_in_hermes_and_openclaw() -> None:
    for word in ("true", "false", "null", "yes", "my-model:", "qwen:"):
        ctx = recipes.Ctx(base="http://127.0.0.1:8080", key="tf-k", model=word)
        assert f"default: {json.dumps(word)}" in recipes.SNIPPETS["hermes"](ctx)
        assert f"id: {json.dumps(word)}" in recipes.SNIPPETS["openclaw"](ctx)
    assert recipes._yaml("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080/v1"


def test_target_matching_enforces_arch_role_sk_and_output_f32() -> None:
    g = _genome()
    shape = {
        "id": 7, "role": "mlp_gate_up", "n": 34816, "k": 5120, "bits": 4, "group": 64,
        "sk": 1, "phase": "decode", "external_sums": True, "output_f32": False,
    }
    live = {"chip": "Apple M5 Max", "backend": "metal4", "arch": "qwen3_5", "shapes": [shape]}
    assert target_matches_live(g, live) == ("matmul", 7)

    # Matching via live status["model"] name prefix works, while a different model/arch fails closed.
    assert target_matches_live(g, {k: v for k, v in live.items() if k != "arch"} | {"model": "Qwen/Qwen3.5-27B"}) == ("matmul", 7)
    assert target_matches_live(g, {**live, "arch": "gemma4"}) is None
    assert target_matches_live(g, {k: v for k, v in live.items() if k != "arch"} | {"model": "google/gemma-4-26b"}) is None
    assert target_matches_live(g, {k: v for k, v in live.items() if k != "arch"}) is None
    assert target_matches_live(g, {**live, "arch": "unknown"}) is None

    # Cross-role, split-K, and output_f32 mismatches fail closed.
    assert target_matches_live(g, {**live, "shapes": [{**shape, "role": "qkv"}]}) is None
    assert target_matches_live(g, {**live, "shapes": [{k: v for k, v in shape.items() if k != "role"}]}) is None
    assert target_matches_live(g, {**live, "shapes": [{**shape, "sk": 4}]}) is None
    assert target_matches_live(g, {**live, "shapes": [{**shape, "output_f32": True}]}) is None

    g_f32 = _genome()
    g_f32["target"]["output_f32"] = True
    assert target_matches_live(g_f32, live) is None
    assert target_matches_live(g_f32, {**live, "shapes": [{**shape, "output_f32": True}]}) == ("matmul", 7)


def test_daemon_serializes_concurrent_ticks_and_rechecks_idle_before_install(monkeypatch) -> None:
    genome = _signed(SEED_A)
    load_state = {"running": 0, "waiting": 0}
    installs: list[str] = []
    in_install = threading.Event()
    release_install = threading.Event()
    load_calls = {"count": 0}
    busy_on_second_load = {"enabled": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/myelin/status":
            return httpx.Response(200, json={
                "enabled": True, "chip": "Apple M5 Max", "backend": "metal4", "arch": "qwen3_5",
                "shapes": [{"id": 3, "role": "mlp_gate_up", "n": 34816, "k": 5120, "bits": 4, "group": 64,
                            "sk": 1, "phase": "decode", "external_sums": True, "output_f32": False}],
            })
        if request.url.path == "/v1/load":
            load_calls["count"] += 1
            if busy_on_second_load["enabled"] and load_calls["count"] >= 2:
                return httpx.Response(200, json={"running": 1, "waiting": 0})
            return httpx.Response(200, json=load_state)
        if request.url.path == "/v1/myelin/install":
            in_install.set()
            assert release_install.wait(timeout=5.0)
            installs.append(str(json.loads(request.content).get("label")))
            return httpx.Response(200, json={
                "ok": True, "installed": True, "outcome": "installed", "tx_id": 1,
                "target": "mlp_gate_up", "bit_exact": True, "compile_ms": 10.0, "total_ms": 50.0,
                "baseline_us": 100.0, "candidate_us": 90.0, "gain_pct": 10.0,
            })
        return httpx.Response(404)

    real_client = httpx.Client
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(myelin_hive.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(myelin_hive_daemon.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(myelin_hive.httpx, "get", lambda url, **kw: real_client(transport=transport).get(url))

    with tempfile.TemporaryDirectory() as tmp:
        hive = MyelinHive(Path(tmp) / "hive.json", lambda: "http://127.0.0.1:18080", lambda: None,
                          enabled=lambda: True, publishers=lambda: [PUB_A], crypto=FakeCrypto)
        hive.configure({"auto_pull": True, "auto_activate_verified": True})
        hive.stop_daemon()
        assert hive.ingest_pckg(genome)[0] is True

        # Mid-tick busy transition: /v1/load is idle at tick start, busy right before install -> never installs.
        busy_on_second_load["enabled"] = True
        res_busy = hive.run_daemon_tick()
        assert res_busy["ok"] is True and res_busy["idle"] is False and installs == []
        assert hive._daemon._attempted == set()

        # Concurrent ticks serialize: only one install executes for the same genome.
        busy_on_second_load["enabled"] = False
        results: list[dict[str, Any]] = []
        t1 = threading.Thread(target=lambda: results.append(hive.run_daemon_tick()))
        t2 = threading.Thread(target=lambda: results.append(hive.run_daemon_tick()))
        t1.start()
        assert in_install.wait(timeout=5.0)
        t2.start()
        release_install.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert len(installs) == 1
        assert sorted(len(r["auto_activated"]) for r in results) == [0, 1]


def test_target_matching_handles_day0_metal_hf_class_names() -> None:
    shape = {
        "id": 7, "role": "mlp_gate_up", "n": 34816, "k": 5120, "bits": 4, "group": 64,
        "sk": 1, "phase": "decode", "external_sums": True, "output_f32": False,
    }
    base_live = {"chip": "Apple M5 Max", "backend": "metal4", "shapes": [shape]}

    for model_name, tgt_arch in (
        ("LlamaForCausalLM", "llama"),
        ("MistralForCausalLM", "mistral"),
        ("Qwen3_5ForConditionalGeneration", "qwen3_5"),
        ("Gemma4ForConditionalGeneration", "gemma4"),
        ("DeepseekV3ForCausalLM", "deepseek_v3"),
        ("Qwen3MoeForCausalLM", "qwen3_moe"),
    ):
        g = _genome()
        g["target"]["arch"] = tgt_arch
        assert target_matches_live(g, {**base_live, "model": model_name}) == ("matmul", 7), (model_name, tgt_arch)

    for model_name, tgt_arch in (
        ("Llama4ForConditionalGeneration", "llama"),
        ("Qwen3_5ForConditionalGeneration", "qwen3"),
        ("Gemma4ForConditionalGeneration", "gemma3"),
        ("Qwen3MoeForCausalLM", "qwen3"),
        ("Qwen/Qwen3.5-27B", "qwen3"),
        ("Qwen/Qwen3-MoE-30B", "qwen3"),
        ("my-local-model", "qwen3_5_text"),
    ):
        g = _genome()
        g["target"]["arch"] = tgt_arch
        assert target_matches_live(g, {**base_live, "model": model_name}) is None, (model_name, tgt_arch)


def test_graph_enrichment_matches_custom_dir_model_in_status_verify_and_daemon(monkeypatch) -> None:
    genome = _genome()
    genome["target"]["arch"] = "qwen3_5_text"
    genome["publisher_pubkey"] = PUB_A
    genome["signature"] = FakeCrypto.sign(SEED_A, signing_message(genome)).hex()
    gid = str(genome["genome_id"])
    graph_resp: dict[str, Any] = {"status": 200, "json": {"valid": True, "model_type": "qwen3_5_text"}}
    installs: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/myelin/status":
            return httpx.Response(200, json={
                "enabled": True, "chip": "Apple M5 Max", "model": "my-local-model",
                "shapes": [{"id": 3, "role": "mlp_gate_up", "n": 34816, "k": 5120, "bits": 4, "group": 64,
                            "sk": 1, "phase": "decode", "external_sums": True, "output_f32": False}],
            })
        if request.url.path == "/v1/myelin/graph":
            return httpx.Response(graph_resp["status"], json=graph_resp["json"])
        if request.url.path == "/v1/load":
            return httpx.Response(200, json={"running": 0, "waiting": 0})
        if request.url.path == "/v1/myelin/install":
            installs.append(str(json.loads(request.content).get("label")))
            return httpx.Response(200, json={
                "ok": True, "installed": True, "outcome": "installed", "tx_id": 2,
                "target": "mlp_gate_up", "bit_exact": True, "compile_ms": 10.0, "total_ms": 40.0,
                "baseline_us": 100.0, "candidate_us": 90.0, "gain_pct": 10.0,
            })
        return httpx.Response(404)

    real_client = httpx.Client
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(myelin_hive.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(myelin_hive_daemon.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(myelin_hive.httpx, "get", lambda url, **kw: real_client(transport=transport).get(url))

    with tempfile.TemporaryDirectory() as tmp:
        hive = MyelinHive(Path(tmp) / "hive.json", lambda: "http://127.0.0.1:18080", lambda: None,
                          enabled=lambda: True, publishers=lambda: [PUB_A], crypto=FakeCrypto)
        hive.configure({"auto_pull": True, "auto_activate_verified": True})
        hive.stop_daemon()
        assert hive.ingest_pckg(genome)[0] is True

        # Valid /v1/myelin/graph enriches status(), verify_and_activate(), and daemon tick().
        st = hive.status()
        assert st["matched_genomes"] == 1 and st["genomes"][0]["matches_live"] is True
        act = hive.verify_and_activate(gid)
        assert act["ok"] is True and act["verification"]["installed"] is True
        tick = hive.run_daemon_tick()
        assert tick["ok"] is True and tick["auto_activated"] == [gid]
        assert "qwen3_5_text" in hive.status()["daemon"]["last_model_key"]
        assert len(installs) == 2

        # Invalid or missing /v1/myelin/graph fails closed on opaque folder name.
        graph_resp["json"] = {"valid": False, "model_type": "qwen3_5_text"}
        assert hive.status()["matched_genomes"] == 0
        assert hive.verify_and_activate(gid)["ok"] is False
        graph_resp["status"] = 404
        assert hive.status()["matched_genomes"] == 0
