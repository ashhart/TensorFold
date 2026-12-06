"""Tests for TensorFold Myelin's Autonomous Self-Synthesizer loop and API."""

from __future__ import annotations

from typing import Self

import httpx
from fastapi.testclient import TestClient

from tensorfold_web.myelin_synth import (
    SelfSynthesizer,
    SynthConfig,
    compact_diff,
    load_is_idle,
    parse_synthesis_reply,
)
from tensorfold_web.server import create_app
from tensorfold_web.settings import Settings


def test_parse_synthesis_reply_extracts_hypothesis_label_and_metal() -> None:
    reply = (
        "HYPOTHESIS: Vectorize bf16 loads using bfloat4 for higher throughput\n"
        "LABEL: vec4_load_v1\n"
        "```metal\n"
        "#include <metal_stdlib>\n"
        "kernel void tf_lane_reg() {}\n"
        "```\n"
    )
    hyp, lbl, src = parse_synthesis_reply(reply)
    assert "bfloat4" in hyp
    assert lbl == "vec4_load_v1"
    assert src is not None and "tf_lane_reg" in src


def test_parse_synthesis_reply_handles_missing_code_block() -> None:
    hyp, lbl, src = parse_synthesis_reply("HYPOTHESIS: Idea only\nNo code here.")
    assert hyp == "Idea only"
    assert lbl == "SYNTH"
    assert src is None


def test_compact_diff_truncates_long_diffs() -> None:
    a = "\n".join(f"line_{i}" for i in range(40))
    b = "\n".join(f"mod_{i}" for i in range(40))
    diff = compact_diff(a, b, max_lines=10)
    assert "more diff lines" in diff


def test_target_picker_prioritizes_open_and_rotates_on_stagnation() -> None:
    s = SelfSynthesizer(lambda: "http://127.0.0.1:1", lambda: None)
    status = {
        "open_kernels": [{"id": 1, "kind": "mlp_xs", "calls": 64}, {"id": 2, "kind": "norm_xs", "calls": 64}],
        "shapes": [{"id": 1, "role": "mlp_gate_up", "calls": 64, "weight_mb": 40.0, "bw_pct": 80.0}],
    }
    first = s._pick_target(status, SynthConfig())
    assert first is not None and first[0] == "open" and first[1] == 1
    s._stagnation[("open", 1)] = 4
    second = s._pick_target(status, SynthConfig())
    assert second is not None and (second[0], second[1]) != ("open", 1)


def test_synth_http_routes_and_feedback_loop(home, monkeypatch) -> None:
    calls: list[str] = []

    class FakeResp:
        def __init__(self, data: dict, code: int = 200) -> None:
            self._data = data
            self.status_code = code

        def json(self) -> dict:
            return self._data

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=None)  # type: ignore[arg-type]

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args) -> None:
            pass

        def get(self, url: str, **kwargs) -> FakeResp:
            calls.append(f"GET {url}")
            if url.endswith("/v1/myelin/status"):
                return FakeResp({
                    "enabled": True, "mode": "myelin", "chip": "Apple M5 Max", "chip_gbs": 614, "chip_tflops": 48,
                    "open_kernels": [{"id": 1, "kind": "mlp_xs", "calls": 64}], "shapes": [],
                })
            if "/v1/myelin/source?open_id=1" in url:
                return FakeResp({
                    "id": 1, "role": "mlp_xs", "entry": "custom_kernel_q27_mlp_xs",
                    "active_us": 18.0, "baseline_us": 18.0, "active_tgem": 128, "active_occ": 1024,
                    "source": "kernel void custom_kernel_q27_mlp_xs() {}\n",
                })
            if url.endswith("/v1/models"):
                return FakeResp({"data": [{"id": "qwen3.8-27b"}]})
            return FakeResp({"running": 0, "waiting": 0})

        def post(self, url: str, **kwargs) -> FakeResp:
            calls.append(f"POST {url}")
            if url.endswith("/v1/chat/completions"):
                return FakeResp({
                    "choices": [{"message": {"content": (
                        "HYPOTHESIS: Unroll group reduction loop\n"
                        "LABEL: unroll_v1\n"
                        "```metal\nkernel void custom_kernel_q27_mlp_xs() { /* v2 */ }\n```"
                    )}}]
                })
            if url.endswith("/v1/myelin/install"):
                return FakeResp({
                    "ok": True, "installed": True, "outcome": "installed", "tx_id": 7,
                    "compile_ms": 42.5, "total_ms": 148.0, "baseline_us": 18.0, "candidate_us": 16.2,
                    "gain_pct": 10.0, "bit_exact": True, "max_abs_err": 0.0, "cand_tgem": 128, "cand_occ": 1024,
                    "code_sha256": "a" * 64, "compiler_log": "",
                })
            return FakeResp({})

    monkeypatch.setattr("tensorfold_web.myelin_synth.httpx.Client", FakeClient)
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080"), token=None)
    client = TestClient(app, client=("127.0.0.1", 50000), base_url="http://localhost")

    r0 = client.get("/api/myelin/synth/status")
    assert r0.status_code == 200
    assert r0.json()["config"]["enabled"] is False

    r1 = client.post("/api/myelin/synth/step", json={"target_kind": "open", "target_id": 1})
    assert r1.status_code == 200
    body = r1.json()
    assert body["ok"] is True
    assert body["attempt"]["installed"] is True
    assert body["attempt"]["gain_pct"] == 10.0
    assert body["attempt"]["tx_id"] == 7
    assert body["status"]["stats"]["wins"] == 1


def test_engine_counts_as_idle_only_when_load_says_so() -> None:
    assert load_is_idle({"running": 0, "waiting": 0})
    assert not load_is_idle({"running": 1, "waiting": 0}) and not load_is_idle({"running": 0, "waiting": 2})
    assert not load_is_idle({"active": 0, "queued": 0})            # fields the engine does not publish
    assert not load_is_idle({}) and not load_is_idle(None) and not load_is_idle({"running": False, "waiting": 0})


def test_an_unreadable_load_counts_as_busy() -> None:
    class Down:
        def get(self, *a, **k):
            raise httpx.ConnectError("refused")

    class Refused:
        def get(self, *a, **k):
            return type("R", (), {"status_code": 401, "json": lambda self: {"running": 0, "waiting": 0}})()

    s = SelfSynthesizer(lambda: "http://127.0.0.1:1", lambda: None)
    assert s._is_engine_idle(Down(), "http://127.0.0.1:1") is False
    assert s._is_engine_idle(Refused(), "http://127.0.0.1:1") is False
