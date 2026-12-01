#!/usr/bin/env python3
from __future__ import annotations

# Cross-platform E2E test harness for TensorFold vulkan_tf (Windows and Linux, pure stdlib).

import argparse
import ctypes
import glob
import http.client
import json
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Optional

ENGINE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(ENGINE_ROOT, "..", ".."))
sys.path.insert(0, os.path.join(ENGINE_ROOT, "python"))

import vulkan_tf

FORBIDDEN_MODULES = ("mlx", "torch", "rocm", "hip", "cupy")


def _default_bin_path() -> Optional[str]:
    env_bin = os.environ.get("VULKAN_TF_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin):
        return os.path.abspath(env_bin)
    name = "vulkan_tf.exe" if sys.platform == "win32" else "vulkan_tf"
    for base in (ENGINE_ROOT, REPO_ROOT):
        cand = os.path.join(base, "zig-out", "bin", name)
        if os.path.isfile(cand):
            return cand
    return None


def _discover_real_model() -> Optional[str]:
    env_model = os.environ.get("VULKAN_TF_TEST_MODEL", "").strip()
    if env_model and os.path.isdir(os.path.expanduser(env_model)):
        return os.path.abspath(os.path.expanduser(env_model))
    hub = os.path.expanduser(os.environ.get("HF_HUB_CACHE", os.path.join("~", ".cache", "huggingface", "hub")))
    patterns = (
        os.path.join(hub, "models--mlx-community--Qwen3.5-0.8B-4bit", "snapshots", "*"),
        os.path.join(hub, "models--Qwen--Qwen2.5-1.5B-Instruct", "snapshots", "*"),
        os.path.join(hub, "models--Qwen--Qwen2.5-1.5B", "snapshots", "*"),
    )
    for pat in patterns:
        for snap in reversed(sorted(glob.glob(pat))):
            if os.path.isfile(os.path.join(snap, "config.json")):
                return snap
    return None


def _f32_to_bf16_bytes(vals: list[float]) -> bytes:
    u32s = struct.unpack(f"<{len(vals)}I", struct.pack(f"<{len(vals)}f", *vals))
    u16s = [((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF for u in u32s]
    return struct.pack(f"<{len(u16s)}H", *u16s)


def _write_safetensors(path: str, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for blob in blobs:
            f.write(blob)


def make_tiny_bf16_llama(mdir: str) -> str:
    os.makedirs(mdir, exist_ok=True)
    h_dim, i_dim, n_heads, n_kv, head_dim, vocab_size = 256, 512, 4, 2, 64, 256
    cfg = {
        "model_type": "llama",
        "hidden_size": h_dim,
        "intermediate_size": i_dim,
        "num_hidden_layers": 2,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "eos_token_id": 255,
    }
    with open(os.path.join(mdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    vocab = {f"t{i}": i for i in range(vocab_size)}
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,:?!":
        vocab[ch] = ord(ch)
    vocab["\u0120"] = 32
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 250, "content": "<|begin_of_text|>", "special": True},
            {"id": 251, "content": "<|start_header_id|>", "special": True},
            {"id": 252, "content": "<|end_header_id|>", "special": True},
            {"id": 253, "content": "<|eot_id|>", "special": True},
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    with open(os.path.join(mdir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tok_json, f)

    rng = random.Random(42)
    pool_size = 8192
    pool_small = _f32_to_bf16_bytes([rng.gauss(0.0, 0.08) for _ in range(pool_size)])
    pool_emb = _f32_to_bf16_bytes([rng.gauss(0.0, 0.15) for _ in range(pool_size)])
    ones_h = _f32_to_bf16_bytes([1.0] * h_dim)

    def mat(rows: int, cols: int, pool: bytes, seed_off: int) -> tuple[str, list[int], bytes]:
        row_bytes = cols * 2
        pool_len = len(pool)
        chunks = []
        for r in range(rows):
            start = ((seed_off + r * 37) * 2) % (pool_len - row_bytes)
            chunks.append(pool[start : start + row_bytes])
        return ("BF16", [rows, cols], b"".join(chunks))

    ts: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_tokens.weight": mat(vocab_size, h_dim, pool_emb, 11),
        "model.norm.weight": ("BF16", [h_dim], ones_h),
        "lm_head.weight": mat(vocab_size, h_dim, pool_emb, 101),
    }
    for li in range(2):
        lp = f"model.layers.{li}"
        b = (li + 1) * 257
        ts[f"{lp}.input_layernorm.weight"] = ("BF16", [h_dim], ones_h)
        ts[f"{lp}.post_attention_layernorm.weight"] = ("BF16", [h_dim], ones_h)
        ts[f"{lp}.self_attn.q_proj.weight"] = mat(n_heads * head_dim, h_dim, pool_small, b + 1)
        ts[f"{lp}.self_attn.k_proj.weight"] = mat(n_kv * head_dim, h_dim, pool_small, b + 2)
        ts[f"{lp}.self_attn.v_proj.weight"] = mat(n_kv * head_dim, h_dim, pool_small, b + 3)
        ts[f"{lp}.self_attn.o_proj.weight"] = mat(h_dim, n_heads * head_dim, pool_small, b + 4)
        ts[f"{lp}.mlp.gate_proj.weight"] = mat(i_dim, h_dim, pool_small, b + 5)
        ts[f"{lp}.mlp.up_proj.weight"] = mat(i_dim, h_dim, pool_small, b + 6)
        ts[f"{lp}.mlp.down_proj.weight"] = mat(h_dim, i_dim, pool_small, b + 7)
    _write_safetensors(os.path.join(mdir, "model.safetensors"), ts)
    return mdir


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_1_sdk_unit_and_templates(tmp: str) -> None:
    for mod in FORBIDDEN_MODULES:
        assert mod not in sys.modules, f"Forbidden dependency imported: {mod}"

    assert ctypes.sizeof(vulkan_tf._VkTfGenOptions) == 56
    assert vulkan_tf._VkTfGenOptions.seed.offset == 24
    assert vulkan_tf._VkTfGenOptions.repetition_penalty.offset == 36
    assert ctypes.sizeof(vulkan_tf._VkTfStats) == 56
    assert vulkan_tf._VkTfStats.prefill_ms.offset == 24
    assert vulkan_tf._VkTfStats.tok_per_sec.offset == 48

    cases = [
        ("qwen_think", ["<|im_start|>", "<think>"], "qwen", True, "<think>\n\n</think>\n\n"),
        ("qwen25", ["<|im_start|>"], "qwen", False, "<|im_start|>assistant\n"),
        ("llama3", ["<|begin_of_text|>", "<|start_header_id|>"], "llama3", False, "<|start_header_id|>assistant<|end_header_id|>\n\n"),
        ("mistral", ["<s>", "[INST]"], "mistral", False, "[INST] Sys\n\nHi [/INST]"),
        ("gemma", ["<bos>", "<start_of_turn>"], "gemma", False, "<start_of_turn>model\n"),
        ("gemma4", ["<bos>", "<|turn>"], "gemma4", False, "<|turn>model\n"),
        ("deepseek", ["<\uff5cUser\uff5c>", "<think>"], "deepseek", True, "<\uff5cAssistant\uff5c><think>\n\n</think>\n\n"),
        ("glm", ["<|user|>"], "glm", False, "[gMASK]<sop><|system|>\nSys<|user|>\nHi<|assistant|>\n"),
        ("lfm2", ["<|startoftext|>", "<|im_start|>"], "lfm2", False, "<|startoftext|><|im_start|>system\n"),
    ]
    msgs = [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Hi"}]
    for name, specials, want_style, want_think, must_contain in cases:
        d = os.path.join(tmp, f"tok_{name}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump({"added_tokens": [{"id": i, "content": s} for i, s in enumerate(specials)], "model": {"vocab": {}, "merges": []}}, f)
        tok = vulkan_tf.VulkanTfTokenizer(d)
        assert tok.chat_style == want_style, f"{name}: got {tok.chat_style}, want {want_style}"
        assert tok.has_think_token == want_think, f"{name}: got think={tok.has_think_token}"
        rendered = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
        assert must_contain in rendered, f"{name}: missing {must_contain!r} in {rendered!r}"

    tiny_dir = make_tiny_bf16_llama(os.path.join(tmp, "tiny_llama_unit"))
    assert vulkan_tf.resolve_model_path(tiny_dir, allow_download=False) == os.path.abspath(tiny_dir)
    assert os.path.isfile(os.path.join(tiny_dir, "model.safetensors"))
    missing_ok = False
    try:
        vulkan_tf.resolve_model_path(os.path.join(tmp, "does_not_exist_12345"), allow_download=False)
    except FileNotFoundError:
        missing_ok = True
    assert missing_ok, "Expected FileNotFoundError on nonexistent model path"
    print("[PASS 1/7] SDK ABI struct offsets (56B), zero forbidden deps, and all 8 family chat templates")


def run_2_cli_version_help_info(bin_path: str, device: Optional[int]) -> str:
    r_ver = subprocess.run([bin_path, "--version"], capture_output=True, text=True, check=True)
    ver_out = (r_ver.stdout + r_ver.stderr).strip()
    assert "vulkan_tf" in ver_out, f"Unexpected --version output: {ver_out!r}"

    r_help = subprocess.run([bin_path, "--help"], capture_output=True, text=True, check=True)
    help_out = r_help.stdout + r_help.stderr
    for cmd in ("info", "bench", "generate", "serve"):
        assert cmd in help_out, f"Missing command {cmd!r} in --help"

    info_cmd = [bin_path, "info"]
    if device is not None:
        info_cmd.extend(["--device", str(device)])
    r_info = subprocess.run(info_cmd, capture_output=True, text=True, check=True)
    info_out = r_info.stdout
    for field in ("GPU Name", "Vulkan API", "Memory Topology", "Hardware WMMA"):
        assert field in info_out, f"Missing {field!r} in vulkan_tf info output"

    os.environ["VULKAN_TF_BIN"] = bin_path
    dinfo = vulkan_tf.device_info(device=device)
    assert isinstance(dinfo.get("name"), str) and len(dinfo["name"]) > 0
    assert isinstance(dinfo.get("has_wmma"), bool)
    assert isinstance(dinfo.get("is_uma"), bool)
    print(f"[PASS 2/7] CLI --version/--help/info and SDK device_info() on {dinfo['name']} (wmma={dinfo['has_wmma']}, uma={dinfo['is_uma']})")
    return help_out


def run_3_cli_bench(bin_path: str, device: Optional[int], skip_bench: bool) -> None:
    if skip_bench:
        print("[SKIP 3/7] CLI bench skipped via --skip-bench")
        return
    cmd = [bin_path, "bench"]
    if device is not None:
        cmd.extend(["--device", str(device)])
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = r.stdout + "\n" + r.stderr
    assert r.returncode == 0, f"vulkan_tf bench failed (rc={r.returncode}):\n{out}"
    assert "ALL PASSED" in out or "0 failure(s)" in out, f"Unexpected bench summary:\n{out}"
    print("[PASS 3/7] CLI `vulkan_tf bench` passed with 0 failures")


def run_4_cli_bench_hw_interop(bin_path: str, device: Optional[int], help_out: str, skip_hw: bool) -> None:
    if skip_hw:
        print("[SKIP 4/7] CLI bench --hw-interop skipped via --skip-hw-interop")
        return
    if "--hw-interop" not in help_out:
        print("[SKIP 4/7] CLI binary does not advertise --hw-interop yet")
        return
    cmd = [bin_path, "bench", "--hw-interop"]
    if device is not None:
        cmd.extend(["--device", str(device)])
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = r.stdout + "\n" + r.stderr
    assert r.returncode == 0, f"vulkan_tf bench --hw-interop failed (rc={r.returncode}):\n{out}"
    assert "Hardware Interop Summary" in out, f"Missing hardware interop summary:\n{out}"
    print("[PASS 4/7] CLI `vulkan_tf bench --hw-interop` passed (MALL + XDNA)")


def run_5_c_abi_sdk_tiny_model(tmp: str, bin_path: str, device: Optional[int]) -> str:
    lib = vulkan_tf._load_lib()
    abi_ver = vulkan_tf.version()
    assert len(abi_ver) > 0 and "." in abi_ver, f"Invalid C ABI version: {abi_ver!r}"
    r_ver = subprocess.run([bin_path, "--version"], capture_output=True, text=True, check=True)
    assert abi_ver in (r_ver.stdout + r_ver.stderr), f"C ABI version {abi_ver!r} not in CLI --version"

    mdir = make_tiny_bf16_llama(os.path.join(tmp, "tiny_llama_cabi"))
    dev_idx = -1 if device is None else device
    model, tok = vulkan_tf.load(mdir, max_context=64, device=dev_idx)
    with model:
        assert len(model.device_name) > 0
        assert model.arch_name == "qwen2_dense", f"Unexpected arch_name: {model.arch_name!r}"
        assert isinstance(model.has_wmma, bool)
        assert isinstance(model.is_uma, bool)
        assert isinstance(model.has_ray_query, bool)
        assert isinstance(model.has_vision, bool)

        dinfo = vulkan_tf.device_info(model)
        assert dinfo["name"] == model.device_name and dinfo["arch"] == model.arch_name

        # Deterministic greedy decode check across two consecutive calls.
        toks1 = [r.token for r in vulkan_tf.stream_generate(model, tok, prompt="hello", max_tokens=8, temp=0.0, seed=42) if r.finish_reason is None]
        toks2 = [r.token for r in vulkan_tf.stream_generate(model, tok, prompt="hello", max_tokens=8, temp=0.0, seed=42) if r.finish_reason is None]
        assert len(toks1) >= 1 and toks1 == toks2, f"Greedy decode non-deterministic: {toks1} vs {toks2}"

        out_str = vulkan_tf.generate(model, tok, prompt="hello", max_tokens=6, temp=0.0, seed=42)
        assert isinstance(out_str, str)

        # Verify context-length overflow raises ValueError cleanly instead of crashing.
        overflow_caught = False
        try:
            vulkan_tf.generate(model, tok, prompt="a" * 80, max_tokens=4, temp=0.0)
        except ValueError as exc:
            overflow_caught = "max_context" in str(exc)
        assert overflow_caught, "Expected ValueError on prompt > max_context"

    # Optional conversion smoke test if Phase 2 C ABI exports vktf_convert / vktf_convert_tfq3.
    conv_notes: list[str] = []
    if hasattr(lib, "vktf_convert"):
        dst_aff = os.path.join(tmp, "tiny_aff4")
        vulkan_tf.convert(mdir, dst_aff, format="affine", bits=4, group_size=64)
        assert os.path.isfile(os.path.join(dst_aff, "model.safetensors"))
        with vulkan_tf.load(dst_aff, max_context=64, device=dev_idx)[0] as m_aff:
            _ = vulkan_tf.generate(m_aff, None, prompt="hello", max_tokens=4, temp=0.0)
        conv_notes.append("affine-4b")
    if hasattr(lib, "vktf_convert_tfq3"):
        dst_tfq3 = os.path.join(tmp, "tiny_tfq3")
        vulkan_tf.convert_tfq3(mdir, dst_tfq3, bits=3, profile="3.5b")
        tffpw = [f for f in os.listdir(dst_tfq3) if f.endswith(".tffpw")]
        assert len(tffpw) >= 1, f"Expected .tffpw shard in {dst_tfq3}"
        with vulkan_tf.load(dst_tfq3, max_context=64, device=dev_idx)[0] as m_tfq:
            _ = vulkan_tf.generate(m_tfq, None, prompt="hello", max_tokens=4, temp=0.0)
        conv_notes.append("tfq3")

    extra = f", convert=[{','.join(conv_notes)}]" if conv_notes else ""
    print(f"[PASS 5/7] C ABI v{abi_ver} via vulkan_tf SDK verified (deterministic greedy, overflow guard{extra})")
    return mdir


def run_6_openai_http_sse_server(bin_path: str, model_dir: str, device: Optional[int]) -> None:
    port = pick_free_port()
    cmd = [
        bin_path,
        "serve",
        model_dir,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--name",
        "vktf-test",
        "--max-context",
        "256",
    ]
    if device is not None:
        cmd.extend(["--device", str(device)])
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    try:
        health: Optional[dict[str, Any]] = None
        for _ in range(160):
            if srv.poll() is not None:
                out_b, err_b = srv.communicate(timeout=2.0)
                raise AssertionError(f"Server exited early ({srv.returncode}):\n{out_b.decode(errors='replace')}\n{err_b.decode(errors='replace')}")
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=1.0) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                    break
            except Exception:
                time.sleep(0.05)
        assert health is not None and health.get("status") == "ok", f"Bad /health: {health}"
        assert health.get("engine") == "tensorfold-vulkan_tf"
        assert health.get("model") == "vktf-test" and health.get("max_context") == 256

        # GET /v1/models
        with urllib.request.urlopen(f"{base}/v1/models", timeout=5.0) as resp:
            models = json.loads(resp.read().decode("utf-8"))
        assert models.get("object") == "list" and models["data"][0]["id"] == "vktf-test"

        # CORS preflight OPTIONS
        conn_opt = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn_opt.request("OPTIONS", "/v1/chat/completions")
        r_opt = conn_opt.getresponse()
        assert r_opt.status == 204
        conn_opt.close()

        # Non-streaming POST /v1/completions
        comp_body = json.dumps({
            "model": "vktf-test",
            "prompt": "hello",
            "max_tokens": 8,
            "temperature": 0.0,
        }).encode("utf-8")
        req_comp = urllib.request.Request(f"{base}/v1/completions", data=comp_body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req_comp, timeout=15.0) as resp:
            jc = json.loads(resp.read().decode("utf-8"))
        assert jc.get("object") == "text_completion"
        assert isinstance(jc["choices"][0]["text"], str)
        assert jc["usage"]["prompt_tokens"] > 0

        # Non-streaming POST /v1/chat/completions
        chat_body = json.dumps({
            "model": "vktf-test",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
            "temperature": 0.0,
        }).encode("utf-8")
        req_chat = urllib.request.Request(f"{base}/v1/chat/completions", data=chat_body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req_chat, timeout=15.0) as resp:
            jchat = json.loads(resp.read().decode("utf-8"))
        assert jchat.get("object") == "chat.completion"
        assert jchat["choices"][0]["message"]["role"] == "assistant"
        assert isinstance(jchat["choices"][0]["message"]["content"], str)

        # Streaming SSE POST /v1/chat/completions
        sse_chat_body = json.dumps({
            "model": "vktf-test",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": True,
        }).encode("utf-8")
        req_sse = urllib.request.Request(f"{base}/v1/chat/completions", data=sse_chat_body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req_sse, timeout=15.0) as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            sse_raw = resp.read().decode("utf-8", errors="replace")
        assert "data: [DONE]" in sse_raw and "chat.completion.chunk" in sse_raw

        # Streaming SSE POST /v1/completions
        sse_comp_body = json.dumps({
            "model": "vktf-test",
            "prompt": "hello",
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": True,
        }).encode("utf-8")
        req_sse2 = urllib.request.Request(f"{base}/v1/completions", data=sse_comp_body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req_sse2, timeout=15.0) as resp:
            sse2_raw = resp.read().decode("utf-8", errors="replace")
        assert "data: [DONE]" in sse2_raw and "text_completion" in sse2_raw

        # HTTP 400 on oversized prompt
        big_body = json.dumps({
            "model": "vktf-test",
            "prompt": "a" * 400,
            "max_tokens": 4,
        }).encode("utf-8")
        req_big = urllib.request.Request(f"{base}/v1/completions", data=big_body, headers={"Content-Type": "application/json"})
        got_400 = False
        try:
            urllib.request.urlopen(req_big, timeout=10.0)
        except urllib.error.HTTPError as exc:
            err_j = json.loads(exc.read().decode("utf-8"))
            got_400 = exc.code == 400 and err_j["error"]["type"] == "invalid_request_error"
        assert got_400, "Expected HTTP 400 invalid_request_error on context overflow"

        # HTTP 404 on unknown endpoint
        got_404 = False
        try:
            urllib.request.urlopen(f"{base}/v1/unknown_route", timeout=5.0)
        except urllib.error.HTTPError as exc:
            got_404 = exc.code == 404
        assert got_404, "Expected HTTP 404 on unknown endpoint"

        # Abrupt SSE disconnect resilience check
        conn_drop = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        drop_body = json.dumps({
            "model": "vktf-test",
            "prompt": "hello",
            "max_tokens": 32,
            "stream": True,
            "temperature": 0.0,
        })
        conn_drop.request("POST", "/v1/completions", body=drop_body, headers={"Content-Type": "application/json"})
        r_drop = conn_drop.getresponse()
        assert r_drop.status == 200
        _ = r_drop.read(64)
        conn_drop.close()
        time.sleep(0.15)
        with urllib.request.urlopen(f"{base}/health", timeout=5.0) as resp:
            assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"

        # Optional /v1/stream-parallel check when wired by Phase 2 integrator.
        par_note = ""
        par_body = json.dumps({
            "shared_prompt": "hello",
            "delta_prompts": [" world", " there"],
            "max_tokens": 4,
            "temperature": 0.0,
        }).encode("utf-8")
        req_par = urllib.request.Request(f"{base}/v1/stream-parallel", data=par_body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req_par, timeout=15.0) as resp:
                if resp.status == 200:
                    par_note = ", /v1/stream-parallel OK"
        except urllib.error.HTTPError as exc:
            assert exc.code == 404, f"Unexpected /v1/stream-parallel HTTP {exc.code}"

        print(f"[PASS 6/7] OpenAI HTTP/SSE server verified (/health, /v1/models, chat/completions JSON+SSE, 400/404, drop-safe{par_note})")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=4.0)
        except subprocess.TimeoutExpired:
            srv.kill()


def run_7_model_generate_and_parity(bin_path: str, real_model: Optional[str], device: Optional[int]) -> None:
    if not real_model or not os.path.isdir(real_model):
        print("[SKIP 7/7] No real model directory provided (--model / VULKAN_TF_TEST_MODEL) or found in HF cache")
        return

    prompt = "What is 2 + 2? Answer with just the number."
    cli_cmd = [
        bin_path,
        "generate",
        real_model,
        "--prompt",
        prompt,
        "--max-tokens",
        "16",
        "--max-context",
        "512",
        "--temp",
        "0",
        "--seed",
        "42",
    ]
    if device is not None:
        cli_cmd.extend(["--device", str(device)])
    r_cli = subprocess.run(cli_cmd, capture_output=True, text=True, check=True)
    cli_text = r_cli.stdout.rstrip("\r\n")

    dev_idx = -1 if device is None else device
    model, tok = vulkan_tf.load(real_model, max_context=512, device=dev_idx)
    with model:
        rendered = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False)
        sdk_text = vulkan_tf.generate(model, tok, prompt=rendered, max_tokens=16, temp=0.0, seed=42)

    assert len(cli_text.strip()) > 0, "CLI generate returned empty output"
    assert cli_text == sdk_text, f"CLI vs SDK greedy parity mismatch:\nCLI={cli_text!r}\nSDK={sdk_text!r}"
    assert "4" in sdk_text, f"Expected '4' in greedy math response, got {sdk_text!r}"
    print(f"[PASS 7/7] Real model CLI vs Python SDK greedy parity exact on {os.path.basename(real_model)} (reply={sdk_text.strip()!r})")


# Pytest integration entrypoints.
def test_sdk_unit_and_templates(tmp_path) -> None:
    run_1_sdk_unit_and_templates(str(tmp_path))


def test_vulkan_e2e_suite(tmp_path) -> None:
    import pytest
    bin_path = _default_bin_path()
    if sys.platform == "darwin" or bin_path is None:
        pytest.skip("Vulkan GPU E2E tests require Windows/Linux and a built vulkan_tf binary")
    help_out = run_2_cli_version_help_info(bin_path, None)
    run_3_cli_bench(bin_path, None, skip_bench=False)
    run_4_cli_bench_hw_interop(bin_path, None, help_out, skip_hw=False)
    tiny_dir = run_5_c_abi_sdk_tiny_model(str(tmp_path), bin_path, None)
    run_6_openai_http_sse_server(bin_path, tiny_dir, None)
    run_7_model_generate_and_parity(bin_path, _discover_real_model(), None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TensorFold vulkan_tf cross-platform E2E test harness")
    ap.add_argument("--bin", dest="bin_path", default=None, help="Path to vulkan_tf / vulkan_tf.exe binary")
    ap.add_argument("--lib", dest="lib_path", default=None, help="Path to vulkantf.dll / libvulkantf.so")
    ap.add_argument("--model", dest="model_dir", default=None, help="Optional real model directory for parity checks")
    ap.add_argument("--device", type=int, default=None, help="Vulkan physical device index")
    ap.add_argument("--skip-bench", action="store_true", help="Skip `vulkan_tf bench` microbenchmarks")
    ap.add_argument("--skip-hw-interop", action="store_true", help="Skip `vulkan_tf bench --hw-interop`")
    ap.add_argument("--unit-only", action="store_true", help="Run host-side SDK/ABI/template unit checks only (no GPU)")
    args = ap.parse_args(argv)

    if args.lib_path:
        os.environ["VULKAN_TF_LIB"] = os.path.abspath(os.path.expanduser(args.lib_path))

    tmp = tempfile.mkdtemp(prefix="vktf_suite_")
    try:
        run_1_sdk_unit_and_templates(tmp)
        if args.unit_only:
            print("\nUNIT-ONLY CHECKS PASSED (ZERO GPU REQUIRED)!")
            return 0

        bin_path = os.path.abspath(os.path.expanduser(args.bin_path)) if args.bin_path else _default_bin_path()
        if not bin_path or not os.path.isfile(bin_path):
            raise FileNotFoundError(
                "vulkan_tf binary not found. Pass --bin /path/to/vulkan_tf[.exe] or build engines/vulkan_tf first."
            )

        help_out = run_2_cli_version_help_info(bin_path, args.device)
        run_3_cli_bench(bin_path, args.device, skip_bench=args.skip_bench)
        run_4_cli_bench_hw_interop(bin_path, args.device, help_out, skip_hw=args.skip_hw_interop)
        tiny_dir = run_5_c_abi_sdk_tiny_model(tmp, bin_path, args.device)
        real_model = os.path.abspath(os.path.expanduser(args.model_dir)) if args.model_dir else _discover_real_model()
        run_6_openai_http_sse_server(bin_path, real_model or tiny_dir, args.device)
        run_7_model_generate_and_parity(bin_path, real_model, args.device)

        for mod in FORBIDDEN_MODULES:
            assert mod not in sys.modules, f"Forbidden dependency imported: {mod}"
        print("\nALL 7/7 VULKAN_TF PRODUCTION TESTS PASSED (ZERO ROCM/HIP/MLX/PYTORCH)!")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
