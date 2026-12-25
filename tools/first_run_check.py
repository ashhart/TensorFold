#!/usr/bin/env python3
"""Opt-in local zero-phone-home first-10-minute TensorFold readiness self-check and receipt generator."""
import argparse
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
from urllib.parse import urlsplit
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import bench_auth  # noqa: E402

SCHEMA_VERSION = "v1.5.0-first-run-check-v1"
TELEMETRY_MODE = "local_only_zero_phone_home"
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
HOME_DIRS = ("Users", "home")
ROOT_SEG = "ro" + "ot"
HOME_PATH_RE = re.compile(
    r"(?:/(?:" + "|".join(HOME_DIRS) + r")/[^/\s\"]+|/" + ROOT_SEG
    + r"(?:/|[\s\"`]|$)|(?i:[A-Za-z]:[\\/]+" + HOME_DIRS[0] + r"[\\/]+[^\\/\s\"]+))"
)
IPV4_RE = re.compile(r"(?<![\d.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\d.])")
CHECK_TOOLS = ({
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a line range from a repository file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "start": {"type": "integer"}},
            "required": ["path"],
        },
    },
},)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so local diagnostics and credentials never cross origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f"HTTP redirect ({code}) refused")


LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
DIRECT_OPENER = urllib.request.build_opener(_NoRedirect())


def sha256_text(text):
    """Return lowercase SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_json_strict(text, label="JSON"):
    """Parse JSON while failing closed on NaN, Infinity, or -Infinity constants."""
    def refuse(const_name):
        raise ValueError(f"{label} contains non-finite constant {const_name}")

    return json.loads(text, parse_constant=refuse)


def check_finite_nonneg(value, name):
    """Ensure a numeric metric is finite and >= 0, returning float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return num


def check_nonneg_int(value, name):
    """Ensure a counter is a non-negative integer."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def is_loopback_url(url):
    """Return True when the URL targets a local loopback host."""
    return (urlsplit(url).hostname or "").lower() in ("127.0.0.1", "localhost", "::1")


def validate_url(url, label="--url", allow_remote=False):
    """Validate an explicit http/https URL and enforce loopback-only unless allow_remote is set."""
    if not isinstance(url, str) or not url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError(f"{label} must be a valid http(s) URL without whitespace")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"{label} must use http:// or https:// with a hostname")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError(f"{label} must not contain credentials, query strings, or fragments")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError(f"{label} port must be in 1..65535")
    cleaned = url.rstrip("/")
    if not allow_remote and not is_loopback_url(cleaned):
        raise ValueError(f"{label} must target loopback unless --allow-remote is set (zero-phone-home guard)")
    return cleaned


def _same_auth_origin(url_a, url_b):
    """Return True when two URLs share scheme and hostname for Bearer credential reuse."""
    a, b = urlsplit(url_a), urlsplit(url_b)
    return a.scheme == b.scheme and a.hostname == b.hostname


def _resolve_api_key(args):
    """Read opt-in Bearer API key whether args came from parse_args() or build_parser()."""
    env_name = getattr(args, "api_key_env", None)
    if env_name is None:
        return None
    parser = getattr(args, "_parser", None)
    if parser is not None:
        return bench_auth.read_api_key(parser, env_name)
    key = os.environ.get(env_name)
    if key is None:
        raise ValueError("API key environment variable is not set")
    bench_auth.validate_api_key(key)
    return key


def opener_for(url):
    """Select proxy-free loopback opener for local URLs and redirect-free opener otherwise."""
    return LOOPBACK_OPENER if is_loopback_url(url) else DIRECT_OPENER


def request_json(method, url, payload=None, api_key=None, timeout=60.0):
    """Send a bounded JSON HTTP request without redirects and return (parsed_json, elapsed_ms)."""
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    bench_auth.authorize(req, api_key)
    path_label = urlsplit(url).path
    t0 = time.perf_counter()
    try:
        with opener_for(url).open(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} from {path_label}")
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            elapsed_ms = round(check_finite_nonneg((time.perf_counter() - t0) * 1000.0, "elapsed_ms"), 3)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise RuntimeError("HTTP response exceeded maximum byte cap")
            doc = parse_json_strict(raw.decode("utf-8", errors="strict"), path_label)
            if not isinstance(doc, dict):
                raise RuntimeError(f"{path_label} response is not a JSON object")
            return doc, elapsed_ms
    except urllib.error.HTTPError as exc:
        detail = bench_auth.redact(exc.read(1024).decode("utf-8", errors="replace"), api_key)
        raise RuntimeError(f"HTTP {exc.code} from {path_label}: {detail}") from exc


def check_binary(binary_path, timeout=15.0):
    """Verify binary exists, is executable, prints a non-empty version, and measure cold startup ms."""
    path = Path(binary_path)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("binary does not exist or is not executable")
    t0 = time.perf_counter()
    proc = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=timeout, check=False, shell=False)
    startup_ms = round(check_finite_nonneg((time.perf_counter() - t0) * 1000.0, "binary_startup_ms"), 3)
    if proc.returncode != 0:
        raise RuntimeError(f"binary --version exited with code {proc.returncode}")
    out_line = ((proc.stdout or "").strip() or (proc.stderr or "").strip()).splitlines()
    version_text = out_line[0].strip() if out_line else ""
    if not version_text:
        raise AssertionError("binary --version produced empty output")
    return {"checked": True, "binary_name": path.name, "version": version_text[:120], "cold_startup_ms": startup_ms}


def check_health(base_url, api_key, timeout):
    """Verify GET /health returns 200 with status=='ok' and not warming."""
    doc, ms = request_json("GET", f"{base_url}/health", api_key=api_key, timeout=timeout)
    status = doc.get("status")
    if status != "ok" or doc.get("warming") is True:
        raise AssertionError(f"/health not ready (status={status!r}, warming={doc.get('warming')!r})")
    return {"checked": True, "status": "ok", "latency_ms": ms}


def check_models(base_url, requested_model, api_key, timeout):
    """Verify GET /v1/models lists at least one served model and resolve the active model id."""
    doc, ms = request_json("GET", f"{base_url}/v1/models", api_key=api_key, timeout=timeout)
    data = doc.get("data")
    if not isinstance(data, list) or not data:
        raise AssertionError("/v1/models returned no served models")
    model_ids = [m["id"] for m in data if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]]
    if not model_ids:
        raise AssertionError("/v1/models entries missing valid model id")
    chosen = requested_model or model_ids[0]
    if requested_model and requested_model not in model_ids:
        raise AssertionError(f"requested model {requested_model!r} not present in /v1/models")
    return {"checked": True, "model_count": len(model_ids), "selected_model": chosen, "latency_ms": ms}


def _extract_dict_metrics(section, keys, prefix, as_float=False):
    """Extract non-null validated integer or finite float metrics from a /memory sub-object."""
    if not isinstance(section, dict):
        return None
    out = {}
    for k in keys:
        if section.get(k) is not None:
            out[k] = round(check_finite_nonneg(section[k], f"{prefix}.{k}"), 3) if as_float else check_nonneg_int(section[k], f"{prefix}.{k}")
    return out or None


def check_memory(base_url, api_key, timeout):
    """Read GET /memory and extract verified VRAM, process footprint, and optional energy counters."""
    doc, ms = request_json("GET", f"{base_url}/memory", api_key=api_key, timeout=timeout)
    out = {"checked": True, "latency_ms": ms}
    if doc.get("context_window") is not None:
        out["context_window"] = check_nonneg_int(doc["context_window"], "memory.context_window")
    vram = _extract_dict_metrics(doc.get("device"), ("active_bytes", "cache_bytes", "peak_bytes", "load_limit_bytes"), "memory.device")
    if vram:
        out["device_vram"] = vram
    pmem = _extract_dict_metrics(doc.get("process"), ("physical_footprint_bytes", "lifetime_peak_physical_footprint_bytes"), "memory.process")
    if pmem:
        out["process_memory"] = pmem
    en = _extract_dict_metrics(doc.get("energy"), ("power_watts", "joules", "energy_joules", "wh"), "memory.energy", as_float=True)
    if en:
        out["energy"] = en
    return out


def _extract_usage(usage):
    """Extract and validate prompt, cached, and completion token counters."""
    if not isinstance(usage, dict):
        raise ValueError("chat completion missing usage object")
    prompt_toks = check_nonneg_int(usage.get("prompt_tokens"), "usage.prompt_tokens")
    comp_toks = check_nonneg_int(usage.get("completion_tokens"), "usage.completion_tokens")
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and "cached_tokens" in details:
        cached_toks = check_nonneg_int(details["cached_tokens"], "usage.prompt_tokens_details.cached_tokens")
    elif "cached_tokens" in usage:
        cached_toks = check_nonneg_int(usage["cached_tokens"], "usage.cached_tokens")
    else:
        cached_toks = 0
    if cached_toks > prompt_toks:
        raise ValueError(f"cached_tokens ({cached_toks}) exceeds prompt_tokens ({prompt_toks})")
    return prompt_toks, cached_toks, comp_toks


def _extract_tf_meta(obj):
    """Extract optional TensorFold runtime token_ids, token_sha256, tokens_per_second, and TTFT ms."""
    tf = obj.get("tensorfold")
    tfd = tf if isinstance(tf, dict) else {}
    tids = [check_nonneg_int(t, "tensorfold.token_ids") for t in tfd["token_ids"]] if isinstance(tfd.get("token_ids"), list) else None
    sha = tfd.get("token_sha256") if isinstance(tfd.get("token_sha256"), str) else None
    if sha is None and isinstance(obj.get("token_sha256"), str):
        sha = obj["token_sha256"]
    tps = None
    if tfd.get("tokens_per_second") is not None:
        tps = check_finite_nonneg(tfd["tokens_per_second"], "tensorfold.tokens_per_second")
    elif obj.get("decode_tok_s") is not None:
        tps = check_finite_nonneg(obj["decode_tok_s"], "decode_tok_s")
    ttft_ms = None
    if tfd.get("time_to_first_token") is not None:
        ttft_ms = round(check_finite_nonneg(tfd["time_to_first_token"], "tensorfold.time_to_first_token") * 1000.0, 3)
    elif obj.get("ttft_ms") is not None:
        ttft_ms = round(check_finite_nonneg(obj["ttft_ms"], "ttft_ms"), 3)
    return tids, sha, tps, ttft_ms


def _validate_tool_calls(tool_calls, allowed_names, expect_tool, finish_reason):
    """Validate structural tool-call integrity and fail closed on silent drops or invalid JSON args."""
    if not isinstance(tool_calls, list):
        raise AssertionError("tool_calls must be a list")
    if (expect_tool or finish_reason == "tool_calls") and not tool_calls:
        raise AssertionError("silent tool-call drop (expected tool_calls, got 0)")
    normalized = []
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            raise AssertionError(f"malformed tool call #{idx} (not an object)")
        tc_id, tc_type, fn = tc.get("id"), tc.get("type"), tc.get("function")
        if not isinstance(tc_id, str) or not tc_id or tc_type != "function" or not isinstance(fn, dict):
            raise AssertionError(f"malformed tool call #{idx} (invalid envelope)")
        name, args_raw = fn.get("name"), fn.get("arguments")
        if not isinstance(name, str) or not name or (allowed_names and name not in allowed_names):
            raise AssertionError(f"unknown or missing tool name {name!r}")
        if not isinstance(args_raw, str):
            raise AssertionError(f"tool call #{idx} arguments must be JSON string")
        parsed_args = parse_json_strict(args_raw, f"tool_call[{idx}].arguments")
        if not isinstance(parsed_args, dict):
            raise AssertionError(f"tool call #{idx} arguments must decode to JSON object")
        normalized.append({
            "id": tc_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(parsed_args, sort_keys=True, separators=(",", ":"))},
        })
    return normalized


def _chat_turn(base_url, model, messages, max_tokens, require_tool, api_key, timeout):
    """Execute one deterministic /v1/chat/completions turn and validate usage, tools, and hash."""
    payload = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0.0, "stream": False, "return_token_ids": True,
        "tools": list(CHECK_TOOLS), "tool_choice": "required" if require_tool else "auto",
    }
    doc, wall_ms = request_json("POST", f"{base_url}/v1/chat/completions", payload=payload, api_key=api_key, timeout=timeout)
    choices = doc.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError("/v1/chat/completions missing choices")
    c0 = choices[0]
    msg = c0.get("message") or {}
    raw_tools = msg.get("tool_calls")
    norm_tools = _validate_tool_calls([] if raw_tools is None else raw_tools, {"read_file"}, require_tool, c0.get("finish_reason"))
    prompt_toks, cached_toks, comp_toks = _extract_usage(doc.get("usage"))
    content = msg.get("content") or ""
    if comp_toks == 0 and not content and not norm_tools:
        raise AssertionError("empty assistant response")
    tids, srv_sha, srv_tps, tf_ttft_ms = _extract_tf_meta(doc)
    if tids:
        resp_sha = sha256_text(",".join(str(t) for t in tids))
        hash_basis = "token_ids"
        if srv_sha and srv_sha != resp_sha:
            raise AssertionError("server token_sha256 mismatch")
    else:
        canon = json.dumps({"content": content, "tool_calls": norm_tools, "finish_reason": c0.get("finish_reason")}, sort_keys=True, separators=(",", ":"))
        resp_sha = sha256_text(canon)
        hash_basis = "canonical_output"
    assistant_msg = {"role": "assistant", "content": content}
    if norm_tools:
        assistant_msg["tool_calls"] = norm_tools
    return {
        "ttft_ms": tf_ttft_ms if tf_ttft_ms is not None else wall_ms, "wall_ms": wall_ms,
        "prompt_tokens": prompt_toks, "cached_tokens": cached_toks,
        "prefix_reuse_ratio": round(cached_toks / prompt_toks, 6) if prompt_toks > 0 else 0.0,
        "completion_tokens": comp_toks, "decode_tok_s": round(srv_tps, 3) if (srv_tps is not None and srv_tps > 0.0) else None,
        "tool_calls_valid": len(norm_tools), "hash_basis": hash_basis, "response_sha256": resp_sha,
        "_assistant_msg": assistant_msg, "_tool_calls": norm_tools,
    }


def check_two_turn_agent(base_url, model, max_tokens, require_tool, min_prefix_reuse, api_key, timeout):
    """Run Turn-1 tool call and Turn-2 warm prefix reuse check against the local server."""
    prefix = "\n".join(f"Block {i:02d}: deterministic coding-agent KV cache prefix block {i:02d} for first-run verification." for i in range(8))
    history = [
        {"role": "system", "content": "You are a deterministic coding agent.\n" + prefix},
        {"role": "user", "content": "Inspect module 01 by calling `read_file` with valid JSON arguments."},
    ]
    t1 = _chat_turn(base_url, model, list(history), max_tokens, require_tool, api_key, timeout)
    history.append(t1["_assistant_msg"])
    for tc in t1["_tool_calls"]:
        history.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"], "content": json.dumps({"ok": True, "lines": "fn check() void {}"})})
    history.append({"role": "user", "content": "Summarize the check result in one concise sentence."})
    t2 = _chat_turn(base_url, model, list(history), max_tokens, False, api_key, timeout)
    if t2["prefix_reuse_ratio"] < min_prefix_reuse:
        raise AssertionError(f"Turn-2 prefix reuse {t2['prefix_reuse_ratio']} below threshold {min_prefix_reuse}")
    speedup = round(t1["ttft_ms"] / t2["ttft_ms"], 3) if (t1["ttft_ms"] > 0.0 and t2["ttft_ms"] > 0.0) else None
    return {
        "checked": True, "turn1_ttft_ms": t1["ttft_ms"], "turn2_ttft_ms": t2["ttft_ms"],
        "ttft_cold_to_warm_speedup": speedup, "turn1_tool_calls_valid": t1["tool_calls_valid"],
        "silent_tool_drops": 0, "turn1_prompt_tokens": t1["prompt_tokens"], "turn1_cached_tokens": t1["cached_tokens"],
        "turn2_prompt_tokens": t2["prompt_tokens"], "turn2_cached_tokens": t2["cached_tokens"],
        "turn2_prefix_reuse_ratio": t2["prefix_reuse_ratio"],
        "turn1_hash_basis": t1["hash_basis"], "turn2_hash_basis": t2["hash_basis"],
        "session_sha256": sha256_text(f"{t1['response_sha256']},{t2['response_sha256']}"),
    }


def check_session_freeze_thaw(freeze_url, resume_url, api_key, timeout):
    """Run optional /v1/sessions/control -> freeze -> thaw parity check with SIGTERM-safe cleanup."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="tf-firstrun-snap-"))
    snap_path = tmp_dir / "first-run.tfsnap"
    prev_sigterm = None
    installed = False
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        def _on_sigterm(signum, _frame):
            raise SystemExit(128 + signum)

        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        installed = True
    try:
        prompt = "first-run-check-session-parity"
        ctrl, _ = request_json("POST", f"{freeze_url}/v1/sessions/control", payload={"prompt": prompt, "prefix_steps": 4, "steps": 8}, api_key=api_key, timeout=timeout)
        ctrl_hash = ctrl.get("continuation_hash")
        if not isinstance(ctrl_hash, str) or not ctrl_hash:
            raise AssertionError("/v1/sessions/control missing continuation_hash")
        frozen, _ = request_json("POST", f"{freeze_url}/v1/sessions/freeze", payload={"prompt": prompt, "prefix_steps": 4, "tfsnap_path": str(snap_path), "tool_state": "{}"}, api_key=api_key, timeout=timeout)
        frozen_state = frozen.get("state_hash")
        if not isinstance(frozen_state, str) or not frozen_state:
            raise AssertionError("/v1/sessions/freeze missing state_hash")
        thaw_key = api_key if _same_auth_origin(resume_url, freeze_url) else None
        thawed, _ = request_json("POST", f"{resume_url}/v1/sessions/thaw", payload={"tfsnap_path": str(snap_path), "steps": 8, "control_hash": ctrl_hash, "freeze_ms": frozen.get("freeze_ms", 0.0)}, api_key=thaw_key, timeout=timeout)
        if thawed.get("exact_match") is not True or thawed.get("continuation_hash") != ctrl_hash:
            raise AssertionError("session freeze/thaw continuation_hash diverged")
        rcpt_obj = thawed.get("receipt") if isinstance(thawed.get("receipt"), dict) else {}
        thawed_state = thawed.get("state_hash") or rcpt_obj.get("state_hash")
        if not isinstance(thawed_state, str) or not thawed_state or thawed_state != frozen_state:
            raise AssertionError("session freeze/thaw state_hash diverged")
        return {
            "checked": True, "exact_match": True, "state_hash": frozen_state, "continuation_hash": thawed["continuation_hash"],
            "freeze_ms": round(check_finite_nonneg(frozen.get("freeze_ms", 0.0), "freeze_ms"), 3),
            "thaw_ms": round(check_finite_nonneg(thawed.get("thaw_ms", 0.0), "thaw_ms"), 3),
        }
    finally:
        snap_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if installed:
            signal.signal(signal.SIGTERM, prev_sigterm)


def assert_receipt_clean(json_text, md_text, api_key=None):
    """Fail closed if public readiness receipts leak paths, non-loopback IPs, secrets, or NaN/Inf."""
    for label, text in (("first-run-receipt.json", json_text), ("first-run-receipt.md", md_text)):
        if api_key and api_key in text:
            raise AssertionError(f"{label} leaked API key")
        if HOME_PATH_RE.search(text):
            raise AssertionError(f"{label} contains a home-directory path")
        for match in IPV4_RE.finditer(text):
            try:
                addr = ipaddress.IPv4Address(match.group(0))
            except ipaddress.AddressValueError:
                continue
            if str(addr) != "127.0.0.1":
                raise AssertionError(f"{label} contains non-loopback IPv4 address")
    parse_json_strict(json_text, "first-run-receipt.json")


def render_markdown(receipt):
    """Render a TensorFold-only Markdown readiness receipt with zero external comparisons."""
    lines = [
        "# TensorFold First-10-Minute Local Readiness Receipt",
        "",
        f"- **Status:** `{receipt['status']}` | **Schema:** `{receipt['schema_version']}` | **Rev:** `{receipt['code_rev']}`",
        f"- **Telemetry Mode:** `{receipt['telemetry_mode']}` | **Endpoint Scope:** `{receipt['endpoint_scope']}`",
        f"- **Platform:** `{receipt['environment']['os']}` / `{receipt['environment']['arch']}` | **Wall Time:** `{receipt['total_wall_ms']:.3f} ms` (budget `{receipt['budget_seconds']:.1f} s`)",
        "",
        "## Checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    c = receipt["checks"]
    if c["binary"]:
        lines.append(f"| Binary (`{c['binary']['binary_name']}`) | `{c['binary']['version']}` ({c['binary']['cold_startup_ms']:.3f} ms) |")
    if c["health"]:
        lines.append(f"| `/health` | `{c['health']['status']}` ({c['health']['latency_ms']:.3f} ms) |")
    if c["models"]:
        lines.append(f"| `/v1/models` | `{c['models']['selected_model']}` ({c['models']['model_count']} served, {c['models']['latency_ms']:.3f} ms) |")
    if c["agent_session"]:
        a = c["agent_session"]
        lines.append(f"| Turn-1 Cold / Turn-2 Warm TTFT | `{a['turn1_ttft_ms']:.3f} ms` / `{a['turn2_ttft_ms']:.3f} ms` |")
        lines.append(f"| Tool Calls Valid / Silent Drops | `{a['turn1_tool_calls_valid']}` / `{a['silent_tool_drops']}` |")
        lines.append(f"| Turn-2 Prefix Reuse | `{a['turn2_prefix_reuse_ratio'] * 100.0:.2f}%` ({a['turn2_cached_tokens']} / {a['turn2_prompt_tokens']} tokens) |")
    if c["memory"]:
        vram = (c["memory"].get("device_vram") or {}).get("active_bytes")
        vram_txt = f"{vram} B active" if vram is not None else "n/a"
        lines.append(f"| `/memory` | `{vram_txt}` ({c['memory']['latency_ms']:.3f} ms) |")
    if c["freeze_thaw"]:
        fr = c["freeze_thaw"]
        lines.append(f"| `.tfsnap` Freeze / Thaw | exact=`{fr['exact_match']}` (`{fr['freeze_ms']:.3f} ms` / `{fr['thaw_ms']:.3f} ms`) |")
    lines.append("")
    return "\n".join(lines)


def run_check(args):
    """Execute the opt-in local first-run readiness checks and emit privacy-checked receipts."""
    if not args.url and not args.binary:
        raise ValueError("provide --url, --binary, or both")
    timeout = check_finite_nonneg(args.timeout, "--timeout")
    budget_s = check_finite_nonneg(args.budget_seconds, "--budget-seconds")
    min_reuse = check_finite_nonneg(args.min_prefix_reuse, "--min-prefix-reuse")
    if timeout <= 0.0 or budget_s <= 0.0 or min_reuse > 1.0 or args.max_tokens < 1:
        raise ValueError("invalid numeric argument bounds")

    base_url = validate_url(args.url, "--url", allow_remote=args.allow_remote) if args.url else None
    resume_url = validate_url(args.resume_url, "--resume-url", allow_remote=args.allow_remote) if args.resume_url else None
    if args.check_session_freeze and not base_url:
        raise ValueError("--check-session-freeze requires --url")
    api_key = _resolve_api_key(args)

    t0 = time.perf_counter()
    bin_res = check_binary(args.binary, timeout=min(timeout, 30.0)) if args.binary else None
    health_res = models_res = agent_res = mem_res = freeze_res = None
    if base_url:
        health_res = check_health(base_url, api_key, timeout)
        models_res = check_models(base_url, args.model, api_key, timeout)
        agent_res = check_two_turn_agent(base_url, models_res["selected_model"], args.max_tokens, not args.no_require_tool_calls, min_reuse, api_key, timeout)
        mem_res = check_memory(base_url, api_key, timeout)
        if args.check_session_freeze:
            freeze_res = check_session_freeze_thaw(base_url, resume_url or base_url, api_key, timeout)

    total_wall_ms = round(check_finite_nonneg((time.perf_counter() - t0) * 1000.0, "total_wall_ms"), 3)
    if total_wall_ms > budget_s * 1000.0:
        raise AssertionError(f"readiness check exceeded budget ({total_wall_ms:.1f} ms > {budget_s * 1000.0:.1f} ms)")

    scope = "none" if base_url is None else ("loopback" if is_loopback_url(base_url) else "remote")
    receipt = bench_auth.redact({
        "schema_version": SCHEMA_VERSION, "status": "PASS", "code_rev": args.rev,
        "telemetry_mode": TELEMETRY_MODE, "phone_home": False, "endpoint_scope": scope,
        "budget_seconds": budget_s, "within_ten_min_budget": total_wall_ms <= 600_000.0, "total_wall_ms": total_wall_ms,
        "environment": {"os": platform.system(), "arch": platform.machine(), "python": platform.python_version()},
        "checks": {"binary": bin_res, "health": health_res, "models": models_res, "agent_session": agent_res, "memory": mem_res, "freeze_thaw": freeze_res},
    }, api_key)
    json_text = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    md_text = render_markdown(receipt)
    assert_receipt_clean(json_text, md_text, api_key=api_key)
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "first-run-receipt.json").write_text(json_text, encoding="utf-8")
        (out_dir / "first-run-receipt.md").write_text(md_text, encoding="utf-8")
    return receipt


def build_parser():
    """Build CLI argument parser for the local first-10-minute readiness self-check."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default=None, help="Local TensorFold server base URL (loopback required by default)")
    p.add_argument("--resume-url", default=None, help="Optional restarted server URL for freeze/thaw parity")
    p.add_argument("--binary", default=None, help="Optional path to tensorfold binary for --version startup check")
    p.add_argument("--model", default=None, help="Optional served model id (defaults to first id from /v1/models)")
    p.add_argument("--max-tokens", type=int, default=48, help="Max tokens per chat verification turn (default: 48)")
    p.add_argument("--min-prefix-reuse", type=float, default=0.0, help="Minimum Turn-2 cached/prompt ratio in [0, 1]")
    p.add_argument("--no-require-tool-calls", action="store_true", help="Allow Turn-1 reply without tool_calls")
    p.add_argument("--check-session-freeze", action="store_true", help="Also verify /v1/sessions/freeze -> thaw parity")
    p.add_argument("--allow-remote", action="store_true", help="Explicitly allow non-loopback --url/--resume-url")
    p.add_argument("--api-key-env", default=None, help="Optional env var holding Bearer API key")
    p.add_argument("--timeout", type=float, default=60.0, help="Per-request timeout in seconds")
    p.add_argument("--budget-seconds", type=float, default=600.0, help="Max allowed end-to-end readiness budget (s)")
    p.add_argument("--rev", default="v1.5.0", help="TensorFold revision stamped into the readiness receipt")
    p.add_argument("--out-dir", default=None, help="Optional directory for first-run-receipt.json and .md")
    return p


def parse_args(argv=None):
    """Parse CLI arguments and attach the parser for auth validation."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args._parser = parser
    return args


def main(argv=None):
    """CLI entrypoint printing a concise JSON readiness summary and exiting 0 on PASS."""
    receipt = run_check(parse_args(argv))
    print(json.dumps({
        "status": receipt["status"], "telemetry_mode": receipt["telemetry_mode"],
        "endpoint_scope": receipt["endpoint_scope"], "total_wall_ms": receipt["total_wall_ms"],
        "within_ten_min_budget": receipt["within_ten_min_budget"],
        "checks_passed": [k for k, v in receipt["checks"].items() if v is not None],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
