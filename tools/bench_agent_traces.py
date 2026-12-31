#!/usr/bin/env python3
"""Clean-room multi-turn coding-agent trace benchmark and exactness receipt harness for TensorFold."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import signal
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
from bench_agent_traces_schema import (  # noqa: E402
    SCHEMA_VERSION,
    assert_public_receipt_clean,
    build_builtin_trace,
    check_finite_nonneg,
    check_nonneg_int,
    declared_tool_names,
    load_jsonl_trace,
    parse_json_strict,
    render_markdown,
    sha256_text,
    summarize_session,
    validate_tool_calls,
)

MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so credentials and session headers never cross origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f"HTTP redirect ({code}) refused")


LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
DIRECT_OPENER = urllib.request.build_opener(_NoRedirect())


def validate_url(url, label="--url"):
    """Validate an explicit http/https endpoint URL without userinfo, query, or fragment."""
    if not isinstance(url, str) or not url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError(f"{label} must be a valid http(s) URL without whitespace")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"{label} must use http:// or https:// with a hostname")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError(f"{label} must not contain credentials, query strings, or fragments")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError(f"{label} port must be in 1..65535")
    return url.rstrip("/")


def is_loopback_url(url):
    """Return True when the URL targets a local loopback host."""
    return (urlsplit(url).hostname or "").lower() in ("127.0.0.1", "localhost", "::1")


def opener_for(url):
    """Select proxy-free loopback opener for local URLs and redirect-free opener otherwise."""
    return LOOPBACK_OPENER if is_loopback_url(url) else DIRECT_OPENER


def endpoint_scope(url):
    """Return a privacy-safe endpoint scope label without leaking private IPv4 addresses."""
    return "loopback" if is_loopback_url(url) else "remote"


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


def extract_usage(usage):
    """Extract and validate prompt, cached, and completion token counters from a usage object."""
    if not isinstance(usage, dict):
        raise ValueError("response missing usage object")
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


def _extract_tensorfold_meta(obj):
    """Extract TensorFold runtime token_ids, token_sha256, decode tok/s, and TTFT ms."""
    tf = obj.get("tensorfold")
    tf_dict = tf if isinstance(tf, dict) else {}
    tids = [check_nonneg_int(t, "tensorfold.token_ids") for t in tf_dict["token_ids"]] if isinstance(tf_dict.get("token_ids"), list) else None
    sha = tf_dict.get("token_sha256") if isinstance(tf_dict.get("token_sha256"), str) else None
    if sha is None and isinstance(obj.get("token_sha256"), str):
        sha = obj["token_sha256"]
    tps = None
    if tf_dict.get("tokens_per_second") is not None:
        tps = check_finite_nonneg(tf_dict["tokens_per_second"], "tensorfold.tokens_per_second")
    elif obj.get("decode_tok_s") is not None:
        tps = check_finite_nonneg(obj["decode_tok_s"], "decode_tok_s")
    ttft_ms = None
    if tf_dict.get("time_to_first_token") is not None:
        ttft_ms = round(check_finite_nonneg(tf_dict["time_to_first_token"], "tensorfold.time_to_first_token") * 1000.0, 3)
    elif obj.get("ttft_ms") is not None:
        ttft_ms = round(check_finite_nonneg(obj["ttft_ms"], "ttft_ms"), 3)
    return tids, sha, tps, ttft_ms


def _merge_stream_tool_calls(acc, deltas):
    """Accumulate OpenAI SSE streaming tool_calls deltas by index, failing closed on corruption."""
    for item in deltas:
        if not isinstance(item, dict):
            raise AssertionError("malformed SSE tool_calls delta (not an object)")
        idx = check_nonneg_int(item.get("index", 0), "tool_call.index")
        slot = acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        if isinstance(item.get("id"), str) and item["id"]:
            slot["id"] = item["id"]
        if isinstance(item.get("type"), str) and item["type"]:
            slot["type"] = item["type"]
        fn = item.get("function")
        if fn is not None and not isinstance(fn, dict):
            raise AssertionError("malformed SSE tool_calls delta (function must be an object)")
        if isinstance(fn, dict):
            if isinstance(fn.get("name"), str):
                slot["function"]["name"] += fn["name"]
            if isinstance(fn.get("arguments"), str):
                slot["function"]["arguments"] += fn["arguments"]


def _read_sse_reply(resp, t_start):
    """Read a streaming SSE chat completion response and measure real TTFT and decode span."""
    content_parts, reasoning_parts, tool_acc, token_ids = [], [], {}, []
    usage = finish_reason = server_token_sha = server_decode_tps = tf_token_ids = None
    t_first = t_last = None
    seen_done = False
    total_bytes = 0

    for raw_line in resp:
        total_bytes += len(raw_line)
        if total_bytes > MAX_RESPONSE_BYTES:
            raise RuntimeError("SSE response exceeded maximum byte cap")
        line = raw_line.decode("utf-8", errors="strict").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            seen_done = True
            break
        chunk = parse_json_strict(payload, "SSE chunk")
        if not isinstance(chunk, dict):
            raise RuntimeError("SSE chunk is not a JSON object")
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        tf_tids, tf_sha, tf_tps, _ = _extract_tensorfold_meta(chunk)
        if tf_tids is not None:
            tf_token_ids = tf_tids
        if tf_sha is not None:
            server_token_sha = tf_sha
        if tf_tps is not None:
            server_decode_tps = tf_tps
        if isinstance(chunk.get("token_ids"), list):
            token_ids.extend(check_nonneg_int(t, "token_id") for t in chunk["token_ids"])
        choices = chunk.get("choices") or []
        if not choices:
            continue
        c0 = choices[0]
        if c0.get("finish_reason") is not None:
            finish_reason = c0["finish_reason"]
        if isinstance(c0.get("token_ids"), list):
            token_ids.extend(check_nonneg_int(t, "token_id") for t in c0["token_ids"])
        delta = c0.get("delta") or {}
        emitted = False
        if isinstance(delta.get("content"), str) and delta["content"]:
            content_parts.append(delta["content"])
            emitted = True
        if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
            reasoning_parts.append(delta["reasoning_content"])
            emitted = True
        raw_delta_tools = delta.get("tool_calls")
        if raw_delta_tools is not None:
            if not isinstance(raw_delta_tools, list):
                raise AssertionError("malformed SSE delta.tool_calls (must be a list)")
            if raw_delta_tools:
                _merge_stream_tool_calls(tool_acc, raw_delta_tools)
                emitted = True
        if isinstance(delta.get("token_ids"), list) and delta["token_ids"]:
            token_ids.extend(check_nonneg_int(t, "token_id") for t in delta["token_ids"])
            emitted = True
        if emitted:
            now = time.perf_counter()
            t_first = now if t_first is None else t_first
            t_last = now

    t_end = time.perf_counter()
    if not seen_done:
        raise RuntimeError("SSE stream terminated without [DONE]")
    if tf_token_ids is not None and token_ids and tf_token_ids != token_ids:
        raise AssertionError("SSE stream token_ids diverged from tensorfold.token_ids")
    final_token_ids = tf_token_ids if tf_token_ids is not None else token_ids
    ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_span_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else None
    return {
        "content": "".join(content_parts), "reasoning_content": "".join(reasoning_parts),
        "tool_calls": [tool_acc[k] for k in sorted(tool_acc)],
        "token_ids": final_token_ids, "server_token_sha": server_token_sha, "usage": usage,
        "finish_reason": finish_reason,
        "ttft_ms": round(check_finite_nonneg(ttft_s * 1000.0, "ttft_ms"), 3),
        "turn_wall_ms": round(check_finite_nonneg((t_end - t_start) * 1000.0, "turn_wall_ms"), 3),
        "decode_span_s": decode_span_s, "server_decode_tps": server_decode_tps,
    }


def _read_json_reply(resp, t_start):
    """Read a non-streaming JSON chat completion response with strict bounds and parsing."""
    raw = resp.read(MAX_RESPONSE_BYTES + 1)
    t_end = time.perf_counter()
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RuntimeError("JSON response exceeded maximum byte cap")
    doc = parse_json_strict(raw.decode("utf-8", errors="strict"), "chat completion")
    if not isinstance(doc, dict):
        raise RuntimeError("chat completion response is not a JSON object")
    choices = doc.get("choices") or []
    if not choices:
        raise RuntimeError("chat completion response missing choices")
    c0 = choices[0]
    msg = c0.get("message") or {}
    tf_tids, server_token_sha, server_tps, tf_ttft_ms = _extract_tensorfold_meta(doc)
    if tf_tids is not None:
        token_ids = tf_tids
    else:
        tids = c0.get("token_ids") if isinstance(c0.get("token_ids"), list) else doc.get("token_ids")
        token_ids = [check_nonneg_int(t, "token_id") for t in tids] if isinstance(tids, list) else []
    wall_ms = round(check_finite_nonneg((t_end - t_start) * 1000.0, "turn_wall_ms"), 3)
    ttft_ms = tf_ttft_ms if tf_ttft_ms is not None else wall_ms
    raw_tools = msg.get("tool_calls")
    return {
        "content": msg.get("content") or "", "reasoning_content": msg.get("reasoning_content") or "",
        "tool_calls": [] if raw_tools is None else raw_tools,
        "token_ids": token_ids, "server_token_sha": server_token_sha,
        "usage": doc.get("usage"), "finish_reason": c0.get("finish_reason"),
        "ttft_ms": ttft_ms, "turn_wall_ms": wall_ms, "decode_span_s": None, "server_decode_tps": server_tps,
    }


def post_json(url, payload, api_key=None, timeout=120.0, extra_headers=None):
    """Send a JSON POST request and return strict-parsed JSON response."""
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    bench_auth.authorize(req, api_key)
    try:
        with opener_for(url).open(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} from {url}")
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise RuntimeError("response exceeded maximum byte cap")
            return parse_json_strict(raw.decode("utf-8", errors="strict"), url)
    except urllib.error.HTTPError as exc:
        detail = bench_auth.redact(exc.read(1024).decode("utf-8", errors="replace"), api_key)
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def execute_turn(base_url, model, messages, turn_spec, session_id, temperature, stream, api_key, timeout, seed=None):
    """Replay one chat turn, validate tool calls and usage, and compute response hash witness."""
    body = {
        "model": model, "messages": messages, "max_tokens": turn_spec["max_tokens"],
        "temperature": temperature, "stream": stream, "return_token_ids": True,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if seed is not None:
        body["seed"] = seed
    if turn_spec["tools"]:
        body["tools"] = turn_spec["tools"]
        body["tool_choice"] = "required" if turn_spec["expect_tool_call"] else "auto"

    headers = {"Content-Type": "application/json"}
    if session_id:
        headers["X-TensorFold-Session-Id"] = session_id
    url = f"{base_url}/v1/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    bench_auth.authorize(req, api_key)

    t_start = time.perf_counter()
    try:
        with opener_for(url).open(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"turn {turn_spec['turn']}: HTTP {resp.status}")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            reply = _read_sse_reply(resp, t_start) if (stream and "text/event-stream" in ctype) else _read_json_reply(resp, t_start)
    except urllib.error.HTTPError as exc:
        detail = bench_auth.redact(exc.read(1024).decode("utf-8", errors="replace"), api_key)
        raise RuntimeError(f"turn {turn_spec['turn']}: HTTP {exc.code}: {detail}") from exc

    prompt_toks, cached_toks, comp_toks = extract_usage(reply["usage"])
    norm_tools = validate_tool_calls(
        turn_spec["turn"], reply["tool_calls"], declared_tool_names(turn_spec["tools"]),
        turn_spec["expect_tool_call"], reply["finish_reason"],
    )
    if comp_toks == 0 and not reply["content"] and not norm_tools:
        raise AssertionError(f"turn {turn_spec['turn']}: empty assistant response")
    # Compare rendered output independently of token IDs; call IDs are transport metadata.
    rendered = {"content": reply["content"], "reasoning_content": reply["reasoning_content"],
                "tool_calls": [call["function"] for call in norm_tools], "finish_reason": reply["finish_reason"]}
    output_sha = sha256_text(json.dumps(rendered, sort_keys=True, separators=(",", ":")))
    if reply["token_ids"]:
        resp_sha = sha256_text(",".join(str(t) for t in reply["token_ids"]))
        hash_basis = "token_ids"
        if reply["server_token_sha"] and reply["server_token_sha"] != resp_sha:
            raise AssertionError(f"turn {turn_spec['turn']}: server token_sha256 mismatch")
    else:
        canon = json.dumps(
            {"content": reply["content"], "tool_calls": norm_tools, "finish_reason": reply["finish_reason"]},
            sort_keys=True, separators=(",", ":"),
        )
        resp_sha = sha256_text(canon)
        hash_basis = "canonical_output"

    decode_tps = None
    if reply["decode_span_s"] and comp_toks > 1:
        decode_tps = round(check_finite_nonneg((comp_toks - 1) / reply["decode_span_s"], "decode_tok_s"), 3)
    elif reply["server_decode_tps"] is not None and reply["server_decode_tps"] > 0.0:
        decode_tps = round(reply["server_decode_tps"], 3)

    reuse_ratio = round(cached_toks / prompt_toks, 6) if prompt_toks > 0 else 0.0
    check_finite_nonneg(reuse_ratio, "prefix_reuse_ratio")
    assistant_msg = {"role": "assistant", "content": reply["content"]}
    if norm_tools:
        assistant_msg["tool_calls"] = norm_tools
    return {
        "turn": turn_spec["turn"], "ttft_ms": reply["ttft_ms"], "turn_wall_ms": reply["turn_wall_ms"],
        "prompt_tokens": prompt_toks, "cached_tokens": cached_toks, "prefix_reuse_ratio": reuse_ratio,
        "completion_tokens": comp_toks, "decode_tok_s": decode_tps, "tool_calls_count": len(norm_tools),
        "tool_calls_valid": len(norm_tools), "expected_tool_call": turn_spec["expect_tool_call"],
        "finish_reason": reply["finish_reason"], "hash_basis": hash_basis, "response_sha256": resp_sha,
        "_output_sha256": output_sha,
        "_assistant_msg": assistant_msg, "_tool_calls": norm_tools, "_token_ids": reply["token_ids"],
    }


def run_freeze_resume_check(freeze_url, resume_url, prompt_text, pause_turn, steps, api_key, timeout):
    """Verify turn-boundary /v1/sessions/freeze -> /v1/sessions/thaw exact parity and clean up temp .tfsnap."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="tf-trace-snap-"))
    snap_path = tmp_dir / f"turn-{pause_turn}.tfsnap"
    prev_sigterm = None
    installed_sigterm = False
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        def _handle_sigterm(signum, _frame):
            raise SystemExit(128 + signum)

        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True
    try:
        ctrl = post_json(
            f"{freeze_url}/v1/sessions/control",
            {"prompt": prompt_text, "prefix_steps": 4, "steps": steps}, api_key=api_key, timeout=timeout,
        )
        ctrl_hash = ctrl.get("continuation_hash")
        if not isinstance(ctrl_hash, str) or not ctrl_hash:
            raise AssertionError(f"turn {pause_turn}: /v1/sessions/control missing continuation_hash")
        frozen = post_json(
            f"{freeze_url}/v1/sessions/freeze",
            {"prompt": prompt_text, "prefix_steps": 4, "tfsnap_path": str(snap_path),
             "tool_state": json.dumps({"pause_turn": pause_turn}, sort_keys=True)},
            api_key=api_key, timeout=timeout,
        )
        frozen_state = frozen.get("state_hash")
        if not isinstance(frozen_state, str) or not frozen_state:
            raise AssertionError(f"turn {pause_turn}: /v1/sessions/freeze missing state_hash")
        thaw_key = api_key if _same_auth_origin(resume_url, freeze_url) else None
        thawed = post_json(
            f"{resume_url}/v1/sessions/thaw",
            {"tfsnap_path": str(snap_path), "steps": steps,
             "control_hash": ctrl_hash, "freeze_ms": frozen.get("freeze_ms", 0.0)},
            api_key=thaw_key, timeout=timeout,
        )
        if thawed.get("exact_match") is not True or thawed.get("continuation_hash") != ctrl_hash:
            raise AssertionError(f"turn {pause_turn}: session freeze/thaw continuation hash diverged")
        receipt_obj = thawed.get("receipt") if isinstance(thawed.get("receipt"), dict) else {}
        thawed_state = thawed.get("state_hash") or receipt_obj.get("state_hash")
        if not isinstance(thawed_state, str) or not thawed_state or thawed_state != frozen_state:
            raise AssertionError(f"turn {pause_turn}: session freeze/thaw state_hash diverged")
        return {
            "checked": True, "pause_turn": pause_turn, "exact_match": True,
            "state_hash": frozen_state, "continuation_hash": thawed["continuation_hash"],
            "freeze_ms": round(check_finite_nonneg(frozen.get("freeze_ms", 0.0), "freeze_ms"), 3),
            "thaw_ms": round(check_finite_nonneg(thawed.get("thaw_ms", 0.0), "thaw_ms"), 3),
            "compression_ratio": round(check_finite_nonneg(frozen.get("compression_ratio", 1.0), "compression_ratio"), 3),
        }
    finally:
        snap_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)


def replay_session(base_url, trace, model, session_id, temperature, stream, api_key, timeout, seed=None,
                   check_freeze=False, resume_url=None, pause_turn=None):
    """Replay all turns of a multi-turn coding-agent trace and collect per-turn metrics."""
    history = [{"role": "system", "content": trace["system"]}] if trace["system"] else []
    results = []
    freeze_res = None
    t0 = time.perf_counter()
    has_explicit_pause = any(t["pause_boundary"] for t in trace["turns"])
    default_pause = None if (pause_turn is None and has_explicit_pause) else (
        pause_turn if pause_turn is not None else max(1, len(trace["turns"]) // 2)
    )

    for spec in trace["turns"]:
        if spec["messages"] is not None:
            req_messages = list(spec["messages"])
        else:
            for tr in spec.get("tool_results") or ():
                history.append({
                    "role": "tool", "tool_call_id": tr["tool_call_id"],
                    "name": tr["name"], "content": tr["content"],
                })
            if spec["user"] is not None:
                history.append({"role": "user", "content": spec["user"]})
            req_messages = list(history)

        rec = execute_turn(
            base_url, model, req_messages, spec, session_id, temperature, stream, api_key, timeout, seed=seed,
        )
        results.append(rec)
        if spec["messages"] is None:
            history.append(rec["_assistant_msg"])
            for tc in rec["_tool_calls"]:
                history.append({
                    "role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"],
                    "content": json.dumps({"ok": True, "turn": spec["turn"], "tool": tc["function"]["name"]}),
                })
        if check_freeze and freeze_res is None and (
            (default_pause is not None and spec["turn"] == default_pause) or (pause_turn is None and spec["pause_boundary"])
        ):
            prompt_summary = f"pause-turn-{spec['turn']}:{rec['response_sha256'][:16]}"
            freeze_res = run_freeze_resume_check(
                base_url, resume_url or base_url, prompt_summary, spec["turn"],
                min(spec["max_tokens"], 16), api_key, timeout,
            )

    if check_freeze and freeze_res is None:
        raise ValueError(f"--check-session-freeze did not match any turn (pause_turn={pause_turn!r})")
    wall_ms = round(check_finite_nonneg((time.perf_counter() - t0) * 1000.0, "session_wall_ms"), 3)
    return results, wall_ms, freeze_res


def run_benchmark(args):
    """Run the multi-turn agent trace benchmark, verify greedy invariance, and emit public receipts."""
    base_url = validate_url(args.url, "--url")
    resume_url = validate_url(args.resume_url, "--resume-url") if args.resume_url else None
    temp = check_finite_nonneg(args.temperature, "--temperature")
    timeout = check_finite_nonneg(args.timeout, "--timeout")
    if timeout <= 0.0:
        raise ValueError("--timeout must be > 0")
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be >= 1")
    if args.verify_repeat and temp != 0.0:
        raise ValueError("--verify-repeat requires --temperature 0.0")
    api_key = _resolve_api_key(args)

    if args.trace_file:
        trace = load_jsonl_trace(args.trace_file, default_max_tokens=args.max_tokens)
    else:
        trace = build_builtin_trace(args.turns, args.prefix_blocks, args.max_tokens, not args.no_require_tool_calls)

    trace_digest = sha256_text(json.dumps(trace, sort_keys=True, separators=(",", ":")))
    sess_id = None if args.no_session_header else (args.session_id or f"tf-trace-{trace_digest[:12]}")

    pass1, wall1_ms, freeze_res = replay_session(
        base_url, trace, args.model, sess_id, temp, not args.no_stream, api_key, timeout,
        seed=args.seed, check_freeze=args.check_session_freeze, resume_url=resume_url, pause_turn=args.pause_turn,
    )

    greedy_invariant = None
    if (args.verify_repeat or resume_url is not None) and temp == 0.0:
        replay_url = resume_url or base_url
        sess2 = None if sess_id is None else f"{sess_id}-r2"
        key2 = api_key if _same_auth_origin(replay_url, base_url) else None
        pass2, _, _ = replay_session(
            replay_url, trace, args.model, sess2, temp, not args.no_stream, key2, timeout, seed=args.seed,
        )
        for r1, r2 in zip(pass1, pass2):
            if r1["response_sha256"] != r2["response_sha256"] or r1["_token_ids"] != r2["_token_ids"]:
                raise AssertionError(
                    f"greedy hash divergence at turn {r1['turn']}: {r1['response_sha256']} != {r2['response_sha256']}"
                )
            if r1["_output_sha256"] != r2["_output_sha256"]:
                raise AssertionError(f"greedy output divergence at turn {r1['turn']}")
        greedy_invariant = True

    public_turns = [{k: v for k, v in r.items() if not k.startswith("_")} for r in pass1]
    receipt = bench_auth.redact({
        "schema_version": SCHEMA_VERSION, "status": "PASS", "code_rev": args.rev, "model": args.model,
        "endpoint_scope": endpoint_scope(base_url), "session_header_sent": sess_id is not None,
        "temperature": temp, "stream": not args.no_stream,
        "environment": {"os": platform.system(), "arch": platform.machine(), "python": platform.python_version()},
        "trace": {"label": trace["label"], "trace_sha256": trace_digest, "turn_count": len(trace["turns"])},
        "summary": summarize_session(pass1, wall1_ms, greedy_invariant, freeze_res),
        "turns": public_turns,
    }, api_key)

    json_text = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    md_text = render_markdown(receipt)
    assert_public_receipt_clean(json_text, md_text, api_key=api_key)
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "agent-trace-receipt.json").write_text(json_text, encoding="utf-8")
        (out_dir / "agent-trace-receipt.md").write_text(md_text, encoding="utf-8")
    return receipt


def build_parser():
    """Build CLI argument parser for the multi-turn coding-agent trace benchmark."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True, help="Live TensorFold OpenAI-compatible server base URL")
    p.add_argument("--resume-url", default=None, help="Optional second/restarted server URL for resume parity")
    p.add_argument("--model", default="served", help="Served model name for /v1/chat/completions")
    p.add_argument("--trace-file", default=None, help="Optional JSONL trace file (defaults to built-in 48-turn trace)")
    p.add_argument("--turns", type=int, default=48, help="Turn count for built-in coding-agent trace (default: 48)")
    p.add_argument("--prefix-blocks", type=int, default=8, help="Immutable prefix context blocks for built-in trace")
    p.add_argument("--max-tokens", type=int, default=64, help="Default max_tokens per turn")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 for greedy invariance)")
    p.add_argument("--seed", type=int, default=None, help="Optional deterministic sampling seed")
    p.add_argument("--session-id", default=None, help="Explicit X-TensorFold-Session-Id value")
    p.add_argument("--no-session-header", action="store_true", help="Omit X-TensorFold-Session-Id header")
    p.add_argument("--no-stream", action="store_true", help="Use non-streaming JSON responses instead of SSE")
    p.add_argument("--no-require-tool-calls", action="store_true", help="Do not require tool_calls on built-in turns")
    p.add_argument("--verify-repeat", action="store_true", help="Replay trace twice and assert greedy hash invariance")
    p.add_argument("--check-session-freeze", action="store_true", help="Run /v1/sessions/freeze+thaw at pause boundary")
    p.add_argument("--pause-turn", type=int, default=None, help="Turn index for --check-session-freeze")
    p.add_argument("--api-key-env", default=None, help="Optional env var holding Bearer API key")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds")
    p.add_argument("--rev", default="v1.5.0", help="TensorFold revision stamped into the public receipt")
    p.add_argument("--out-dir", default=None, help="Directory for agent-trace-receipt.json and agent-trace-receipt.md")
    return p


def parse_args(argv=None):
    """Parse CLI arguments and attach the parser for auth validation."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args._parser = parser
    return args


def main(argv=None):
    """CLI entrypoint emitting a concise JSON summary and exiting 0 on full pass."""
    receipt = run_benchmark(parse_args(argv))
    s = receipt["summary"]
    print(json.dumps({
        "status": receipt["status"], "trace": receipt["trace"]["label"], "turns": s["turns_completed"],
        "cold_turn1_ttft_ms": s["cold_turn1_ttft_ms"], "warm_turns_ttft_p50_ms": s["warm_turns_ttft_p50_ms"],
        "warm_prefix_reuse_ratio": s["warm_prefix_reuse_ratio"], "mean_decode_tok_s": s["mean_decode_tok_s"],
        "tool_calls_valid": s["tool_calls_valid"], "silent_tool_drops": s["silent_tool_drops"],
        "greedy_hash_invariant": s["greedy_hash_invariant"], "session_sha256": s["session_sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
