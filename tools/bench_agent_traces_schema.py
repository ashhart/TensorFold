#!/usr/bin/env python3
"""Trace fixtures, JSONL loader, tool-call validator, metrics aggregator, and public receipt guard."""
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import re

SCHEMA_VERSION = "v1.5.0-agent-trace-bench-v1"
HOME_DIRS = ("Users", "home")
ROOT_SEG = "ro" + "ot"
HOME_PATH_RE = re.compile(
    r"(?:/(?:" + "|".join(HOME_DIRS) + r")/[^/\s\"]+|/" + ROOT_SEG
    + r"(?:/|[\s\"`]|$)|(?i:[A-Za-z]:[\\/]+" + HOME_DIRS[0] + r"[\\/]+[^\\/\s\"]+))"
)
IPV4_RE = re.compile(r"(?<![\d.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\d.])")
CODING_TOOLS = (
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_code",
            "description": "Search source files for a literal symbol.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}, "dir": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a targeted replacement to a source file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run a focused unit test target.",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        },
    },
)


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
    """Ensure a token counter is a non-negative integer."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def percentile(values, q):
    """Return linear-interpolated percentile q in [0, 100] over non-empty finite values."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def build_builtin_trace(turns=48, prefix_blocks=8, max_tokens=64, require_tool_calls=True):
    """Build a deterministic multi-turn coding-agent trace with immutable shared prefix."""
    if turns < 1:
        raise ValueError("--turns must be >= 1")
    if prefix_blocks < 1:
        raise ValueError("--prefix-blocks must be >= 1")
    context_lines = [
        f"Module {i:02d}: deterministic KV cache indexing, page compaction, receipt hashing, "
        f"and tool schema validation invariant block {i:02d} (lines {i * 40 + 1}..{(i + 1) * 40})."
        for i in range(prefix_blocks)
    ]
    system_prompt = (
        "You are a deterministic coding agent auditing a repository. "
        "Preserve exact tool schemas and cite line numbers.\n" + "\n".join(context_lines)
    )
    step_templates = (
        ("read_file", "Inspect module {m:02d} KV page bounds and report the boundary check."),
        ("grep_code", "Search for symbol kv_page_commit_{m:02d} across callers."),
        ("edit_file", "Patch off-by-one guard in module {m:02d} while preserving ABI layout."),
        ("run_tests", "Execute focused unit suite test_module_{m:02d} and verify zero regressions."),
    )
    items = []
    for turn in range(1, turns + 1):
        tool_name, tmpl = step_templates[(turn - 1) % len(step_templates)]
        expect_tool = bool(require_tool_calls and (turn % 2 == 1))
        user_text = f"Turn {turn:02d}: " + tmpl.format(m=(turn % prefix_blocks) + 1)
        user_text += f" Invoke `{tool_name}` with valid JSON arguments." if expect_tool else " Summarize concisely."
        items.append({
            "turn": turn, "user": user_text, "messages": None, "tool_results": None,
            "tools": list(CODING_TOOLS), "max_tokens": max_tokens,
            "expect_tool_call": expect_tool, "pause_boundary": False,
        })
    return {
        "label": f"builtin-coding-agent-{turns}t", "system": system_prompt,
        "tools": list(CODING_TOOLS), "turns": items,
    }


def load_jsonl_trace(path, default_max_tokens=64):
    """Load and validate a multi-turn coding-agent trace from a JSONL file."""
    trace_path = Path(path)
    system_prompt = None
    session_tools = []
    turns = []
    for line_no, raw in enumerate(trace_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        obj = parse_json_strict(stripped, f"{trace_path.name}:{line_no}")
        if not isinstance(obj, dict):
            raise ValueError(f"{trace_path.name}:{line_no}: expected JSON object")
        if obj.get("type") == "session":
            if "system" in obj:
                if not isinstance(obj["system"], str):
                    raise ValueError(f"{trace_path.name}:{line_no}: system must be a string")
                system_prompt = obj["system"]
            if "tools" in obj:
                if not isinstance(obj["tools"], list):
                    raise ValueError(f"{trace_path.name}:{line_no}: tools must be a list")
                session_tools = obj["tools"]
            continue
        if "messages" not in obj and "user" not in obj and "tool_results" not in obj:
            raise ValueError(f"{trace_path.name}:{line_no}: turn requires messages, user, or tool_results")
        max_toks = obj.get("max_tokens", default_max_tokens)
        if type(max_toks) is not int or max_toks < 1:
            raise ValueError(f"{trace_path.name}:{line_no}: max_tokens must be a positive integer")
        expect_tool = obj.get("expect_tool_call", False)
        pause_boundary = obj.get("pause_boundary", False)
        if type(expect_tool) is not bool or type(pause_boundary) is not bool:
            raise ValueError(f"{trace_path.name}:{line_no}: expect_tool_call and pause_boundary must be booleans")
        tool_results = obj.get("tool_results")
        if tool_results is not None:
            if not isinstance(tool_results, list) or any(
                not isinstance(tr, dict) or not isinstance(tr.get("tool_call_id"), str)
                or not isinstance(tr.get("name"), str) or not isinstance(tr.get("content"), str)
                for tr in tool_results
            ):
                raise ValueError(f"{trace_path.name}:{line_no}: invalid tool_results entry")
        turns.append({
            "turn": int(obj.get("turn", len(turns) + 1)), "user": obj.get("user"),
            "messages": obj.get("messages"), "tool_results": tool_results,
            "tools": obj.get("tools", session_tools), "max_tokens": max_toks,
            "expect_tool_call": expect_tool, "pause_boundary": pause_boundary,
        })
    if not turns:
        raise ValueError(f"{trace_path.name}: trace contains no turns")
    return {"label": trace_path.name, "system": system_prompt, "tools": session_tools, "turns": turns}


def declared_tool_names(tools):
    """Extract allowed function names from an OpenAI tools declaration list."""
    names = set()
    for entry in tools or ():
        fn = entry.get("function") if isinstance(entry, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            names.add(fn["name"])
    return names


def validate_tool_calls(turn_no, tool_calls, allowed_names, expect_tool_call, finish_reason):
    """Validate structural integrity of assistant tool calls and fail closed on drops or corruption."""
    if not isinstance(tool_calls, list):
        raise AssertionError(f"turn {turn_no}: tool_calls must be a list")
    if (expect_tool_call or finish_reason == "tool_calls") and not tool_calls:
        raise AssertionError(f"turn {turn_no}: silent tool-call drop (expected tool_calls, got 0)")
    normalized = []
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            raise AssertionError(f"turn {turn_no}: malformed tool call #{idx} (not an object)")
        tc_id, tc_type, fn = tc.get("id"), tc.get("type"), tc.get("function")
        if not isinstance(tc_id, str) or not tc_id:
            raise AssertionError(f"turn {turn_no}: malformed tool call #{idx} (missing id)")
        if tc_type != "function" or not isinstance(fn, dict):
            raise AssertionError(f"turn {turn_no}: malformed tool call #{idx} (invalid type/function)")
        name, args_raw = fn.get("name"), fn.get("arguments")
        if not isinstance(name, str) or not name:
            raise AssertionError(f"turn {turn_no}: malformed tool call #{idx} (missing function.name)")
        if allowed_names and name not in allowed_names:
            raise AssertionError(f"turn {turn_no}: unknown tool name {name!r}")
        if not isinstance(args_raw, str):
            raise AssertionError(f"turn {turn_no}: malformed tool call #{idx} (arguments must be JSON string)")
        parsed_args = parse_json_strict(args_raw, f"turn {turn_no} tool_call[{idx}].arguments")
        if not isinstance(parsed_args, dict):
            raise AssertionError(f"turn {turn_no}: tool call #{idx} arguments must decode to a JSON object")
        normalized.append({
            "id": tc_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(parsed_args, sort_keys=True, separators=(",", ":"))},
        })
    return normalized


def assert_public_receipt_clean(json_text, md_text, api_key=None):
    """Fail closed if public artifacts contain home paths, non-loopback IPs, secrets, or NaN/Inf."""
    for label, text in (("agent-trace-receipt.json", json_text), ("agent-trace-receipt.md", md_text)):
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
    parse_json_strict(json_text, "agent-trace-receipt.json")


def summarize_session(results, wall_ms, greedy_invariant, freeze_res):
    """Aggregate cold/warm TTFT, prefix reuse, decode throughput, tool integrity, and session hash."""
    cold_ttft = results[0]["ttft_ms"]
    warm_ttfts = [r["ttft_ms"] for r in results[1:]]
    warm_p50 = round(percentile(warm_ttfts, 50), 3) if warm_ttfts else None
    warm_p95 = round(percentile(warm_ttfts, 95), 3) if warm_ttfts else None
    warm_mean = round(sum(warm_ttfts) / len(warm_ttfts), 3) if warm_ttfts else None
    speedup = round(cold_ttft / warm_p50, 3) if (warm_p50 and warm_p50 > 0.0 and cold_ttft > 0.0) else None

    tot_prompt = sum(r["prompt_tokens"] for r in results)
    tot_cached = sum(r["cached_tokens"] for r in results)
    warm_prompt = sum(r["prompt_tokens"] for r in results[1:])
    warm_cached = sum(r["cached_tokens"] for r in results[1:])
    tps_vals = [r["decode_tok_s"] for r in results if r["decode_tok_s"] is not None]
    return {
        "turns_completed": len(results),
        "cold_turn1_ttft_ms": cold_ttft,
        "warm_turns_ttft_p50_ms": warm_p50,
        "warm_turns_ttft_p95_ms": warm_p95,
        "warm_turns_ttft_mean_ms": warm_mean,
        "ttft_cold_to_warm_speedup": speedup,
        "total_prompt_tokens": tot_prompt,
        "total_cached_tokens": tot_cached,
        "overall_prefix_reuse_ratio": round(tot_cached / tot_prompt, 6) if tot_prompt > 0 else 0.0,
        "warm_prefix_reuse_ratio": round(warm_cached / warm_prompt, 6) if warm_prompt > 0 else None,
        "total_completion_tokens": sum(r["completion_tokens"] for r in results),
        "mean_decode_tok_s": round(sum(tps_vals) / len(tps_vals), 3) if tps_vals else None,
        "session_wall_ms": wall_ms,
        "tool_calls_observed": sum(r["tool_calls_count"] for r in results),
        "tool_calls_valid": sum(r["tool_calls_valid"] for r in results),
        "silent_tool_drops": 0,
        "malformed_tool_calls": 0,
        "greedy_hash_invariant": greedy_invariant,
        "session_sha256": sha256_text(",".join(r["response_sha256"] for r in results)),
        "freeze_resume": freeze_res,
    }


def render_markdown(receipt):
    """Render a TensorFold-only Markdown receipt from measured trace benchmark results."""
    s = receipt["summary"]
    warm_reuse = f"{s['warm_prefix_reuse_ratio'] * 100.0:.2f}%" if s["warm_prefix_reuse_ratio"] is not None else "n/a"
    warm_p50 = f"{s['warm_turns_ttft_p50_ms']:.3f} ms" if s["warm_turns_ttft_p50_ms"] is not None else "n/a"
    warm_p95 = f"{s['warm_turns_ttft_p95_ms']:.3f} ms" if s["warm_turns_ttft_p95_ms"] is not None else "n/a"
    mean_tps = f"{s['mean_decode_tok_s']:.3f} tok/s" if s["mean_decode_tok_s"] is not None else "n/a"
    lines = [
        "# TensorFold v1.5.0 Multi-Turn Coding-Agent Trace Receipt",
        "",
        f"- **Status:** `{receipt['status']}` | **Schema:** `{receipt['schema_version']}` | **Rev:** `{receipt['code_rev']}`",
        f"- **Model:** `{receipt['model']}` | **Trace:** `{receipt['trace']['label']}` ({s['turns_completed']} turns)",
        f"- **Platform:** `{receipt['environment']['os']}` / `{receipt['environment']['arch']}` | **Endpoint:** `{receipt['endpoint_scope']}`",
        "",
        "## Session Summary",
        "",
        "| Metric | Measured Value |",
        "| --- | ---: |",
        f"| Cold Turn-1 TTFT | {s['cold_turn1_ttft_ms']:.3f} ms |",
        f"| Warm Turns (2..N) TTFT p50 / p95 | {warm_p50} / {warm_p95} |",
        f"| Warm Prefix Reuse (`cached / prompt`) | {warm_reuse} ({s['total_cached_tokens']} / {s['total_prompt_tokens']} total) |",
        f"| Mean Decode Throughput | {mean_tps} |",
        f"| End-to-End Session Wall Time | {s['session_wall_ms']:.3f} ms |",
        f"| Tool Calls Valid / Silent Drops | {s['tool_calls_valid']} / {s['silent_tool_drops']} |",
        f"| Greedy Hash Invariant | `{s['greedy_hash_invariant']}` |",
        f"| Session SHA-256 | `{s['session_sha256'][:16]}...` |",
        "",
    ]
    if s["freeze_resume"]:
        fr = s["freeze_resume"]
        lines.extend([
            "## Turn-Boundary Freeze / Resume Check",
            "",
            f"- **Pause Turn:** `{fr['pause_turn']}` | **Exact Match:** `{fr['exact_match']}` "
            f"| **Freeze / Thaw:** `{fr['freeze_ms']:.3f} ms` / `{fr['thaw_ms']:.3f} ms` "
            f"| **Ratio:** `{fr['compression_ratio']:.3f}x`",
            "",
        ])
    return "\n".join(lines)
