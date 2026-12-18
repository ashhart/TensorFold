"""Decode speed of an OpenAI-compatible server under concurrent requests (bench_openai's prompts and settings).

Default: four cells (code and chat prompts, sampled and greedy). In each cell N requests of the same prompt start
at once, stream i with seed ``seed + i`` (greedy: all ``seed``), each ``--tokens`` long with ignore_eos. Per stream: decode tok/s =
(tokens - 1) / (last token - first token) and time to first token. Aggregate tok/s = the streams' tokens after
their first / (last token of any stream - first token of any stream). Medians over ``--reps``.

``--mixed``: request i takes prompt i % 2 and seed seed + i // 2. The steady aggregate needs every stream measured
and a shared output window. It estimates tokens from the characters each stream delivered in that window.
``--alone``: runs every request alone first and checks each concurrent reply's token-id hash (``token_sha256``)
against it; ``--serial`` checks the alone runs against ``"draft": false``. Both counts are a report, not a gate:
the cell names them ``vacuous`` when they compared nothing (``alone``: a rep with fewer than two observed decode
spans, or without overlap between those spans; ``serial``: the drafted runs accepted no draft, or the plain ones drafted,
or the server reports no draft counters). ``--no-seed``: sampled requests carry
no seed (mlx_lm's server batches only those), for measuring a standard; no hash checks then. Run a standard with its
prompt cache off (mlx_lm: ``--prompt-cache-size 0``): a cached reply can arrive as one text piece. Tokens come from
the reply's usage. A request that fails to connect or errors counts in ``failed``; one whose text came in fewer than
``MIN_PIECES`` pieces counts in ``unmeasured``; neither enters the rates. ``--stagger-ms`` spaces the starts (a
server with a small listen backlog resets simultaneous connections; those resets are reported, not hidden).
Each request also carries bench_metrics' figures (prompt/TTFT tok/s, token ITL/TPOT, chunk estimates, round gaps) and
bench_stream's boundaries and completion class (docs/cache-benchmarks.md defines them); each rep pools them over its
streams, and each cell gives medians ("request" and "pooled") and its completion classes.
Every stream of a default cell sends the same prompt (greedy: and gets the same reply), so a mixture-of-experts
model routes all of them to the same experts, which can flatter multi-stream rates. ``--prompts FILE`` (for example
tools/bench_prompts.json) runs one "distinct" cell instead, where request i sends the file's item i (modulo its length).
Standard library only.

  python3 tools/bench_concurrent.py http://127.0.0.1:8080 MODEL --levels 1,2,4,8 --alone --output out.json
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

from bench_evidence import token_equal
from bench_auth import authorize, read_api_key, redact
from bench_args import validate_temperatures
import bench_metrics
import bench_stream
import bench_timing
import bench_thinking

if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11+ is required (this is {sys.version.split()[0]}); "
             "TensorFold's tools use PEP 604 unions. Try: python3.12 tools/bench_concurrent.py ...")

MIN_PIECES = 4           # text pieces a reply needs before its span is timed
_MAX_JSON_DEPTH = 128


def _valid_http_base(url: str, *, allow_bare: bool = False) -> str:
    if type(url) is not str or not url.strip() or any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError("base URL must be an http:// or https:// URL without control characters")
    try:
        parsed = urllib.parse.urlsplit(url)
        _ = parsed.hostname
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("base URL is malformed or has an invalid port") from exc
    if parsed.query or parsed.fragment:
        raise ValueError("base URL must not include a query or fragment")
    if parsed.scheme:
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("base URL must use http:// or https:// with a host")
    elif not allow_bare or "://" in url:
        raise ValueError("base URL must use http:// or https:// with a host")
    return url.rstrip("/")


def _finite_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _safe_div(num, den) -> float | None:
    try:
        out = num / den
    except (OverflowError, ZeroDivisionError):
        return None
    return out if math.isfinite(out) else None


def _check_json_depth(text: str, limit: int = _MAX_JSON_DEPTH) -> None:
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "]}":
            if depth > 0:
                depth -= 1


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {token}")
    return value


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _loads_json(text: str):
    _check_json_depth(text)
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_pairs,
    )


def _write_json_atomic(path: str | Path, document: dict) -> None:
    payload = json.dumps(document, indent=1, allow_nan=False) + "\n"
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.resolve().parent, prefix=".bench-concurrent-", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(payload)
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)

PROMPTS = [
    {"name": "code", "kind": "completion",
     "prompt": "Write a short Python function that computes the Fibonacci sequence and explain it."},
    {"name": "chat", "kind": "chat",
     "prompt": "Explain how matrix multiplication uses a GPU in plain English, then give a small numerical example."},
]


def stream(base: str, model: str, item: dict, tokens: int, temperature: float, seed: int | None,
           draft: bool = True, gate: threading.Barrier | None = None, *, api_key: str | None = None,
           cancel: threading.Event | None = None) -> dict:
    try:
        return _stream(base, model, item, tokens, temperature, seed, draft, gate, api_key, cancel)
    except Exception as exc:  # noqa: BLE001 - a failed request is reported, not fatal
        if gate is not None:
            gate.abort()
        return failed_run(item, seed, type(exc).__name__)


def failed_run(item: dict, seed: int | None, error: str) -> dict:
    return {"prompt": item["name"], "seed": seed, "sent": None, "first": None, "last": None, "tokens": None,
            "pieces": [], "ttft_s": None, "decode_tps": None, "token_sha": None, "token_sha256": None,
            "completed": None, "error": error, "complete": False, "prompt_tokens": None,
            "cached_tokens": None, "cache_state": "unverified", "output_sha256": None, "tool_calls": None,
            "tool_sha256": None, **bench_stream.EMPTY, **bench_thinking.receipt(item)}


def _stream(base: str, model: str, item: dict, tokens: int, temperature: float, seed: int | None, draft: bool,
            gate: threading.Barrier | None, api_key: str | None = None, cancel: threading.Event | None = None) -> dict:
    base = _valid_http_base(base)
    body = {"model": model, "max_tokens": tokens, "temperature": temperature, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True}
    if seed is not None:
        body["seed"] = seed
    if not draft:
        body["draft"] = False
    if "cache_salt" in item:
        body["cache_salt"] = item["cache_salt"]
    if temperature > 0:
        body.update(top_k=20, top_p=0.95)
    if item["kind"] == "chat":
        url = base + "/v1/chat/completions"
        body["messages"] = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
        if bench_thinking.request_off(item):
            body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        url = base + "/v1/completions"
        body["prompt"] = item["prompt"]
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    authorize(req, api_key)
    if gate is not None:
        gate.wait(timeout=30)
    sent = time.perf_counter()
    reply = bench_stream.Collector(sent)
    with urllib.request.urlopen(req, timeout=1800) as resp:
        reply.read(resp, cancel)
    if reply.end == "error":
        raise RuntimeError("server_stream_error")
    completed = time.perf_counter()
    complete = reply.end == "done"
    # reasoning counts: its tokens are in completion_tokens, so the clock starts with them
    pieces = reply.pieces
    observed = reply.evidence.finish(reply.usage, reply.runtime, complete)
    n = observed["tokens"]
    out = {"prompt": item["name"], "seed": seed, "sent": sent, "first": None, "last": None, "tokens": n,
           "pieces": pieces, "completed": completed, "ttft_s": None, "decode_tps": None, **observed,
           **reply.receipt()}
    if not complete:
        out["error"] = "client_cancelled" if reply.end == "cancelled" else "incomplete_stream"
    if pieces:
        first, last = pieces[0][0], pieces[-1][0]
        out.update(first=first, last=last, ttft_s=first - sent if complete else None)
        if complete and n is not None and n > 1 and last > first and len(pieces) >= MIN_PIECES:
            out["decode_tps"] = (n - 1) / (last - first)
        else:
            out["unmeasured"] = True
    else:
        out["unmeasured"] = True
    return {**out, **bench_timing.request(out), **bench_metrics.request(out), **bench_thinking.receipt(item)}


def together(base: str, model: str, specs: list[tuple[dict, int | None]], tokens: int, temperature: float,
             stagger_ms: float = 0.0, *, api_key: str | None = None) -> list[dict]:
    if not bench_timing.timestamp(stagger_ms):
        raise ValueError("stagger_ms must be finite and nonnegative")
    if not specs:
        return []
    gate = threading.Barrier(len(specs))
    out = [failed_run(item, seed, "worker_incomplete") for item, seed in specs]

    def run(i: int) -> None:
        item, seed = specs[i]
        try:
            if stagger_ms:
                gate.wait(timeout=30)
                time.sleep(i * stagger_ms / 1e3)
                out[i] = stream(base, model, item, tokens, temperature, seed, api_key=api_key)
            else:
                out[i] = stream(base, model, item, tokens, temperature, seed, gate=gate, api_key=api_key)
        except Exception as exc:  # noqa: BLE001 - retain failures outside the HTTP request too
            gate.abort()
            out[i] = failed_run(item, seed, type(exc).__name__)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(specs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def _measured_run(run: dict) -> bool:
    if not isinstance(run, dict):
        return False
    tps = _finite_number(run.get("decode_tps"))
    first = _finite_number(run.get("first"))
    last = _finite_number(run.get("last"))
    tokens = run.get("tokens")
    return (
        tps is not None and first is not None and last is not None and last >= first
        and type(tokens) is int and tokens >= 1 and _finite_number(tokens) is not None
    )


def aggregates(runs: list[dict]) -> dict:
    done = [r for r in runs if _measured_run(r)]
    out: dict = {"failed": sum(1 for r in runs if isinstance(r, dict) and r.get("error")),
                 "unmeasured": sum(1 for r in runs if isinstance(r, dict) and r.get("unmeasured")),
                 "aggregate_tps": 0.0, "steady_overlap_s": None, "measured_decode_requests": len(done),
                 **bench_timing.workload(runs)}
    if not done:
        return out
    first = min(float(r["first"]) for r in done)
    last = max(float(r["last"]) for r in done)
    span = last - first
    if math.isfinite(span) and span > 0:
        rate = _safe_div(sum(r["tokens"] - 1 for r in done), span)
        if rate is not None:
            out["aggregate_tps"] = rate
    if len(done) < 2 or len(done) != len(runs) or not out["timing_valid"]:
        return out
    lo, hi = max(float(r["first"]) for r in done), min(float(r["last"]) for r in done)
    overlap = hi - lo
    if math.isfinite(overlap) and overlap > 0:
        share = 0.0
        for r in done:
            pieces = r.get("pieces")
            if not isinstance(pieces, list):
                return out
            chars = 0
            in_window = 0
            for pair in pieces:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    return out
                t_val = _finite_number(pair[0])
                c_val = pair[1]
                if t_val is None or type(c_val) is not int or c_val < 0:
                    return out
                chars += c_val
                if lo <= t_val <= hi:
                    in_window += c_val
            part = _safe_div(r["tokens"] * in_window, chars or 1)
            if part is None:
                return out
            share += part
            if not math.isfinite(share):
                return out
        steady = _safe_div(share, overlap)
        if steady is not None:
            out["steady_tps"] = steady
            out["steady_overlap_s"] = overlap
    return out


METRICS = ("prompt_ttft_tps", "prefill_tps", "itl_mean_ms", "itl_p50_ms", "itl_p95_ms", "tpot_ms",
           "chunk_tpot_estimate_ms", "round_gap_p50_ms", "round_gap_p95_ms", "tokens_per_chunk",
           *bench_stream.BOUNDARIES)
POOLED = ("aggregate_prompt_ttft_tps", "aggregate_prefill_tps", "itl_mean_ms", "itl_p50_ms", "itl_p95_ms", "tpot_ms",
          "chunk_tpot_estimate_ms", "round_gap_p50_ms", "round_gap_p95_ms", "tokens_per_chunk")


def overlapped(runs: list[dict]) -> bool | None:
    """True when two streams decoded at once (one's first token before another's last); None under two streams."""
    spans = []
    for r in runs:
        if not isinstance(r, dict):
            continue
        first = _finite_number(r.get("first"))
        last = _finite_number(r.get("last"))
        if first is not None and last is not None and first <= last:
            spans.append((first, last))
    spans.sort()
    return any(b[0] < a[1] for a, b in zip(spans, spans[1:])) if len(spans) > 1 else None


def draft_count(run: dict, key: str) -> int | None:
    """A run's speculative count, None when the server reported none."""
    value = (run.get("speculative") or {}).get(key)
    return value if type(value) is int and value >= 0 else None


def cache_pairs(pairs) -> dict:
    """Count observed cache states in comparison order, independently of token equality."""
    return dict(Counter(f"{left['cache_state']}/{right['cache_state']}" for left, right in pairs))


def serial_evidence(alone: dict) -> dict:
    """Drafts the alone runs accepted and the ``"draft": false`` runs drafted; ``vacuous`` says why that proves none."""
    accepted = [draft_count(r, "accepted") for r in alone.values()]
    plain = [draft_count(r.get("serial_run") or {}, "drafted") for r in alone.values()]
    out = {"accepted": sum(v or 0 for v in accepted), "plain_drafted": sum(v or 0 for v in plain)}
    if None in accepted or None in plain:
        out["vacuous"] = "the server reported no draft counters for some runs"
    elif not out["accepted"]:
        out["vacuous"] = "the drafted runs accepted no draft"
    elif out["plain_drafted"]:
        out["vacuous"] = f"the \"draft\": false runs drafted {out['plain_drafted']} tokens"
    return out


def median(values) -> float | None:
    """The median of the values that are not None, rounded to 3 places; None when there are none."""
    got = [num for v in values if (num := _finite_number(v)) is not None]
    if not got:
        return None
    mid = statistics.median(got)
    return round(mid, 3) if math.isfinite(mid) else None


def distinct(path: str) -> list[dict]:
    """``--prompts``' file: a JSON list of {"name", "kind", "prompt"} items with unique names."""
    with open(path, encoding="utf-8") as f:
        items = _loads_json(f.read())
    ok = isinstance(items, list) and len(items) > 0 and all(
        isinstance(x, dict) and isinstance(x.get("name"), str) and x["name"].strip()
        and x.get("kind") in ("chat", "completion")
        and isinstance(x.get("prompt"), str) and x["prompt"].strip() for x in items)
    if not ok or len({x["name"] for x in items}) != len(items):
        raise ValueError("--prompts: expected a JSON list of {name, kind, prompt} items with unique names")
    return [{"name": x["name"], "kind": x["kind"], "prompt": x["prompt"]} for x in items]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("model")
    p.add_argument("--levels", default="4", help="concurrent requests, a comma list")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--temperatures", default="1.0,0")
    p.add_argument("--mixed", action="store_true", help="request i takes prompt i %% 2 (sampled only)")
    p.add_argument("--alone", action="store_true",
                   help="check each reply's full token_sha256 against its request alone")
    p.add_argument("--serial", action="store_true", help="check the alone runs against \"draft\": false")
    p.add_argument("--no-seed", action="store_true", help="sampled requests without a seed (standards; no checks)")
    p.add_argument("--stagger-ms", type=float, default=0.0, help="start request i this many ms after request i - 1")
    p.add_argument("--prompts", metavar="FILE",
                   help="one cell where request i sends item i %% len of this JSON list (tools/bench_prompts.json)")
    p.add_argument("--label", default="")
    p.add_argument("--output")
    p.add_argument("--compare-receipt", metavar="FILE", help="flag rows whose thinking label differs from this receipt")
    p.add_argument("--api-key-env", metavar="NAME", help="read the bearer API key from this environment variable")
    args = p.parse_args(argv)
    try:
        args.base = _valid_http_base(args.base, allow_bare=True)
    except ValueError as exc:
        p.error(str(exc))
    if not args.model.strip() or any(ord(c) < 32 or ord(c) == 127 for c in args.model):
        p.error("model must be a non-empty string without control characters")
    if args.tokens < 1:
        p.error("--tokens must be greater than 0")
    if args.reps < 1:
        p.error("--reps must be greater than 0")
    try:
        levels = [int(x) for x in args.levels.split(",")]
    except ValueError:
        p.error("--levels must be a comma-separated list of positive integers")
    if any(n < 1 for n in levels):
        p.error("--levels must be a comma-separated list of positive integers")
    if not bench_timing.timestamp(args.stagger_ms):
        p.error("--stagger-ms must be finite and nonnegative")
    api_key = read_api_key(p, args.api_key_env)
    if not args.mixed:
        validate_temperatures(p, args.temperatures)
    try:
        previous = bench_thinking.load_comparison(args.compare_receipt)
    except (OSError, ValueError, TypeError):
        p.error("cannot read comparison receipt")
    if args.no_seed:
        args.alone = args.serial = False
    temps = [1.0] if args.mixed else [float(t) for t in args.temperatures.split(",")]
    if args.prompts and args.mixed:
        p.error("--prompts and --mixed are exclusive")
    pool = PROMPTS
    if args.prompts:
        try:
            pool = distinct(args.prompts)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    capabilities = bench_thinking.discover(args.base, args.model, api_key)
    switch = capabilities["thinking_switch"]
    pool = bench_thinking.configure(pool, capabilities)
    cells = [None] if args.mixed or args.prompts else pool
    report: dict = {"label": args.label, "tokens": args.tokens, "mixed": args.mixed, "cells": [],
                    "deprecated_keys": bench_metrics.NOTE, "collector_us_per_chunk": round(bench_stream.overhead(), 2)}
    report["thinking_switch"] = switch
    report["thinking_applicable"] = capabilities["thinking_applicable"]
    if args.prompts:
        report["prompts"] = [q["name"] for q in pool]
    for temp in temps:
        for item in cells:
            specs: list[tuple[dict, int | None]]
            if args.prompts:
                specs = [(pool[i % len(pool)], args.seed + i if temp > 0 else args.seed) for i in range(max(levels))]
            elif args.mixed or item is None:
                specs = [(pool[i % len(pool)], args.seed + i // 2) for i in range(max(levels))]
            else:
                specs = [(item, args.seed + i if temp > 0 else args.seed) for i in range(max(levels))]
            if args.no_seed:
                specs = [(spec[0], None) for spec in specs]
            together(args.base, args.model, specs[:1], 16, temp, api_key=api_key)  # warm-up
            alone: dict[tuple[str, int | None], dict] = {}
            if args.alone or args.serial:
                for spec in specs:
                    key = (spec[0]["name"], spec[1])
                    if key not in alone:
                        alone[key] = stream(args.base, args.model, spec[0], args.tokens, temp, spec[1], api_key=api_key)
            if args.serial:
                for key, ref in alone.items():
                    serial = stream(args.base, args.model, next(q for q in pool if q["name"] == key[0]),
                                    args.tokens, temp, key[1], draft=False, api_key=api_key)
                    ref["serial_equal"] = token_equal(serial, ref)
                    ref["serial_run"] = serial
            for n in levels:
                reps = []
                for _ in range(args.reps):
                    runs = together(args.base, args.model, specs[:n], args.tokens, temp, args.stagger_ms, api_key=api_key)
                    rep = aggregates(runs)
                    rep["per_stream_tps"] = [round(r["decode_tps"], 1) for r in runs if r["decode_tps"] is not None]
                    rep["ttft_s"] = [round(r["ttft_s"], 2) if r["ttft_s"] is not None else None for r in runs]
                    rep["errors"] = [r["error"] for r in runs if r.get("error")]
                    rep["thinking_modes"] = sorted({r["thinking"] for r in runs if "thinking" in r})
                    rep["requests"] = [{k: r.get(k) for k in ("prompt_tokens", "ttft_s", "decode_tps", "thinking", "thinking_off_requested",
                                                              "completion", "token_timing", *METRICS)}
                                       for r in runs]
                    rep["pooled"] = bench_metrics.pooled(runs)
                    rep["evidence"] = [{k: r.get(k) for k in ("prompt_tokens", "cached_tokens", "tokens",
                                       "cache_state", "complete", "token_sha", "token_sha256", "output_sha256",
                                       "completion", "finish_reasons", "tool_calls", "tool_sha256", "speculative")}
                                       for r in runs]
                    rep["client_intervals"] = [{"start": r["sent"], "first": r.get("first"),
                                                "last": r.get("last"), "end": r.get("completed"),
                                                **bench_timing.request(r)} for r in runs]
                    rep["overlapped"] = overlapped(runs)
                    if alone:
                        # None: the request or its solo run failed (not an exactness result)
                        rep["equal_alone"] = [token_equal(alone[(r["prompt"], r["seed"])], r) for r in runs]
                        fields = ("prompt_tokens", "cached_tokens", "cache_state", "tokens", "token_sha256",
                                  "output_sha256", "complete", "error", "thinking")
                        rep["comparisons"] = []
                        for r in runs:
                            ref = alone[(r["prompt"], r["seed"])]
                            pair = {"concurrent": r, "alone": ref, "serial": ref.get("serial_run", {})}
                            rep["comparisons"].append({k: {f: v.get(f) for f in fields} for k, v in pair.items()})
                    reps.append(rep)
                name = "distinct" if args.prompts else "mixed" if args.mixed or item is None else item["name"]
                cell = {"prompt": name, "temperature": temp,
                        **(bench_thinking.receipt(item) if item is not None else {"thinking": "per request", "thinking_switch": switch}),
                        "streams": n, "failed": sum(r["failed"] for r in reps),
                        "unmeasured": sum(r["unmeasured"] for r in reps),
                        "aggregate_tps": round(statistics.median(r["aggregate_tps"] for r in reps), 1),
                        "per_stream_tps": round(statistics.median([v for r in reps for v in r["per_stream_tps"]] or [0.0]), 1),
                        "ttft_s_max": max((t for r in reps for t in r["ttft_s"] if t is not None), default=None)}
                # request: medians over every request of every rep; pooled: medians of the reps' pooled figures
                asked = [q for r in reps for q in r["requests"]]
                cell["request"] = {k: median(q.get(k) for q in asked) for k in ("ttft_s", "decode_tps", *METRICS)}
                cell["pooled"] = {k: median(r["pooled"].get(k) for r in reps) for k in POOLED}
                classes = [q["completion"] for q in asked]
                cell["completions"] = {c: classes.count(c) for c in sorted(set(classes), key=str)}
                valid = all(r["timing_valid"] for r in reps)
                cell["timing_valid"] = valid
                for key in ("end_to_end_tps", "makespan_s"):
                    cell[key] = statistics.median(r[key] for r in reps) if valid else None
                steady = all(r["steady_overlap_s"] is not None for r in reps)
                cell["steady_overlap_s"] = statistics.median(r["steady_overlap_s"] for r in reps) if steady else None
                if steady:
                    cell["steady_tps"] = round(statistics.median(r["steady_tps"] for r in reps), 1)
                if alone:
                    checks = [v for r in reps for v in r["equal_alone"]]
                    cell["alone"] = {"equal": checks.count(True), "unequal": checks.count(False),
                                     "failed": checks.count(None)}
                    cell["cache_pairs"] = {"concurrent_vs_alone": cache_pairs(
                        (row["concurrent"], row["alone"]) for rep in reps for row in rep["comparisons"])}
                    apart = sum(r["overlapped"] is False for r in reps)
                    unknown = sum(r["overlapped"] is None for r in reps)
                    reasons = []
                    if apart:
                        reasons.append(f"{apart} of {len(reps)} reps had no two streams decoding at once")
                    if unknown:
                        reasons.append(f"{unknown} of {len(reps)} reps had fewer than two observed decode spans")
                    if reasons:
                        cell["alone"]["vacuous"] = "; ".join(reasons)
                if args.serial:
                    keys = {(prompt["name"], seed) for prompt, seed in specs[:n]}
                    references = {key: alone[key] for key in keys}
                    checks = [ref["serial_equal"] for ref in references.values()]
                    cell["serial"] = {"equal": checks.count(True), "unequal": checks.count(False),
                                      "failed": checks.count(None), **serial_evidence(references)}
                    cell["cache_pairs"]["alone_vs_serial"] = cache_pairs(
                        (ref, ref["serial_run"]) for ref in references.values())
                errors = sorted({e for r in reps for e in r["errors"]})
                if errors:
                    cell["errors"] = errors[:3]
                if item is None:
                    cell["thinking_modes"] = sorted({mode for rep in reps for mode in rep.get("thinking_modes", [])})
                cell = bench_thinking.comparison(cell, previous)
                print(json.dumps(redact({"label": args.label, **cell}, api_key), allow_nan=False), flush=True)
                report["cells"].append({**cell, "reps": reps})
    if args.output:
        _write_json_atomic(args.output, redact(report, api_key))


if __name__ == "__main__":
    main()
