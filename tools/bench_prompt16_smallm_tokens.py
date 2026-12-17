#!/usr/bin/env python3
"""Compare greedy served tokens with independent exact-length prompts.

Run with the server's prefix cache disabled (TF_KV_SHARE=0), then run baseline,
candidate, baseline in that order for an A/B/A measurement. Use the same
checkpoint, engine, GPU and prompt source for all three receipts; any cache hit
is rejected, and each measured prompt begins with a distinct token.
"""
import argparse
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from bench_auth import authorize, read_api_key
from bench_evidence import token_equal
import bench_metrics
import bench_stream
import bench_thinking

_MAX_JSON_DEPTH = 128
_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_SOURCE_BYTES = 64 * 1024 * 1024
_MAX_SSE_LINE_BYTES = 1024 * 1024
_MAX_SSE_TOTAL_BYTES = 64 * 1024 * 1024
_MAX_TOKEN_ID = 0xFFFFFFFF


def _check_json_depth(text, limit=_MAX_JSON_DEPTH):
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
        elif ch in "{[":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "}]" and depth > 0:
            depth -= 1


def _reject_constant(token):
    raise ValueError(f"non-finite JSON constant: {token}")


def _finite_float(token):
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


def _loads_strict(raw):
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="strict")
    elif isinstance(raw, str):
        text = raw
    else:
        raise ValueError("JSON input must be str or bytes")
    _check_json_depth(text)
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_pairs,
    )


def _validate_base(base):
    if type(base) is not str or not base or any(ord(ch) <= 32 or ord(ch) == 127 for ch in base):
        raise ValueError("base URL must be an http(s) origin without whitespace or control characters")
    if "?" in base or "#" in base or "\\" in base:
        raise ValueError("base URL must not include a query, fragment, or backslash")
    try:
        parsed = urlsplit(base)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("base URL is malformed or has an invalid port") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("base URL must use http:// or https:// with a hostname")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError("base URL must not include credentials, query, or fragment")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("base URL port must be in 1..65535")
    return base.rstrip("/")


def _validate_text_arg(value, label):
    if type(value) is not str or not value.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} must be nonempty without control characters")
    return value


def _read_bounded_file(path, max_bytes, label):
    if isinstance(path, str) and "\x00" in path:
        raise ValueError(f"{label} path is invalid")
    target = Path(path)
    if not target.is_file() or not stat.S_ISREG(target.stat().st_mode):
        raise ValueError(f"{label} must be an existing regular file")
    with target.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"{label} exceeds size limit")
    return raw


def _load_baseline_receipt(path):
    raw = _read_bounded_file(path, _MAX_JSON_BYTES, "baseline receipt")
    doc = _loads_strict(raw)
    if type(doc) is not dict:
        raise ValueError("baseline receipt must be a JSON object")
    rows = doc.get("rows")
    if rows is not None and not isinstance(rows, list):
        raise ValueError("baseline receipt rows must be a list")
    return doc


def _same_path(left, right):
    a, b = Path(left), Path(right)
    try:
        return (a.exists() and b.exists() and os.path.samefile(a, b)) or a.resolve() == b.resolve()
    except OSError:
        return a.resolve() == b.resolve()


def _preflight_output(output, sources=()):
    if type(output) is not str or not output or "\x00" in output:
        raise ValueError("output path must be a valid file path")
    target = Path(output)
    parent = target.parent if str(target.parent) else Path(".")
    if target.is_dir() or not parent.is_dir():
        raise ValueError("output path must target a file in an existing directory")
    for src in sources:
        if src and _same_path(target, src):
            raise ValueError("output path must not overwrite an input file")


def _write_text_atomic(output, encoded):
    target = Path(output)
    parent = target.parent if str(target.parent) else Path(".")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(encoded.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)


def _bounded_lines(response):
    total = 0
    readline = getattr(response, "readline", None)
    if callable(readline):
        while True:
            raw = readline(_MAX_SSE_LINE_BYTES + 1)
            if not raw:
                return
            if not isinstance(raw, (bytes, bytearray)) or len(raw) > _MAX_SSE_LINE_BYTES:
                raise ValueError("stream line exceeds size limit")
            total += len(raw)
            if total > _MAX_SSE_TOTAL_BYTES:
                raise ValueError("stream response exceeds size limit")
            yield bytes(raw)
    for raw in response:
        if not isinstance(raw, (bytes, bytearray)) or len(raw) > _MAX_SSE_LINE_BYTES:
            raise ValueError("stream line exceeds size limit")
        total += len(raw)
        if total > _MAX_SSE_TOTAL_BYTES:
            raise ValueError("stream response exceeds size limit")
        yield bytes(raw)


def _safe_div(num, den):
    try:
        out = num / den
    except (OverflowError, ZeroDivisionError):
        return None
    return out if math.isfinite(out) else None


def _stream_completion(base, model, item, tokens, temperature, seed, *, api_key=None):
    base = _validate_base(base)
    body = {"model": model, "max_tokens": tokens, "temperature": temperature, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True}
    if seed is not None:
        body["seed"] = seed
    if temperature > 0:
        body.update(top_k=20, top_p=0.95)
    if item["kind"] == "chat":
        url = base + "/v1/chat/completions"
        body["messages"] = [{"role": "user", "content": item["prompt"]}]
        if bench_thinking.request_off(item):
            body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        url = base + "/v1/completions"
        body["prompt"] = item["prompt"]
    req = urllib.request.Request(url, data=json.dumps(body, allow_nan=False).encode(),
                                 headers={"Content-Type": "application/json"})
    authorize(req, api_key)
    start = time.perf_counter()
    reply = bench_stream.Collector(start, json_decoder=_loads_strict)
    with urllib.request.urlopen(req, timeout=600) as resp:
        reply.read(_bounded_lines(resp))
    if reply.end == "error":
        raise RuntimeError("server_stream_error")
    complete = reply.end == "done"
    pieces = reply.pieces
    first, last = (pieces[0][0], pieces[-1][0]) if pieces else (None, None)
    observed = reply.evidence.finish(reply.usage, reply.runtime, complete)
    n = observed["tokens"]
    span = last - first if first is not None else None
    runtime = reply.runtime if isinstance(reply.runtime, dict) else {}
    ttft = first - start if complete and first is not None and math.isfinite(first - start) else None
    decode_tps = (_safe_div(n - 1, span)
                  if complete and type(n) is int and n > 1 and span is not None and span > 0 else None)
    out = {"ttft_s": max(0.0, ttft) if ttft is not None else None, "decode_s": span, **observed,
           "decode_tps": decode_tps,
           "prefill_seconds": runtime.get("prefill_seconds"),
           "time_to_first_token": runtime.get("time_to_first_token"),
           "prefill_widths": runtime.get("prefill_widths"),
           "text": "".join(reply.text), "pieces": pieces, **reply.receipt()}
    return {**out, **bench_metrics.request(out), **bench_thinking.receipt(item)}


def tokenize(base, text, api_key):
    base = _validate_base(base)
    if not isinstance(text, str):
        raise ValueError("prompt text must be a string")
    body = json.dumps({"prompt": text, "add_special_tokens": False}, allow_nan=False).encode()
    request = urllib.request.Request(base + "/tokenize", body, {"Content-Type": "application/json"})
    authorize(request, api_key)
    with urllib.request.urlopen(request, timeout=600) as response:
        raw = response.read(_MAX_JSON_BYTES + 1)
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError("tokenizer response exceeds size limit")
    doc = _loads_strict(raw)
    if type(doc) is not dict or "tokens" not in doc:
        raise ValueError("tokenizer returned invalid payload")
    ids = doc["tokens"]
    if not isinstance(ids, list) or any(type(token) is not int or not 0 <= token <= _MAX_TOKEN_ID for token in ids):
        raise ValueError("tokenizer returned invalid IDs")
    return ids


def summary(result):
    return {key: result.get(key) for key in (
        "prompt_tokens", "cached_tokens", "tokens", "cache_state", "complete",
        "ttft_s", "prefill_tps", "decode_tps", "decode_s", "prompt_ttft_tps",
        "itl_p50_ms", "itl_p95_ms", "tpot_ms", "token_sha", "token_sha256",
        "output_sha256", "tool_sha256")}


def prompt_text(source, trial, length, nonce):
    words = sorted(set(source.split())) or [""]  # digit-split tokenizers start every hex nonce with the token "0"
    return f"{words[nonce % len(words)]} {trial}-{length}: {source}"


def make_prompts(base, source, lengths, repeats, api_key, prior=None):
    base = _validate_base(base)
    if not isinstance(source, str):
        raise ValueError("source must be a string")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not isinstance(lengths, (list, tuple)) or not lengths \
            or any(type(length) is not int or length < 1 for length in lengths) \
            or len(set(lengths)) != len(lengths):
        raise ValueError("lengths must be distinct positive integers")
    existing = {}
    if prior is not None:
        if type(prior) is not dict or not isinstance(prior.get("prompts"), list):
            raise ValueError("baseline receipt prompts must be a list")
        for p in prior["prompts"]:
            if type(p) is not dict:
                raise ValueError("baseline receipt prompt entry must be an object")
            trial_k, rows_k, nonce_k = p.get("trial"), p.get("rows"), p.get("nonce")
            ids_k = p.get("prompt_ids")
            if type(trial_k) is not int or trial_k < 0 or type(rows_k) is not int or rows_k < 1 \
                    or type(nonce_k) is not int or nonce_k < 0:
                raise ValueError("baseline receipt prompt entry has invalid metadata")
            if not isinstance(ids_k, list) or len(ids_k) != rows_k \
                    or any(type(tok) is not int or not 0 <= tok <= _MAX_TOKEN_ID for tok in ids_k):
                raise ValueError("baseline receipt prompt entry has invalid prompt_ids")
            key = (trial_k, rows_k)
            if key in existing:
                raise ValueError("baseline receipt contains duplicate prompt entry")
            existing[key] = p
    prompts = []
    first_tokens = set()
    for trial in range(repeats):
        for length in lengths:
            prior_prompt = existing.get((trial, length))
            nonce_start = prior_prompt["nonce"] if prior_prompt else 0
            chosen = None
            for nonce in range(nonce_start, nonce_start + (1 if prior_prompt else 100)):
                ids = tokenize(base, prompt_text(source, trial, length, nonce), api_key)
                if len(ids) < length:
                    continue
                selected = ids[:length]
                if prior_prompt is not None:
                    if selected != prior_prompt.get("prompt_ids"):
                        raise ValueError(f"tokenizer mismatch at trial {trial}, prompt-{length}")
                    chosen = {"trial": trial, "rows": length, "nonce": nonce, "prompt_ids": selected}
                    break
                # Unique first tokens prevent prefix-cache hits across the prompt set.
                if selected[0] not in first_tokens:
                    first_tokens.add(selected[0])
                    chosen = {"trial": trial, "rows": length, "nonce": nonce, "prompt_ids": selected}
                    break
            if chosen is None:
                raise ValueError(f"could not create an independent exact-length prompt for trial {trial}, prompt-{length}")
            prompts.append(chosen)
    if prior is not None and len(prompts) != len(prior.get("prompts", [])):
        raise ValueError("baseline receipt prompt set does not match requested lengths and repeats")
    return prompts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("baseline", "candidate"))
    parser.add_argument("base", help="OpenAI-compatible server URL")
    parser.add_argument("model")
    parser.add_argument("--source", default="README.md", help="public text tokenized into independent exact-length prompts")
    parser.add_argument("--lengths", default="17,32,64,128")
    parser.add_argument("--repeats", type=int, default=3, help="independent requests per prompt length")
    parser.add_argument("--tokens", type=int, default=16, help="greedy completion tokens")
    parser.add_argument("--baseline", help="baseline JSON receipt required for candidate")
    parser.add_argument("--checkpoint", required=True, help="checkpoint name or revision")
    parser.add_argument("--engine", required=True, help="engine build/revision")
    parser.add_argument("--gpu", required=True, help="GPU model and physical SM count")
    parser.add_argument("--dispatch", required=True, help="active prompt dispatch, e.g. classic or smallm")
    parser.add_argument("--output", required=True)
    parser.add_argument("--api-key-env", metavar="NAME")
    args = parser.parse_args(argv)
    if args.tokens < 1 or args.repeats < 1:
        parser.error("--tokens and --repeats must be positive")
    try:
        lengths = [int(value) for value in args.lengths.split(",")]
    except ValueError:
        parser.error("--lengths must be comma-separated positive integers")
    if not lengths or any(length < 1 for length in lengths) or len(set(lengths)) != len(lengths):
        parser.error("--lengths must contain distinct positive integers")
    if args.role == "candidate" and not args.baseline:
        parser.error("candidate requires --baseline")
    try:
        base = _validate_base(args.base)
        for val, label in (
            (args.model, "model"),
            (args.checkpoint, "--checkpoint"),
            (args.engine, "--engine"),
            (args.gpu, "--gpu"),
            (args.dispatch, "--dispatch"),
        ):
            _validate_text_arg(val, label)
        _preflight_output(args.output, (args.source, args.baseline))
    except ValueError as exc:
        parser.error(str(exc))
    api_key = read_api_key(parser, args.api_key_env)
    try:
        raw_source = _read_bounded_file(args.source, _MAX_SOURCE_BYTES, "source file")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    source = raw_source.decode("utf-8", errors="replace")
    source_sha256 = hashlib.sha256(source.encode()).hexdigest()

    prior = None
    prior_rows = {}
    if args.role == "candidate":
        try:
            prior = _load_baseline_receipt(args.baseline)
        except (OSError, ValueError, UnicodeError) as exc:
            parser.error(f"invalid baseline receipt: {exc}")
        expected = {"model": args.model, "checkpoint": args.checkpoint, "engine": args.engine,
                    "gpu": args.gpu, "source_sha256": source_sha256,
                    "lengths": lengths, "repeats": args.repeats, "reply_tokens": args.tokens}
        if any(prior.get(key) != value for key, value in expected.items()):
            parser.error("candidate settings must match the baseline receipt's model, checkpoint, engine, GPU, source and lengths")
        if prior.get("dispatch") == args.dispatch:
            parser.error("candidate must use a different dispatch from the baseline")
        for row in prior.get("rows") or []:
            if type(row) is not dict or type(row.get("trial")) is not int or type(row.get("rows")) is not int:
                parser.error("baseline receipt contains malformed row entry")
            key = (row["trial"], row["rows"])
            if key in prior_rows:
                parser.error("baseline receipt contains duplicate row entry")
            prior_rows[key] = row

    prompts = make_prompts(base, source, lengths, args.repeats, api_key, prior)

    rows = []
    exact = True
    for prompt in prompts:
        key = (prompt["trial"], prompt["rows"])
        item = {"name": f"trial-{prompt['trial']}-prompt-{prompt['rows']}",
                "kind": "completion", "prompt": prompt["prompt_ids"]}
        try:
            result = _stream_completion(base, args.model, item, args.tokens, 0, 1234, api_key=api_key)
        except (OSError, ValueError, RuntimeError, UnicodeError) as exc:
            parser.error(f"completion request failed: {type(exc).__name__}")
        row = {"trial": prompt["trial"], "rows": prompt["rows"], **summary(result)}
        if row["prompt_tokens"] != prompt["rows"] or row["cached_tokens"] != 0 or row["cache_state"] != "cold" or not row["complete"]:
            parser.error(f"trial {prompt['trial']} prompt-{prompt['rows']} was not cold with exactly the requested tokens")
        if prior is not None:
            equal = token_equal(prior_rows.get(key, {}), result)
            row["token_equal"] = equal
            exact = exact and equal is True
        rows.append(row)

    report = {"schema_version": 2, "role": args.role, "model": args.model,
              "checkpoint": args.checkpoint, "engine": args.engine, "gpu": args.gpu,
              "dispatch": args.dispatch, "source_sha256": source_sha256,
              "lengths": lengths, "repeats": args.repeats, "reply_tokens": args.tokens,
              "temperature": 0, "seed": 1234, "prompts": prompts, "rows": rows,
              "all_token_ids_equal": exact if prior is not None else None}
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    _write_text_atomic(args.output, encoded)
    print(json.dumps({"role": args.role, "checkpoint": args.checkpoint,
                      "engine": args.engine, "gpu": args.gpu, "dispatch": args.dispatch,
                      "rows": rows, "all_token_ids_equal": report["all_token_ids_equal"]},
                     allow_nan=False), flush=True)
    return 0 if prior is None or exact else 1


if __name__ == "__main__":
    sys.exit(main())
