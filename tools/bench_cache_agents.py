"""Sequential served agent-cache receipts and exact A/B comparison; standard library only."""
import argparse
import json
import math
import os
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import bench_agent_compare as comparison
import bench_stream
import bench_thinking
from bench_agent_trace import MIDPOINT_TRACES, SHAPES, Texts, digest, prepare, requests
from bench_auth import authorize, read_api_key, redact
from bench_evidence import Evidence

_MAX_JSON_DEPTH = 128
_MAX_RECEIPT_JSON_DEPTH = 1024
_MAX_RECEIPT_BYTES = 64 * 1024 * 1024
_MAX_TOKENIZER_BYTES = 16 * 1024 * 1024
_MAX_SSE_LINE_BYTES = 1024 * 1024
_MAX_SSE_TOTAL_BYTES = 64 * 1024 * 1024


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
                raise ValueError("deeply_nested_json")
        elif ch in "}]" and depth > 0:
            depth -= 1


def _reject_constant(_token):
    raise ValueError("nonfinite_json")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite_json")
    return value


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate_json_key")
        out[key] = value
    return out


def _loads_strict(raw, max_depth=_MAX_JSON_DEPTH):
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="strict")
    elif isinstance(raw, str):
        text = raw
    else:
        raise ValueError("invalid_json_input")
    _check_json_depth(text, limit=max_depth)
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_pairs,
    )


def _check_container_depth(root, limit=_MAX_JSON_DEPTH):
    stack = [(root, 0, False)]
    active = set()
    while stack:
        node, depth, exiting = stack.pop()
        if exiting:
            active.discard(id(node))
            continue
        if isinstance(node, (dict, list, tuple)):
            node_id = id(node)
            if node_id in active or depth + 1 > limit:
                raise ValueError("deeply_nested_body")
            active.add(node_id)
            stack.append((node, depth, True))
            children = node.values() if isinstance(node, dict) else node
            for child in children:
                stack.append((child, depth + 1, False))


def _bounded_lines(response):
    total = 0
    readline = getattr(response, "readline", None)
    if callable(readline):
        while True:
            raw = readline(_MAX_SSE_LINE_BYTES + 1)
            if not raw:
                return
            if not isinstance(raw, (bytes, bytearray)):
                raise ValueError("invalid_stream_line")
            if len(raw) > _MAX_SSE_LINE_BYTES:
                raise ValueError("stream_line_limit")
            total += len(raw)
            if total > _MAX_SSE_TOTAL_BYTES:
                raise ValueError("stream_size_limit")
            yield bytes(raw)
        return
    for raw in response:
        if not isinstance(raw, (bytes, bytearray)):
            raise ValueError("invalid_stream_line")
        if len(raw) > _MAX_SSE_LINE_BYTES:
            raise ValueError("stream_line_limit")
        total += len(raw)
        if total > _MAX_SSE_TOTAL_BYTES:
            raise ValueError("stream_size_limit")
        yield bytes(raw)


def _validate_base(base):
    if type(base) is not str or not base or any(ord(ch) <= 32 or ord(ch) == 127 for ch in base):
        raise ValueError("invalid_base_url")
    if "?" in base or "#" in base or "\\" in base:
        raise ValueError("invalid_base_url")
    try:
        parsed = urlsplit(base)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid_base_url") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("invalid_base_url")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError("invalid_base_url")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("invalid_base_url")
    return base.rstrip("/")


def _validate_model(model):
    if type(model) is not str or not model.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in model):
        raise ValueError("invalid_model")
    return model


def _same_path(left, right):
    a, b = Path(left), Path(right)
    try:
        return (a.exists() and b.exists() and os.path.samefile(a, b)) or a.resolve() == b.resolve()
    except OSError:
        return a.resolve() == b.resolve()


def _preflight_output(output, sources=()):
    if type(output) is not str or not output or "\x00" in output:
        raise ValueError("invalid_output_path")
    target = Path(output)
    parent = target.parent if str(target.parent) else Path(".")
    if target.is_dir() or not parent.is_dir():
        raise ValueError("invalid_output_path")
    for src in sources:
        if src and _same_path(target, src):
            raise ValueError("output_aliases_input")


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


def _validate_timeout(timeout):
    if type(timeout) not in (int, float):
        raise ValueError("invalid_timeout")
    try:
        numeric = float(timeout)
    except OverflowError as exc:
        raise ValueError("invalid_timeout") from exc
    if not math.isfinite(numeric) or numeric <= 0 or numeric > threading.TIMEOUT_MAX:
        raise ValueError("invalid_timeout")
    return numeric


class History(Evidence):
    """Collect the next assistant message during the same parse that provides the shared evidence."""

    def __init__(self):
        super().__init__()
        self.content, self.reasoning = [], []
        self.terminal = self.stopped = False

    def add(self, choice):
        if type(choice) is not dict:
            raise ValueError("unexpected_choice")
        index = choice.get("index", 0)
        if type(index) is not int or index != 0:
            raise ValueError("unexpected_choice")
        delta = choice.get("delta")
        if delta is None:
            delta = {}
        elif not isinstance(delta, dict):
            raise ValueError("invalid_choice_delta")
        text = choice.get("text")
        content = delta.get("content")
        reasoning = delta.get("reasoning_content")
        if any(v is not None and not isinstance(v, str) for v in (text, content, reasoning)):
            raise ValueError("invalid_choice_text")
        kinds = super().add(choice)
        self.stopped = not self.terminal and choice.get("finish_reason") == "stop"
        self.terminal |= choice.get("finish_reason") is not None
        self.content.append(text or content or "")
        self.reasoning.append(reasoning or "")
        return kinds

    def message(self):
        out = {"role": "assistant", "content": "".join(self.content)}
        if any(self.reasoning):
            out["reasoning_content"] = "".join(self.reasoning)
        return out


def stream(base, body, timeout, api_key, *, details=False):
    base = _validate_base(base)
    timeout = _validate_timeout(timeout)
    if not isinstance(body, dict):
        raise ValueError("invalid_request_body")
    _check_container_depth(body)
    payload = json.dumps(body, allow_nan=False).encode()
    request = urllib.request.Request(base + "/v1/chat/completions", payload, {"Content-Type": "application/json"})
    authorize(request, api_key)
    sent = time.perf_counter()
    reply = bench_stream.Collector(sent)
    reply.json_decoder = _loads_strict
    reply.evidence = History()
    error = None
    elapsed = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            reply.read(_bounded_lines(response))
            if details:
                elapsed = time.perf_counter() - sent
        if reply.end != "done":
            error = "server_stream_error" if reply.end == "error" else "incomplete_stream"
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001
        error = type(exc).__name__
        if isinstance(exc, urllib.error.HTTPError):
            exc.close()
    complete = reply.end == "done" and error is None
    evidence = reply.evidence.finish(reply.usage, reply.runtime, complete)
    if evidence["tool_calls"]:
        error = error or "unexpected_tool_reply"
    ttft_s = None
    if complete and reply.pieces:
        delta_s = reply.pieces[0][0] - sent
        if math.isfinite(delta_s):
            ttft_s = max(0.0, delta_s)
    row = {**evidence, "error": error, "completion": reply.completion(), "ttft_s": ttft_s}
    if details:
        row.update(stopped=complete and reply.evidence.stopped,
                   first_content_s=reply.receipt()["first_content_s"] if complete else None,
                   elapsed_s=elapsed if complete else None)
    return row, reply.evidence.message()


class _GuardedTexts(Texts):
    def post(self, path, body):
        if (not isinstance(path, str) or not path.startswith("/") or path.startswith("//")
                or any(ord(ch) <= 32 or ord(ch) == 127 for ch in path)
                or "?" in path or "#" in path or ".." in path.split("/")):
            raise ValueError("invalid_tokenizer_path")
        if type(body) is not dict:
            raise ValueError("invalid_tokenizer_body")
        _check_container_depth(body)
        payload = json.dumps({"model": self.model, **body}, allow_nan=False).encode()
        request = urllib.request.Request(self.base + path, payload, {"Content-Type": "application/json"})
        authorize(request, self.key)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise ValueError("invalid_tokenizer_status")
            raw = response.read(_MAX_TOKENIZER_BYTES + 1)
        if len(raw) > _MAX_TOKENIZER_BYTES:
            raise ValueError("tokenizer_response_too_large")
        doc = _loads_strict(raw)
        if type(doc) is not dict:
            raise ValueError("invalid_tokenizer_response")
        return doc


def run(args, api_key):
    settings = {key: getattr(args, key) for key in ("trace", "conversations", "rounds", "prefix_tokens", "seed")}
    settings.update(reply_tokens=args.tokens, temperature=0, one_offs_per_turn=2, history_mode="measured_replies")
    report = {"schema_version": 1, "benchmark": "cache_agents", "settings": settings,
              "thinking": None, "system_prefixes": [], "rows": [],
              "expected_requests": args.conversations * args.rounds * 3, "completed_schedule": False,
              "setup_error": None}
    try:
        capabilities = bench_thinking.discover(args.base, args.model, api_key)
        item = {"kind": "chat", **capabilities}
        report["thinking"] = bench_thinking.receipt(item)
        fixtures = prepare(_GuardedTexts(args.base, args.model, args.timeout, api_key), settings)
        report["system_prefixes"] = [proof for _, proof in fixtures[0]]
        for index, (identity, messages) in enumerate(requests(settings, fixtures)):
            body = {"model": args.model, "messages": messages, "temperature": 0, "seed": args.seed + index,
                    "max_tokens": args.tokens, "stream": True, "stream_options": {"include_usage": True},
                    "ignore_eos": True}
            if bench_thinking.request_off(item):
                body["chat_template_kwargs"] = {"enable_thinking": False}
            request_sha = digest({key: value for key, value in body.items() if key != "model"})
            observed, assistant = stream(args.base, body, args.timeout, api_key)
            if api_key and any(api_key in value for key, value in assistant.items() if key != "role"):
                observed["error"] = "credential_in_reply"
            row = {"index": index, "trace": args.trace, **identity, "request_seed": body["seed"],
                   "request_sha256": request_sha, **observed}
            report["rows"].append(row)
            if row["error"]:
                break
            if identity["kind"] == "agent":
                messages.append(assistant)
        report["completed_schedule"] = len(report["rows"]) == report["expected_requests"] and not any(r["error"] for r in report["rows"])
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001
        report["setup_error"] = type(exc).__name__
        if isinstance(exc, urllib.error.HTTPError):
            exc.close()
    report["fixture_sha256"] = digest([r["request_sha256"] for r in report["rows"]])
    report["summary"] = comparison.summarize(report["rows"])
    report["qualified"] = comparison.qualify(report)
    public = redact(report, api_key)
    if public != report:
        report["qualified"] = False
        public = redact(report, api_key)
    return public, report["qualified"]


def load(path):
    if isinstance(path, str) and "\x00" in path:
        raise ValueError("invalid_receipt_path")
    target = Path(path)
    if not target.is_file() or not stat.S_ISREG(target.stat().st_mode):
        raise ValueError("invalid_receipt_file")
    with target.open("rb") as handle:
        raw = handle.read(_MAX_RECEIPT_BYTES + 1)
    if len(raw) > _MAX_RECEIPT_BYTES:
        raise ValueError("receipt_size_limit")
    doc = _loads_strict(raw, max_depth=_MAX_RECEIPT_JSON_DEPTH)
    if type(doc) is not dict:
        raise ValueError("invalid_receipt_object")
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run", help="one trace, one request at a time; start a fresh server for each receipt")
    runner.add_argument("base")
    runner.add_argument("model")
    runner.add_argument("--trace", choices=SHAPES, required=True)
    runner.add_argument("--conversations", type=int, default=6)
    runner.add_argument("--rounds", type=int, default=48)
    runner.add_argument("--prefix-tokens", type=int, default=8192,
                        help="standalone system-text token count, checked with the server's tokenizer")
    runner.add_argument("--tokens", type=int, default=16, help="reply token limit")
    runner.add_argument("--seed", type=int, default=7)
    runner.add_argument("--timeout", type=float, default=600)
    runner.add_argument("--api-key-env", metavar="NAME")
    runner.add_argument("--output")
    comparator = sub.add_parser("compare", help="verify every reply's token fingerprint and report per-trace sums")
    comparator.add_argument("a")
    comparator.add_argument("b")
    comparator.add_argument("--output")
    args = parser.parse_args(argv)
    if args.command == "run":
        if min(args.conversations, args.rounds, args.prefix_tokens, args.tokens) < 1:
            runner.error("conversations, rounds, prefix tokens and reply tokens must be positive")
        if args.trace in MIDPOINT_TRACES and args.rounds < 2:
            runner.error(f"{args.trace} requires at least two rounds")
        if args.seed < 0 or args.seed + args.conversations * args.rounds * 3 - 1 > 0xffffffffffffffff:
            runner.error("request seeds must fit unsigned 64-bit integers")
        try:
            _validate_model(args.model)
        except ValueError:
            runner.error("model must be nonempty without control characters")
        try:
            _validate_base(args.base)
        except ValueError:
            runner.error("base URL must be an http or https origin without credentials, query or fragment")
        try:
            _validate_timeout(args.timeout)
        except ValueError:
            runner.error("timeout must be finite and positive")
        if args.output:
            try:
                _preflight_output(args.output)
            except ValueError:
                runner.error("invalid output path")
        report, qualified = run(args, read_api_key(runner, args.api_key_env))
    else:
        if args.output:
            try:
                _preflight_output(args.output, (args.a, args.b))
            except ValueError:
                comparator.error("invalid or aliased output path")
        try:
            report = comparison.compare(load(args.a), load(args.b))
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            report = {"qualified": False, "error": "invalid_comparison_receipt"}
            code = 2
        else:
            code = 0 if report["qualified"] else 1
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        try:
            _write_text_atomic(args.output, encoded)
        except OSError:
            parser.error("cannot write receipt")
    print(encoded, end="", flush=True)
    return (0 if qualified else 1) if args.command == "run" else code


if __name__ == "__main__":
    sys.exit(main())
