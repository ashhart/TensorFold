import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile
import time

import bench_burst_client as client
import bench_cache_pool as bench
import cache_pool

_MAX_JSON_DEPTH = 128
_UINT32_LIMIT = 1 << 32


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


def _valid_uint32_list(values, name: str) -> list[int]:
    if not isinstance(values, list) or any(type(v) is not int or v < 0 or v >= _UINT32_LIMIT for v in values):
        raise ValueError(f"{name} must be a list of uint32 integers")
    return values


def _nonneg_int(value, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _finite_nonneg(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float") from exc
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return out


def _valid_variant(value: str) -> str:
    if type(value) is not str or not value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("variant must be a non-empty string without control characters")
    return value


def competing(a, b):
    msg = {"role": "user", "content": "List every integer from 100 to 300 in order, separated by commas."}
    body = json.dumps(dict(model="test4b", messages=[msg], max_tokens=96, temperature=0,
                           stream=True, return_token_ids=True,
                           stream_options=dict(tensorfold_token_stream_version=1, include_usage=True)),
                      allow_nan=False).encode()
    start = time.monotonic()
    arrivals = []
    pending = None

    def timed(response):
        nonlocal pending
        for line in response:
            if line.startswith(b"data:"):
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    yield line
                    break
                chunk = _loads_json(payload.decode("utf-8"))
                if not isinstance(chunk, dict):
                    raise ValueError("SSE data payload must be a JSON object")
                if chunk.get("object") == "tensorfold.token.chunk":
                    token_ids = _valid_uint32_list(chunk.get("token_ids"), "token_ids")
                    if token_ids:
                        offset = _nonneg_int(chunk.get("offset"), "offset")
                        arrivals.append(time.monotonic())
                        if offset + len(token_ids) >= 5 and pending is None:
                            pending = workers.submit(bench.request, b, "b", "contender")
            yield line

    with ThreadPoolExecutor(1) as workers:
        completed = False
        try:
            result = client.exchange(a[1], "/v1/chat/completions", body,
                                     lambda response: client.parse(timed(response), start))
            elapsed = _finite_nonneg(time.monotonic() - start, "elapsed")
            if pending is None or len(arrivals) < 6:
                raise ValueError("Stream ended before the second request joined")
            if not isinstance(result, dict):
                raise ValueError("stream result must be a dictionary")
            ids = _valid_uint32_list(result.get("ids"), "ids")
            text = result.get("text")
            if type(text) is not str:
                raise ValueError("result text must be a string")
            gaps = [_finite_nonneg(y - x, "arrival_gap") for x, y in zip(arrivals, arrivals[1:])]
            bench.record(event="reply", phase="active", server="a", seconds=elapsed, ids=ids,
                         usage=result.get("usage"), first=result.get("first"), finish=result.get("finish"),
                         worst_gap=max(gaps), request_sha=client.digest(body),
                         token_sha256=client.digest(json.dumps(ids, allow_nan=False).encode()),
                         text_sha256=client.digest(text.encode()))
            pending.result()
            completed = True
        finally:
            if pending is not None and not completed:
                wait([pending])


def stress(args, root):
    pool = root / "pool" if args.shared else None
    if pool:
        cache_pool.initialize(pool, 192, 64, 16)
    bench.record(event="setup", binary=bench.fingerprint(args.exe), variants=args.variants, shared=args.shared,
                 total_mib=192)
    with ExitStack() as stack:
        def launch(name, index):
            return stack.enter_context(bench.server(args, root, pool, name, args.variants[index]))

        a, b = launch("a", 0), launch("b", 1)
        bench.ready(a, "a")
        bench.ready(b, "b")
        bench.sample(pool, "opened", 128)
        bench.request(a, "a", "first")
        time.sleep(0.4)
        competing(a, b)
        bench.request(a, "a", "protected")
        time.sleep(0.4)
        bench.sample(pool, "before-exit")
        a[0].kill()
        a[0].wait(timeout=30)
        a[1].unlink(missing_ok=True)
        bench.sample(pool, "after-exit", 64)
        a = launch("a", 0)
        bench.ready(a, "reopened")
        bench.sample(pool, "restarted", 128)
        bench.request(a, "a", "restored")
        bench.request(a, "a", "changed", bench.LEDGER.replace("item 1 has 7 units.", "item 1 has 8 units."))
        bench.request(b, "b", "after-recovery")
    bench.sample(pool, "closed", 0)


def main(argv: list[str] | None = None):
    cli = argparse.ArgumentParser(description="Exercise contention and kill only a disposable child server")
    cli.add_argument("exe", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("logs", type=Path)
    cli.add_argument("--shared", action="store_true")
    cli.add_argument("--variants", nargs=2, default=["bit217", "bit245"])
    args = cli.parse_args(argv)
    try:
        args.variants = [_valid_variant(v) for v in args.variants]
    except ValueError as exc:
        cli.error(str(exc))
    if not args.exe.is_file():
        cli.error(f"server binary not found: {args.exe}")
    if not args.model.is_dir():
        cli.error(f"model directory not found: {args.model}")
    if args.shared and not cache_pool.supported():
        cli.error(cache_pool.UNSUPPORTED)
    args.logs.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="tfstress-") as tmp:
        stress(args, Path(tmp))


if __name__ == "__main__":
    main()
