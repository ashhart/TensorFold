"""Decode replies after one long message: token-equal to a reference report, and their decode speed.

The message is `--context-words` reproducible fixture words and one question. The first request prefills it cold
(4 tokens); each later request sends it again and decodes `--tokens` tokens at each temperature, `--reps` times,
so every reply reads a cache of the whole message. With `--compare-file`, token and output hashes must equal the
earlier report's reply by reply (exit 1 otherwise), e.g. a decode kernel switch against main on the same fixture:

  python3 tools/bench_long_decode.py http://127.0.0.1:8080 MODEL --context-words 150000 --min-cached 139264 \\
      --tokens 256 --reps 3 --temperatures 0,1 --output on.json --compare-file main.json
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import urllib.parse
from pathlib import Path

import bench_concurrent as bench
from bench_args import validate_temperatures
from bench_auth import read_api_key, redact
from bench_cache import receipt
from bench_evidence import token_equal

WORDS = ("alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta", "river", "stone", "amber", "cedar")

QUESTION = ("Write a detailed, well structured explanation (at least 350 words, plain prose, no code) of how a "
            "key-value cache speeds up autoregressive decoding in transformer language models.")

_MAX_JSON_DEPTH = 128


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


def _valid_http_base(base: str) -> str:
    if type(base) is not str or not base or any(ord(c) <= 32 or ord(c) == 127 for c in base):
        raise ValueError("base URL must be an http(s) URL without whitespace or control characters")
    try:
        parsed = urllib.parse.urlsplit(base)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("base URL is malformed") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("base URL must use http or https with a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base URL must not embed credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("base URL must not include a query or fragment")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("base URL port is out of range")
    return base.rstrip("/")


def _valid_model(model: str) -> str:
    if type(model) is not str or not model.strip() or any(ord(c) < 32 or ord(c) == 127 for c in model):
        raise ValueError("model must be a non-empty string without control characters")
    return model


def _same_file(first: str, second: str) -> bool:
    p1, p2 = Path(first), Path(second)
    try:
        if p1.exists() and p2.exists() and os.path.samefile(p1, p2):
            return True
    except OSError:
        pass
    return p1.resolve() == p2.resolve()


def _write_text_atomic(path: str, content: str) -> None:
    target = Path(path)
    parent = target.parent if str(target.parent) else Path(".")
    fd, tmp_name = tempfile.mkstemp(prefix=".bench_long_decode.", suffix=".tmp", dir=str(parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def words(count, state):
    """`count` fixture words from a 64-bit LCG, and the generator's next state."""
    if type(count) is not int or count < 0:
        raise ValueError("count must be a non-negative integer")
    if type(state) is not int:
        raise ValueError("state must be an integer")
    out = []
    for _ in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        out.append(WORDS[(state >> 33) % len(WORDS)])
    return " ".join(out), state


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _finite_num(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _pos_int(value):
    return type(value) is int and value > 0


def _nonneg_int(value):
    return type(value) is int and value >= 0


def same_reply(a, b):
    """Token and output hashes equal, and tool-call hashes when either side made one."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if token_equal(a, b) is not True or not sha(a.get("output_sha256")) or a["output_sha256"] != b.get("output_sha256"):
        return False
    if a.get("tool_sha256") is None and b.get("tool_sha256") is None:
        return True
    return sha(a.get("tool_sha256")) and a.get("tool_sha256") == b.get("tool_sha256")


def fixture(context_words, seed):
    """The long first message and its hash."""
    if type(context_words) is not int or context_words < 1:
        raise ValueError("context_words must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    text, _ = words(context_words, seed)
    message = "Source dump follows.\n\n" + text + "\n\n" + QUESTION
    return message, hashlib.sha256(json.dumps([context_words, seed, message], allow_nan=False).encode()).hexdigest()


def qualify(first, rows, min_cached=0, reference=None):
    """The first request completed; every reply completed with observed output, reused at least `min_cached`
    cached tokens, and (with a reference) has the reference reply's token and output hashes."""
    if not _nonneg_int(min_cached):
        return False
    if not isinstance(first, dict) or first.get("error") or first.get("complete") is not True:
        return False
    if not isinstance(rows, list) or not rows:
        return False
    for r in rows:
        if (not isinstance(r, dict) or r.get("error") or r.get("complete") is not True
                or not _pos_int(r.get("tokens")) or not sha(r.get("output_sha256"))):
            return False
        if r.get("cache_state") != "reused" or not _nonneg_int(r.get("cached_tokens")) or r["cached_tokens"] < min_cached:
            return False
    if reference is None:
        return True
    if not isinstance(reference, list) or len(reference) != len(rows):
        return False
    return all(isinstance(b, dict) and _finite_num(a.get("temperature")) and _finite_num(b.get("temperature"))
               and a["temperature"] == b["temperature"] and same_reply(a, b) for a, b in zip(rows, reference))


def median_tps(rows, temperature):
    if not isinstance(rows, list) or not _finite_num(temperature):
        return None
    v = [r["decode_tps"] for r in rows if isinstance(r, dict) and _finite_num(r.get("temperature"))
         and r["temperature"] == temperature and _finite_num(r.get("decode_tps")) and r["decode_tps"] > 0]
    if not v:
        return None
    ordered = sorted(v)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    lo, hi = float(ordered[mid - 1]), float(ordered[mid])
    out = lo + (hi - lo) / 2.0
    return out if math.isfinite(out) else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base")
    p.add_argument("model")
    p.add_argument("--context-words", type=int, default=150000, help="fixture words of the retained message")
    p.add_argument("--min-cached", type=int, default=0, help="cached prompt tokens every reply must reuse")
    p.add_argument("--tokens", type=int, default=256, help="reply tokens a request")
    p.add_argument("--reps", type=int, default=3, help="replies at each temperature")
    p.add_argument("--temperatures", default="0", help="a comma list")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--compare-file", help="an earlier report on the same fixture: hashes must be equal reply by reply")
    p.add_argument("--api-key-env", metavar="NAME", help="read the bearer API key from this environment variable")
    p.add_argument("--output")
    args = p.parse_args(argv)
    api_key = read_api_key(p, args.api_key_env)
    try:
        base = _valid_http_base(args.base)
        model = _valid_model(args.model)
    except ValueError as exc:
        p.error(str(exc))
    validate_temperatures(p, args.temperatures)
    temps = [float(x) for x in args.temperatures.split(",")]
    if any(t < 0.0 for t in temps):
        p.error("--temperatures must be non-negative")
    if min(args.context_words, args.tokens, args.reps) < 1:
        p.error("context-words, tokens and reps must be positive")
    if args.min_cached < 0:
        p.error("min-cached must be non-negative")
    if args.output:
        out_path = Path(args.output)
        if out_path.is_dir():
            p.error("--output must not be a directory")
        parent = out_path.parent if str(out_path.parent) else Path(".")
        if not parent.is_dir():
            p.error("--output parent directory does not exist")
        if args.compare_file and _same_file(args.output, args.compare_file):
            p.error("--output must not overwrite --compare-file")
    message, fixture_sha = fixture(args.context_words, args.seed)
    reference = None
    if args.compare_file:
        try:
            with open(args.compare_file, encoding="utf-8") as f:
                other = _loads_json(f.read())
        except (OSError, ValueError):
            p.error("cannot read comparison report")
        if (not isinstance(other, dict) or other.get("fixture_sha256") != fixture_sha
                or type(other.get("requested_reply_tokens")) is not int
                or other["requested_reply_tokens"] != args.tokens or not isinstance(other.get("rows"), list)):
            p.error("the compared report used another fixture, reply length, or malformed rows")
        reference = other["rows"]
    first = receipt(bench.stream(base, model, {"name": "first", "kind": "chat", "prompt": message, "thinking_switch": True},
                                 4, 0, args.seed, api_key=api_key), "first")
    rows = []
    for t in temps:
        for rep in range(args.reps):
            item = {"name": f"reply-t{t}-{rep}", "kind": "chat", "prompt": message, "thinking_switch": True}
            run = bench.stream(base, model, item, args.tokens, t, args.seed + rep, api_key=api_key)
            rows.append({**receipt(run, "reply"), "temperature": t, "seed": args.seed + rep})
    report = {"schema_version": 1, "fixture_sha256": fixture_sha, "context_words": args.context_words,
              "requested_reply_tokens": args.tokens, "temperatures": temps, "reps": args.reps, "first": first,
              "rows": rows, "decode_tps_median": {str(t): median_tps(rows, t) for t in temps},
              "equal_reference": None if reference is None else qualify(first, rows, args.min_cached, reference),
              "qualified": qualify(first, rows, args.min_cached, reference)}
    encoded = json.dumps(redact(report, api_key), indent=2, allow_nan=False) + "\n"
    if args.output:
        _write_text_atomic(args.output, encoded)
    print(encoded, end="", flush=True)
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    sys.exit(main())
