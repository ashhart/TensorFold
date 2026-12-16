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
import re
import statistics
import sys

import bench_concurrent as bench
from bench_args import validate_temperatures
from bench_auth import read_api_key, redact
from bench_cache import receipt
from bench_evidence import token_equal

WORDS = ("alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta", "river", "stone", "amber", "cedar")

QUESTION = ("Write a detailed, well structured explanation (at least 350 words, plain prose, no code) of how a "
            "key-value cache speeds up autoregressive decoding in transformer language models.")


def words(count, state):
    """`count` fixture words from a 64-bit LCG, and the generator's next state."""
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
    text, _ = words(context_words, seed)
    message = "Source dump follows.\n\n" + text + "\n\n" + QUESTION
    return message, hashlib.sha256(json.dumps([context_words, seed, message]).encode()).hexdigest()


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
    return statistics.median(v) if v else None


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
    validate_temperatures(p, args.temperatures)
    temps = [float(x) for x in args.temperatures.split(",")]
    if min(args.context_words, args.tokens, args.reps) < 1:
        p.error("context-words, tokens and reps must be positive")
    if args.min_cached < 0:
        p.error("min-cached must be non-negative")
    message, fixture_sha = fixture(args.context_words, args.seed)
    reference = None
    if args.compare_file:
        try:
            with open(args.compare_file, encoding="utf-8") as f:
                other = json.load(f)
        except (OSError, ValueError):
            p.error("cannot read comparison report")
        if (not isinstance(other, dict) or other.get("fixture_sha256") != fixture_sha
                or type(other.get("requested_reply_tokens")) is not int
                or other["requested_reply_tokens"] != args.tokens or not isinstance(other.get("rows"), list)):
            p.error("the compared report used another fixture, reply length, or malformed rows")
        reference = other["rows"]
    base = args.base.rstrip("/")
    first = receipt(bench.stream(base, args.model, {"name": "first", "kind": "chat", "prompt": message, "thinking_switch": True},
                                 4, 0, args.seed, api_key=api_key), "first")
    rows = []
    for t in temps:
        for rep in range(args.reps):
            item = {"name": f"reply-t{t}-{rep}", "kind": "chat", "prompt": message, "thinking_switch": True}
            run = bench.stream(base, args.model, item, args.tokens, t, args.seed + rep, api_key=api_key)
            rows.append({**receipt(run, "reply"), "temperature": t, "seed": args.seed + rep})
    report = {"schema_version": 1, "fixture_sha256": fixture_sha, "context_words": args.context_words,
              "requested_reply_tokens": args.tokens, "temperatures": temps, "reps": args.reps, "first": first,
              "rows": rows, "decode_tps_median": {str(t): median_tps(rows, t) for t in temps},
              "equal_reference": None if reference is None else qualify(first, rows, args.min_cached, reference),
              "qualified": qualify(first, rows, args.min_cached, reference)}
    encoded = json.dumps(redact(report, api_key), indent=2, allow_nan=False) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(encoded)
    print(encoded, end="", flush=True)
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    sys.exit(main())
