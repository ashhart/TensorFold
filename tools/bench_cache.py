"""Measure first, repeated and concurrent requests with observed cache evidence; never reset server state."""
import argparse
import hashlib
import json
import re
import sys

import bench_concurrent as bench
import bench_timing
from bench_evidence import token_equal
from bench_auth import read_api_key, redact

SHA256 = re.compile(r"[0-9a-f]{64}")

FIELDS = ("prompt_tokens", "cached_tokens", "tokens", "cache_state", "complete", "token_sha", "token_sha256",
          "output_sha256", "ttft_s", "decode_tps", "error", "unmeasured", "elapsed_s",
          "chunk_offsets_s", "chunk_gaps_ms", "completion", "headers_s", "first_payload_s", "first_output_s",
          "last_output_s", "tool_calls", "tool_sha256")


def _sha256(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _pos_int(value):
    return type(value) is int and value > 0


def receipt(run, phase, reference=None):
    """Export counters and hashes only, with no origin, model alias, raw prompt, output or server error text."""
    out = {"phase": phase, **{k: run[k] for k in FIELDS if k in run}}
    if reference is not None:
        out["equal_first_tokens"] = token_equal(reference, run)
        a, b = reference.get("output_sha256"), run.get("output_sha256")
        out["equal_first_output"] = a == b if _sha256(a) and _sha256(b) else None
    return out


def qualify(rows, expected=None, require_cold=False, require_reuse=False):
    """Qualification needs observed output and affirmative evidence for each requested assertion."""
    if not isinstance(rows, (list, tuple)) or not rows or any(not isinstance(r, dict) for r in rows):
        return False
    if expected is not None and not _pos_int(expected):
        return False
    if any(r.get("error") is not None or r.get("complete") is not True or not _pos_int(r.get("tokens"))
           or not _sha256(r.get("output_sha256")) for r in rows):
        return False
    if any(r.get("equal_first_tokens") is False or r.get("equal_first_output") is False for r in rows):
        return False
    if expected is not None and any(type(r.get("prompt_tokens")) is not int or r["prompt_tokens"] != expected for r in rows):
        return False
    if require_cold and rows[0].get("cache_state") != "cold":
        return False
    if require_reuse:
        repeated = [r for r in rows if r.get("phase") == "repeated"]
        if not repeated or any(r.get("cache_state") != "reused" for r in repeated):
            return False
    return True


def concurrent_metrics(runs):
    """Summarize observed concurrent reuse and first-to-second output chunk gaps, in seconds."""
    verified = [r for r in runs if r.get("complete") is True and r.get("error") is None
                and type(r.get("cached_tokens")) is int and type(r.get("prompt_tokens")) is int
                and 0 <= r["cached_tokens"] <= r["prompt_tokens"]
                and r.get("cache_state") == ("cold" if r["cached_tokens"] == 0 else "reused")]
    gaps = []
    for run in runs:
        offsets = bench_timing.request(run)["chunk_offsets_s"]
        if offsets is not None and len(offsets) >= 2:
            gaps.append(offsets[1] - offsets[0])
    observed = bool(runs) and len(verified) == len(runs)
    return {"requests": len(runs), "cache_verified_requests": len(verified),
            "cached_tokens": sum(r["cached_tokens"] for r in verified) if observed else None,
            "cold_fallbacks": sum(r["cached_tokens"] == 0 for r in verified) if observed else None,
            "chunk1_to_chunk2_requests": len(gaps),
            "max_chunk1_to_chunk2_gap_s": max(gaps) if gaps else None}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("model")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--streams", type=int, default=2)
    p.add_argument("--prompt-file", help="JSON array of raw token IDs; use the checkpoint's own tokenizer")
    p.add_argument("--expected-prompt-tokens", type=int)
    p.add_argument("--require-cold", action="store_true", help="require the first request to report zero cached tokens")
    p.add_argument("--require-reuse", action="store_true", help="require repeated requests to report positive cached tokens")
    p.add_argument("--api-key-env", metavar="NAME", help="read the bearer API key from this environment variable")
    p.add_argument("--output")
    args = p.parse_args(argv)
    api_key = read_api_key(p, args.api_key_env)
    if min(args.tokens, args.repeats, args.streams) < 1 or args.streams > 512:
        p.error("tokens/repeats/streams must be positive; streams must not exceed 512")
    if args.expected_prompt_tokens is not None and args.expected_prompt_tokens < 1:
        p.error("expected prompt tokens must be positive")
    prompt = "A public benchmark fixture: count the following words.\n" + "alpha beta gamma delta\n" * 512
    if args.prompt_file:
        try:
            with open(args.prompt_file, encoding="utf-8") as f:
                prompt = json.load(f)
            if not isinstance(prompt, list) or not prompt or any(type(n) is not int or not 0 <= n <= 0xffffffff for n in prompt):
                raise ValueError("invalid_token_array")
        except (OSError, ValueError, RecursionError):
            p.error("prompt file must contain a nonempty JSON array of unsigned 32-bit token IDs")
    item = {"name": "fixture", "kind": "completion", "prompt": prompt}
    first = bench.stream(args.base.rstrip("/"), args.model, item, args.tokens, 0, 1234, api_key=api_key)
    rows = [receipt(first, "first")]
    for _ in range(args.repeats):
        rows.append(receipt(bench.stream(args.base.rstrip("/"), args.model, item, args.tokens, 0, 1234, api_key=api_key), "repeated", first))
    runs = bench.together(args.base.rstrip("/"), args.model, [(item, 1234)] * args.streams, args.tokens, 0, api_key=api_key)
    rows.extend(receipt(r, "concurrent", first) for r in runs)
    report = {"schema_version": 1, "fixture_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
              "requested_reply_tokens": args.tokens, "temperature": 0, "seed": 1234, "rows": rows,
              "concurrent_timing": bench_timing.workload(runs),
              "concurrent": concurrent_metrics(runs),
              "qualified": qualify(rows, args.expected_prompt_tokens, args.require_cold, args.require_reuse)}
    encoded = json.dumps(redact(report, api_key), indent=2, allow_nan=False) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(encoded)
    print(encoded, end="", flush=True)
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    sys.exit(main())
