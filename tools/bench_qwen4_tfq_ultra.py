"""Compare a freshly started TFQ server's greedy streams with the same-format Vulkan fixture."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import urllib.parse

import bench_concurrent as bench

FIXTURE = Path(__file__).resolve().parent / "tests" / "fixtures" / "evidence" / "ultra-vulkan-greedy.json"
_MAX_JSON_DEPTH = 128
_MAX_TOKEN_ID = (1 << 32) - 1


def _valid_http_base(url: str) -> str:
    if type(url) is not str or not url or any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError("base URL must be an http:// or https:// URL without control characters")
    parsed = urllib.parse.urlsplit(url)
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("base URL has an invalid port") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
        raise ValueError("base URL must use http:// or https:// with a host and no query or fragment")
    return url.rstrip("/")


def _valid_model(model: str) -> str:
    if type(model) is not str or not model.strip() or any(ord(c) < 32 or ord(c) == 127 for c in model):
        raise ValueError("model must be a non-empty string without control characters")
    return model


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


def _loads_json_object(raw) -> dict:
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    if not isinstance(text, str):
        raise ValueError("expected JSON text or bytes")
    _check_json_depth(text)
    doc = json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_pairs,
    )
    if not isinstance(doc, dict):
        raise ValueError("fixture must be a JSON object")
    return doc


def _validate_case(case) -> dict:
    if not isinstance(case, dict):
        raise ValueError("fixture case must be an object")
    name = case.get("name")
    if type(name) is not str or not name.strip():
        raise ValueError("fixture case name must be a non-empty string")
    input_tokens = case.get("input_tokens")
    if type(input_tokens) is not int or input_tokens < 1:
        raise ValueError(f"fixture case {name!r} input_tokens must be a positive integer")
    output_ids = case.get("output_ids")
    if (
        not isinstance(output_ids, list)
        or not output_ids
        or not all(type(tok) is int and 0 <= tok <= _MAX_TOKEN_ID for tok in output_ids)
    ):
        raise ValueError(f"fixture case {name!r} output_ids must be a non-empty list of uint32 integers")
    return case


def _load_fixture(path: Path) -> dict:
    doc = _loads_json_object(Path(path).read_text(encoding="utf-8"))
    checkpoint = doc.get("checkpoint")
    if type(checkpoint) is not str or not checkpoint.strip():
        raise ValueError("fixture checkpoint must be a non-empty string")
    cases = doc.get("cases")
    if not isinstance(cases, list) or len(cases) < 3:
        raise ValueError("fixture cases must be a list with at least 3 cases")
    seen = set()
    for case in cases:
        _validate_case(case)
        if case["name"] in seen:
            raise ValueError(f"duplicate fixture case name: {case['name']}")
        seen.add(case["name"])
    return doc


def _finite_positive(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        out = float(value)
    except OverflowError:
        return False
    return math.isfinite(out) and out > 0.0


def _write_json_atomic(path: Path, document: dict) -> None:
    payload = json.dumps(document, indent=2, allow_nan=False) + "\n"
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.resolve().parent, prefix=".tfq-ultra-", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(payload)
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def measure(base, model, cases, cached):
    base = _valid_http_base(base)
    model = _valid_model(model)
    if type(cached) is not bool:
        raise ValueError("cached must be a bool")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list")
    expected = {}
    for case in cases:
        _validate_case(case)
        if case["name"] in expected:
            raise ValueError(f"duplicate case name: {case['name']}")
        expected[case["name"]] = case
    lengths = {len(case["output_ids"]) for case in cases}
    if len(lengths) != 1:
        raise ValueError("concurrent requests must have the same generation length")
    runs = bench.together(base, model, [(case, None) for case in cases], lengths.pop(), 0)
    aggregate = bench.aggregates(runs)
    results = []
    seen_prompts = []
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("benchmark run entry must be a dict")
        prompt_name = run.get("prompt")
        if prompt_name not in expected:
            raise ValueError(f"unexpected prompt in benchmark result: {prompt_name!r}")
        seen_prompts.append(prompt_name)
        case = expected[prompt_name]
        encoded = ",".join(map(str, case["output_ids"])).encode("ascii")
        expected_sha = hashlib.sha256(encoded).hexdigest()
        matched = run.get("token_sha256") == expected_sha
        expected_cached = case["input_tokens"] - 1 if cached else 0
        valid = (
            run.get("complete") is True
            and not run.get("error")
            and matched
            and type(run.get("tokens")) is int
            and run["tokens"] == len(case["output_ids"])
            and type(run.get("prompt_tokens")) is int
            and run["prompt_tokens"] == case["input_tokens"]
            and type(run.get("cached_tokens")) is int
            and run["cached_tokens"] == expected_cached
        )
        fields = ("prompt", "tokens", "prompt_tokens", "cached_tokens", "token_sha256", "ttft_s", "decode_tps", "error")
        results.append({**{key: run.get(key) for key in fields}, "matches_vulkan": matched, "passed": bool(valid)})
    covered = len(results) == len(cases) and set(seen_prompts) == set(expected)
    overlap = aggregate.get("steady_overlap_s") if isinstance(aggregate, dict) else None
    valid_overlap = len(cases) == 1 or not cached or _finite_positive(overlap)
    return {
        "passed": covered and all(row["passed"] for row in results) and valid_overlap,
        "requests": results,
        "aggregate": aggregate,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="base URL for a fresh native HTTP server")
    parser.add_argument("model", help="served model name")
    parser.add_argument("--output", required=True, type=Path, help="JSON receipt path")
    parser.add_argument("--fixture", type=Path, default=FIXTURE, help="checked-in Vulkan token fixture for the served pack")
    args = parser.parse_args(argv)
    try:
        base = _valid_http_base(args.base)
        model = _valid_model(args.model)
        fixture = _load_fixture(args.fixture)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    cases = fixture["cases"]
    runs = {}
    for workload, selected, cached in (
        ("release-color", cases[:1], False),
        ("solo-cold", cases[1:2], False),
        ("solo-resumed", cases[1:2], True),
        ("four-cold", cases[2:], False),
        ("four-resumed", cases[2:], True),
    ):
        runs[workload] = measure(base, model, selected, cached)
    passed = all(row["passed"] for row in runs.values())
    _write_json_atomic(args.output, {"checkpoint": fixture["checkpoint"], "passed": passed, "rows": runs})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
