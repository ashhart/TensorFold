"""Compare sequential agent receipts without treating missing usage or token hashes as evidence."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

from bench_agent_trace import MIDPOINT_TRACES, SHAPES, digest, request_schedule
from bench_evidence import token_equal

_MAX_JSON_DEPTH = 128
SETTING_KEYS = {"trace", "conversations", "rounds", "prefix_tokens", "reply_tokens", "seed",
                "temperature", "one_offs_per_turn", "history_mode"}
IDENTITY = ("index", "trace", "conversation", "round", "turn", "kind", "request_seed", "request_sha256")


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
        elif ch in "{[":
            depth += 1
            if depth > limit:
                raise ValueError("json_depth_exceeded")
        elif ch in "}]":
            depth -= 1


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("nonfinite_json")
    return value


def _reject_constant(token: str):
    raise ValueError(f"nonfinite_json: {token}")


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate_json_key")
        out[key] = value
    return out


def loads_receipt(text: str) -> dict:
    if not isinstance(text, str):
        raise ValueError("invalid_receipt_text")
    _check_json_depth(text)
    doc = json.loads(text, parse_float=_finite_float, parse_constant=_reject_constant, object_pairs_hook=_unique_pairs)
    if type(doc) is not dict:
        raise ValueError("invalid_receipt_object")
    return doc


def load_receipt(path) -> dict:
    try:
        raw = Path(path).read_bytes()
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("unreadable_receipt") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("invalid_receipt_utf8") from exc
    return loads_receipt(text)


def _same_file(one, other) -> bool:
    try:
        if os.path.samefile(one, other):
            return True
    except (OSError, TypeError, ValueError):
        pass
    try:
        return Path(one).resolve() == Path(other).resolve()
    except (OSError, RuntimeError, ValueError):
        return False


def write_json_atomic(path, payload) -> None:
    out = Path(path)
    if out.exists() and out.is_dir():
        raise ValueError("output_is_directory")
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out.parent, prefix=f".{out.name}.",
                                         suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _valid_json_tree(value) -> bool:
    stack = [(value, False)]
    active = set()
    while stack:
        node, exiting = stack.pop()
        if exiting:
            active.remove(id(node))
            continue
        if node is None or type(node) in (bool, int, str):
            continue
        if type(node) is float:
            if not math.isfinite(node):
                return False
            continue
        if type(node) is dict:
            nid = id(node)
            if nid in active:
                return False
            active.add(nid)
            stack.append((node, True))
            for key, val in node.items():
                if type(key) is not str:
                    return False
                stack.append((val, False))
            continue
        if type(node) is list:
            nid = id(node)
            if nid in active:
                return False
            active.add(nid)
            stack.append((node, True))
            for item in node:
                stack.append((item, False))
            continue
        return False
    return True


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def integer(value):
    return type(value) is int and value >= 0


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def seconds(value):
    return _finite(value) and value >= 0


def _same_typed(left, right):
    stack = [(left, right)]
    seen = set()
    while stack:
        a, b = stack.pop()
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            if a.keys() != b.keys():
                return False
            pair = (id(a), id(b))
            if pair in seen:
                continue
            seen.add(pair)
            for key in a:
                stack.append((a[key], b[key]))
        elif isinstance(a, list):
            if len(a) != len(b):
                return False
            pair = (id(a), id(b))
            if pair in seen:
                continue
            seen.add(pair)
            stack.extend(zip(a, b))
        elif type(a) is float and (not math.isfinite(a) or not math.isfinite(b)):
            return False
        elif a != b:
            return False
    return True


def _ttft_sum(rows):
    if not rows or not all(time_verified(r) for r in rows):
        return None
    try:
        total = sum(r["ttft_s"] for r in rows)
    except OverflowError:
        return None
    return total if seconds(total) else None


def _finite_delta(right_val, left_val):
    if right_val is None or left_val is None:
        return None
    try:
        delta = right_val - left_val
    except OverflowError:
        return None
    return delta if _finite(delta) else None


def validate(report):
    if not isinstance(report, dict) or type(report.get("schema_version")) is not int or report["schema_version"] != 1 or report.get("benchmark") != "cache_agents":
        raise ValueError("invalid_receipt")
    settings, rows = report.get("settings"), report.get("rows")
    if not isinstance(settings, dict) or set(settings) != SETTING_KEYS or settings["trace"] not in SHAPES:
        raise ValueError("invalid_settings")
    if any(not integer(settings[k]) or settings[k] < 1 for k in ("conversations", "rounds", "prefix_tokens", "reply_tokens")):
        raise ValueError("invalid_settings")
    if (not integer(settings["seed"]) or type(settings["temperature"]) is not int or settings["temperature"] != 0
            or type(settings["one_offs_per_turn"]) is not int or settings["one_offs_per_turn"] != 2
            or settings["history_mode"] != "measured_replies"):
        raise ValueError("invalid_settings")
    if settings["trace"] in MIDPOINT_TRACES and settings["rounds"] < 2:
        raise ValueError("invalid_settings")
    expected = settings["conversations"] * settings["rounds"] * 3
    if type(report.get("expected_requests")) is not int or report["expected_requests"] != expected or not isinstance(rows, list) or len(rows) > expected:
        raise ValueError("invalid_schedule")
    for index, (row, identity) in enumerate(zip(rows, request_schedule(settings))):
        if not isinstance(row, dict) or not integer(row.get("index")) or row["index"] != index or row.get("trace") != settings["trace"]:
            raise ValueError("invalid_request_identity")
        if any(type(row.get(key)) is not type(value) or row[key] != value for key, value in identity.items()):
            raise ValueError("invalid_request_identity")
        if not integer(row.get("request_seed")) or row["request_seed"] != settings["seed"] + index:
            raise ValueError("invalid_request_identity")
        if not sha(row.get("request_sha256")):
            raise ValueError("invalid_request_fingerprint")
    if rows:
        prefixes = report.get("system_prefixes")
        phases = 2 if settings["trace"] == "agent_cohorts" else 1
        if not isinstance(prefixes, list) or len(prefixes) != phases or not isinstance(report.get("thinking"), dict):
            raise ValueError("missing_fixture_evidence")
        if not _valid_json_tree(report["thinking"]) or not _valid_json_tree(prefixes):
            raise ValueError("invalid_fixture_evidence")
        for proof in prefixes:
            if (not isinstance(proof, dict) or type(proof.get("tokens")) is not int
                    or proof["tokens"] != settings["prefix_tokens"]
                    or not all(sha(proof.get(k)) for k in ("text_sha256", "ids_sha256"))):
                raise ValueError("invalid_fixture_evidence")
    elif report.get("thinking") is not None:
        if not isinstance(report["thinking"], dict) or not _valid_json_tree(report["thinking"]):
            raise ValueError("invalid_fixture_evidence")
    if report.get("fixture_sha256") != digest([r["request_sha256"] for r in rows]):
        raise ValueError("invalid_fixture_fingerprint")
    return settings, rows, expected


def usage_verified(row):
    if not isinstance(row, dict):
        return False
    prompt, cached = row.get("prompt_tokens"), row.get("cached_tokens")
    return (row.get("complete") is True and row.get("error") is None and integer(prompt) and integer(cached)
            and cached <= prompt and row.get("cache_state") == ("cold" if cached == 0 else "reused"))


def time_verified(row):
    if not isinstance(row, dict):
        return False
    return row.get("complete") is True and row.get("error") is None and sha(row.get("output_sha256")) and seconds(row.get("ttft_s"))


def token_verified(row):
    return isinstance(row, dict) and time_verified(row) and integer(row.get("tokens")) and row["tokens"] > 0 and token_equal(row, row) is True


def qualify(report):
    _, rows, expected = validate(report)
    return (report.get("completed_schedule") is True and len(rows) == expected
            and all(usage_verified(r) and token_verified(r) for r in rows))


def summarize(rows):
    if not isinstance(rows, list):
        raise ValueError("invalid_rows")
    return {"requests": len(rows), "usage_verified": sum(usage_verified(r) for r in rows),
            "cache_evidence": "verified" if rows and all(usage_verified(r) for r in rows) else "unverified",
            "rebuilt_rows": sum(r["prompt_tokens"] - r["cached_tokens"] for r in rows)
            if rows and all(usage_verified(r) for r in rows) else None,
            "ttft_sum_s": _ttft_sum(rows)}


def compare(left, right):
    settings_a, a, expected_a = validate(left)
    settings_b, b, expected_b = validate(right)
    issues = []
    for field in ("settings", "thinking", "system_prefixes", "fixture_sha256"):
        if not _same_typed(left.get(field), right.get(field)):
            issues.append(field + "_differ")
    if (expected_a != expected_b or len(a) != expected_a or len(b) != expected_b
            or left.get("completed_schedule") is not True or right.get("completed_schedule") is not True):
        issues.append("incomplete_schedule")
    equal, per_request = [], []
    for x, y in zip(a, b):
        aligned = all(type(x.get(k)) is type(y.get(k)) and x.get(k) == y.get(k) for k in IDENTITY)
        same = token_equal(x, y) if aligned and token_verified(x) and token_verified(y) else None
        output_equal = sha(x.get("output_sha256")) and x.get("output_sha256") == y.get("output_sha256")
        prompt_equal = usage_verified(x) and usage_verified(y) and x["prompt_tokens"] == y["prompt_tokens"]
        completion_equal = integer(x.get("tokens")) and integer(y.get("tokens")) and x["tokens"] == y["tokens"]
        equal.append(same)
        per_request.append({k: x[k] for k in ("index", "trace", "conversation", "round")}
                           | {"identity_equal": aligned, "token_equal": same,
                              "output_equal": output_equal,
                              "prompt_counts_equal": prompt_equal, "completion_counts_equal": completion_equal})
        if not aligned and "request_identities_differ" not in issues:
            issues.append("request_identities_differ")
        if not output_equal and "output_unverified_or_different" not in issues:
            issues.append("output_unverified_or_different")
        if not prompt_equal and "prompt_usage_unverified_or_different" not in issues:
            issues.append("prompt_usage_unverified_or_different")
        if not completion_equal and "completion_counts_differ" not in issues:
            issues.append("completion_counts_differ")
    complete_pairs = len(a) == len(b) == expected_a == expected_b
    exact = False if False in equal else True if complete_pairs and equal and all(x is True for x in equal) else None
    traces = {}
    for trace in sorted({settings_a["trace"], settings_b["trace"]}):
        sa = summarize([r for r in a if r["trace"] == trace])
        sb = summarize([r for r in b if r["trace"] == trace])
        paired = not issues and exact is True
        rows_delta = sb["rebuilt_rows"] - sa["rebuilt_rows"] if paired and sa["rebuilt_rows"] is not None and sb["rebuilt_rows"] is not None else None
        ttft_delta = _finite_delta(sb["ttft_sum_s"], sa["ttft_sum_s"]) if paired else None
        traces[trace] = {"a": sa, "b": sb, "rebuilt_rows_b_minus_a": rows_delta,
                         "ttft_sum_b_minus_a_s": ttft_delta,
                         "rows_no_worse": rows_delta <= 0 if rows_delta is not None else None}
    return {"schema_version": 1, "benchmark": "cache_agents_comparison", "token_exact": exact,
            "qualified": not issues and exact is True and qualify(left) and qualify(right),
            "issues": issues, "traces": traces, "per_request": per_request,
            "note": "Latency and rebuilt-row changes are reported; no performance threshold is imposed."}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", help="first agent receipt JSON file")
    parser.add_argument("b", help="second agent receipt JSON file")
    parser.add_argument("--output", help="write comparison JSON atomically to this path")
    args = parser.parse_args(argv)
    if args.output and (_same_file(args.output, args.a) or _same_file(args.output, args.b)):
        parser.error("--output must not overwrite an input receipt")
    try:
        report = compare(load_receipt(args.a), load_receipt(args.b))
    except (OSError, ValueError, TypeError, KeyError):
        report = {"qualified": False, "error": "invalid_comparison_receipt"}
        code = 2
    else:
        code = 0 if report["qualified"] else 1
    if args.output:
        try:
            write_json_atomic(args.output, report)
        except (OSError, ValueError) as exc:
            parser.error(f"cannot write output: {exc}")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
