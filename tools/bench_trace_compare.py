#!/usr/bin/env python3
"""Compare matched trace receipts; refuse workload drift and report token equality separately from performance."""
import argparse
import math
import re
import sys
from pathlib import Path

from bench_trace_slo import IDENTITY_FIELDS, identity, schedule, summarize, thresholds, workload_key
from bulk_json import digest, dumps, loads


def _finite_nonneg(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _same_typed(left, right):
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_typed(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_typed(a, b) for a, b in zip(left, right))
    return left == right


def read(path):
    with Path(path).open("rb") as f:
        raw = f.read(256 * 1024 * 1024 + 1)
    if len(raw) > 256 * 1024 * 1024:
        raise ValueError("receipt size limit")
    value = loads(raw)
    verify(value)
    return value


def verify(value):
    if not isinstance(value, dict) or value.get("schema") != "tensorfold.trace.v1":
        raise ValueError("unknown trace schema")
    identity(value.get("identity"))
    rows, config, offsets = value.get("rows"), value.get("config"), value.get("arrivals_s")
    if not isinstance(rows, list) or not isinstance(config, dict) or not isinstance(value.get("summary"), dict):
        raise ValueError("malformed trace receipt")
    schedule(len(rows), "explicit", explicit=offsets)
    limits = config.get("slo")
    if not isinstance(limits, dict) or set(limits) != {"ttft_ms", "tpot_ms", "e2e_ms"}:
        raise ValueError("invalid SLO declaration")
    thresholds(limits["ttft_ms"], limits["tpot_ms"], limits["e2e_ms"])
    for field in ("input_sha256", "workload_sha256"):
        if not isinstance(value.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", value[field]):
            raise ValueError("invalid workload fingerprint")
    if value["workload_sha256"] != workload_key(value["input_sha256"], offsets, config):
        raise ValueError("workload fingerprint mismatch")
    for index, row in enumerate(rows):
        arrival = row.get("arrival_s") if isinstance(row, dict) else None
        if not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != index \
                or not _finite_nonneg(arrival) or arrival != offsets[index] or type(row.get("complete")) is not bool:
            raise ValueError("invalid request row or arrival binding")
        for metric in ("ttft_ms", "tpot_ms", "e2e_ms", "dispatch_lag_ms"):
            v = row.get(metric)
            if v is not None and not _finite_nonneg(v):
                raise ValueError("invalid latency observation")
    summary = value["summary"]
    if type(summary.get("interrupted")) is not bool:
        raise ValueError("invalid interruption state")
    actual = summarize(rows, summary.get("elapsed_s"), limits, summary["interrupted"])
    if not _same_typed(summary, actual):
        raise ValueError("summary does not match retained observations")


def compare(before, after, require_tokens=False):
    verify(before)
    verify(after)
    if before["workload_sha256"] != after["workload_sha256"]:
        raise ValueError("workload, arrival, limits or measurement client changed")
    if any(before["identity"][k] != after["identity"][k] for k in IDENTITY_FIELDS):
        raise ValueError("checkpoint, tokenizer, template, precision, hardware or rank count changed")
    if before["summary"]["interrupted"] or after["summary"]["interrupted"]:
        raise ValueError("an interrupted run cannot qualify a comparison")
    equality = {"equal": 0, "different": 0, "unverified": 0}
    for left, right in zip(before["rows"], after["rows"]):
        hashes = [left.get("token_sha256"), right.get("token_sha256")]
        verified = all(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
        verified &= all(r.get("complete") is True and r.get("error") is None
                        and type(r.get("tokens")) is int and r["tokens"] > 0 for r in (left, right))
        equality["unverified" if not verified else "equal" if hashes[0] == hashes[1] else "different"] += 1
    exact = equality["equal"] == len(before["rows"]) and equality["equal"] > 0
    if require_tokens and not exact:
        raise ValueError("token-equality gate failed or lacked complete evidence")
    metrics = {}
    for name in ("request_goodput_per_s", "token_goodput_per_s", "completed_tokens_per_s", "slo_fraction"):
        a, b = before["summary"][name], after["summary"][name]
        ratio = b / a if a else None
        if ratio is not None and not math.isfinite(ratio):
            raise ValueError("non-finite metric ratio")
        metrics[name] = {"baseline": a, "candidate": b, "ratio": ratio}
    return {"schema": "tensorfold.trace_comparison.v1", "workload_sha256": before["workload_sha256"],
            "identity_evidence": "matched_user_declarations_not_hardware_or_quality_attestation",
            "token_equality": equality, "all_tokens_equal": exact, "metrics": metrics,
            "limitations": ["one run pair is not statistical significance", "token equality is not semantic correctness",
                            "TPOT uses semantic event arrivals and reported token counts; not individual token timings"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--require-token-equality", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    try:
        before, after = read(args.baseline), read(args.candidate)
        result = compare(before, after, args.require_token_equality)
        result["baseline_receipt_sha256"] = digest(before)
        result["candidate_receipt_sha256"] = digest(after)
        raw = dumps(result) + b"\n"
        if args.output:
            with args.output.open("xb") as f:
                f.write(raw)
        else:
            sys.stdout.buffer.write(raw)
        return 0
    except (OSError, ValueError, OverflowError, UnicodeError, RecursionError, TypeError, KeyError) as exc:
        print(f"comparison refused: {type(exc).__name__}; receipts must be complete, consistent and matched", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
