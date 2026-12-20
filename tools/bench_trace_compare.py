#!/usr/bin/env python3
"""Compare matched trace receipts; refuse workload drift and report token equality separately from performance."""
import argparse
import errno
import math
import os
import re
import sys
import tempfile
from pathlib import Path

from bench_trace_slo import IDENTITY_FIELDS, identity, schedule, summarize, thresholds, workload_key
from bulk_json import MAX_DEPTH, digest, dumps, loads

_MAX_JSON_DEPTH = min(MAX_DEPTH, 128)


def _scan_json_depth(raw_text: str, max_level: int = _MAX_JSON_DEPTH) -> None:
    level = 0
    quoted = False
    esc = False
    for ch in raw_text:
        if quoted:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                quoted = False
            continue
        if ch == '"':
            quoted = True
        elif ch in "{[":
            level += 1
            if level > max_level:
                raise ValueError("JSON nesting limit")
        elif ch in "}]" and level > 0:
            level -= 1


def _finite_nonneg(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _same_typed(left, right):
    stack = [(left, right)]
    visited = set()
    while stack:
        a, b = stack.pop()
        if type(a) is bool or type(b) is bool:
            if type(a) is not type(b) or a != b:
                return False
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            pair_id = (id(a), id(b))
            if pair_id in visited:
                continue
            visited.add(pair_id)
            if a.keys() != b.keys():
                return False
            for k in a:
                stack.append((a[k], b[k]))
            continue
        if isinstance(a, list) and isinstance(b, list):
            pair_id = (id(a), id(b))
            if pair_id in visited:
                continue
            visited.add(pair_id)
            if len(a) != len(b):
                return False
            for x, y in zip(a, b):
                stack.append((x, y))
            continue
        if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
            return False
        if a != b:
            return False
    return True


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve(strict=False) == right.resolve(strict=False)
    except OSError:
        return False


def _preflight_output(target: Path, sources) -> None:
    if target.exists() or target.is_symlink():
        raise FileExistsError("output path already exists")
    if not target.parent.is_dir():
        raise FileNotFoundError("output directory does not exist")
    for src in sources:
        if src is not None and _same_path(target, src):
            raise ValueError("output path must not alias an input receipt")


def _write_exclusive_atomic(target: Path, payload: bytes) -> None:
    if target.exists() or target.is_symlink():
        raise FileExistsError("output path already exists")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp_path, target)
        except FileExistsError:
            raise
        except (OSError, NotImplementedError) as exc:
            raise OSError(
                getattr(exc, "errno", errno.EOPNOTSUPP),
                "atomic exclusive publication requires hardlink support",
            ) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def read(path):
    with Path(path).open("rb") as f:
        raw = f.read(256 * 1024 * 1024 + 1)
    if len(raw) > 256 * 1024 * 1024:
        raise ValueError("receipt size limit")
    text = raw.decode("utf-8", errors="strict")
    _scan_json_depth(text)
    value = loads(text)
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
        tok = row.get("tokens")
        if tok is not None and (type(tok) is not int or not _finite_nonneg(tok)):
            raise ValueError("invalid token count observation")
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
    if type(require_tokens) is not bool:
        raise ValueError("require_tokens must be a boolean")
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
        if not verified:
            equality["unverified"] += 1
        elif hashes[0] != hashes[1]:
            equality["different"] += 1
        elif left["tokens"] != right["tokens"]:
            equality["unverified"] += 1
        else:
            equality["equal"] += 1
    exact = equality["equal"] == len(before["rows"]) and equality["equal"] > 0
    if require_tokens and not exact:
        raise ValueError("token-equality gate failed or lacked complete evidence")
    metrics = {}
    for name in ("request_goodput_per_s", "token_goodput_per_s", "completed_tokens_per_s", "slo_fraction"):
        a, b = before["summary"][name], after["summary"][name]
        if a:
            try:
                ratio = b / a
            except (OverflowError, ZeroDivisionError):
                raise ValueError("non-finite metric ratio") from None
        else:
            ratio = None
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
        if args.output:
            _preflight_output(args.output, (args.baseline, args.candidate))
        before, after = read(args.baseline), read(args.candidate)
        result = compare(before, after, args.require_token_equality)
        result["baseline_receipt_sha256"] = digest(before)
        result["candidate_receipt_sha256"] = digest(after)
        raw = dumps(result) + b"\n"
        if args.output:
            _write_exclusive_atomic(args.output, raw)
        else:
            sys.stdout.buffer.write(raw)
        return 0
    except (OSError, ValueError, OverflowError, UnicodeError, RecursionError, TypeError, KeyError) as exc:
        print(f"comparison refused: {type(exc).__name__}; receipts must be complete, consistent and matched", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
