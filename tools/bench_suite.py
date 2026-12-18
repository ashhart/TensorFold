#!/usr/bin/env python3
"""Unified public benchmark suite across backends (solo cold/warm, concurrent, agent replay).

Runs the checksummed v1 prompt pack against any OpenAI-compatible /v1/chat/completions
endpoint, records engine version, flags, checkpoint, backend, hardware, and exact-mode
metadata alongside every cell, verifies token/text exactness against the serial reference,
and compares results against a baseline fail-closed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import platform
import re
import statistics
import sys
import time
import urllib.request

SCHEMA_PACK = "tf-bench-pack-v1"
SCHEMA_RESULT = "tf-bench-suite-v1"
DEFAULT_PACK = Path(__file__).resolve().parent / "bench" / "prompts_v1.json"
ALL_CELLS = ("solo_cold", "solo_warm", "concurrent", "agent_replay")


class StreamError(RuntimeError):
    """The response stream did not produce a usable benchmark reply."""


def canonical_sha256(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_pack(path: Path = DEFAULT_PACK) -> dict:
    pack = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(pack, dict):
        raise ValueError("prompt pack must be a JSON object")
    if pack.get("schema") != SCHEMA_PACK:
        raise ValueError(f"unsupported prompt pack schema: {pack.get('schema')!r}")
    cats = pack.get("categories")
    if not isinstance(cats, dict):
        raise ValueError("prompt pack missing categories")
    cat_hashes = pack.get("category_sha256")
    if not isinstance(cat_hashes, dict):
        raise ValueError("prompt pack missing category_sha256")
    for cell in ALL_CELLS:
        if cell not in cats:
            raise ValueError(f"prompt pack missing required cell {cell!r}")
        expected = canonical_sha256(cats[cell])
        if cat_hashes.get(cell) != expected:
            raise ValueError(f"category digest mismatch for {cell!r}")
    expected_pack = canonical_sha256({"categories": cats, "category_sha256": cat_hashes})
    if pack.get("pack_sha256") != expected_pack:
        raise ValueError("prompt pack pack_sha256 mismatch")
    return pack


def post_chat_stream(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    seed: int = 0,
    temperature: float = 0.0,
    api_key: str = "",
    timeout_s: float = 120.0,
) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []
    token_ids: list[int] = []
    completion_tokens = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    event = json.loads(body)
                except ValueError:
                    raise StreamError("malformed SSE JSON") from None
                if not isinstance(event, dict):
                    raise StreamError("SSE payload must be a JSON object")
                if event.get("error") is not None:
                    raise StreamError("server sent an error during the stream")
                usage = event.get("usage")
                if usage is not None:
                    if not isinstance(usage, dict):
                        raise StreamError("invalid usage payload")
                    ct = usage.get("completion_tokens")
                    if ct is not None:
                        if type(ct) is not int or ct < 0:
                            raise StreamError("invalid completion_tokens")
                        completion_tokens = ct
                choices = event.get("choices")
                if choices is None:
                    continue
                if not isinstance(choices, list):
                    raise StreamError("invalid choices payload")
                if not choices:
                    continue
                first_choice = choices[0]
                if not isinstance(first_choice, dict):
                    raise StreamError("invalid choice entry")
                delta = first_choice.get("delta")
                if delta is None:
                    continue
                if not isinstance(delta, dict):
                    raise StreamError("invalid delta payload")
                text = delta.get("content")
                if text is not None:
                    if not isinstance(text, str):
                        raise StreamError("invalid delta content")
                    if text:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks.append(text)
                tid = delta.get("token_id")
                if tid is not None:
                    if type(tid) is not int or tid < 0:
                        raise StreamError("invalid delta token_id")
                    token_ids.append(tid)
            else:
                raise StreamError("stream ended before [DONE]")
    except (OSError, http.client.HTTPException) as exc:
        raise StreamError(f"stream transport failed: {type(exc).__name__}") from None

    t1 = time.perf_counter()
    if not chunks and not token_ids:
        raise StreamError("stream completed with no output")
    output_text = "".join(chunks)
    if completion_tokens <= 0:
        completion_tokens = len(token_ids) if token_ids else max(1, len(output_text.split()))
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else (t1 - t0) * 1000.0
    total_s = max(t1 - t0, 1e-6)
    decode_s = max((t1 - first_tok_t) if first_tok_t is not None else total_s, 1e-6)
    out_sha = canonical_sha256({"token_ids": token_ids, "text": output_text})
    return {
        "text": output_text,
        "token_ids": token_ids,
        "output_sha256": out_sha,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 3),
        "elapsed_ms": round(total_s * 1000.0, 3),
        "decode_tok_s": round(completion_tokens / decode_s, 3),
    }


def _run_solo_cold(pack: dict, call_fn) -> dict:
    items = pack["categories"]["solo_cold"]
    results = []
    for item in items:
        msgs = [{"role": "user", "content": item["prompt"]}]
        r = call_fn(msgs, item["max_tokens"])
        results.append({"id": item["id"], **r})
    return _summarize_cell("solo_cold", results)


def _run_solo_warm(pack: dict, call_fn) -> dict:
    items = pack["categories"]["solo_warm"]
    results = []
    for item in items:
        msgs = [{"role": "system", "content": item["system"]}]
        for idx, turn in enumerate(item["turns"]):
            msgs.append({"role": "user", "content": turn})
            r = call_fn(list(msgs), item["max_tokens"])
            msgs.append({"role": "assistant", "content": r["text"]})
            results.append({"id": f"{item['id']}:turn{idx}", **r})
    return _summarize_cell("solo_warm", results)


def _run_concurrent(pack: dict, call_fn, concurrency: int) -> dict:
    items = pack["categories"]["concurrent"]
    workers = max(1, min(concurrency, len(items)))
    serial_refs = {}
    for item in items:
        msgs = [{"role": "user", "content": item["prompt"]}]
        serial_refs[item["id"]] = call_fn(msgs, item["max_tokens"])["output_sha256"]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            (item["id"], pool.submit(call_fn, [{"role": "user", "content": item["prompt"]}], item["max_tokens"]))
            for item in items
        ]
        results = []
        exact_ok = True
        for item_id, fut in futs:
            r = fut.result()
            matched = r["output_sha256"] == serial_refs[item_id]
            exact_ok = exact_ok and matched
            results.append({"id": item_id, "serial_ref_sha256": serial_refs[item_id], "exact_match": matched, **r})
    wall_s = max(time.perf_counter() - t0, 1e-6)
    cell = _summarize_cell("concurrent", results)
    cell["concurrency"] = workers
    cell["aggregate_tok_s"] = round(sum(r["completion_tokens"] for r in results) / wall_s, 3)
    cell["serial_exact_ok"] = exact_ok
    return cell


def _run_agent_replay(pack: dict, call_fn) -> dict:
    items = pack["categories"]["agent_replay"]
    results = []
    for item in items:
        msgs = [{"role": "system", "content": item["system"]}]
        for idx, turn in enumerate(item["turns"]):
            msgs.append({"role": "user", "content": turn})
            r = call_fn(list(msgs), item["max_tokens"])
            msgs.append({"role": "assistant", "content": r["text"]})
            results.append({"id": f"{item['id']}:pass1:turn{idx}", "replay_mode": item["mode"], **r})
        if item["mode"] == "edited_earlier_turn":
            edit_idx = int(item["edited_turn_index"])
            edited_msgs = [{"role": "system", "content": item["system"]}]
            for idx, turn in enumerate(item["turns"]):
                content = item["edited_turn_content"] if idx == edit_idx else turn
                edited_msgs.append({"role": "user", "content": content})
                r = call_fn(list(edited_msgs), item["max_tokens"])
                edited_msgs.append({"role": "assistant", "content": r["text"]})
                results.append({"id": f"{item['id']}:edited:turn{idx}", "replay_mode": "edited_pass", **r})
    return _summarize_cell("agent_replay", results)


def _summarize_cell(name: str, runs: list[dict]) -> dict:
    tok_rates = [r["decode_tok_s"] for r in runs]
    ttfts = [r["ttft_ms"] for r in runs]
    exact_digest = canonical_sha256([{"id": r["id"], "sha": r["output_sha256"]} for r in runs])
    return {
        "cell": name,
        "count": len(runs),
        "median_tok_s": round(statistics.median(tok_rates), 3) if tok_rates else 0.0,
        "median_ttft_ms": round(statistics.median(ttfts), 3) if ttfts else 0.0,
        "total_tokens": sum(r["completion_tokens"] for r in runs),
        "exactness_sha256": exact_digest,
        "runs": runs,
    }


def run_suite(
    base_url: str,
    model: str,
    backend: str,
    checkpoint: str,
    engine_version: str,
    flags: list[str],
    hardware: str,
    exact_mode: str = "greedy",
    cells: tuple[str, ...] = ALL_CELLS,
    concurrency: int = 4,
    seed: int = 0,
    pack_path: Path = DEFAULT_PACK,
    api_key: str = "",
) -> dict:
    pack = load_pack(pack_path)
    temperature = 0.0 if exact_mode == "greedy" else 0.7

    def call_fn(messages: list[dict], max_tokens: int) -> dict:
        return post_chat_stream(
            base_url=base_url,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            seed=seed,
            temperature=temperature,
            api_key=api_key,
        )

    cell_results: dict[str, dict] = {}
    for cell in cells:
        if cell == "solo_cold":
            cell_results[cell] = _run_solo_cold(pack, call_fn)
        elif cell == "solo_warm":
            cell_results[cell] = _run_solo_warm(pack, call_fn)
        elif cell == "concurrent":
            cell_results[cell] = _run_concurrent(pack, call_fn, concurrency=concurrency)
        elif cell == "agent_replay":
            cell_results[cell] = _run_agent_replay(pack, call_fn)
        else:
            raise ValueError(f"unknown cell: {cell!r}")

    meta = {
        "backend": backend,
        "checkpoint": checkpoint,
        "engine_version": engine_version,
        "flags": list(flags),
        "hardware": hardware,
        "host_platform": f"{platform.system().lower()}/{platform.machine().lower()}",
        "exact_mode": exact_mode,
        "seed": seed,
        "pack_schema": pack["schema"],
        "pack_sha256": pack["pack_sha256"],
    }
    report = {
        "schema": SCHEMA_RESULT,
        "metadata": meta,
        "cells": cell_results,
    }
    report["report_sha256"] = canonical_sha256({"metadata": meta, "cells": cell_results})
    return report


def compare_reports(baseline: dict, candidate: dict, max_regression_pct: float = 0.0) -> list[str]:
    """Fail-closed comparison enforcing identical pack, checkpoint, exact_mode, exact outputs, and non-regression."""
    if type(max_regression_pct) not in (int, float) or not 0 <= max_regression_pct <= 100:
        return ["max_regression_pct must be a finite number between 0 and 100"]
    errors = []
    for label, report in (("baseline", baseline), ("candidate", candidate)):
        error = _comparison_error(report)
        if error:
            errors.append(f"{label} {error}")
    if errors:
        return errors
    bm = baseline["metadata"]
    cm = candidate["metadata"]
    for field in ("pack_sha256", "checkpoint", "exact_mode", "seed"):
        if bm[field] != cm[field]:
            errors.append(f"metadata mismatch on {field}: baseline={bm[field]!r} candidate={cm[field]!r}")
    if errors:
        return errors

    b_cells = baseline["cells"]
    c_cells = candidate["cells"]
    for name, b_cell in b_cells.items():
        if name not in c_cells:
            errors.append(f"candidate missing cell {name!r}")
            continue
        c_cell = c_cells[name]
        if c_cell["exactness_sha256"] != b_cell["exactness_sha256"]:
            errors.append(f"exactness divergence in cell {name!r}")
        base_tok = b_cell["median_tok_s"]
        cand_tok = c_cell["median_tok_s"]
        floor = base_tok * (1.0 - max_regression_pct / 100.0)
        if cand_tok < floor:
            errors.append(
                f"cell {name!r} regressed: candidate {cand_tok:.2f} tok/s < floor {floor:.2f} tok/s (baseline {base_tok:.2f})"
            )
    return errors


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _comparison_error(report: object) -> str | None:
    """Validate the evidence consumed by comparison for each selected cell."""
    if not isinstance(report, dict) or report.get("schema") != SCHEMA_RESULT:
        return "has an invalid benchmark report schema"
    metadata = report.get("metadata")
    if not isinstance(metadata, dict):
        return "is missing a metadata object"
    if not _is_sha256(metadata.get("pack_sha256")):
        return "metadata pack_sha256 must be a SHA-256 digest"
    checkpoint = metadata.get("checkpoint")
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        return "metadata checkpoint must be a non-empty string"
    if metadata.get("exact_mode") not in ("greedy", "seeded"):
        return "metadata exact_mode must be greedy or seeded"
    if type(metadata.get("seed")) is not int:
        return "metadata seed must be an integer"
    cells = report.get("cells")
    if not isinstance(cells, dict) or not cells:
        return "must contain at least one benchmark cell"
    for name, cell in cells.items():
        if name not in ALL_CELLS or not isinstance(cell, dict):
            return f"has an invalid benchmark cell {name!r}"
        if not _is_sha256(cell.get("exactness_sha256")):
            return f"cell {name!r} exactness_sha256 must be a SHA-256 digest"
        rate = cell.get("median_tok_s")
        if type(rate) not in (int, float) or not 0 < rate <= sys.float_info.max:
            return f"cell {name!r} median_tok_s must be a finite positive number"
        if name == "concurrent" and cell.get("serial_exact_ok") is not True:
            return "concurrent cell requires serial_exact_ok=true"
    return None


def format_markdown(report: dict) -> str:
    m = report["metadata"]
    lines = [
        f"### Public Benchmark Suite (`{report['report_sha256'][:16]}`)",
        f"- Backend: `{m['backend']}` | Engine: `{m['engine_version']}` | Checkpoint: `{m['checkpoint']}`",
        f"- Hardware: `{m['hardware']}` | Exact mode: `{m['exact_mode']}` (seed `{m['seed']}`) | Pack: `{m['pack_sha256'][:16]}`",
        "",
        "| Cell | Runs | Median tok/s | Median TTFT (ms) | Exactness SHA-256 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name, cell in report["cells"].items():
        lines.append(
            f"| `{name}` | {cell['count']} | {cell['median_tok_s']:.2f} | {cell['median_ttft_ms']:.2f} | `{cell['exactness_sha256'][:16]}` |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run or compare the TensorFold public cross-backend benchmark suite.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="run the benchmark suite against an OpenAI-compatible server")
    run_p.add_argument("--url", required=True)
    run_p.add_argument("--model", required=True)
    run_p.add_argument("--backend", required=True)
    run_p.add_argument("--checkpoint", required=True)
    run_p.add_argument("--engine-version", default="dev")
    run_p.add_argument("--flags", default="", help="space-separated engine flags")
    run_p.add_argument("--hardware", default="unknown")
    run_p.add_argument("--exact-mode", choices=("greedy", "seeded"), default="greedy")
    run_p.add_argument("--seed", type=int, default=0)
    run_p.add_argument("--concurrency", type=int, default=4)
    run_p.add_argument("--cells", default=",".join(ALL_CELLS))
    run_p.add_argument("--pack", default=str(DEFAULT_PACK))
    run_p.add_argument("--api-key", default="")
    run_p.add_argument("--out", required=True)
    run_p.add_argument("--markdown-out", default="")
    run_p.add_argument("--baseline", default="")
    run_p.add_argument("--max-regression-pct", type=float, default=0.0)

    cmp_p = sub.add_parser("compare", help="compare two suite JSON reports fail-closed")
    cmp_p.add_argument("--baseline", required=True)
    cmp_p.add_argument("--candidate", required=True)
    cmp_p.add_argument("--max-regression-pct", type=float, default=0.0)

    args = ap.parse_args(argv)
    if args.cmd == "compare":
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
        errs = compare_reports(base, cand, max_regression_pct=args.max_regression_pct)
        if errs:
            for e in errs:
                print(f"FAIL: {e}", file=sys.stderr)
            return 1
        print("OK: exactness and throughput checks passed")
        return 0

    cells = tuple(c.strip() for c in args.cells.split(",") if c.strip())
    flags = [f for f in args.flags.split() if f]
    try:
        report = run_suite(
            base_url=args.url,
            model=args.model,
            backend=args.backend,
            checkpoint=args.checkpoint,
            engine_version=args.engine_version,
            flags=flags,
            hardware=args.hardware,
            exact_mode=args.exact_mode,
            cells=cells,
            concurrency=args.concurrency,
            seed=args.seed,
            pack_path=Path(args.pack),
            api_key=args.api_key,
        )
    except StreamError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = format_markdown(report)
    if args.markdown_out:
        Path(args.markdown_out).write_text(md + "\n", encoding="utf-8")
    print(md)
    if args.baseline:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        errs = compare_reports(base, report, max_regression_pct=args.max_regression_pct)
        if errs:
            for e in errs:
                print(f"FAIL: {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
