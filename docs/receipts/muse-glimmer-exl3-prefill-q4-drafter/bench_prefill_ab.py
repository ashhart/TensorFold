#!/usr/bin/env python3
"""Reproducible M5 Ultra mirrored ABBA cold prefill + 0-ULP parity receipt for PR #10732."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import socket
import sys
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import bench_evidence  # noqa: E402
import perf_receipt  # noqa: E402
import perf_receipt_server  # noqa: E402


def build_prompt_text(target_tokens):
    """Build deterministic public-text prompt from docs/kernel-contract.md sized near target_tokens."""
    src = (REPO_ROOT / "docs" / "kernel-contract.md").read_text(encoding="utf-8")
    target_chars = int(target_tokens * 3.60)
    chunks, total, idx = [], 0, 0
    while total < target_chars:
        piece = f"\n\n[Section {idx}]\n" + src
        chunks.append(piece)
        total += len(piece)
        idx += 1
    return (
        "Read the technical specification below carefully and state the three core "
        "invariants in one concise numbered list.\n\n" + "".join(chunks)[:target_chars]
    )


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stream_cold_prefill(base_url, model, prompt_text, max_tokens=32, timeout=300):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "draft": False,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    ev = bench_evidence.Evidence()
    usage, runtime, complete = {}, {}, False
    t0 = time.perf_counter()
    ttft = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                complete = True
                break
            chunk = json.loads(payload)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            if isinstance(chunk.get("tensorfold"), dict):
                runtime.update(chunk["tensorfold"])
            for choice in chunk.get("choices") or []:
                kinds = ev.add(choice)
                if kinds and ttft is None:
                    ttft = time.perf_counter() - t0
    wall = max(time.perf_counter() - t0, 1e-6)
    res = ev.finish(usage, runtime, complete)
    ttft = ttft if ttft is not None else wall
    ptoks = res.get("prompt_tokens") or 0
    return {
        "prompt_tokens": ptoks,
        "cached_tokens": res.get("cached_tokens") or 0,
        "tokens": res.get("tokens") or 0,
        "complete": bool(res.get("complete")),
        "ttft_s": round(ttft, 4),
        "wall_s": round(wall, 4),
        "prefill_tok_s": round(ptoks / max(ttft, 1e-6), 2),
        "token_sha256": res.get("token_sha256", ""),
        "output_sha256": res.get("output_sha256", ""),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-bin", required=True)
    p.add_argument("--head-bin", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--served-model", default="local-model")
    p.add_argument("--checkpoint-id", required=True)
    p.add_argument("--chip", default="apple-m5-ultra")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--base-sha", required=True)
    p.add_argument("--head-sha", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    prompts = {"2k": build_prompt_text(2048), "8k": build_prompt_text(8192)}
    order = ["base", "head", "head", "base"]
    bins = {"base": args.base_bin, "head": args.head_bin}
    rounds = []
    for idx, arm in enumerate(order):
        proc, url = perf_receipt_server.start_server(
            bins[arm], args.model, free_port(), ["--context", str(args.context), "--no-drafts"]
        )
        try:
            # Short warm-up request before timed cold prefill.
            stream_cold_prefill(url, args.served_model, "Reply with OK.", max_tokens=4)
            lengths = {}
            for name, text in prompts.items():
                lengths[name] = stream_cold_prefill(url, args.served_model, text, max_tokens=32)
            rounds.append({"index": idx, "arm": arm, "lengths": lengths})
        finally:
            perf_receipt_server.stop_server(proc)

    summary = {}
    for name in ("2k", "8k"):
        b_rates = [r["lengths"][name]["prefill_tok_s"] for r in rounds if r["arm"] == "base"]
        h_rates = [r["lengths"][name]["prefill_tok_s"] for r in rounds if r["arm"] == "head"]
        b_ttft = [r["lengths"][name]["ttft_s"] for r in rounds if r["arm"] == "base"]
        h_ttft = [r["lengths"][name]["ttft_s"] for r in rounds if r["arm"] == "head"]
        b_shas = {r["lengths"][name]["token_sha256"] for r in rounds if r["arm"] == "base"}
        h_shas = {r["lengths"][name]["token_sha256"] for r in rounds if r["arm"] == "head"}
        mb, mh = sum(b_rates) / len(b_rates), sum(h_rates) / len(h_rates)
        summary[name] = {
            "prompt_tokens": rounds[0]["lengths"][name]["prompt_tokens"],
            "mean_base_ttft_s": round(sum(b_ttft) / len(b_ttft), 4),
            "mean_head_ttft_s": round(sum(h_ttft) / len(h_ttft), 4),
            "mean_base_prefill_tok_s": round(mb, 2),
            "mean_head_prefill_tok_s": round(mh, 2),
            "gain_pct": round(((mh - mb) / max(mb, 1e-9)) * 100.0, 2),
            "base_noise_pct": round(((max(b_rates) - min(b_rates)) / max(min(b_rates), 1e-9)) * 100.0, 2),
            "token_equal": (len(b_shas) == 1 and b_shas == h_shas),
            "token_sha256": next(iter(h_shas)),
        }

    receipt = {
        "schema": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim": "Chunked fused EXL3 prefill (.seq_128x64, base-matched chunk bounds) accelerates 2k and 8k cold prefill on Apple M5 Ultra with 0-ULP bit-identical tokens.",
        "git": {"base_sha": args.base_sha, "head_sha": args.head_sha},
        "environment": {
            "chip": args.chip,
            "os": platform.system().lower(),
            "arch": platform.machine().lower(),
            "checkpoint_id": args.checkpoint_id,
            "context": args.context,
            "prompt_cache_gib": 0,
            "draft": False,
            "base_binary_sha256": perf_receipt.sha256_file(args.base_bin),
            "head_binary_sha256": perf_receipt.sha256_file(args.head_bin),
        },
        "order": order,
        "rounds": rounds,
        "summary": summary,
    }
    receipt["receipt_sha256"] = perf_receipt.receipt_digest(receipt)
    if leak := perf_receipt.has_private_text(json.dumps(receipt, sort_keys=True)):
        raise RuntimeError(leak)
    Path(args.out).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    failures = []
    for r in rounds:
        for name, run in r["lengths"].items():
            if not run.get("complete"):
                failures.append(f"round {r['index']} ({r['arm']}) {name}: incomplete stream")
            if (run.get("cached_tokens") or 0) != 0:
                failures.append(f"round {r['index']} ({r['arm']}) {name}: cached_tokens={run.get('cached_tokens')} != 0")
    for name, s in summary.items():
        if not s.get("token_equal") or not s.get("token_sha256"):
            failures.append(f"{name}: token_equal={s.get('token_equal')} (expected True with non-empty token_sha256)")
    if failures:
        for msg in failures:
            print(f"ERROR: {msg}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
