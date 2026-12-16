"""Serial Qwen Recall experiment on fixed public prompts. Standard library only."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import time
import urllib.error
import urllib.request


WORKLOAD = Path(__file__).with_name("workload.json")
ARMS = ("default", "stock-recall", "short-recall")


def http_request(url, data=None, headers=None):
    headers = dict(headers or {})
    if token := os.environ.get("TENSORFOLD_API_KEY"):
        headers["Authorization"] = "Bearer " + token
    return urllib.request.Request(url, data=data, headers=headers)


def record_state(base):
    try:
        with urllib.request.urlopen(http_request(base + "/v1/recall"), timeout=20) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"state": "off"}
        raise


def stream_case(base, model, case, limit):
    data = {
        "model": model,
        "messages": [{"role": "user", "content": case["prompt"]}],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": limit,
        "temperature": 0,
        "seed": 1234,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = http_request(
        base + "/v1/chat/completions", data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    runtime, speculative, usage = {}, {}, {}
    first = last = finish = None
    done = False
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            obj = json.loads(raw)
            if obj.get("error"):
                raise RuntimeError(obj["error"])
            if obj.get("usage"):
                usage.update(obj["usage"])
            runtime.update(obj.get("tensorfold") or obj.get("runtime") or {})
            speculative.update(obj.get("speculative") or {})
            for choice in obj.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or choice.get("text"):
                    last = time.perf_counter()
                    if first is None:
                        first = last
    end = time.perf_counter()
    ids = runtime.get("token_ids")
    if not done or not finish or not isinstance(ids, list) or not ids:
        raise ValueError(f"{case['id']}: incomplete stream or absent token IDs")
    count = usage["completion_tokens"]
    if count != len(ids):
        raise ValueError(f"{case['id']}: completion count {count} differs from {len(ids)} IDs")
    seconds = runtime.get("seconds", runtime.get("decode_s"))
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{case['id']}: missing server decode time")
    span = last - first if first is not None and last != first else None
    return {
        "id": case["id"], "split": case["split"], "family": case["family"],
        "prompt_tokens": usage.get("prompt_tokens"), "tokens": count, "finish": finish,
        "token_sha256": hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest(),
        "token_ids": ids, "decode_seconds": seconds, "decode_tps": (count - 1) / seconds,
        "delivery_seconds": span, "delivery_tps": (count - 1) / span if span else None,
        "ttft_seconds": first - start if first is not None else None,
        "end_to_end_seconds": end - start, "end_to_end_tps": count / (end - start),
        "speculative": speculative,
        "recall": (speculative.get("proposer") or {}).get("recall"),
    }


SHORT_COUNTS = ("proposals", "proposed", "accepted")


def short_delta(before, after):
    if "short" not in before or "short" not in after:
        raise ValueError("candidate needs short-mode counters from GET /v1/recall")
    counts = {k: after["short"][k] - before["short"][k] for k in SHORT_COUNTS}
    if min(counts.values()) < 0 or counts["accepted"] > counts["proposed"]:
        raise ValueError("inconsistent short Recall counters")
    return counts


def run(args):
    source = WORKLOAD.read_bytes()
    fixture = json.loads(source)
    cases = fixture["cases"]
    if len(set(c["id"] for c in cases)) != len(cases) or len(set(c["prompt"] for c in cases)) != len(cases):
        raise ValueError("duplicate workload IDs or prompts")
    before = record_state(args.base)
    training = args.command == "seed"
    if training:
        if before.get("state") != "on" or before.get("ids") != 0:
            raise ValueError("seeding requires an empty writable Recall record")
    elif args.arm == "default":
        if before.get("state") != "off":
            raise ValueError("default measurement requires Recall off")
    elif before.get("state") != "read-only" or not before.get("ids"):
        raise ValueError("Recall measurement requires a populated read-only record")
    cases = [c for c in cases if (c["split"] == "train") == training]
    if not training:
        random.Random(81337 + args.block).shuffle(cases)
    report = {
        "mode": args.command, "arm": args.arm, "block": args.block, "model": args.model,
        "workload_sha256": hashlib.sha256(source).hexdigest(), "before": before, "rows": [],
    }
    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    previous = before
    if args.arm == "short-recall":
        short_delta(before, before)
    for case in cases:
        row = stream_case(args.base, args.model, case, fixture["max_tokens"])
        if args.arm == "short-recall":
            # Each request finishes before this untimed poll on the dedicated serial server.
            current = record_state(args.base)
            row["short_recall"] = short_delta(previous, current)
            previous = current
        report["rows"].append(row)
        print(case["id"], row["tokens"], round(row["decode_tps"], 2), row["recall"], flush=True)
    report["after"] = record_state(args.base)
    if args.arm == "short-recall":
        total = short_delta(before, report["after"])
        if any(total[k] != sum(r["short_recall"][k] for r in report["rows"]) for k in SHORT_COUNTS):
            raise ValueError("per-case short counters do not reconcile with the block")
    if training and report["after"].get("ids", 0) <= 0:
        raise ValueError("the seed run did not populate Recall")
    if not training and report["after"].get("ids") != before.get("ids"):
        raise ValueError("the evaluation modified the frozen Recall record")
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")


def compare(paths):
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    fixtures = {r["workload_sha256"] for r in reports}
    models = {r["model"] for r in reports}
    if len(fixtures) != 1 or len(models) != 1 or any(r["mode"] != "measure" for r in reports):
        raise ValueError("expected measurements with a shared workload and model")
    expected = {c["id"] for c in json.loads(WORKLOAD.read_bytes())["cases"] if c["split"] != "train"}
    if next(iter(fixtures)) != hashlib.sha256(WORKLOAD.read_bytes()).hexdigest():
        raise ValueError("measurements use another workload")
    blocks, ids, result = {}, {}, {}
    sizes = {(r["before"].get("ids"), r["before"].get("tokenizer")) for r in reports if r["arm"] != "default"}
    if len(sizes) != 1:
        raise ValueError("the read-only inputs differ in tokenizer or record size")
    for r in reports:
        key = (r["block"], r["arm"])
        if key in blocks:
            raise ValueError(f"duplicate measurement {key}")
        rows = r["rows"]
        if len(rows) != len(expected) or {x["id"] for x in rows} != expected:
            raise ValueError("incomplete block")
        blocks[key] = rows
        for x in rows:
            tokens = x.get("token_ids")
            if (not isinstance(tokens, list) or not tokens or type(x.get("tokens")) is not int
                    or x["tokens"] != len(tokens)
                    or any(type(token) is not int or not 0 <= token < 2 ** 32 for token in tokens)):
                raise ValueError(f"invalid token evidence for {x['id']} in {key}")
            key_id = x["id"]
            value = (tokens, x["finish"])
            if ids.setdefault(key_id, value) != value:
                raise ValueError(f"token or finish mismatch for {key_id} in {key}")
    block_ids = sorted({b for b, _ in blocks})
    for b in block_ids:
        if {a for block, a in blocks if block == b} != set(ARMS):
            raise ValueError(f"all three arms are required for block {b}")
        if len({tuple(x["id"] for x in blocks[b, arm]) for arm in ARMS}) != 1:
            raise ValueError(f"case orders differ in block {b}")
    for split in ("related", "unrelated"):
        group = result[split] = {}
        for arm in ARMS:
            rates = []
            all_rows = []
            for b in block_ids:
                rows = [x for x in blocks[b, arm] if x["split"] == split]
                all_rows.extend(rows)
                def rate(time_key, offset=0):
                    eligible = [x for x in rows if x[time_key] is not None]
                    if len(eligible) != len(rows):
                        return None
                    return sum(x["tokens"] - offset for x in eligible) / sum(x[time_key] for x in eligible)
                rates.append({"block": b, "decode": rate("decode_seconds", 1), "delivery": rate("delivery_seconds", 1),
                              "end_to_end": rate("end_to_end_seconds")})
            group[arm] = {
                "block_tps": rates, "token_count": sum(x["tokens"] for x in all_rows),
                "recall": {k: sum((x["recall"] or {}).get(k, 0) for x in all_rows)
                           for k in ("lookups", "proposals", "proposed", "accepted")},
                "recall_rows_with_telemetry": sum(x["recall"] is not None for x in all_rows),
                "short_recall": ({k: sum(x["short_recall"][k] for x in all_rows) for k in SHORT_COUNTS}
                                 if all("short_recall" in x for x in all_rows) else None),
            }
        for control in ("default", "stock-recall"):
            for metric in ("decode", "delivery", "end_to_end"):
                pairs = zip(group["short-recall"]["block_tps"], group[control]["block_tps"])
                ratios = [a[metric] / b[metric] for a, b in pairs if a[metric] and b[metric]]
                group[f"{metric}_ratio_vs_{control}"] = {
                    "block_ratios": ratios, "median": statistics.median(ratios) if ratios else None,
                }
    print(json.dumps({"parity": True, "cases": len(ids), "blocks": block_ids, "results": result}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("seed", "measure"):
        p = sub.add_parser(name)
        p.add_argument("--base", default="http://127.0.0.1:8080", type=lambda s: s.rstrip("/"))
        p.add_argument("--model", required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "measure":
            p.add_argument("--arm", choices=ARMS, required=True)
            p.add_argument("--block", type=int, required=True)
        else:
            p.set_defaults(arm=None, block=None)
    sub.add_parser("compare").add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args.reports)
    else:
        run(args)


if __name__ == "__main__":
    main()
