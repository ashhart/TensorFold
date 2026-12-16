"""Capture a local native server run, or compare four saved runs without a server."""
import argparse
import hashlib
import json
import math
import secrets
import sys
import time
from pathlib import Path

import adaptive_protocol as protocol
import bench_concurrent as client
from bench_agent_trace import Texts
from bench_auth import read_api_key
from bench_timing import workload


def _finite_number(value, message):
    if type(value) not in (int, float):
        raise ValueError(message)
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(numeric):
        raise ValueError(message)
    return numeric


def _load_receipt(path):
    def reject(_):
        raise ValueError("non-finite JSON constant")

    try:
        doc = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    except RecursionError as exc:
        raise ValueError("deeply nested JSON receipt") from exc
    if type(doc) is not dict:
        raise ValueError("receipt must be a JSON object")
    return doc


def fixtures(texts):
    prefix, _ = texts.text(4800, "First section")
    suffix, _ = texts.text(7500, "Second section")
    items = protocol.cases(prefix, suffix)
    metadata = {}
    for name, item in items.items():
        body = {"messages": [{"role": "user", "content": item["prompt"]}],
                "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True}
        response = texts.post("/tokenize", body)
        if type(response) is not dict:
            raise ValueError("invalid tokenizer response")
        ids = response.get("tokens")
        if not isinstance(ids, list) or not ids or not all(protocol.natural(t) and t < 2**32 for t in ids):
            raise ValueError("invalid rendered tokens")
        metadata[name] = {"ids_sha256": protocol.digest(ids), "rendered": len(ids), "body_sha256": protocol.digest(body)}
    return items, metadata


def receipt(run, meta, mode, rep, origin):
    protocol.require(isinstance(run, dict) and isinstance(meta, dict), "invalid receipt input")
    name = run.get("prompt")
    protocol.require(isinstance(name, str), "invalid prompt name")
    origin = _finite_number(origin, "invalid origin timestamp")
    temperature, seed = protocol.settings(name, rep)
    fields = ("tokens", "cached_tokens", "prompt_tokens", "complete", "token_sha256", "output_sha256",
              "ttft_s", "decode_tps")
    raw_reasons = run.get("finish_reasons")
    if raw_reasons is None:
        reasons = []
    else:
        protocol.require(isinstance(raw_reasons, list) and all(isinstance(r, str) for r in raw_reasons),
                         "invalid finish_reasons")
        reasons = raw_reasons
    spec = run.get("speculative")
    if spec is None:
        spec = {}
    else:
        protocol.require(isinstance(spec, dict), "invalid speculative counters")
    evidence = spec.get("adaptive")
    if evidence is not None:
        protocol.require(isinstance(evidence, dict), "invalid adaptive counters")
        evidence = {k: evidence.get(k) for k in (*protocol.SWITCHES, *protocol.COUNTS)}
    times = {}
    for k in protocol.TIMES:
        raw_time = run.get(k)
        if raw_time is None:
            times[k] = None
        else:
            delta = _finite_number(raw_time, f"invalid timestamp {k}") - origin
            protocol.require(math.isfinite(delta), f"non-finite timestamp delta {k}")
            times[k] = delta
    return {"name": name, "mode": mode, "rep": rep, "temperature": temperature, "seed": seed, **meta,
            "times_s": times, "adaptive": evidence,
            "error": bool(run.get("error")), "finish": reasons[0] if len(reasons) == 1 else None,
            **{k: run.get(k) for k in fields},
            **{k: client.draft_count(run, k) for k in ("drafted", "accepted", "rounds")}}


def measure(url, model, config, key):
    items, meta = fixtures(Texts(url, model, 60, key))
    tokens = config["tokens"]
    origin = time.perf_counter()
    for rep in range(config["reps"]):
        edit_salt = secrets.token_hex(16)
        for name in protocol.NAMES:
            temp, seed = protocol.settings(name, rep)
            for mode in ("plain", "draft"):
                follow = name.startswith("edit") and mode == "draft"
                item = dict(items[name], cache_salt=edit_salt if follow else secrets.token_hex(16))
                run = client.stream(url, model, item, tokens, temp, seed, mode == "draft", api_key=key)
                yield receipt(run, meta[name], mode, rep, origin)
        specs = [(dict(items[n], cache_salt=secrets.token_hex(16)), protocol.settings(n, rep)[1])
                 for n in ("prose", "code")]
        pair = client.together(url, model, specs, tokens, 0.0, api_key=key)
        for run in pair:
            yield {**receipt(run, meta[run["prompt"]], "pair", rep, origin), "overlap": client.overlapped(pair),
                   "aggregate_tps": workload(pair)["end_to_end_tps"]}


def capture(args, key):
    config = {k: getattr(args, k) for k in
              ("backend", "checkpoint", "drafter", "ram_gib", "lanes", "context", "cache_gib", "tokens", "reps")}
    for name in ("device", "model", "launch"):
        config[name + "_sha256"] = protocol.digest(getattr(args, name))
    scripts = ("adaptive_protocol", "bench_adaptive", "bench_agent_trace", "bench_concurrent", "bench_evidence",
               "bench_stream", "bench_thinking", "bench_timing", "bench_metrics", "bench_auth")
    config["client_sha256"] = protocol.digest([
        hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest() for name in scripts])
    with args.binary.open("rb") as stream:
        binary = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"protocol": protocol.VERSION, "config": config, "slot": args.slot, "features": sorted(args.feature),
              "binary_sha256": binary, "started_ns": time.time_ns(), "rows": []}
    url = f"http://127.0.0.1:{args.port}"
    with args.output.open("x", encoding="utf-8") as stream:
        try:
            report["rows"].extend(measure(url, args.model, config, key))
        finally:
            report["ended_ns"] = time.time_ns()
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    protocol.validate(report)
    return {"slot": args.slot, "checked_requests": len(report["rows"]), "sha256": protocol.digest(report)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="operation", required=True)
    cap = commands.add_parser("capture")
    cap.add_argument("slot", choices=protocol.SLOTS)
    cap.add_argument("--output", type=Path, required=True)
    cap.add_argument("--binary", type=Path, required=True)
    cap.add_argument("--port", type=int, default=8080)
    cap.add_argument("--feature", choices=protocol.FEATURES, action="append", default=[])
    cap.add_argument("--backend", choices=("metal", "cuda", "hip"), required=True)
    cap.add_argument("--checkpoint", required=True, help="40-hex checkpoint and tokenizer revision")
    cap.add_argument("--drafter", required=True, help="none, embedded or a 40-hex revision")
    cap.add_argument("--launch", required=True, help="common precision, template and other non-secret launch settings")
    cap.add_argument("--model", required=True)
    cap.add_argument("--device", required=True)
    cap.add_argument("--api-key-env")
    for name in ("ram-gib", "lanes", "cache-gib", "context"):
        cap.add_argument("--" + name, type=int, required=True)
    cap.add_argument("--tokens", type=int, default=128)
    cap.add_argument("--reps", type=int, default=3)
    commands.add_parser("compare").add_argument("receipts", nargs=4, type=Path)
    args = p.parse_args(argv)
    try:
        if args.operation == "compare":
            result = protocol.compare([_load_receipt(f) for f in args.receipts])
        else:
            if not all(s.strip() for s in (args.device, args.launch, args.model)):
                p.error("model, device and common launch settings are required")
            if not 1 <= args.port <= 65535:
                p.error("invalid port")
            if not 2 <= args.reps <= 100 or not 16 <= args.tokens <= 4096 or args.lanes < 2:
                p.error("use 2-100 repetitions, 16-4096 tokens and at least two lanes")
            if args.context < 13000 + args.tokens or min(args.cache_gib, args.ram_gib) < 1:
                p.error("provide a positive cache and RAM size and room for the edit fixture")
            if not protocol.valid_hash(args.checkpoint, 40) or not (
                    args.drafter in ("none", "embedded") or protocol.valid_hash(args.drafter, 40)):
                p.error("invalid checkpoint or drafter revision")
            if bool(args.feature) != args.slot.startswith("B") or len(args.feature) != len(set(args.feature)):
                p.error("declare enabled features once each, on B captures only")
            result = capture(args, read_api_key(p, args.api_key_env))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, KeyError, TypeError, OSError, OverflowError, RecursionError) as exc:
        print("Adaptive benchmark failed", str(exc) if type(exc) is ValueError else type(exc).__name__, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
