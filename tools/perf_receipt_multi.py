"""Multi-rank TP>1 rank-group receipt assembly and workload-profile helpers for perf_receipt.py."""
import argparse
import concurrent.futures
import datetime
import json
from pathlib import Path
import platform
import statistics
import sys
import time
import perf_receipt as pr

WORKLOADS = ("default", "prefill", "warm-cache", "concurrent")


def _validate_sha(val, label):
    if not isinstance(val, str) or len(val) != 40 or any(c not in "0123456789abcdef" for c in val.lower()):
        raise ValueError(f"{label} must be a 40-char lowercase hex git SHA")


def _run_concurrent_round(url, model, prompts, draft, api_key, concurrency):
    """Run all prompts with bounded concurrency and return per-prompt stats + aggregate tok/s."""
    t0 = time.perf_counter()
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        # A one-prompt arm round shares run's skip of a logprobs prompt the backend refuses.
        futs = {pool.submit(pr._run_arm_round, url, model, [p], draft, api_key): p["id"] for p in prompts}
        for fut in concurrent.futures.as_completed(futs):
            pid = futs[fut]
            results[pid] = fut.result()["prompts"][pid]
    elapsed = max(time.perf_counter() - t0, 1e-9)
    total_toks = sum(r.get("tokens") or 0 for r in results.values())
    total_prompt = sum(r.get("prompt_tokens") or 0 for r in results.values())
    ttfts = [r["ttft_s"] for r in results.values() if r.get("ttft_s") is not None]
    return {
        "prompts": results,
        "agg_tok_s": total_toks / elapsed,
        "prefill_tok_s": total_prompt / elapsed,
        "median_ttft_s": statistics.median(ttfts) if ttfts else 0.0,
        "wall_s": elapsed,
    }


def record_rank_group(args):
    """Record one arm (base or head) for a TP>1 rank group under an explicit workload profile."""
    if args.arm not in ("base", "head"):
        raise ValueError("--arm must be 'base' or 'head'")
    if args.workload not in WORKLOADS:
        raise ValueError(f"--workload must be one of {WORKLOADS}")
    if type(args.world_size) is not int or args.world_size < 1:
        raise ValueError("--world-size must be >= 1")
    if type(args.concurrency) is not int or args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    if type(args.rounds) is not int or args.rounds < 1:
        raise ValueError("--rounds must be >= 1")
    _validate_sha(args.base_sha, "base_sha")
    _validate_sha(args.head_sha, "head_sha")
    for label, text in (("claim", args.claim), ("chip", args.chip), ("checkpoint_id", args.checkpoint_id), ("topology", args.topology)):
        if pr.has_private_text(text):
            raise ValueError(f"private path or host string in {label}")
    pack, pack_sha = pr.load_pack(args.pack)
    prompts = pack["prompts"]
    rounds = []
    prompt_out = {}
    if args.workload == "warm-cache":
        _run_concurrent_round(args.url, args.served_model, prompts, args.draft, args.api_key, 1)
    for idx in range(args.rounds):
        started = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        r = _run_concurrent_round(args.url, args.served_model, prompts, args.draft, args.api_key, args.concurrency)
        rounds.append({
            "index": idx,
            "arm": args.arm,
            "started_at_utc": started,
            "agg_tok_s": round(r["agg_tok_s"], 4),
            "prefill_tok_s": round(r["prefill_tok_s"], 4),
            "median_ttft_s": round(r["median_ttft_s"], 6),
            "wall_s": round(r["wall_s"], 6),
        })
        if idx == 0:
            prompt_out = r["prompts"]
    control = None
    if args.arm == "base":
        seeded = next((p for p in prompts if p.get("sampling") == "seeded"), prompts[0])
        alt = pr._stream_chat(args.url, args.served_model, seeded, args.draft, seed_override=99991, api_key=args.api_key)
        base_tok = prompt_out[seeded["id"]].get("token_sha256", "")
        alt_tok = alt.get("token_sha256", "")
        control = {"prompt_id": seeded["id"], "base_token_sha256": base_tok, "alt_token_sha256": alt_tok,
                   "diverged": bool(base_tok and alt_tok and base_tok != alt_tok)}
    record = {
        "schema": "tf-receipt-rank-group-v1",
        "pack_id": pack["pack_id"],
        "pack_sha256": pack_sha,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm": args.arm,
        "rank_group": args.rank_group,
        "world_size": args.world_size,
        "topology": args.topology,
        "git": {"base_sha": args.base_sha, "head_sha": args.head_sha},
        "binary_sha256": args.binary_sha256,
        "checkpoint_id": args.checkpoint_id,
        "chip": args.chip,
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "claim": args.claim,
        "control": control,
        "workload": {
            "profile": args.workload,
            "cold_cache": args.workload != "warm-cache",
            "concurrency": args.concurrency,
            "draft": bool(args.draft),
            "prompt_lengths": {p["id"]: prompt_out[p["id"]].get("prompt_tokens", 0) for p in prompts},
        },
        "rounds": rounds,
        "prompts": prompt_out,
    }
    record["record_sha256"] = pr.sha256_bytes(pr.canonical_json(record))
    return record


def _rounds_as_run(group, base_recs, head_recs, order):
    """A rank group's rounds by start time; ValueError unless their arms alternated as `order` does."""
    ran = [dict(r, arm="base") for rec in base_recs for r in rec["rounds"]]
    ran += [dict(r, arm="head") for rec in head_recs for r in rec["rounds"]]
    if not all(r.get("started_at_utc") for r in ran):
        raise ValueError(f"rank group {group!r} has a round without started_at_utc; record it again with this tool")
    ran.sort(key=lambda r: r["started_at_utc"])
    arms = [r["arm"] for r in ran]
    if arms != order:
        raise ValueError(f"rank group {group!r} ran {', '.join(arms)}; an ABBA receipt needs {', '.join(order)}")
    return ran


def assemble_rank_groups(records, pairs=1):
    """Assemble base + head rank-group records, whose rounds ran as mirrored ABBA, into one tf-receipt-v1 JSON."""
    if not records:
        raise ValueError("at least one base and one head rank-group record is required")
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError("rank-group record must be a JSON object")
        chk = dict(rec)
        claimed = chk.pop("record_sha256", "")
        if pr.sha256_bytes(pr.canonical_json(chk)) != claimed:
            raise ValueError(f"rank-group record_sha256 mismatch for group {rec.get('rank_group')}")
    ref = records[0]
    ref_wl = ref.get("workload")
    if not isinstance(ref_wl, dict):
        raise ValueError("rank-group record missing workload object")
    by_group = {}
    for rec in records:
        for key in ("pack_id", "pack_sha256", "world_size", "topology", "checkpoint_id", "chip"):
            if rec.get(key) != ref.get(key):
                raise ValueError(f"mismatched {key} across rank-group records: {rec.get(key)!r} != {ref.get(key)!r}")
        if rec.get("git") != ref.get("git"):
            raise ValueError("mismatched git base_sha/head_sha across rank-group records")
        rec_wl = rec.get("workload")
        if not isinstance(rec_wl, dict):
            raise ValueError("rank-group record missing workload object")
        for wkey in ("profile", "concurrency", "cold_cache", "draft"):
            if rec_wl.get(wkey) != ref_wl.get(wkey):
                raise ValueError(f"mismatched workload {wkey} across rank-group records")
        if not isinstance(rec.get("prompts"), dict) or not rec["prompts"]:
            raise ValueError("rank-group record missing prompts")
        if not isinstance(rec.get("rounds"), list) or not rec["rounds"]:
            raise ValueError("rank-group record missing rounds")
        by_group.setdefault((rec["rank_group"], rec["arm"]), []).append(rec)
    groups = sorted({g for g, _ in by_group})
    for g in groups:
        if (g, "base") not in by_group or (g, "head") not in by_group:
            raise ValueError(f"incomplete base/head pair for rank group {g!r}")
    order = pr._abba_order(pairs)
    ran = [r for g in groups for r in _rounds_as_run(g, by_group[(g, "base")], by_group[(g, "head")], order)]
    for recs in by_group.values():
        recs.sort(key=lambda rec: rec["rounds"][0]["started_at_utc"])
    base_rec = by_group[(groups[0], "base")][0]
    head_rec = by_group[(groups[0], "head")][0]
    expected_prompts = set(base_rec["prompts"])
    for (g, arm), recs in by_group.items():
        if any(set(rec["prompts"]) != expected_prompts for rec in recs):
            raise ValueError(f"mismatched prompt set for rank group {g!r} arm {arm!r}")
    prompt_pairs = {}
    for pid, bdata in sorted(base_rec["prompts"].items()):
        hdata = head_rec["prompts"].get(pid)
        if not isinstance(bdata, dict) or not isinstance(hdata, dict):
            raise ValueError(f"missing or malformed prompt entry {pid}")
        for (g, arm), recs in by_group.items():
            first = bdata if arm == "base" else hdata
            for data in (rec["prompts"][pid] for rec in recs):
                if not isinstance(data, dict):
                    raise ValueError(f"malformed prompt entry {pid} in rank group {g!r}")
                same_skip = bool(data.get("skipped")) == bool(first.get("skipped"))
                if not same_skip or data.get("token_sha256") != first.get("token_sha256"):
                    raise ValueError(f"{arm} token_sha256 divergence on {pid} in rank group {g!r}")
        if bdata.get("skipped") or hdata.get("skipped"):
            if not (bdata.get("skipped") and hdata.get("skipped")):
                raise ValueError(f"prompt {pid!r} was skipped on one arm only")
            prompt_pairs[pid] = {"base": {"skipped": bdata["skipped"]}, "head": {"skipped": hdata["skipped"]}}
            continue
        prompt_pairs[pid] = {
            "base": bdata,
            "head": hdata,
            "token_equal": bool(bdata.get("token_sha256") and bdata["token_sha256"] == hdata.get("token_sha256")),
        }
    base_runs, head_runs = ([r for r in ran if r["arm"] == arm] for arm in ("base", "head"))
    base_rates = [r["agg_tok_s"] for r in base_runs]
    head_rates = [r["agg_tok_s"] for r in head_runs]
    base_ttfts = [r.get("median_ttft_s", 0.0) for r in base_runs]
    head_ttfts = [r.get("median_ttft_s", 0.0) for r in head_runs]
    base_prefills = [r.get("prefill_tok_s", 0.0) for r in base_runs]
    head_prefills = [r.get("prefill_tok_s", 0.0) for r in head_runs]
    rounds = [{"index": idx, **{k: r[k] for k in ("arm", "started_at_utc", "agg_tok_s")}} for idx, r in enumerate(ran)]
    mean_base = sum(base_rates) / len(base_rates)
    mean_head = sum(head_rates) / len(head_rates)
    noise_pct = round(((max(base_rates) - min(base_rates)) / max(min(base_rates), 1e-9)) * 100.0, 3)
    gain_pct = round(((mean_head - mean_base) / max(mean_base, 1e-9)) * 100.0, 3)
    receipt = {
        "schema": pr.SCHEMA,
        "pack_id": ref["pack_id"],
        "pack_sha256": ref["pack_sha256"],
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim": ref["claim"],
        "git": dict(ref["git"]),
        "environment": {
            "chip": ref["chip"],
            "os": base_rec.get("os", "linux"),
            "arch": base_rec.get("arch", "aarch64"),
            "checkpoint_id": ref["checkpoint_id"],
            "draft": ref["workload"]["draft"],
            "base_binary_sha256": base_rec.get("binary_sha256", ""),
            "head_binary_sha256": head_rec.get("binary_sha256", ""),
            "world_size": ref["world_size"],
            "topology": ref["topology"],
            "rank_groups": groups,
        },
        "control": base_rec.get("control") or {},
        "draft_check": None,
        "order": [r["arm"] for r in ran],
        "rounds": rounds,
        "summary": {
            "mean_base_tok_s": round(mean_base, 3),
            "mean_head_tok_s": round(mean_head, 3),
            "gain_pct": gain_pct,
            "base_noise_pct": noise_pct,
        },
        "workload": {
            "profile": ref["workload"]["profile"],
            "cold_cache": ref["workload"]["cold_cache"],
            "concurrency": ref["workload"]["concurrency"],
            "prompt_lengths": ref["workload"]["prompt_lengths"],
            "base_median_ttft_s": round(statistics.median(base_ttfts), 6),
            "head_median_ttft_s": round(statistics.median(head_ttfts), 6),
            "base_median_prefill_tok_s": round(statistics.median(base_prefills), 4),
            "head_median_prefill_tok_s": round(statistics.median(head_prefills), 4),
        },
        "rank_group_digests": {f"{g}:{arm}" + (f":{i + 1}" if i else ""): rec["record_sha256"]
                               for (g, arm), recs in sorted(by_group.items()) for i, rec in enumerate(recs)},
        "prompts": prompt_pairs,
        "exactness_sha256": pr.exactness_digest(prompt_pairs),
    }
    receipt["receipt_sha256"] = pr.receipt_digest(receipt)
    return receipt


def verify_assembled(receipt, pack_path=pr.DEFAULT_PACK, expect_base=None, expect_head=None,
                     expect_world_size=None, expect_workload=None, allow_no_speedup=False, min_gain_pct=0.5):
    """Verify an assembled multi-rank/workload receipt with base perf_receipt checks + topology/workload gates."""
    base_errors, _ = pr.verify_receipt(receipt, pack_path=pack_path, expect_base=expect_base, expect_head=expect_head,
                                       min_gain_pct=min_gain_pct, require_speedup=not allow_no_speedup)
    errors = list(base_errors)
    env = receipt.get("environment") if isinstance(receipt, dict) else None
    if not isinstance(env, dict):
        errors.append("missing or invalid environment object")
        env = {}
    ws = env.get("world_size")
    groups = env.get("rank_groups")
    if type(ws) is not int or ws < 1:
        errors.append("missing or invalid environment.world_size")
    if (not isinstance(groups, list) or not groups or any(not isinstance(g, str) or not g for g in groups)
            or len(set(groups)) != len(groups)):
        errors.append("missing or invalid environment.rank_groups")
    if expect_world_size is not None and (type(ws) is not int or ws != expect_world_size):
        errors.append(f"world_size mismatch: got {ws}, expected {expect_world_size}")
    wl = receipt.get("workload") if isinstance(receipt, dict) else None
    if not isinstance(wl, dict):
        errors.append("missing or invalid workload object")
        wl = {}
    prof = wl.get("profile")
    if prof not in WORKLOADS:
        errors.append(f"invalid workload.profile: {prof!r}")
    if expect_workload is not None and prof != expect_workload:
        errors.append(f"workload.profile mismatch: got {prof!r}, expected {expect_workload!r}")
    digests = receipt.get("rank_group_digests") if isinstance(receipt, dict) else None
    if not isinstance(digests, dict):
        errors.append("missing or invalid rank_group_digests object")
    elif isinstance(groups, list):
        for g in groups:
            if not isinstance(g, str) or not g:
                continue
            for arm in ("base", "head"):
                val = digests.get(f"{g}:{arm}")
                if not isinstance(val, str) or len(val) != 64 or any(c not in "0123456789abcdef" for c in val):
                    errors.append(f"missing or invalid rank_group_digests entry for {g}:{arm}")
    return errors


def add_subparsers(sub):
    """Register record-group and assemble subcommands on perf_receipt's parser."""
    rec = sub.add_parser("record-group", help="record one arm of a TP>1 rank-group workload run")
    rec.add_argument("--arm", required=True, choices=("base", "head"))
    rec.add_argument("--url", required=True)
    rec.add_argument("--served-model", default="local-model")
    rec.add_argument("--rank-group", required=True)
    rec.add_argument("--world-size", type=int, required=True)
    rec.add_argument("--topology", required=True)
    rec.add_argument("--checkpoint-id", required=True)
    rec.add_argument("--chip", required=True)
    rec.add_argument("--claim", required=True)
    rec.add_argument("--base-sha", required=True)
    rec.add_argument("--head-sha", required=True)
    rec.add_argument("--binary-sha256", default="")
    rec.add_argument("--workload", default="default", choices=WORKLOADS)
    rec.add_argument("--concurrency", type=int, default=1)
    rec.add_argument("--rounds", type=int, default=1, help="rounds in a row; an ABBA pair is base 1, head 2, base 1")
    rec.add_argument("--draft", action="store_true")
    rec.add_argument("--api-key", default="")
    rec.add_argument("--pack", default=str(pr.DEFAULT_PACK))
    rec.add_argument("--out", required=True)
    asm = sub.add_parser("assemble", help="assemble TP>1 rank-group records that ran as ABBA into a receipt")
    asm.add_argument("records", nargs="+", help="rank-group JSON files, one or more an arm")
    asm.add_argument("--pairs", type=int, default=1)
    asm.add_argument("--out", required=True)


def dispatch(args):
    """Execute record-group or assemble subcommand; returns exit code or None if unhandled."""
    if args.cmd == "record-group":
        rec = record_rank_group(args)
        Path(args.out).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    if args.cmd == "assemble":
        recs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.records]
        receipt = assemble_rank_groups(recs, pairs=args.pairs)
        Path(args.out).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(pr.format_markdown(receipt))
        return 0
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    add_subparsers(sub)
    args = parser.parse_args(argv)
    return dispatch(args) or 0


if __name__ == "__main__":
    sys.exit(main())
