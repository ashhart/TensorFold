"""Re-run the fixed challenge with one warmup on each fresh native server."""
import argparse
import json
from pathlib import Path
import statistics
import sys


def summarize(arms, key):
    if len(arms) < 4 or len(arms) % 4:
        raise ValueError("incomplete ABBA")
    pairs, controls = [], []
    for i in range(0, len(arms), 4):
        block = arms[i:i + 4]
        if block[0]["arm"] == "B":
            block = [block[i] for i in (1, 0, 3, 2)]
        if "".join(r["arm"] for r in block) != "ABBA":
            raise ValueError("bad arm order")
        a, b, c, d = (r[key] for r in block)
        pairs.extend(((a, b), (d, c)))
        controls.append(100 * (max(a, d) / min(a, d) - 1))
    median = statistics.median
    rates = [a for a, _ in pairs]
    changes = [100 * (b / a - 1) for a, b in pairs]
    return dict(base_tok_s=median(rates), head_tok_s=median(b for _, b in pairs),
                paired_change_pct=median(changes), slower=sum(x < 0 for x in changes), pairs=len(pairs),
                aa_median_pct=median(controls), aa_range_pct=100 * (max(rates) / min(rates) - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--alternate", action="store_true", help="reverse the arms every other block")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(Path.cwd() / "tools"))
    import perf_receipt as perf

    receipt = json.loads((here / "author-perf-receipt.json").read_text())
    pack, digest = perf.load_pack()
    if digest != receipt["pack_sha256"]:
        raise ValueError("unexpected challenge pack")
    prompts = pack["prompts"]
    arms = []
    order = "".join("BAAB" if args.alternate and i % 2 else "ABBA" for i in range(args.blocks))
    for arm in order:
        exe = args.base if arm == "A" else args.head
        proc, url = perf._start_server(exe.resolve(), args.model, perf._free_port(), ["--context", "8192"])
        try:
            perf._stream_chat(url, "local-model", prompts[0], False)
            run = perf._run_arm_round(url, "local-model", prompts, False, "")
        finally:
            perf._stop_server(proc)
        row = dict(arm=arm, aggregate=run["agg_tok_s"])
        for pid, result in run["prompts"].items():
            reference = receipt["prompts"][pid]["base"]
            if result.get("skipped") and reference.get("skipped") == result["skipped"]:
                continue
            if (not result["complete"] or result["cached_tokens"] or
                    result["token_sha256"] != reference["token_sha256"] or result["tokens"] != reference["tokens"]):
                raise ValueError(f"{arm} mismatch for {pid}")
            row[pid] = result["tok_s"]
        print(row, file=sys.stderr, flush=True)
        arms.append(row)
    summary = {k: summarize(arms, k) for k in arms[0] if k != "arm"}
    print(json.dumps(dict(pack_sha256=digest, runs=arms, summary=summary), indent=2))


if __name__ == "__main__":
    main()
