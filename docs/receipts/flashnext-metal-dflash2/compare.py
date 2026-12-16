import json
import pathlib
import statistics
import sys

root = pathlib.Path(sys.argv[1])
records = [json.loads(p.read_text()) for p in sorted(root.glob("*.json"))
           if p.stem.split("-", 1)[0].isdigit()]
if not records or any("after_requests" not in r for r in records):
    raise SystemExit("benchmark is incomplete")

reference = {}
summary = []
for arm in records:
    mode = arm["arm"]
    memory = arm["after_requests"]["process"]
    peak = memory["lifetime_peak_physical_footprint_bytes"] / (1 << 30)
    after_load = arm["after_load"]["process"]["physical_footprint_bytes"] / (1 << 30)
    cases = sorted({row["name"] for row in arm["rows"]})
    for name in cases:
        rows = [r for r in arm["rows"] if r["name"] == name]
        plain = next(row for row in rows if row["mode"] == "plain")
        ids = reference.setdefault(name, plain["tensorfold"]["token_ids"])
        for row in rows:
            got = row["tensorfold"]["token_ids"]
            if ids != got:
                index = next((i for i, (a, b) in enumerate(zip(ids, got)) if a != b),
                             min(len(ids), len(got)))
                raise SystemExit(f"{mode} {name} {row['mode']} differs from plain at token index {index}")
        stock = [r for r in rows if r["mode"] == "drafted"]
        active = [r for r in stock if r["speculative"]["drafted"] > 0]
        drafted = [r["tensorfold"] for r in (active or stock)]
        spec = [r["speculative"] for r in active]
        offered = sum(s["drafted"] for s in spec)
        summary.append({
            "arm": mode, "prompt": name, "prompt_tokens": plain["usage"]["prompt_tokens"],
            "tokens": len(ids), "token_sha256": plain["ids_sha256"], "reps": len(stock),
            "active_drafting_reps": len(active), "plain_tok_s": plain["tensorfold"]["tokens_per_second"],
            "decode_tok_s": statistics.median(r["tokens_per_second"] for r in drafted),
            "prefill_s": statistics.median(r["prefill_seconds"] for r in drafted),
            "accepted": sum(s["accepted"] for s in spec), "offered": offered,
            "after_load_gib": after_load, "lifetime_peak_gib": peak,
        })
print(json.dumps(summary, indent=2))
