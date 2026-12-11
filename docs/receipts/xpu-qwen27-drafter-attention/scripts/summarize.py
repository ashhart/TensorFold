"""Tables of the receipt from runs/: lengths and profiles for main (M), main + guard (G) and the head (F), passes in the
order M G F F G M; concurrency for M and F, passes M F F M. usage: summarize.py RUNS_DIR"""
import json, statistics as st, sys

R = sys.argv[1]
LP = ["M-p1", "G-p2", "F-p3", "F-p4", "G-p5", "M-p6"]


def jl(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def sides(med):
    m, g, f = (med["M-p1"] + med["M-p6"]) / 2, (med["G-p2"] + med["G-p5"]) / 2, (med["F-p3"] + med["F-p4"]) / 2
    return m, g, f, (med["G-p2"] / med["M-p1"], med["G-p5"] / med["M-p6"]), (med["F-p3"] / med["M-p1"], med["F-p4"] / med["M-p6"])


print("## lengths (decode tok/s: median of a pass's measured requests, mean of a side's two passes)")
for tag in ("", "-sampled"):
    runs = {a: jl(f"{R}/lengths/R-{a}{tag}.jsonl") for a in LP}
    for k in sorted({r["prompt_tokens"] for r in runs["M-p1"]}):
        med = {a: st.median(r["decode_tok_s"] for r in runs[a] if r["prompt_tokens"] == k and not r["warmup"]) for a in LP}
        m, g, f, gp, fp = sides(med)
        hs = {r["token_sha256"] for a in LP for r in runs[a] if r["prompt_tokens"] == k}
        n = sum(1 for a in LP for r in runs[a] if r["prompt_tokens"] == k)
        print(f"{tag or 'greedy':8s} {k:>7} M {m:7.2f} G {g:7.2f} F {f:7.2f} G/M {g/m:.3f} ({gp[0]:.3f}, {gp[1]:.3f})"
              f" F/M {f/m:.3f} ({fp[0]:.3f}, {fp[1]:.3f}) F/G {f/g:.3f} requests {n} hashes {len(hs)} {sorted(hs)[0][:16]}")
print("## profiles (same reading; rep 0 is the warm-up; accepted = median tokens per drafted round, first pass of a side)")
q = {a: jl(f"{R}/profiles/Q-{a}.jsonl") for a in LP}
for t in dict.fromkeys(r["task"] for r in q["M-p1"]):
    rows = lambda a: [r for r in q[a] if r["task"] == t and r["rep"] > 0]
    med = {a: st.median(r["decode_tok_s"] for r in rows(a)) for a in LP}
    acc = {a: st.median((r["speculative"] or {}).get("tokens_per_round") or 0 for r in rows(a)) for a in LP}
    m, g, f, gp, fp = sides(med)
    hs = {r["token_sha256"] for a in LP for r in q[a] if r["task"] == t}
    pt = {r["prompt_tokens"] for a in LP for r in q[a] if r["task"] == t}
    print(f"{t:11s} prompt {min(pt)} M {m:6.1f} G {g:6.1f} F {f:6.1f} G/M {g/m:.3f} F/M {f/m:.3f} ({fp[0]:.3f}, {fp[1]:.3f})"
          f" accepted M {acc['M-p1']:.2f} G {acc['G-p2']:.2f} F {acc['F-p3']:.2f} hashes {len(hs)}")
print("## concurrency (aggregate tok/s, mean of a side; pairs F-p2/M-p1 and F-p3/M-p4)")
c = {f: json.load(open(f"{R}/concurrency/C-{f}.conc.json"))["cells"] for f in ("M-p1", "F-p2", "F-p3", "M-p4")}
bad = sum(x["failed"] + x["alone"]["unequal"] + x["alone"]["failed"] + x["serial"]["unequal"] + x["serial"]["failed"]
          for cs in c.values() for x in cs)
for i, x in enumerate(c["M-p1"]):
    m = [c["M-p1"][i]["aggregate_tps"], c["M-p4"][i]["aggregate_tps"]]
    p = [c["F-p2"][i]["aggregate_tps"], c["F-p3"][i]["aggregate_tps"]]
    print(f"{x['prompt']:4s} T {x['temperature']} streams {x['streams']} M {sum(m)/2:6.1f} F {sum(p)/2:6.1f}"
          f" F/M {sum(p)/sum(m):.3f} ({p[0]/m[0]:.3f}, {p[1]/m[1]:.3f})")
print("check failures (failed + alone and serial unequal or failed, all passes):", bad)
