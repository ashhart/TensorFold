#!/usr/bin/env python3
"""Fixed widths 1-15 and rule A replayed exactly, per regime, under the time curve and the engine prices.
usage: analyze.py RUNS_DIR PROMPTS.json  (runs from campaign.sh; pure Python)"""
import json, math, statistics as st, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simlib

RUNS = os.environ.get("RUNS", sys.argv[1] if len(sys.argv) > 1 else "")
PROMPTS = os.environ.get("PROMPTS", sys.argv[2] if len(sys.argv) > 2 else "")
REG = ["text", "code", "deep"]
COLD = {"text": 15, "code": 15, "deep": 7, "long": 3}

def arm(name):
    """Measured requests of an arm, by prompt id, with their server rounds; the warm-up first, then measure, then drift."""
    reqs = simlib.server_requests(f"{RUNS}/{name}.server.log")
    simlib.resolve(reqs)
    rows = simlib.bench(f"{RUNS}/{name}.jsonl")
    assert len(reqs) == len(rows), (name, len(reqs), len(rows))
    return [dict(b, rounds=r) for b, r in zip(rows, reqs)]

def regime_data(g):
    f0 = arm(f"f0-{g}")
    prompts = [x for x in f0 if x["role"] == "measure"]
    for x in prompts:
        x["answer"] = simlib.answer_of(x["rounds"])
        x["trees"] = simlib.trees_of(x["rounds"])
        assert all(len(r["tok"]) == 1 for r in x["rounds"]), x["id"]
    warm = f0[0]
    return f0, prompts, warm

def curve(g):
    """Real round time by drafted nodes: least squares a + b n over the head and fixed arms' timed rounds."""
    pts = []
    for name in os.listdir(RUNS):
        if not name.endswith(".server.log") or not (name.startswith("head-") or name.startswith("fixed")) or not name[:-11].endswith(g):
            continue
        if "sampled" in name: continue
        for req in simlib.server_requests(f"{RUNS}/{name}"):
            for r in req[1:]:
                if "ms" in r and not r.get("skip") and r["cold"] == 0:
                    pts.append((r["drafted"], r["ms"]))
    n = len(pts); mx = sum(p[0] for p in pts) / n; my = sum(p[1] for p in pts) / n
    b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)
    by = {}
    for d, ms in pts: by.setdefault(d, []).append(ms)
    return my - b * mx, b, {d: (len(v), st.median(v)) for d, v in sorted(by.items())}

def head_prices(g):
    """Engine prices by prompt id and round rank, from the forward head arm (the first measured request of each id)."""
    out = {}
    for x in arm(f"head-fwd-{g}"):
        if x["role"] == "measure":
            out[x["id"]] = [r["price"] for r in x["rounds"]]
    return out

def e_of(ch, i): return 1 + sum(ch[:i])

def run_rule(prompts, warm, g, decide, account, prices, record=None):
    """Landing carried across the regime's prompts in order after the warm-up (the cold prior's rounds at full offer)."""
    L = simlib.Landing()
    # warm-up: the first prompt at the cold prior, every round offered COLD[g] nodes (the server's first request)
    p0 = prompts[0]; p = 0
    while p < len(p0["answer"]):
        t = p0["trees"][p]; w = min(COLD[g], len(t["ids"]))
        kept = simlib.walk(t, w, p0["answer"], p)
        L.observe_tree(t["par"], t["own"], w, kept); p += len(kept)
    res = {}
    for x in prompts:
        state = {"tok": 0, "ms": 0.0, "last": None, "acc": [], "p": 0}
        pr = prices.get(x["id"], [])
        def rule(ch, k, _pr, t, x=x, pr=pr, state=state):
            P = pr[k] if k < len(pr) and pr[k] else pr[-1] if pr else None
            return decide(ch, P, state, t)
        p, k, ms = 0, 0, 0.0
        while p < len(x["answer"]):
            t = x["trees"][p]
            ch = L.chances(t["par"], t["own"])
            state["p"] = p
            if record: record(x, t, ch, state, p)
            w = max(1, min(rule(ch, k, None, t), len(t["ids"])))
            kept = simlib.walk(t, w, x["answer"], p)
            L.observe_tree(t["par"], t["own"], w, kept)
            P = pr[k] if k < len(pr) and pr[k] else pr[-1] if pr else None
            ms += account(w, P)
            state["tok"] += len(kept); state["ms"] = ms
            tail = kept[-1] - 1  # the last kept node (-1: the root)
            state["last"] = "miss" if any(t["par"][i] == tail for i in range(w)) else "edge"  # target refused a child / tree ran out
            state["acc"].append(len(kept))
            p += len(kept); k += 1
        res[x["id"]] = (len(x["answer"]), ms, k)
    return res

def thr(res): return {i: n / ms * 1e3 for i, (n, ms, _) in res.items()}

def main():
    prompts_meta = {p["id"]: p for p in json.load(open(PROMPTS))}
    report = {}
    for g in REG + ["long"]:
        f0, prompts, warm = regime_data(g)
        a, b, med = curve(g)
        prices = head_prices(g) if os.path.exists(f"{RUNS}/head-fwd-{g}.server.log") else {}
        report[g] = {"curve": (a, b, med), "prompts": [x["id"] for x in prompts]}
        print(f"\n== {g}: {len(prompts)} prompts, curve ms = {a:.2f} + {b:.3f} n; medians {med}")
        # (a) real curve, (b) engine prices, slope x0.8 / x1.2 on the decision prices
        def acct_curve(w, P): return a + b * w
        def acct_price(w, P): return P[w][1] if P and P.get(w) and P[w][1] > 0 else a + b * w
        def scaled(P, s):
            if not P: return None
            base = P[1][1]
            return {i: (e, base + s * (ms - base) if ms > 0 else ms) for i, (e, ms) in P.items()}
        def A(s=1.0):
            def d(ch, P, state, t):
                Q = scaled(P, s)
                return max(range(1, len(ch) + 1), key=lambda i: e_of(ch, i) / Q[i][1] if Q and Q.get(i) and Q[i][1] > 0 else -1)
            return d
        for label, acct, s in (("curve", acct_curve, 1.0), ("prices", acct_price, 1.0), ("curve,slope0.8", acct_curve, 0.8), ("curve,slope1.2", acct_curve, 1.2)):
            fixed = {w: thr(run_rule(prompts, warm, g, lambda ch, P, st_, t, w=w: w, acct, prices)) for w in range(1, 16)}
            Ar = thr(run_rule(prompts, warm, g, A(s), acct, prices))
            ids = [x["id"] for x in prompts]
            mean = lambda d: st.mean(d[i] for i in ids)
            best = max(fixed, key=lambda w: mean(fixed[w]))
            print(f"  [{label}] best fixed {best} {mean(fixed[best]):.2f}; A {mean(Ar):.2f} "
                  f"({(mean(Ar) / mean(fixed[best]) - 1) * 100:+.2f} %); fixed: " +
                  " ".join(f"{w}:{mean(fixed[w]):.1f}" for w in range(1, 16)))
            report[g][label] = {"fixed": fixed, "A": Ar}
    json.dump(report, open(f"{RUNS}/../analysis-stage1.json", "w"), default=str)

if __name__ == "__main__":
    main()
