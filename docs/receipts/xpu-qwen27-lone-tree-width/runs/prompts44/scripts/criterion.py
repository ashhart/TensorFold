#!/usr/bin/env python3
"""The pre-registered criterion: per-round rules A, B, C against D (a fixed width per band, learned) and the best fixed.
Halves: even and odd prompts of each regime in file order (other-genre prompts apart). Train on one, test on the other,
then swap. Decisions price with the head's engine prices at the same round rank of the same prompt; time is accounted
with the real round-time curve (primary) or the engine prices (secondary)."""
import math, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as an, rules

def e_of(ch, i): return 1 + sum(ch[:i])
def price(P, i, a, b): return P[i][1] if P and P.get(i) and P[i][1] > 0 else a + b * i
def mean_thr(res, ids): return st.mean(res[i] for i in ids)

def A_rule(a, b):
    return lambda ch, P, s, t: max(range(1, len(ch) + 1), key=lambda i: e_of(ch, i) / price(P, i, a, b))

def B_rule(mu_of, a, b):
    return lambda ch, P, s, t: max(range(1, len(ch) + 1), key=lambda i: e_of(ch, i) - mu_of(s, P) * price(P, i, a, b))

def C_rule(w, mu, a, b):
    def d(ch, P, s, t):
        ps = [rules.predict(w, rules.features(t, ch, i, s, s["p"])) for i in range(len(ch))]
        return max(range(1, len(ch) + 1), key=lambda i: 1 + sum(ps[:i]) - mu * price(P, i, a, b))
    return d

MUS = [x / 1000 for x in (20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 170, 200)]  # tokens a ms: 20 to 200 tok/s
KAPPAS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5]

def stream_mu(kappa):
    """B unique: mu relative to the stream's realized rate so far (before any round: one token a 1-node price)."""
    return lambda s, P: kappa * (s["tok"] / s["ms"] if s["ms"] > 0 else 1 / price(P, 1, 30, 0.4))

def evaluate(acct_name):
    data = {}
    for g in an.REG:
        f0, prompts, warm = an.regime_data(g)
        a, b, med = an.curve(g)
        prices = an.head_prices(g)
        main = [x for x in prompts if not x["other"]]
        other = [x for x in prompts if x["other"]]
        acct = (lambda w, P, a=a, b=b: a + b * w) if acct_name == "curve" else (lambda w, P, a=a, b=b: price(P, w, a, b))
        data[g] = dict(main=main, other=other, warm=warm, a=a, b=b, prices=prices, acct=acct)
    run = lambda g, ps, rule, rec=None: an.thr(an.run_rule(ps, data[g]["warm"], g, rule, data[g]["acct"], data[g]["prices"], rec))
    out = {g: {} for g in an.REG}
    halves = {g: (data[g]["main"][0::2], data[g]["main"][1::2]) for g in an.REG}
    for g in an.REG:
        d = data[g]
        # every rule on the whole regime in file order (Landing carried as the server would), then read by half
        full = d["main"]
        fixed = {w: run(g, full, lambda ch, P, s, t, w=w: w) for w in range(1, 16)}
        out[g]["fixed"] = fixed
        out[g]["A"] = run(g, full, A_rule(d["a"], d["b"]))
        out[g]["Bmu"] = {mu: run(g, full, B_rule(lambda s, P, mu=mu: mu, d["a"], d["b"])) for mu in MUS}
        out[g]["Bk"] = {k: run(g, full, B_rule(stream_mu(k), d["a"], d["b"])) for k in KAPPAS}
    # C: fit on a half along A's trajectory, then mu on the same half
    for g in an.REG:
        d = data[g]; out[g]["C"] = {}
        for h in (0, 1):
            train = {x["id"] for x in halves[g][h]}
            X, y = [], []
            def rec(x, t, ch, s, p):
                if x["id"] not in train: return
                lab = rules.landed(t, x["answer"], p)
                for i in range(len(ch)):
                    X.append(rules.features(t, ch, i, s, p)); y.append(1.0 if lab[i] else 0.0)
            an.run_rule(d["main"], d["warm"], g, A_rule(d["a"], d["b"]), d["acct"], d["prices"], rec)
            w = rules.fit_logistic(X, y)
            out[g]["C"][h] = {"w": w, "n": len(y), "runs": {mu: run(g, d["main"], C_rule(w, mu, d["a"], d["b"])) for mu in MUS}}
    # per half: choose on train, score on test
    res = {g: {k: {} for k in ("D", "B_regime", "B_unique", "C", "A", "best")} for g in an.REG}
    for h in (0, 1):
        kappa = max(KAPPAS, key=lambda k: sum(mean_thr(out[g]["Bk"][k], [x["id"] for x in halves[g][h]]) /
                                              max(mean_thr(out[g]["fixed"][w], [x["id"] for x in halves[g][h]]) for w in range(1, 16))
                                              for g in an.REG))
        for g in an.REG:
            tr = [x["id"] for x in halves[g][h]]; te = [x["id"] for x in halves[g][1 - h]]
            wD = max(range(1, 16), key=lambda w: mean_thr(out[g]["fixed"][w], tr))
            mu = max(MUS, key=lambda m: mean_thr(out[g]["Bmu"][m], tr))
            muC = max(MUS, key=lambda m: mean_thr(out[g]["C"][h]["runs"][m], tr))
            for i in te:
                res[g]["D"][i] = out[g]["fixed"][wD][i]
                res[g]["B_regime"][i] = out[g]["Bmu"][mu][i]
                res[g]["B_unique"][i] = out[g]["Bk"][kappa][i]
                res[g]["C"][i] = out[g]["C"][h]["runs"][muC][i]
                res[g]["A"][i] = out[g]["A"][i]
            print(f"  [{acct_name}] {g} half {h}: D={wD} mu={mu * 1000:.0f} tok/s kappa={kappa} muC={muC * 1000:.0f}", flush=True)
    for g in an.REG:
        ids = [x["id"] for x in data[g]["main"]]
        wbest = max(range(1, 16), key=lambda w: mean_thr(out[g]["fixed"][w], ids))
        for i in ids: res[g]["best"][i] = out[g]["fixed"][wbest][i]
        res[g]["wbest"] = wbest
    return res, out, data

def paired(x, y, ids):
    """Mean % of x over y, prompt by prompt, and its standard error."""
    d = [(x[i] / y[i] - 1) * 100 for i in ids]
    return st.mean(d), st.stdev(d) / math.sqrt(len(d))

def verdict(res, data):
    lines, passed = [], {}
    for rule in ("A", "B_regime", "B_unique", "C"):
        ok = True; row = []
        for g in an.REG:
            ids = [x["id"] for x in data[g]["main"]]
            vb, sb = paired(res[g][rule], res[g]["best"], ids)
            vd, sd = paired(res[g][rule], res[g]["D"], ids)
            row.append(f"{g}: vs best {vb:+.2f} ± {sb:.2f}, vs D {vd:+.2f} ± {sd:.2f}")
            if vb < -sb: ok = False
            if g in ("text", "deep") and not vd > 2 * sd: ok = False
            if g == "code" and vd < -sd: ok = False
        passed[rule] = ok
        lines.append(f"{rule}: {'PASS' if ok else 'fail'} | " + " | ".join(row))
    for g in an.REG:
        ids = [x["id"] for x in data[g]["main"]]
        vb, sb = paired(res[g]["D"], res[g]["best"], ids)
        lines.append(f"D {g}: vs best fixed ({res[g]['wbest']}) {vb:+.2f} ± {sb:.2f}")
    return lines, passed

if __name__ == "__main__":
    for acct in ("curve", "prices"):
        res, out, data = evaluate(acct)
        lines, passed = verdict(res, data)
        print(f"\n### accounting: {acct}")
        print("\n".join(lines), flush=True)
