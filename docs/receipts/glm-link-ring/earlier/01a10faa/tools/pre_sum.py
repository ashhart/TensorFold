"""pre_sum.py DIR: the pre-measure's rule, written before it ran, over DIR/q{g1,b1,b2,g2}-pre.json.

Per arm and length, the median of the six ttft_s (and of prefill_s, beside it). A mode's value is its two arms' mean;
its spread is the two arms' difference over that mean. bi is slower at a length when its value exceeds gather's by more
than the larger of the two spreads there. Go (N=512) when bi is not slower at 1,536 and 1,920; else stop.
"""
import json
import os
import statistics
import sys

ARMS = {"g": ["qg1", "qg2"], "b": ["qb1", "qb2"]}
DECIDE = [1536, 1920]


def main():
    d = sys.argv[1]
    runs = {a: json.load(open(os.path.join(d, a + "-pre.json"), encoding="utf-8")) for m in ARMS.values() for a in m}
    shas = {a: sorted({(r["len"], r["rep"], r["prompt_sha"]) for r in run["rows"]}) for a, run in runs.items()}
    if len({json.dumps(s) for s in shas.values()}) != 1:
        print("STOP: the arms' prompts differ")
        sys.exit(2)
    lens = sorted({r["len"] for r in runs["qg1"]["rows"]})
    print("| len | pieces | " + " | ".join("%s ttft ms" % a for m in ARMS.values() for a in m)
          + " | gather | bi | bi/gather | spread g, b | verdict | prefill bi/gather |")
    print("|" + "---|" * 12)
    slower = {}
    for n in lens:
        med = {a: statistics.median(r["ttft_s"] for r in runs[a]["rows"] if r["len"] == n) for a in runs}
        pre = {a: statistics.median(r["prefill_s"] for r in runs[a]["rows"] if r["len"] == n) for a in runs}
        val = {m: sum(med[a] for a in arms) / 2 for m, arms in ARMS.items()}
        pv = {m: sum(pre[a] for a in arms) / 2 for m, arms in ARMS.items()}
        spread = {m: abs(med[arms[0]] - med[arms[1]]) / val[m] for m, arms in ARMS.items()}
        ratio = val["b"] / val["g"]
        slow = ratio - 1 > max(spread.values())
        slower[n] = slow
        per = (n + 2) // 3
        size = (per + 127) // 128 * 128
        pieces = [min(size, n - lo) for lo in range(0, n, size)]
        print("| %d | %s | %s | %.1f | %.1f | %.4f | %.4f, %.4f | %s | %.4f |" % (
            n, "/".join(map(str, pieces)), " | ".join("%.1f" % (med[a] * 1000) for m in ARMS.values() for a in m),
            val["g"] * 1000, val["b"] * 1000, ratio, spread["g"], spread["b"],
            "bi slower" if slow else ("bi faster" if ratio < 1 - max(spread.values()) else "within spread"),
            pv["b"] / pv["g"]))
    go = not any(slower[n] for n in DECIDE)
    print()
    print("rule: bi not slower at %s -> %s" % (DECIDE, "GO (N=512)" if go else "STOP (do not build on 512)"))
    for n in (1024, 1152):
        if n in slower and not slower[n]:
            print("note: the control %d does not show bi slower (resolution)" % n)


if __name__ == "__main__":
    main()
