"""dxp_sum.py BENCH HOOKS -- dxp_bench.py's arms side by side (12-12): for each kind (pg gather, pb bi on the links with their
own resources, ps the same with NCCL_COMM_SPLIT_SHARE_RESOURCES=1), the cold first token at each length (first_s, the
mean over the kind's arms and reps, with its ratio to pg's and every value), the token hash of each length and rep
(one across all arms, or each arm's), each arm's d8s window rates (each run and the arm's mean), and rank 0's engine
threads at the hook (HOOKS/threads-LABEL.txt, its first tensorfold-nati line). Reads BENCH/p[gbs]N-dxp.json.
"""
import glob
import json
import os
import statistics
import sys

KINDS = [("pg", "gather"), ("pb", "bi on the links, own resources"), ("ps", "bi on the links, shared")]


def main():
    bench, hooks = sys.argv[1], sys.argv[2]
    arms = {}
    for p in sorted(glob.glob(os.path.join(bench, "p[gbs][0-9]-dxp.json"))):
        label = os.path.basename(p)[:3]
        with open(p, encoding="utf-8") as f:
            arms[label] = json.load(f)
    lens = sorted({c["len"] for d in arms.values() for c in d["cold"]})
    first = {k: {n: [c["first_s"] for a, d in arms.items() if a[:2] == k for c in d["cold"] if c["len"] == n]
                 for n in lens} for k, _ in KINDS}
    out = ["| kind | arms | " + " | ".join("cold %d first token (s)" % n for n in lens) + " |",
           "|---|---|" + "---|" * len(lens)]
    for k, name in KINDS:
        cells = []
        for n in lens:
            m = statistics.mean(first[k][n])
            r = m / statistics.mean(first["pg"][n])
            cells.append("%.3f (x%.3f; %s)" % (m, r, ", ".join("%.3f" % v for v in first[k][n])))
        out.append("| %s (%s) | %s | %s |" % (k, name, " ".join(a for a in arms if a[:2] == k), " | ".join(cells)))
    out.append("")
    for rep, n in sorted({(c["rep"], c["len"]) for d in arms.values() for c in d["cold"]}):   # each rep starts further on
        got = {a: c["runtime"]["token_sha256"] for a, d in arms.items() for c in d["cold"] if (c["rep"], c["len"]) == (rep, n)}
        shas = sorted(set(got.values()))
        out.append("cold %d rep %d token sha256 over %d arms: %s" % (
            n, rep, len(got), shas[0] if len(shas) == 1 else "DIFFER " + " ".join("%s=%s" % kv for kv in got.items())))
    out += ["", "| arm | rank 0's engine threads | d8s window rate (each run) | mean |", "|---|---|---|---|"]
    for a, d in arms.items():
        th = "?"
        with open(os.path.join(hooks, "threads-%s.txt" % a), encoding="utf-8") as f:
            for line in f:
                c, name = line.split(None, 1)
                if name.strip() == "tensorfold-nati":
                    th = c
                    break
        rates = [r["window_rate"] for r in d["runs"] if r["shape"] == "d8s"]
        out.append("| %s | %s | %s | %.2f |" % (a, th, ", ".join("%.2f" % v for v in rates), statistics.mean(rates)))
    print("\n".join(out))


main()
