"""dx_sum.py BENCH HOOKS -- dx_bench.py's arms side by side (12-12): for each kind (dg gather, db bi on the links,
ds the same with NCCL_COMM_SPLIT_SHARE_RESOURCES=1, dl the dx binary's gather that opens the links, dh its gather
without them), every arm's window rate a shape (d1s, d8s, d8l: the mean over its runs, then each run), the mean over
the kind's arms and its ratio to dg's; rank 0's engine threads at the hook (HOOKS/threads-LABEL.txt) and the arm's
window prices (HOOKS/glm-LABEL.txt). Reads BENCH/d??-dx.json.
"""
import glob
import json
import os
import re
import statistics
import sys

KINDS = ["dg", "db", "ds", "dl", "dh"]
SHAPES = ["d1s", "d8s", "d8l"]


def main():
    bench, n8 = sys.argv[1], sys.argv[2]
    arms = {}
    for p in sorted(glob.glob(os.path.join(bench, "d[gbslh][0-9]-dx.json"))):
        label = os.path.basename(p)[:3]
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        by = {s: [r["window_rate"] for r in d["runs"] if r["shape"] == s] for s in SHAPES}
        th = "?"
        try:
            with open(os.path.join(n8, "threads-%s.txt" % label), encoding="utf-8") as f:
                for line in f:
                    n, name = line.split(None, 1)
                    if name.strip() == "tensorfold-nati":
                        th = n
        except OSError:
            pass
        win = ""
        try:
            with open(os.path.join(n8, "glm-%s.txt" % label), encoding="utf-8") as f:
                m = re.search(r"windows \(\w+\): ([0-9.]+) ms at 1 row, ([0-9.]+) at 4, ([0-9.]+) at 32", f.read())
                win = "/".join(m.groups()) if m else ""
        except OSError:
            pass
        arms.setdefault(label[:2], []).append((label, by, th, win))
    base = {}
    for kind in KINDS:
        rows = arms.get(kind, [])
        if not rows:
            continue
        print("== %s (%d arms)" % (kind, len(rows)))
        for label, by, th, win in rows:
            cells = ["%s %.2f [%s]" % (s, statistics.mean(by[s]), " ".join("%.2f" % v for v in by[s])) for s in SHAPES if by[s]]
            print("  %s threads %s windows %s | %s" % (label, th, win, " | ".join(cells)))
        means = {s: statistics.mean(v for _, by, _, _ in rows for v in by[s]) for s in SHAPES if all(by[s] for _, by, _, _ in rows)}
        if kind == "dg":
            base = means
        print("  mean " + " | ".join("%s %.2f%s" % (s, m, (" (x%.4f dg)" % (m / base[s])) if s in base and kind != "dg" else "") for s, m in means.items()))


if __name__ == "__main__":
    main()
