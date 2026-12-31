"""KL of a checkpoint's answers from a reference checkpoint's, over the prompt rows tools/quality_receipt scores."""
import itertools
import json
import math
import runpy
import statistics
import sys

USAGE = """python3 kl.py run TOOLS/quality_receipt run --paths prompt --tokens 192 --out OUT --bin BIN --ref-model A --opt-model B ...
python3 kl.py table OUT...

run: quality_receipt, less its second pass, which asks again for tokens only one side lists and stops at a near tie.
Its own receipt needs that pass, so it ends by refusing one; run succeeds when both sides' answers are there.
table: a row is one position of A's own greedy answer, scored by both. Tokens both list keep their probability and the
rest is one bin on each side, so the KL is a lower bound. Means and standard errors are over prompts,
and each kind of prompt has its own mean."""


def rows(path):
    with open(path, encoding="utf-8") as f:
        return {name: item["prompt_rows"] for name, item in json.load(f)["items"].items() if item.get("prompt_rows")}


def divergence(a, b):
    p, q = ({int(t): math.exp(x) for t, x in row["top"]} for row in (a, b))
    both = p.keys() & q.keys()
    left = [max(1 - sum(d[t] for t in both), 1e-9) for d in (p, q)]
    return max(sum(p[t] * math.log(p[t] / q[t]) for t in both if p[t] > 0) + left[0] * math.log(left[0] / left[1]), 0.0)


def error(values):
    return statistics.stdev(values) / math.sqrt(len(values))


def table(folders):
    kls, same = {}, {}
    for folder in folders:
        a, b = (rows(f"{folder}/{side}.json") for side in ("reference", "optin"))
        if a.keys() != b.keys() or any([r["id"] for r in a[n]] != [r["id"] for r in b[n]] for n in a):
            sys.exit(f"{folder}: the two sides scored different positions")
        kls[folder] = {n: statistics.mean(map(divergence, a[n], b[n])) for n in a}
        same[folder] = [statistics.mean(x["best"] == y["best"] for x, y in zip(a[n], b[n])) for n in a]
    kinds = sorted({n.split("-")[0] for n in kls[folders[0]]})
    print("| run | prompts | KL | standard error | best token the same | " + " | ".join(kinds) + " |")
    print("| --- " * (5 + len(kinds)) + "|")
    for folder, kl in kls.items():
        by_kind = " | ".join(f"{statistics.mean(x for n, x in kl.items() if n.split('-')[0] == k):.5f}" for k in kinds)
        values = list(kl.values())
        print(f"| {folder} | {len(kl)} | {statistics.mean(values):.5f} | {error(values):.5f} | {100 * statistics.mean(same[folder]):.2f} % | {by_kind} |")
    for a, b in itertools.combinations(folders, 2):
        if kls[a].keys() == kls[b].keys():
            apart = [kls[a][n] - kls[b][n] for n in kls[a]]
            print(f"{a} less {b}, prompt by prompt: {statistics.mean(apart):+.5f}, standard error {error(apart):.5f}")


def run(tool, *args):
    sys.path.insert(0, tool)
    import qr_collect
    qr_collect.fill = lambda server, pack, doc, other, log=None: doc
    sys.argv = [tool, *args]
    out = args[args.index("--out") + 1]
    try:
        runpy.run_path(tool + "/__main__.py", run_name="__main__")
    except SystemExit:
        print(f"{out}: {len(rows(out + '/reference.json'))} and {len(rows(out + '/optin.json'))} prompts scored, no receipt of its own")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "table"):
        sys.exit(USAGE)
    run(*sys.argv[2:]) if sys.argv[1] == "run" else table(sys.argv[2:])
