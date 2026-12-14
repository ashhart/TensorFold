"""fxcheck.py BENCH REF LABEL -- BENCH/LABEL-grid.json's replies against
BENCH/REF-grid.json's (grid.py decodes greedy with drafts off): the same cells, and in each cell one token_sha list over
every rep of both, streams in order, as gsum.py reads a cell's replies. Prints one line; exits 1 when a
cell is missing on either side or its replies differ."""
import json
import os
import sys


def cells(bench, label):
    with open(os.path.join(bench, "%s-grid.json" % label), encoding="utf-8") as f:
        return {(c["context"], c["streams"]): c for c in json.load(f)["cells"]}


def main(argv):
    if len(argv) != 3:
        raise SystemExit("usage: fxcheck.py BENCH REF LABEL")
    bench, ref, label = argv
    a, b = cells(bench, ref), cells(bench, label)
    if set(a) != set(b):
        print("%s: cells %s, %s has %s" % (label, sorted(b), ref, sorted(a)))
        return 1
    bad = []
    for k in sorted(a, key=lambda k: (k[1], k[0])):
        lists = {tuple(r["token_sha"]) for r in a[k]["reps"] + b[k]["reps"]}
        if len(lists) != 1:
            bad.append("%dK x%d (%d lists)" % (k[0] // 1024, k[1], len(lists)))
    if bad:
        print("%s: replies differ from %s's in %s" % (label, ref, ", ".join(bad)))
        return 1
    print("%s: replies as %s's in all %d cells" % (label, ref, len(a)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
