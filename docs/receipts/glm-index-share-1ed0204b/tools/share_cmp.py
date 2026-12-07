"""share_cmp.py BENCH REF LABEL...: each LABEL's share_check replies against REF's, stream by stream and rep by rep.
Prints SAME_OK when every token_sha256 equals REF's (and every rep ended), else one line a difference; exit 0 or 1.
"""
import json
import sys


def rows(bench, label):
    with open("%s/%s-share.json" % (bench, label)) as f:
        d = json.load(f)
    if d.get("end") != "end":
        raise SystemExit("%s: ended %r" % (label, d.get("end")))
    return [[r["token_sha256"] for r in rep["rows"]] for rep in d["reps"]], d["streams"], d["tokens"]


def main(argv):
    bench, ref, labels = argv[0], argv[1], argv[2:]
    want, n, t = rows(bench, ref)
    bad = []
    for label in labels:
        got, gn, gt = rows(bench, label)
        if (gn, gt, len(got)) != (n, t, len(want)):
            bad.append("%s: %d streams, %d tokens, %d reps against %d, %d, %d" % (label, gn, gt, len(got), n, t, len(want)))
            continue
        for k, (a, b) in enumerate(zip(want, got)):
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    bad.append("%s rep %d stream %d: %s against %s" % (label, k + 1, i, (y or "-")[:16], (x or "-")[:16]))
    if bad:
        print("\n".join(bad))
        return 1
    print("SAME_OK %s against %s: %d streams x %d reps" % (",".join(labels), ref, n, len(want)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
