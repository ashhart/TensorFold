"""beta_xcmp.py BENCH REF FRESH_LABELS RESUME_LABELS -- beta_x.py's cases compared across arms
(12-09). Labels are comma lists; REF is a fresh arm of main's gather.

The line, fixed before the run: every fresh arm's tokens (token_sha256, else token_sha, and the text's sha) equal
REF's, case by case. Resumed arms: when main's resumed arm (the first RESUME label, main's gather) equals REF, every
resumed arm must equal REF; when it doesn't, resuming differs from a fresh prompt on main itself, and the line becomes
"every resumed arm equals main's resumed arm" (reported as such, not as β's). Prints one line an arm, then
"XCMP SAME_OK ..." (exit 0) or "XCMP DIFF ..." (exit 1); a missing or short file is a DIFF.
"""
import json
import os
import sys


def load(bench, label):
    with open(os.path.join(bench, label + "-x.json"), encoding="utf-8") as f:
        d = json.load(f)
    return {c["x"]: (c.get("token_sha256") or c.get("token_sha"), c.get("text_sha")) for c in d["cases"]}, d["phase"]


def vacuous(bench, label):
    """The cases a resumed arm resumed nothing at (0 cached tokens): its comparison proves nothing there."""
    with open(os.path.join(bench, label + "-x.json"), encoding="utf-8") as f:
        d = json.load(f)
    return [c["x"] for c in d["cases"] if d["phase"] == "resume" and not c.get("cached")]


def main():
    bench, ref = sys.argv[1], sys.argv[2]
    fresh = [x for x in sys.argv[3].split(",") if x]
    resume = [x for x in sys.argv[4].split(",") if x]
    bad = []
    try:
        want, ph = load(bench, ref)
    except (OSError, ValueError, KeyError) as e:
        print("XCMP DIFF: reference %s: %s" % (ref, e))
        return 1
    if ph != "fresh" or not want:
        print("XCMP DIFF: reference %s is %s with %d cases" % (ref, ph, len(want)))
        return 1

    def against(label, phase, base, name):
        try:
            got, p = load(bench, label)
        except (OSError, ValueError, KeyError) as e:
            bad.append("%s: %s" % (label, e))
            print("%s: unread (%s)" % (label, e))
            return False
        if p != phase:
            bad.append("%s is %s, not %s" % (label, p, phase))
        diff = [x for x in base if got.get(x) != base[x]]
        print("%s (%s) against %s: %d of %d cases equal%s" % (label, p, name, len(base) - len(diff), len(base),
                                                               (", differ at " + ",".join(map(str, diff))) if diff else ""))
        if diff:
            bad.append("%s differs from %s at %s" % (label, name, ",".join(map(str, diff))))
        return not diff and p == phase

    for label in fresh:
        if label != ref:
            against(label, "fresh", want, ref)
    line = ref
    for label in resume:
        try:
            v = vacuous(bench, label)
        except (OSError, ValueError, KeyError):
            continue   # reported as unread below
        if v:
            print("%s resumed nothing at %s" % (label, ",".join(map(str, v))))
            bad.append("%s resumed nothing at %s" % (label, ",".join(map(str, v))))
    if resume:
        main_same = against(resume[0], "resume", want, ref)
        if not main_same:
            try:
                want_r, _ = load(bench, resume[0])
                line = resume[0]
                bad = [b for b in bad if not b.startswith(resume[0] + " differs")]
                print("main's resumed arm %s differs from its fresh %s: the line becomes %s" % (resume[0], ref, line))
            except (OSError, ValueError, KeyError):
                want_r = None
        else:
            want_r = want
        if want_r is not None:
            for label in resume[1:]:
                against(label, "resume", want_r, line)
    if bad:
        print("XCMP DIFF: " + "; ".join(bad))
        return 1
    print("XCMP SAME_OK: %d fresh and %d resumed arms, %d cases each, against %s%s" % (
        len(fresh), len(resume), len(want), ref, "" if line == ref else " (resumed against " + line + ")"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
