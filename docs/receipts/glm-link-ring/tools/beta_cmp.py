"""beta_cmp.py BENCH REF LABEL: LABEL's parity replies (BENCH/LABEL-parity/LEN.json) against REF's, length by length:
the text, tensorfold.token_sha and the prompt_logprobs, each equal as JSON (LENp.json, asked without prompt_logprobs,
the text and token_sha). Prints one line a length,
then "SAME_OK N/N ..." (exit 0) or "DIFF K/N ..." with the first difference of each (exit 1)."""
import json
import os
import sys


def first_diff(a, b, path=""):
    """The path of the first place two JSON values differ, or None."""
    if type(a) is not type(b):
        return "%s: %s vs %s" % (path or ".", type(a).__name__, type(b).__name__)
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return "%s.%s: only in one" % (path, k)
            d = first_diff(a[k], b[k], "%s.%s" % (path, k))
            if d:
                return d
        return None
    if isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, "%s[%d]" % (path, i))
            if d:
                return d
        return None if len(a) == len(b) else "%s: %d vs %d items" % (path, len(a), len(b))
    return None if a == b else "%s: %s vs %s" % (path, json.dumps(a)[:80], json.dumps(b)[:80])


def main():
    bench, ref, label = sys.argv[1:4]
    rd, ld = os.path.join(bench, ref + "-parity"), os.path.join(bench, label + "-parity")
    def key(s):
        return int(s.split(".")[0].rstrip("p")), s

    names = sorted(os.listdir(rd), key=key)
    if not names or sorted(os.listdir(ld), key=key) != names:
        print("DIFF: the lengths differ: %s vs %s" % (os.listdir(rd), os.listdir(ld)))
        sys.exit(1)
    bad = []
    for name in names:
        with open(os.path.join(rd, name), encoding="utf-8") as f:
            a = json.load(f)
        with open(os.path.join(ld, name), encoding="utf-8") as f:
            b = json.load(f)
        ca, cb = a["choices"][0], b["choices"][0]
        parts = {"text": (ca.get("text"), cb.get("text")),
                 "token_sha": ((a.get("tensorfold") or {}).get("token_sha"), (b.get("tensorfold") or {}).get("token_sha")),
                 "prompt_logprobs": (ca.get("prompt_logprobs"), cb.get("prompt_logprobs"))}
        if name.endswith("p.json"):
            parts.pop("prompt_logprobs")
        missing = [k for k, (x, y) in parts.items() if x is None or y is None]
        diffs = {k: first_diff(x, y) for k, (x, y) in parts.items() if k not in missing}
        diffs = {k: d for k, d in diffs.items() if d}
        rows = len(ca.get("prompt_logprobs") or [])
        if missing or diffs:
            bad.append(name)
            print("%s: DIFF %s%s" % (name, "; ".join("%s %s" % kv for kv in diffs.items()),
                                       ("; missing " + ",".join(missing)) if missing else ""))
        else:
            print("%s: same (token_sha %s, %d prompt rows)" % (name, parts["token_sha"][0], rows))
    n = len(names)
    if bad:
        print("DIFF %d/%d %s vs %s: %s" % (len(bad), n, label, ref, ",".join(bad)))
        sys.exit(1)
    print("SAME_OK %d/%d %s vs %s (text, token_sha, prompt_logprobs)" % (n, n, label, ref))


if __name__ == "__main__":
    main()
