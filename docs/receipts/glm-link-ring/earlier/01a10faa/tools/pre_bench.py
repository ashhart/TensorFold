"""While a server answers at BASE: pre_bench.py BASE LABEL BENCH -- the threshold's pre-measure: from which piece size bi on the links stops losing to gather, on the v10 binary.

Cold single-chunk prompts (2,048 rows or fewer: three pieces, LENS/3 rows each but 1,024 as 384/384/256 and 2,048 as
768/768/512), REPS of each, round-robin over LENS, REST seconds apart, after one WARM prompt that is not counted. Every
arm takes the same token lists (BENCH/grid-ids.json from AT0 on, each prompt past the last one's end), streamed through
beta_bench.py's stream, drafts off, max_tokens 1, checked as beta_bench.py checks (1 token, 0 cached, drafts off).
Each row keeps the first token's time, the engine's prefill_seconds and the reply's tensorfold fields and usage.
Writes BENCH/LABEL-pre.json; the last line of BENCH/LABEL.log is "pre LABEL end" or "pre LABEL STOP: why".
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beta_bench as bb  # noqa: E402 - beside this file

LENS = [1024, 1152, 1536, 1920, 2048]
REPS = 6
REST = 2
WARM = (290000, 2048)  # (offset, tokens), before AT0
AT0 = 300000


def plan():
    out, at = [], AT0
    for rep in range(REPS):
        for n in LENS:
            out.append({"rep": rep, "len": n, "at": at})
            at += n
    return out


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    base, label, bench = sys.argv[1:4]
    log = open(os.path.join(bench, label + ".log"), "a", encoding="utf-8")

    def say(text):
        log.write(text + "\n")
        log.flush()

    def stop(why):
        say("pre %s STOP: %s" % (label, why))
        sys.exit(1)

    with open(os.path.join(bench, "grid-ids.json"), encoding="utf-8") as f:
        ids = json.load(f)
    rows = plan()
    need = rows[-1]["at"] + rows[-1]["len"]
    if len(ids) < need:
        stop("grid-ids.json holds %d tokens, not %d" % (len(ids), need))
    out = {"label": label, "ids_sha": bb.sha(ids), "warm": None, "rows": []}
    say("pre %s begin: LENS %s, REPS %d, AT0 %d, ids %s" % (label, LENS, REPS, AT0, out["ids_sha"]))
    prompt = ids[WARM[0]:WARM[0] + WARM[1]]
    r = bb.stream(base, prompt, 1)
    why = bb.checked(r, 1, "warm %d" % WARM[1])
    if why:
        stop(why)
    out["warm"] = {"len": WARM[1], "at": WARM[0], "ttft_s": r["pieces"][0] - r["sent"],
                   "prefill_s": (r["runtime"] or {}).get("prefill_seconds")}
    say("warm %s" % json.dumps(out["warm"]))
    for p in rows:
        time.sleep(REST)
        prompt = ids[p["at"]:p["at"] + p["len"]]
        r = bb.stream(base, prompt, 1)
        why = bb.checked(r, 1, "rep %d len %d" % (p["rep"], p["len"]))
        if why:
            stop(why)
        row = dict(p, prompt_sha=bb.sha(prompt), ttft_s=r["pieces"][0] - r["sent"],
                   prefill_s=(r["runtime"] or {}).get("prefill_seconds"), runtime=r["runtime"], usage=r["usage"])
        out["rows"].append(row)
        say("row %s" % json.dumps({k: row[k] for k in ("rep", "len", "ttft_s", "prefill_s")}))
    with open(os.path.join(bench, label + "-pre.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    say("pre %s end" % label)


if __name__ == "__main__":
    main()
