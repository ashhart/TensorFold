"""While a server answers at BASE: dxp_bench.py BASE LABEL BENCH PID -- after dx_bench.py's arms (12-12): does
NCCL_COMM_SPLIT_SHARE_RESOURCES keep the links' long prefill while it gives back batched decode? dx_bench.py's d8s
(REPS runs, threads' CPU as there), then cold prefill of COLD tokens (each length twice, round-robin, max_tokens 1,
REST seconds apart): the first token's time and the engine's prefill_seconds. Every prompt has its own offset out of
BENCH/grid-ids.json, the same in every arm (cached_tokens must be 0, drafts off).
The last line of BENCH/LABEL.log is "dxp LABEL end" or "dxp LABEL STOP: why"; rows into BENCH/LABEL-dxp.json.
"""
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dx_bench as dx  # noqa: E402 - beside this file

REPS = 3
COLD = [4096, 32768, 65536]
COLD_REPS = 2
AT_C = 900000     # the cold prompts, each past the last one's end
REST = 10


def cold(base, prompt):
    body = {"model": dx.MODEL, "prompt": prompt, "max_tokens": 1, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "draft": False}
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = {"first_s": None, "usage": {}, "runtime": {}, "complete": False, "error": None}
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if line == "data: [DONE]":
                    out["complete"] = True
                    break
                if not line.startswith("data:"):
                    continue
                chunk = json.loads(line[5:])
                if "error" in chunk:
                    out["error"] = "server: " + json.dumps(chunk["error"])[:200]
                    break
                out["usage"] = chunk.get("usage") or out["usage"]
                out["runtime"] = chunk.get("tensorfold") or out["runtime"]
                if out["first_s"] is None and any(c.get("text") for c in chunk.get("choices", [])):
                    out["first_s"] = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001 - reported with the row
        out["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
    return out


def main():
    base, label, bench, pid = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    log = open(os.path.join(bench, label + ".log"), "a", encoding="utf-8")

    def say(text):
        log.write(text + "\n")
        log.flush()

    def stop(why):
        say("dxp %s STOP: %s" % (label, why))
        sys.exit(1)

    if not os.path.isdir("/proc/%d/task" % pid):
        stop("no process %d" % pid)
    with open(os.path.join(bench, "grid-ids.json"), encoding="utf-8") as f:
        ids = json.load(f)

    def cut(at, n):
        p = ids[at:at + n]
        if len(p) != n:
            stop("grid-ids.json holds %d tokens, short of %d at %d" % (len(ids), n, at))
        return p

    out = {"label": label, "pid": pid, "runs": [], "cold": []}
    say("dxp %s begin: d8s x %d, cold %s x %d" % (label, REPS, COLD, COLD_REPS))
    for rep in range(REPS):
        prompts = [cut(dx.AT_S + (rep * 8 + k) * 2000, 16) for k in range(8)]
        gate = threading.Barrier(8)
        runs = [None] * 8

        def one(k):
            runs[k] = dx.stream(base, prompts[k], gate)

        ts = [threading.Thread(target=one, args=(k,)) for k in range(8)]
        t0 = dx.threads(pid)
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        t1 = dx.threads(pid)
        for k, r in enumerate(runs):
            why = r["error"] or (None if r["complete"] else "incomplete")
            if not why and (r["usage"] or {}).get("completion_tokens") != dx.TOKENS:
                why = "%s tokens" % (r["usage"] or {}).get("completion_tokens")
            if not why and dx.cached(r["usage"]) != 0:
                why = "%s cached tokens" % dx.cached(r["usage"])
            if not why and (r["runtime"] or {}).get("drafts") is not False:
                why = "drafts %s" % (r["runtime"] or {}).get("drafts")
            if not why and len(r["pieces"]) < 2:
                why = "%d chunks" % len(r["pieces"])
            if why:
                stop("rep %d d8s stream %d: %s" % (rep, k, why))
        first = max(r["pieces"][0] for r in runs)
        last = min(r["pieces"][-1] for r in runs)
        if not first < last:
            stop("rep %d d8s: the spans don't all overlap (%.3f s)" % (rep, first - last))
        rates = [(len(r["pieces"]) - 1) / (r["pieces"][-1] - r["pieces"][0]) for r in runs]
        inside = sum(1 for r in runs for p in r["pieces"] if first < p <= last)
        row = {"rep": rep, "shape": "d8s", "streams": 8, "prompt": 16, "per_stream": rates,
               "median": statistics.median(rates), "sum": sum(rates), "window_s": last - first,
               "window_rate": inside / (last - first), "start_spread_s": first - min(r["pieces"][0] for r in runs),
               "threads": dx.spent(t0, t1)[:16]}
        out["runs"].append(row)
        say("dxp %s rep %d d8s: sum %.2f, window %.2f tok/s over %.2f s; busiest %s" % (
            label, rep, row["sum"], row["window_rate"], row["window_s"], row["threads"][:2]))
    at = AT_C
    for rep in range(COLD_REPS):
        for n in COLD:
            time.sleep(REST)
            r = cold(base, cut(at, n))
            why = r["error"] or (None if r["complete"] else "incomplete")
            if not why and (r["usage"] or {}).get("completion_tokens") != 1:
                why = "%s tokens" % (r["usage"] or {}).get("completion_tokens")
            if not why and dx.cached(r["usage"]) != 0:
                why = "%s cached tokens" % dx.cached(r["usage"])
            if not why and (r["runtime"] or {}).get("drafts") is not False:
                why = "drafts %s" % (r["runtime"] or {}).get("drafts")
            if not why and r["first_s"] is None:
                why = "no token"
            if why:
                stop("cold rep %d %d: %s" % (rep, n, why))
            row = {"rep": rep, "len": n, "at": at, "first_s": r["first_s"],
                   "prefill_s": (r["runtime"] or {}).get("prefill_seconds"), "runtime": r["runtime"]}
            out["cold"].append(row)
            say("dxp %s cold rep %d %d: first %.3f s, prefill %s s" % (label, rep, n, row["first_s"], row["prefill_s"]))
            at += n
    with open(os.path.join(bench, label + "-dxp.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    say("dxp %s end" % label)


if __name__ == "__main__":
    main()
