"""While a server answers at BASE: dx_bench.py BASE LABEL BENCH PID -- why batched decode is slower when the
per-link ring's links exist (12-12: 4 and 8 streams 1.5 to 3% under gather, every stream alike, though
decode never calls the links). PID is rank 0's engine on this host; its threads' CPU time is read from /proc around
each multi-stream run.

Each rep (REPS), in turn: d1s, one stream of a 16-token prompt; d8s, eight streams of 16-token prompts (their
prefill is a few steps, so the span is nearly all batched decode); d8l, eight streams of 1,024-token prompts (the
receipt's shape, as beta_x.py). Each stream 256 greedy tokens, drafts off, ignore_eos, its own prompt out of
BENCH/grid-ids.json (the same offsets in every arm, a new one each rep; cached_tokens must be 0). Rows: each stream's
tokens a second from its first chunk to its last (beta_x.py's), and the window rate: every chunk that arrived while
all the streams were decoding (from the last first chunk to the first last chunk) over that time. A run counts only
when the streams' spans all overlap. Threads: per name, CPU seconds over the run and how many threads.
The last line of BENCH/LABEL.log is "dx LABEL end" or "dx LABEL STOP: why"; rows into BENCH/LABEL-dx.json.
"""
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

MODEL = "glm-tf"
REPS = 3
TOKENS = 256
AT_S = 700000     # the 16-token prompts, 2,000 apart
AT_L = 800000     # the 1,024-token prompts, 3,024 apart
SHAPES = [("d1s", 1, 16), ("d8s", 8, 16), ("d8l", 8, 1024)]


def stream(base, prompt, gate):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": TOKENS, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True, "draft": False}
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = {"pieces": [], "usage": {}, "runtime": {}, "complete": False, "error": None}
    try:
        gate.wait(timeout=60)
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
                if any(c.get("text") for c in chunk.get("choices", [])):
                    out["pieces"].append(time.perf_counter())
    except Exception as e:  # noqa: BLE001 - reported with the row
        out["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        gate.abort()
    return out


def cached(usage):
    return ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")


def threads(pid):
    """{tid: (name, CPU ticks)} of PID's threads; a thread gone between the listing and the read is skipped."""
    out = {}
    root = "/proc/%d/task" % pid
    for tid in os.listdir(root):
        try:
            with open(os.path.join(root, tid, "comm"), encoding="utf-8", errors="replace") as f:
                name = f.read().strip()
            with open(os.path.join(root, tid, "stat"), encoding="utf-8", errors="replace") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            out[tid] = (name, int(fields[11]) + int(fields[12]))   # utime, stime (fields 14 and 15 of stat)
        except OSError:
            continue
    return out


def spent(before, after):
    """Per thread name: CPU seconds over the run and the thread count, busiest first."""
    tick = os.sysconf("SC_CLK_TCK")
    by = {}
    for tid, (name, t) in after.items():
        d = t - before.get(tid, (name, 0))[1]
        s, n = by.get(name, (0.0, 0))
        by[name] = (s + d / tick, n + 1)
    return sorted(([k, round(s, 2), n] for k, (s, n) in by.items()), key=lambda r: -r[1])


def main():
    base, label, bench, pid = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    log = open(os.path.join(bench, label + ".log"), "a", encoding="utf-8")

    def say(text):
        log.write(text + "\n")
        log.flush()

    def stop(why):
        say("dx %s STOP: %s" % (label, why))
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

    out = {"label": label, "pid": pid, "runs": []}
    say("dx %s begin: reps %d, shapes %s, %d tokens" % (label, REPS, SHAPES, TOKENS))
    for rep in range(REPS):
        for name, streams, n in SHAPES:
            if n == 16:
                prompts = [cut(AT_S + (rep * 8 + k) * 2000, n) for k in range(streams)]
            else:
                prompts = [cut(AT_L + (rep * 8 + k) * 3024, n) for k in range(streams)]
            gate = threading.Barrier(streams)
            runs = [None] * streams

            def one(k):
                runs[k] = stream(base, prompts[k], gate)

            ts = [threading.Thread(target=one, args=(k,)) for k in range(streams)]
            t0 = threads(pid)
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            t1 = threads(pid)
            for k, r in enumerate(runs):
                why = r["error"] or (None if r["complete"] else "incomplete")
                if not why and (r["usage"] or {}).get("completion_tokens") != TOKENS:
                    why = "%s tokens" % (r["usage"] or {}).get("completion_tokens")
                if not why and cached(r["usage"]) != 0:
                    why = "%s cached tokens" % cached(r["usage"])
                if not why and (r["runtime"] or {}).get("drafts") is not False:
                    why = "drafts %s" % (r["runtime"] or {}).get("drafts")
                if not why and len(r["pieces"]) < 2:
                    why = "%d chunks" % len(r["pieces"])
                if why:
                    stop("rep %d %s stream %d: %s" % (rep, name, k, why))
            first = max(r["pieces"][0] for r in runs)
            last = min(r["pieces"][-1] for r in runs)
            if not first < last:
                stop("rep %d %s: the spans don't all overlap (%.3f s)" % (rep, name, first - last))
            rates = [(len(r["pieces"]) - 1) / (r["pieces"][-1] - r["pieces"][0]) for r in runs]
            inside = sum(1 for r in runs for p in r["pieces"] if first < p <= last)
            row = {"rep": rep, "shape": name, "streams": streams, "prompt": n, "per_stream": rates,
                   "median": statistics.median(rates), "sum": sum(rates), "window_s": last - first,
                   "window_rate": inside / (last - first),
                   "start_spread_s": first - min(r["pieces"][0] for r in runs),
                   "chunks_a_token": sum(len(r["pieces"]) for r in runs) / (TOKENS * streams),
                   "threads": spent(t0, t1)[:16]}
            out["runs"].append(row)
            say("dx %s rep %d %s: sum %.2f, window %.2f tok/s over %.2f s, start spread %.2f s; busiest %s" % (
                label, rep, name, row["sum"], row["window_rate"], row["window_s"], row["start_spread_s"],
                row["threads"][:4]))
    with open(os.path.join(bench, label + "-dx.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    say("dx %s end" % label)


if __name__ == "__main__":
    main()
