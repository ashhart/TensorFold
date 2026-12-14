"""While a server answers at BASE: beta_x.py BASE LABEL BENCH PHASE -- the per-link ring's extra rows (12-09).
PHASE is fresh or resume.

Cases: four prompts X out of BENCH/grid-ids.json, each at its own offset, and P, a prefix of X. Under
TF_GLM_PROMPT_TAIL=1 a raw prompt is kept at its last chunk start, so P keeps X's first KEEP rows and X resumes there,
its tail one piece (50 rows), 377 rows, and two chunks and more (2,423 and 2,425). fresh: X alone (cached_tokens 0).
resume: P (max_tokens 1, cached_tokens 0: nothing kept from before this start), KEEP_WAIT seconds, then X, whose
cached_tokens should be above 0; a resume that took nothing (0) is recorded as vacuous and the arm goes on (beta_xcmp.py
fails it), so the decode rows still come. X_KEEP_WAIT (seconds, default 10) is for dry runs.
Each X: 64 greedy tokens, drafts off, ignore_eos, no prompt_logprobs (they take the paired step and the solo pass off);
its token_sha256, text and prefill_widths go to BENCH/LABEL-x.json, and beta_xcmp.py compares them across arms.
Decode at 8 streams: three reps, eight 1,024-token prompts of their own, 256 tokens; each stream's tokens a second from
its first chunk to its last, as beta_bench.py's 1 and 4. A rep counts only when every stream's span overlaps every
other's (the last first chunk before the first last chunk): a serve that admits fewer than 8 at once fails it.
The last line of BENCH/LABEL.log is "x LABEL end" or "x LABEL STOP: why".
"""
import hashlib
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

MODEL = "glm-tf"
CHUNK = 2048
# (P, X): P keeps X's first KEEP = (P - 1) // CHUNK * CHUNK rows
CASES = [(4100, 4146), (4196, 4473), (6200, 8567), (32800, 35193)]
CASE_GAP = 60000          # case i's prompt starts at i * CASE_GAP
DECODE_AT = 400000        # the decode prompts start here, each past the last one's end
STREAMS = 8
REPS = 3
TOKENS = 64


def keep_wait():
    v = os.environ.get("X_KEEP_WAIT", "").strip()
    if not v:
        return 10
    return int(v) if v.isdigit() else None


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def post(base, body, timeout=1800):
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def stream(base, prompt, tokens, gate):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": tokens, "temperature": 0, "stream": True,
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


def main():
    base, label, bench, phase = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    log = open(os.path.join(bench, label + ".log"), "a", encoding="utf-8")

    def say(text):
        log.write(text + "\n")
        log.flush()

    def stop(why):
        say("x %s STOP: %s" % (label, why))
        sys.exit(1)

    if phase not in ("fresh", "resume"):
        stop("phase '%s'" % phase)
    wait = keep_wait()
    if wait is None:
        stop("X_KEEP_WAIT is whole seconds, not '%s'" % os.environ.get("X_KEEP_WAIT"))
    with open(os.path.join(bench, "grid-ids.json"), encoding="utf-8") as f:
        ids = json.load(f)

    def cut(at, n):
        p = ids[at:at + n]
        if len(p) != n:
            stop("grid-ids.json holds %d tokens, short of %d at %d" % (len(ids), n, at))
        return p

    out = {"label": label, "phase": phase, "ids_sha": sha(ids), "client": sha(open(__file__, encoding="utf-8").read()),
           "cases": [], "decode": []}
    say("x %s begin: %s, cases %s, decode %d streams x %d reps, ids %s" % (label, phase, CASES, STREAMS, REPS,
                                                                          out["ids_sha"]))
    for i, (p, x) in enumerate(CASES):
        X = cut(i * CASE_GAP, x)
        keep = (p - 1) // CHUNK * CHUNK
        row = {"p": p, "x": x, "keep": keep}
        if phase == "resume":
            try:
                k = post(base, {"model": MODEL, "prompt": X[:p], "max_tokens": 1, "temperature": 0, "draft": False})
            except Exception as e:  # noqa: BLE001
                stop("case %d keep: %s: %s" % (x, type(e).__name__, str(e)[:200]))
            row["keep_cached"] = cached(k.get("usage"))
            if row["keep_cached"] != 0 or isinstance(row["keep_cached"], bool):
                stop("case %d keep: %s cached tokens before anything was kept" % (x, row["keep_cached"]))
            time.sleep(wait)
        t0 = time.perf_counter()
        try:
            r = post(base, {"model": MODEL, "prompt": X, "max_tokens": TOKENS, "temperature": 0, "ignore_eos": True,
                            "draft": False})
        except Exception as e:  # noqa: BLE001
            stop("case %d: %s: %s" % (x, type(e).__name__, str(e)[:200]))
        rt = r.get("tensorfold") or {}
        c = cached(r.get("usage"))
        row.update(s=round(time.perf_counter() - t0, 3), cached=c, token_sha256=rt.get("token_sha256"),
                   token_sha=rt.get("token_sha"), text_sha=sha(r["choices"][0].get("text")),
                   widths=rt.get("prefill_widths"), tokens=(r.get("usage") or {}).get("completion_tokens"),
                   drafts=rt.get("drafts"))
        out["cases"].append(row)
        say("case %s" % json.dumps(row))
        if row["tokens"] != TOKENS or row["drafts"] is not False:
            stop("case %d: %s tokens, drafts %s" % (x, row["tokens"], row["drafts"]))
        if not (row["token_sha256"] or row["token_sha"]):
            stop("case %d: no token sha in the reply" % x)
        if isinstance(c, bool) or not isinstance(c, int):
            stop("case %d: cached tokens '%s'" % (x, c))
        if phase == "fresh" and c != 0:
            stop("case %d: fresh, but %d cached tokens" % (x, c))
        if phase == "resume" and c == 0:
            row["vacuous"] = True
            say("vacuous: case %d resumed nothing (0 cached tokens, P %d, kept at %d); going on" % (x, p, keep))
        elif phase == "resume" and not 0 < c <= p:
            stop("case %d: resumed, but %d cached tokens (P %d, kept at %d)" % (x, c, p, keep))
        elif phase == "resume" and c != keep:
            say("note: case %d resumed at %d, not %d" % (x, c, keep))
    at = DECODE_AT
    for rep in range(REPS):
        prompts = []
        for _ in range(STREAMS):
            prompts.append(cut(at, 1024))
            at += 1024 + 1000
        gate = threading.Barrier(STREAMS)
        runs = [None] * STREAMS

        def one(k):
            runs[k] = stream(base, prompts[k], 256, gate)

        ts = [threading.Thread(target=one, args=(k,)) for k in range(STREAMS)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        for k, r in enumerate(runs):
            why = r["error"] or (None if r["complete"] else "incomplete")
            if not why and (r["usage"] or {}).get("completion_tokens") != 256:
                why = "%s tokens" % (r["usage"] or {}).get("completion_tokens")
            if not why and cached(r["usage"]) != 0:
                why = "%s cached tokens" % cached(r["usage"])
            if not why and (r["runtime"] or {}).get("drafts") is not False:
                why = "drafts %s" % (r["runtime"] or {}).get("drafts")
            if not why and len(r["pieces"]) < 2:
                why = "%d chunks" % len(r["pieces"])
            if why:
                stop("decode rep %d stream %d: %s" % (rep, k, why))
        first = max(r["pieces"][0] for r in runs)
        last = min(r["pieces"][-1] for r in runs)
        if not first < last:
            stop("decode rep %d: the 8 streams' spans don't all overlap (last first chunk %.3f s after the first last "
                 "chunk)" % (rep, first - last))
        rates = [(len(r["pieces"]) - 1) / (r["pieces"][-1] - r["pieces"][0]) for r in runs]
        row = {"rep": rep, "per_stream": rates, "median": statistics.median(rates), "sum": sum(rates),
               "overlap_s": last - first, "chunks_a_token": sum(len(r["pieces"]) for r in runs) / (256 * STREAMS)}
        out["decode"].append(row)
        say("decode %s" % json.dumps(row))
    with open(os.path.join(bench, label + "-x.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    say("x %s end" % label)


if __name__ == "__main__":
    main()
