"""On rank 0's host while a server answers at BASE: share_check.py BASE LABEL BENCH [--streams N] [--tokens T]
[--reps R] -- TF_GLM_INDEX_SHARE's correctness cell.

Two prefixes kept on the server (TF_KV_SHARE, TF_GLM_PROMPT_TAIL=1): A, the first PREFIX tokens of BENCH/grid-ids.json
(grid.py's token list), and B, PREFIX tokens from B_AT. Then N streams start together, A and B in turn, each the prefix,
its next token and 31 tokens of its own (grid.py's OWN_AT), each in one of three ways in turn: greedy with drafts,
seeded sampling (temperature 1, top_p 0.95, its own seed) with drafts, greedy with "draft": false; T tokens, ignore_eos.
R reps, the same requests each time. A rep's every reply must complete its T tokens and resume its prefix; the replies'
token_sha256 go to BENCH/LABEL-share.json, and share_cmp.py compares them across launches. The log BENCH/LABEL.log ends
"share LABEL end" or "share LABEL STOP: why".
"""
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request

MODEL = "glm-tf"
PREFIX = 65536            # a run needs 128 shared blocks (cuda_index_share.share_min): 32,768 tokens; this is 256
B_AT = 524288             # B's first token in the list, far from A's
OWN_AT = 1048576          # grid.py's: where the streams' own tokens start in the token list, 64 apart
OWN = 32
CHUNK = 2048
WAYS = ("greedy-drafts", "seeded-drafts", "greedy-nodraft")


class Stop(Exception):
    pass


def post(base, path, body, timeout):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def body(prompt, tokens, way, i):
    b = {"model": MODEL, "prompt": prompt, "max_tokens": tokens, "ignore_eos": True, "return_token_ids": True}
    if way == "greedy-drafts":
        b["temperature"] = 0
    elif way == "seeded-drafts":
        b.update(temperature=1.0, top_p=0.95, seed=1000 + i)
    else:
        b.update(temperature=0, draft=False)
    return b


def together(base, bodies):
    gate = threading.Barrier(len(bodies))
    out = [None] * len(bodies)

    def one(i):
        try:
            gate.wait(timeout=60)
            out[i] = post(base, "/v1/completions", bodies[i], 1800)
        except Exception as e:  # noqa: BLE001 - reported in the rep
            out[i] = {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}
            gate.abort()

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(bodies))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def sha16(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def main(argv):
    base, label, bench = argv[:3]
    opt = dict(zip(argv[3::2], argv[4::2]))
    n, tokens, nreps = int(opt.get("--streams", 4)), int(opt.get("--tokens", 128)), int(opt.get("--reps", 2))
    logf = open("%s/%s.log" % (bench, label), "a")

    def log(msg):
        logf.write("%s %s\n" % (time.strftime("%F %T"), msg))
        logf.flush()

    out = {"label": label, "client": sha16(__file__), "streams": n, "tokens": tokens, "reps": [], "prefixes": [],
           "end": None}

    def save():
        with open("%s/%s-share.json.tmp" % (bench, label), "w") as f:
            json.dump(out, f)
        os.replace("%s/%s-share.json.tmp" % (bench, label), "%s/%s-share.json" % (bench, label))

    log("== share %s begin: %d streams, %d tokens, %d reps, client %s" % (label, n, tokens, nreps, out["client"]))
    try:
        path = bench + "/grid-ids.json"
        if not os.path.exists(path):
            raise Stop("no %s (grid.py makes it)" % path)
        with open(path) as f:
            ids = json.load(f)
        if len(ids) < OWN_AT + 64 * n:
            raise Stop("grid-ids.json has %d tokens, short of %d" % (len(ids), OWN_AT + 64 * n))
        out["ids"] = sha16(path)
        heads = {"A": ids[:PREFIX + 1], "B": ids[B_AT:B_AT + PREFIX + 1]}
        for name, p in heads.items():  # keep each prefix: one raw request, one token past it
            t = time.perf_counter()
            r = post(base, "/v1/completions", {"model": MODEL, "prompt": p, "max_tokens": 1, "temperature": 0,
                                               "draft": False}, 1800)
            u = r.get("usage") or {}
            step = {"prefix": name, "s": time.perf_counter() - t, "prompt_tokens": u.get("prompt_tokens"),
                    "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}
            out["prefixes"].append(step)
            save()
            log("  prefix %s: %.1f s, prompt %s, cached %s" % (name, step["s"], step["prompt_tokens"], step["cached"]))
            time.sleep(10)
        reqs = []
        for i in range(n):
            head = "AB"[i % 2]
            own = ids[OWN_AT + 64 * i:OWN_AT + 64 * i + OWN - 1]
            way = WAYS[i % len(WAYS)]
            reqs.append({"stream": i, "prefix": head, "way": way, "body": body(heads[head] + own, tokens, way, i)})
        for k in range(nreps):
            got = together(base, [q["body"] for q in reqs])
            rep = []
            why = []
            for q, r in zip(reqs, got):
                u = r.get("usage") or {}
                rt = r.get("tensorfold") or {}
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                row = {"stream": q["stream"], "prefix": q["prefix"], "way": q["way"], "error": r.get("error"),
                       "tokens": u.get("completion_tokens"), "cached": cached, "token_sha256": rt.get("token_sha256"),
                       "token_sha": rt.get("token_sha"), "drafts": rt.get("drafts"), "seed": rt.get("seed")}
                rep.append(row)
                if row["error"]:
                    why.append("stream %d: %s" % (q["stream"], row["error"]))
                elif row["tokens"] != tokens:
                    why.append("stream %d: %s tokens" % (q["stream"], row["tokens"]))
                elif not isinstance(cached, int) or cached < PREFIX - CHUNK:
                    why.append("stream %d: cached %s of a %d prefix" % (q["stream"], cached, PREFIX))
                elif not row["token_sha256"]:
                    why.append("stream %d: no token_sha256" % q["stream"])
            out["reps"].append({"rows": rep, "why": why})
            save()
            log("  rep %d: %s%s" % (k + 1, " ".join("%s%d:%s" % (r["prefix"], r["stream"], (r["token_sha256"] or "-")[:12])
                                                   for r in rep), (" -- " + "; ".join(why)) if why else ""))
            if why:
                raise Stop("rep %d: %s" % (k + 1, "; ".join(why)))
            if k and [r["token_sha256"] for r in rep] != [r["token_sha256"] for r in out["reps"][0]["rows"]]:
                raise Stop("rep %d's replies are not rep 1's" % (k + 1))
            time.sleep(10)
        out["end"] = "end"
    except Stop as e:
        out["end"] = "STOP: %s" % e
    except Exception as e:  # noqa: BLE001 - the log's last line says why
        out["end"] = "STOP: %s: %s" % (type(e).__name__, str(e)[:300])
    save()
    logf.write("share %s %s\n" % (label, out["end"]))
    logf.close()
    return 0 if out["end"] == "end" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
