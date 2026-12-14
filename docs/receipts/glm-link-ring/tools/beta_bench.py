"""While a server answers at BASE: beta_bench.py BASE LABEL BENCH -- the per-link ring's parity set and its rows.

Parity: one raw /v1/completions a length in PARITY (a token list out of BENCH/grid-ids.json at the length's own offset,
the same in every arm), greedy, drafts off, 32 tokens past ignore_eos, prompt_logprobs 0 (every prompt row's logprob;
this server offers no output logprobs: /v1/models says logprobs false); each reply whole into BENCH/LABEL-parity/LEN.json. A chunk is 2,048 rows in three pieces of 128-row multiples, so a tail of 375,
377, 378 or 384 rows ends on a piece of 119, 121, 122 or 128 (3, 1, 2 and 0 rows past a multiple of four), and a
prompt of 4 to 53 rows is one piece; 2,048 alone, then 2,048 plus those tails, then several chunks. On the links a
piece under 512 rows takes the all-gather: 1,300 is one chunk of 512, 512 and 276 rows (links, links, all-gather), and
3,072 and 3,348 are two chunks (2,048, then 1,024 or 1,300: the second all-gather or mixed). prompt_logprobs keeps a
prompt a chunk a step, so PAIR asks those lengths again without it, at their own offsets (one paired step when no
stream decodes; prefill_widths shows the last pass's rows) into BENCH/LABEL-parity/LENp.json.
Rows (streamed, drafts off): cold prefill of 4,096, 32,768 and 65,536 tokens (two each, max_tokens 1: the first
token's time and the engine's prefill_seconds), decode at 1 and 4 streams (1,024-token prompts of their own, 256
tokens: chunks a second from each stream's first chunk to its last), and the first token of 14-, 32- and 1,024-token
prompts (five each). Every prompt has its own offset, so nothing resumes a kept state (cached_tokens must be 0).
Writes BENCH/LABEL-beta.json; the last line of BENCH/LABEL.log is "beta LABEL end" or "beta LABEL STOP: why".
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
PARITY = [4, 6, 50, 51, 53, 375, 377, 378, 384, 1300, 2048, 2101, 2423, 2425, 2426, 3072, 3348, 8000, 33143]
PARITY_GAP = 40000        # parity prompt i starts at i * PARITY_GAP
PAIR = [3072, 3348]
PAIR_AT = 760000          # pair prompt i starts at PAIR_AT + i * 10000, past the parity prompts
ROWS_AT = 800000          # the rows' prompts start here, each past the last one's end
COLD = [4096, 32768, 65536]
SHORT = [14, 32, 1024]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def post(base, body, timeout=1800):
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def stream(base, prompt, tokens, gate=None):
    """A streamed raw completion: each text chunk's arrival (perf_counter), the usage and the tensorfold fields."""
    body = {"model": MODEL, "prompt": prompt, "max_tokens": tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True, "draft": False}
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = {"pieces": [], "usage": {}, "runtime": {}, "complete": False, "error": None, "sent": None}
    try:
        if gate is not None:
            gate.wait(timeout=60)
        out["sent"] = time.perf_counter()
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
        if gate is not None:
            gate.abort()
    return out


def cached(r):
    return ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")


def checked(r, tokens, what):
    """Why a streamed run does not count, or None."""
    if r["error"] or not r["complete"]:
        return "%s: %s" % (what, r["error"] or "incomplete")
    if (r["usage"] or {}).get("completion_tokens") != tokens:
        return "%s: %s tokens, not %d" % (what, (r["usage"] or {}).get("completion_tokens"), tokens)
    if cached(r) != 0 or isinstance(cached(r), bool):
        return "%s: %s cached tokens" % (what, cached(r))
    if (r["runtime"] or {}).get("drafts") is not False:  # grid.py's test: the reply says drafts off
        return "%s: drafts %s" % (what, (r["runtime"] or {}).get("drafts"))
    return None


def rate(r):
    p = r["pieces"]
    return (len(p) - 1) / (p[-1] - p[0]) if len(p) > 1 and p[-1] > p[0] else None


def main():
    base, label, bench = sys.argv[1], sys.argv[2], sys.argv[3]
    log = open(os.path.join(bench, label + ".log"), "a", encoding="utf-8")

    def say(text):
        log.write(text + "\n")
        log.flush()

    def stop(why):
        say("beta %s STOP: %s" % (label, why))
        sys.exit(1)

    with open(os.path.join(bench, "grid-ids.json"), encoding="utf-8") as f:
        ids = json.load(f)
    if len(ids) < ROWS_AT + 300000:
        stop("grid-ids.json holds %d tokens" % len(ids))
    out = {"label": label, "parity": [], "pair": [], "cold": [], "decode": {}, "short": [], "ids_sha": sha(ids)}
    pdir = os.path.join(bench, label + "-parity")
    os.makedirs(pdir, exist_ok=False)
    say("beta %s begin: parity %s, ids %s" % (label, PARITY, out["ids_sha"]))
    for i, n in enumerate(PARITY):
        prompt = ids[i * PARITY_GAP:i * PARITY_GAP + n]
        t0 = time.perf_counter()
        try:
            r = post(base, {"model": MODEL, "prompt": prompt, "max_tokens": 32, "temperature": 0, "ignore_eos": True,
                            "draft": False, "prompt_logprobs": 0})
        except Exception as e:  # noqa: BLE001
            stop("parity %d: %s: %s" % (n, type(e).__name__, str(e)[:200]))
        with open(os.path.join(pdir, "%d.json" % n), "w", encoding="utf-8") as f:
            json.dump(r, f)
        c = r["choices"][0]
        row = {"len": n, "s": round(time.perf_counter() - t0, 3), "token_sha": (r.get("tensorfold") or {}).get("token_sha"),
               "text_sha": sha(c.get("text")), "plp_sha": sha(c.get("prompt_logprobs")),
               "widths": (r.get("tensorfold") or {}).get("prefill_widths"),
               "plp_rows": len(c.get("prompt_logprobs") or []), "usage": r.get("usage")}
        out["parity"].append(row)
        say("parity %d: %s" % (n, json.dumps(row)))
        if c.get("prompt_logprobs") is None:
            stop("parity %d: no prompt_logprobs in the reply" % n)
        if (r.get("tensorfold") or {}).get("drafts") is not False or (r.get("usage") or {}).get("completion_tokens") != 32:
            stop("parity %d: drafts %s, %s tokens" % (n, (r.get("tensorfold") or {}).get("drafts"),
                                                      (r.get("usage") or {}).get("completion_tokens")))
    for i, n in enumerate(PAIR):
        prompt = ids[PAIR_AT + i * 10000:PAIR_AT + i * 10000 + n]
        try:
            r = post(base, {"model": MODEL, "prompt": prompt, "max_tokens": 32, "temperature": 0, "ignore_eos": True,
                            "draft": False})
        except Exception as e:  # noqa: BLE001
            stop("pair %d: %s: %s" % (n, type(e).__name__, str(e)[:200]))
        with open(os.path.join(pdir, "%dp.json" % n), "w", encoding="utf-8") as f:
            json.dump(r, f)
        tf = r.get("tensorfold") or {}
        row = {"len": n, "token_sha": tf.get("token_sha"), "text_sha": sha(r["choices"][0].get("text")),
               "widths": tf.get("prefill_widths"), "usage": r.get("usage")}
        out["pair"].append(row)
        say("pair %d: %s" % (n, json.dumps(row)))
        if tf.get("drafts") is not False or (r.get("usage") or {}).get("completion_tokens") != 32:
            stop("pair %d: drafts %s, %s tokens" % (n, tf.get("drafts"), (r.get("usage") or {}).get("completion_tokens")))
        if cached(r) != 0:
            stop("pair %d: %s cached tokens" % (n, cached(r)))
    at = ROWS_AT

    def take(n):
        nonlocal at
        p = ids[at:at + n]
        at += n + 1000
        return p

    for n in COLD:
        for rep in range(2):
            r = stream(base, take(n), 1)
            why = checked(r, 1, "cold %d rep %d" % (n, rep))
            if why:
                stop(why)
            row = {"len": n, "rep": rep, "ttft_s": r["pieces"][0] - r["sent"],
                   "prefill_s": (r["runtime"] or {}).get("prefill_seconds")}
            out["cold"].append(row)
            say("cold %s" % json.dumps(row))
    for streams in (1, 4):
        prompts = [take(1024) for _ in range(streams)]
        gate = threading.Barrier(streams)
        runs = [None] * streams

        def one(k):
            runs[k] = stream(base, prompts[k], 256, gate)

        ts = [threading.Thread(target=one, args=(k,)) for k in range(streams)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        for k, r in enumerate(runs):
            why = checked(r, 256, "decode %d stream %d" % (streams, k))
            if why:
                stop(why)
        rates = [rate(r) for r in runs]
        row = {"streams": streams, "per_stream": rates, "median": statistics.median(rates), "sum": sum(rates),
               "chunks_a_token": sum(len(r["pieces"]) for r in runs) / (256 * streams)}
        out["decode"][str(streams)] = row
        say("decode %s" % json.dumps(row))
    for n in SHORT:
        for rep in range(5):
            r = stream(base, take(n), 1)
            why = checked(r, 1, "short %d rep %d" % (n, rep))
            if why:
                stop(why)
            out["short"].append({"len": n, "rep": rep, "ttft_s": r["pieces"][0] - r["sent"]})
        say("short %d: ttft median %.4f s" % (n, statistics.median(x["ttft_s"] for x in out["short"] if x["len"] == n)))
    with open(os.path.join(bench, label + "-beta.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    say("beta %s end" % label)


if __name__ == "__main__":
    main()
