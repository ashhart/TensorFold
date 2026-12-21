"""Speed client for a running tensorfold-nemochonk server: cold prefill and single-stream greedy decode.

Usage: speed_harness.py BASE_URL TAG   (corpus_ids.json sits next to this file; prompts are [1] + corpus_ids[off:off + n - 1].)
Prefill: 2048, 8192 and 30000 tokens, two prompts each, max_tokens 1; decode: prose (400-token prompt) and code, 256 tokens,
drafting on (MTP) and off. The server runs with --prompt-cache-gib 0.
"""
import json
import os
import sys
import urllib.request
import time

BASE, TAG = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
IDS = json.load(open(os.path.join(HERE, "corpus_ids.json")))


def http(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


def stream(body):
    """(t_start, t_first, t_last, chunks, usage) of a streamed /v1/completions."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0, tf, tl, n, usage = time.time(), None, None, 0, None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            j = json.loads(line[5:].strip())
            usage = j.get("usage") or usage
            if j.get("choices") and j["choices"][0].get("text"):
                now = time.time()
                tf = tf or now
                tl = now
                n += 1
    return t0, tf, tl, n, usage


def prompt_ids(n, off):
    return [1] + IDS[off : off + n - 1]


stream({"model": "m", "prompt": prompt_ids(1024, 25000), "max_tokens": 4, "temperature": 0.0})  # warm-up, not counted
for n, off in ((2048, 1000), (8192, 12000), (30000, 40000)):
    for rep in range(2):
        o = off + rep * 70000 if off + rep * 70000 + n < len(IDS) else off
        t0, tf, tl, k, usage = stream({"model": "m", "prompt": prompt_ids(n, o), "max_tokens": 1, "temperature": 0.0})
        pt = usage["prompt_tokens"]
        print(f"PREFILL n={n} rep={rep} prompt_tokens={pt} ttft={tf - t0:.3f}s tok/s={pt / (tf - t0):.0f}", flush=True)
code = [1] + http("/v1/tokenize", {"prompt": '```python\nimport math\n\ndef sieve(n):\n    """Return all primes below n using the sieve of Eratosthenes."""\n'})["tokens"]
for name, p in (("prose", prompt_ids(400, 3000)), ("code", code)):
    for draft in (True, False):
        t0, tf, tl, k, usage = stream({"model": "m", "prompt": p, "max_tokens": 256, "temperature": 0.0, **({} if draft else {"draft": False})})
        ct = usage["completion_tokens"]
        print(f"DECODE {name} draft={draft} completion_tokens={ct} decode tok/s={(ct - 1) / (tl - tf):.1f}", flush=True)
