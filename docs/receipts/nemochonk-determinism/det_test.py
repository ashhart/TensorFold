"""Run-to-run determinism client for a running tensorfold-nemochonk server.

Usage: det_test.py BASE_URL TAG MODE   (MODE: p2100, sens or e1short; corpus_ids.json sits next to this file.)
Raw /v1/completions on token ids (BOS = 1 first), temperature 0, "draft": false, return_token_ids.
A prompt is [1] + corpus_ids[off:off + n - 1]; the prompt lengths and offsets are listed in SPECS below.
"""
import hashlib
import json
import os
import sys
import urllib.request
from collections import Counter

if __name__ != "__main__":  # a command-line client, not a test module: pytest collects it by its name
    import pytest

    pytest.skip("command-line client, run it with BASE_URL TAG MODE", allow_module_level=True)

BASE, TAG, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
HERE = os.path.dirname(os.path.abspath(__file__))
IDS = json.load(open(os.path.join(HERE, "corpus_ids.json")))
SPECS = [(900, 60000), (1100, 12000), (1500, 2000), (2100, 33000), (2600, 45000), (3000, 20000), (4000, 52000), (1900, 64000)]


def http(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


def gen(prompt, n):
    body = {"model": "m", "prompt": prompt, "max_tokens": n, "temperature": 0.0, "return_token_ids": True, "draft": False}
    return (http("/v1/completions", body).get("tensorfold") or {}).get("token_ids") or []


def short_hash(tokens):
    return hashlib.md5(json.dumps(tokens).encode()).hexdigest()[:5]


def prompt_ids(n, off):
    return [1] + IDS[off : off + n - 1]


def hist(outs):
    c = Counter(short_hash(o) for o in outs)
    return len(c), " ".join(f"{v}x{k}" for k, v in sorted(c.items()))


if MODE == "p2100":
    outs = [gen(prompt_ids(2100, 33000), 64) for _ in range(14)]
    n, s = hist(outs)
    print(f"RESULT {TAG} p2100 x14 (64 tok, alone, draft off): distinct={n} [{s}]", flush=True)
elif MODE == "sens":
    unstable, res = 0, []
    for j, (n, off) in enumerate(SPECS):
        d, _ = hist([gen(prompt_ids(n, off), 64) for _ in range(4)])
        res.append(f"j{j}(n={n},off={off}):{d}")
        unstable += d > 1
    print(f"RESULT {TAG} sens 8 long prompts x4 (64 tok): " + " ".join(res) + f" unstable_prompts={unstable}/8", flush=True)
elif MODE == "e1short":
    # 30 prompts [1, t]; G = 80 greedy tokens decoded twice; for each R, prefill X + G[:R-2] and compare the next 16 tokens to G
    rows_list = (8, 15, 16, 17, 24, 31, 32, 33, 48, 64)
    total = bad = unstable = 0
    for j in range(30):
        x = [1, IDS[1000 + 97 * j]]
        g, g2 = gen(x, 80), gen(x, 80)
        if g != g2:
            unstable += 1
            print(f"S j={j} G_unstable", flush=True)
            continue
        for r in rows_list:
            h = gen(x + g[: r - 2], 16)
            total += 1
            if h != g[r - 2 : r + 14]:
                bad += 1
                print(f"S j={j} R={r} MISMATCH", flush=True)
    print(f"RESULT {TAG} e1short: prompts with unstable G (decode twice)={unstable}/30, prefill!=decode {bad}/{total} cells", flush=True)
