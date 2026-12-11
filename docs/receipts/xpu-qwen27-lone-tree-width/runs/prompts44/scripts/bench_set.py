#!/usr/bin/env python3
"""One server, one regime: a warm-up, each prompt once, then the first prompt again (drift). One JSON line a request.
usage: bench_set.py URL LABEL OUTDIR PROMPTS.json REGIME
Env: ORDER=fwd|rev, ONLY=id,id (a subset, in file order), SAMPLED=1 (server default sampling, no temperature),
SEEDED=1 (a seed per prompt, from its id)."""
import hashlib, json, os, sys, time, urllib.request

URL, LABEL, OUT, PROMPTS, REGIME = sys.argv[1:6]
os.makedirs(OUT, exist_ok=True)
ps = [p for p in json.load(open(PROMPTS)) if p["regime"] == REGIME]
if os.environ.get("ONLY"):
    keep = os.environ["ONLY"].split(",")
    ps = [p for p in ps if p["id"] in keep]
if os.environ.get("ORDER") == "rev":
    ps = ps[::-1]
sampled = os.environ.get("SAMPLED") == "1"
seeded = os.environ.get("SEEDED") == "1"  # one fixed seed a prompt, from its id: same draws on every server


def post(content, seed=None):
    body = {"model": "m", "messages": [{"role": "user", "content": content}], "max_tokens": 256,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    if not sampled:
        body["temperature"] = 0
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, first, n_text, usage, tsha = time.time(), None, 0, None, None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: {"):
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            tf = d.get("tensorfold") or (d.get("usage") or {}).get("tensorfold") or {}
            if tf.get("token_sha256"):
                tsha = tf["token_sha256"]
            if (d.get("choices") or [{}])[0].get("delta", {}).get("content"):
                first = first or time.time()
                n_text += 1
    t1 = time.time()
    n = (usage or {}).get("completion_tokens", 0)
    return {"ok": bool(n_text and usage and tsha), "token_sha256": tsha, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "completion_tokens": n, "ttft_s": (first or t1) - t0,
            "decode_tok_s": (n - 1) / (t1 - first) if first and t1 > first and n > 1 else None}


seq = [("warmup", ps[0])] + [("measure", p) for p in ps] + [("drift", ps[0])]
failed = 0
with open(f"{OUT}/{LABEL}.jsonl", "a") as out:
    for k, (role, p) in enumerate(seq):
        r = post(p["content"], int(hashlib.sha256(p["id"].encode()).hexdigest()[:8], 16) if seeded else None)
        r.update(label=LABEL, regime=REGIME, id=p["id"], other=p["other"], role=role, request=k, sampled=sampled, seeded=seeded,
                 prompt_sha256=hashlib.sha256(p["content"].encode()).hexdigest())
        out.write(json.dumps(r) + "\n")
        out.flush()
        failed += not r["ok"]
        print(f"{LABEL} {k} {role} {p['id']}: pt={r['prompt_tokens']} n={r['completion_tokens']} "
              f"{r['decode_tok_s'] or 0:.2f} tok/s tsha={(r['token_sha256'] or 'NONE')[:16]}", flush=True)
print("FINI failed=%d" % failed, flush=True)
sys.exit(1 if failed else 0)
