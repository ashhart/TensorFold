#!/usr/bin/env python3
"""Extra identity cells for pr/looped-adapter: seeded sampling (zero penalties) and a long multi-chunk prompt.

usage: client_extra.py PORT TAG OUT.json
Every request sends presence_penalty 0 and frequency_penalty 0 explicitly and thinking off.
"""
import json, sys, time, urllib.error, urllib.request

port, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"http://127.0.0.1:{port}"
mid = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]


def code_file(seed, n):
    rows = []
    for i in range(n):
        k = (i * 7919 + seed) % 1000
        rows.append(
            f"def handler_{seed}_{i}(request, store):\n"
            f"    \"\"\"Route {i}: validate the payload, look up key {k} and return a JSON reply.\"\"\"\n"
            f"    data = request.json() or {{}}\n"
            f"    if 'id' not in data:\n"
            f"        return {{'error': 'missing id', 'code': {400 + i % 7}}}\n"
            f"    item = store.get(data['id'], default={k})\n"
            f"    return {{'ok': True, 'item': item, 'route': {i}}}\n"
        )
    return "\n".join(rows)


def post(body):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return 200, json.load(urllib.request.urlopen(req, timeout=3600))
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")[:300]}


def ask(messages, n, extra=None):
    body = {"model": mid, "messages": messages, "max_tokens": n, "temperature": 0, "return_token_ids": True,
            "presence_penalty": 0.0, "frequency_penalty": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
    if extra:
        body.update(extra)
    t0 = time.time()
    code, r = post(body)
    secs = time.time() - t0
    if code != 200:
        return {"status": code, "error": r.get("error"), "token_ids": []}
    tf = r.get("tensorfold") or {}
    spec = r.get("speculative") or {}
    usage = r.get("usage") or {}
    return {"status": 200, "token_ids": tf.get("token_ids") or [], "finish": r["choices"][0].get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": tf.get("cached_tokens"), "tok_s": tf.get("tokens_per_second"),
            "ttft_s": tf.get("time_to_first_token"), "accepted": spec.get("accepted"), "drafted": spec.get("drafted"),
            "secs": round(secs, 3)}


def chat(s, u):
    return [{"role": "system", "content": s}, {"role": "user", "content": u}]


SEEDED = [
    ("You are a senior Python engineer.", "Write a Python function that parses ISO-8601 durations like P3DT4H5M into seconds, with tests."),
    ("You are a helpful assistant.", "Explain in two paragraphs how a write-ahead log keeps a database consistent after a crash."),
]
LONG = ("You are a senior Python engineer.",
        "Here is a module:\n\n" + code_file(9, 120) + "\n\nList the handlers whose error code is 403, then write one shared validation helper. Output only code.")

res = {"tag": tag, "seeded": [], "long": []}
for i, (s, u) in enumerate(SEEDED):
    for seed in (11, 12):
        r = ask(chat(s, u), 192, {"temperature": 0.8, "top_p": 0.95, "top_k": 20, "seed": seed})
        r["prompt"], r["seed"] = i, seed
        res["seeded"].append(r)
        print(f"[{tag}] seeded {i} seed {seed}: HTTP {r['status']} {r.get('completion_tokens')} tok {r.get('tok_s')} tok/s", flush=True)
for rep in range(2):
    r = ask(chat(*LONG), 128)
    res["long"].append(r)
    print(f"[{tag}] long {rep}: HTTP {r['status']} prompt {r.get('prompt_tokens')} cached {r.get('cached_tokens')} {r.get('completion_tokens')} tok", flush=True)
json.dump(res, open(out, "w"), indent=1)
