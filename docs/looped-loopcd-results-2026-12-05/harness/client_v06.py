#!/usr/bin/env python3
"""v0.6 (presence and frequency penalties) client for one TensorFold server.

usage: client_v06.py PORT TAG OUT.json [--old] [--pair] [--cache] [--off]
  --old    a v0.5 binary: zero-penalty identity and speed only (it refuses nonzero penalties)
  --pair   also two requests at once (one penalized, one not) against their solo runs
  --cache  the prompt cache is on: penalized requests repeated warm and a two-turn conversation
  --off    TF_FLASHNEXT_PENALTIES=0: expect capabilities.penalties false and HTTP 400 for a nonzero penalty
Every identity request is greedy (temperature 0) with thinking off and sends presence_penalty and frequency_penalty
explicitly, so a server default (the card's thinking-off set) can't add one.
"""
import json, sys, threading, time, urllib.error, urllib.request

port, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]
flags = set(sys.argv[4:])
old, pair, cache, off = "--old" in flags, "--pair" in flags, "--cache" in flags, "--off" in flags
base = f"http://127.0.0.1:{port}"
models = json.load(urllib.request.urlopen(base + "/v1/models"))
mid = models["data"][0]["id"]
caps = models["data"][0].get("capabilities") or {}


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


# the v0.5 kit's identity prompts, so the zero-penalty runs compare with v0.5's
PROMPTS = [
    ("You are a senior Python engineer.", "Write a complete Flask app with a /todos REST API (list, create, update, delete) backed by SQLite, with input validation and error handling. Output only code."),
    ("You are a senior Python engineer.", "Here is a module:\n\n" + code_file(5, 30) + "\n\nRefactor it so the 30 handlers share one validation helper and one lookup helper. Output only the new code."),
    ("You are a senior frontend engineer.", "Write a single-file HTML page with inline CSS and JavaScript for a responsive landing page of a coffee shop: header, hero, menu grid, contact form with client-side validation. Output only the HTML."),
]
# each identity prompt's penalties for the penalized pass: presence alone, frequency alone, both
PENS = [(1.5, 0.0), (0.0, 0.5), (0.7, 0.3)]
SPEED = [
    ("You are a senior TypeScript engineer.", "Implement a typed LRU cache class in TypeScript with get, set, delete, has, size, and an onEvict callback, plus Jest tests covering eviction order. Output only code."),
    ("You are a senior Go engineer.", "Write a Go HTTP server with graceful shutdown, structured logging, a /healthz endpoint and a rate-limited /api/echo endpoint, plus a table-driven test. Output only code."),
]
REPEAT = ("You are a helpful assistant.", "Write the word hello 300 times, separated by single spaces. Output nothing else.")


def post(body):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return 200, json.load(urllib.request.urlopen(req, timeout=3600))
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")[:300]}


def ask(messages, n, presence=0.0, frequency=0.0, extra=None):
    body = {"model": mid, "messages": messages, "max_tokens": n, "temperature": 0, "return_token_ids": True,
            "presence_penalty": presence, "frequency_penalty": frequency, "chat_template_kwargs": {"enable_thinking": False}}
    if extra:
        body.update(extra)
    t0 = time.time()
    code, r = post(body)
    secs = time.time() - t0
    if code != 200:
        return {"status": code, "error": r.get("error"), "token_ids": [], "secs": round(secs, 3)}
    tf = r.get("tensorfold") or {}
    spec = r.get("speculative") or {}
    usage = r.get("usage") or {}
    msg = r["choices"][0]["message"]
    return {"status": 200, "token_ids": tf.get("token_ids") or [], "text": (msg.get("content") or "")[:4000],
            "finish": r["choices"][0].get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"), "cached_tokens": tf.get("cached_tokens"),
            "ttft_s": tf.get("time_to_first_token"), "tok_s": tf.get("tokens_per_second"),
            "accepted": spec.get("accepted"), "drafted": spec.get("drafted"), "secs": round(secs, 3)}


def chat(s, u):
    return [{"role": "system", "content": s}, {"role": "user", "content": u}]


def log(kind, i, r):
    if r["status"] != 200:
        print(f"[{tag}] {kind} {i}: HTTP {r['status']} {r.get('error')}", flush=True)
    else:
        print(f"[{tag}] {kind} {i}: {r['completion_tokens']} tok, {r['tok_s']} tok/s, accepted {r['accepted']}/{r['drafted']}, finish {r['finish']}", flush=True)


res = {"tag": tag, "capabilities": caps, "identity": [], "penalized": [], "speed": [], "speed_pen": [], "repeat": None,
       "repeat_pen": None, "sampled": [], "grammar": None, "pair": None, "cache": None, "refused": None}
print(f"[{tag}] capabilities.penalties = {caps.get('penalties')}", flush=True)
ask(chat("You are terse.", "Say ok."), 4)  # warm-up (graphs are captured on a slot's second run)

for i, (s, u) in enumerate(PROMPTS):
    r = ask(chat(s, u), 256)
    res["identity"].append(r)
    log("identity", i, r)
for i, (s, u) in enumerate(SPEED):
    r = ask(chat(s, u), 512)
    res["speed"].append(r)
    log("speed", i, r)

if off:
    r = ask(chat(*PROMPTS[0]), 16, presence=1.5)
    res["refused"] = r
    print(f"[{tag}] presence_penalty 1.5 with TF_FLASHNEXT_PENALTIES=0: HTTP {r['status']}", flush=True)

if not old and not off:
    for i, ((s, u), (p, f)) in enumerate(zip(PROMPTS, PENS)):
        r = ask(chat(s, u), 256, p, f)
        res["penalized"].append(r)
        log(f"penalized p={p} f={f}", i, r)
    for i, (s, u) in enumerate(SPEED):
        r = ask(chat(s, u), 512, 1.5, 0.0)
        res["speed_pen"].append(r)
        log("speed presence 1.5", i, r)
    res["repeat"] = ask(chat(*REPEAT), 512)
    log("repeat (no penalty)", 0, res["repeat"])
    res["repeat_pen"] = ask(chat(*REPEAT), 512, 0.0, 1.0)
    log("repeat (frequency 1.0)", 0, res["repeat_pen"])
    # sampled draws are keyed by seed and position: MTP and no-draft should agree here too
    for i, (p, f) in enumerate([(1.5, 0.0), (0.5, 0.5)]):
        r = ask(chat(*PROMPTS[0]), 192, p, f, {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 1234 + i})
        res["sampled"].append(r)
        log(f"sampled p={p} f={f}", i, r)
    # grammar masks with penalties: a JSON object must still come back and parse
    g = ask(chat("You are a helpful assistant.", "Give a JSON object describing three fruits with name, color and price fields, as {\"fruits\": [...]}."), 256,
            1.5, 0.5, {"response_format": {"type": "json_object"}})
    try:
        json.loads(g.get("text") or "")
        g["json_ok"] = True
    except Exception:
        g["json_ok"] = False
    res["grammar"] = g
    print(f"[{tag}] grammar + penalties: HTTP {g['status']}, JSON parses {g['json_ok']}, finish {g.get('finish')}", flush=True)

if pair and not off:
    got = [None, None]
    penal = [(0.0, 0.0), (0.0, 0.0)] if old else [PENS[0], (0.0, 0.0)]

    def go(k):
        got[k] = ask(chat(*PROMPTS[k]), 256, *penal[k])

    th = [threading.Thread(target=go, args=(k,)) for k in (0, 1)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    res["pair"] = {"penalties": penal, "runs": got}
    alone = [res["penalized"][0] if not old else res["identity"][0], res["identity"][1]]
    for k in (0, 1):
        print(f"[{tag}] pair {k} (penalties {penal[k]}): == alone {got[k]['token_ids'] == alone[k]['token_ids']}, {got[k].get('tok_s')} tok/s", flush=True)

if cache and not old and not off:
    c = {"repeat": [], "turns": []}
    for i in (0, 1):  # the same penalized request twice: the second starts from a kept prompt state
        r = ask(chat(*PROMPTS[0]), 256, *PENS[0])
        c["repeat"].append(r)
        log("cache repeat", i, r)
    msgs = chat(*PROMPTS[1])
    for turn in range(2):
        r = ask(msgs, 192, *PENS[1])
        c["turns"].append(r)
        log("cache turn", turn, r)
        msgs = msgs + [{"role": "assistant", "content": r.get("text") or ""}, {"role": "user", "content": "Now add type hints and docstrings to it. Output only code."}]
    res["cache"] = c

json.dump(res, open(out, "w"), indent=1)
