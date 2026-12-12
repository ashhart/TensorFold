"""Profile client: 5 tasks (code-new, code-copy, prose-sum, needle, prose-copy), greedy, rep 0 warm-up + 3 measured.
usage: dwin_bench.py URL LABEL OUTDIR CODE_CORPUS PROSE_CORPUS"""
import hashlib, json, sys, time, urllib.request
URL, LABEL, OUT, CODE, PROSE = sys.argv[1:6]
code = open(CODE, errors="ignore").read()[:26000]
prose = open(PROSE, errors="ignore").read()[:30000]
import os
_I = os.path.dirname(CODE)
plant = open(_I + "/corp_plant.txt", errors="ignore").read()[92000:120600]
plant_ask = open(_I + "/plant_ask.txt").read().strip()
TASKS = [
    ("code-new", "Here is the material:\n\n" + code + "\n\nReview the code above in detail, then write one new, complete Python function in the same style."),
    ("code-copy", "Here is the material:\n\n" + code + "\n\nRewrite the last complete function of the material above verbatim, then add type hints to it."),
    ("prose-sum", "Here is the material:\n\n" + prose + "\n\nSummarize the material above in detail, section by section."),
    ("needle", "Here is the material:\n\n" + plant + "\n\n" + plant_ask),
    ("prose-copy", "Here is the material:\n\n" + prose + "\n\nQuote verbatim the first three paragraphs of the material above, and nothing else."),
]
def post(content):
    body = {"model": "m", "messages": [{"role": "user", "content": content}], "max_tokens": 256, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0, first, n_text, usage, tsha, spec = time.time(), None, 0, None, None, None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: {"): continue
            d = json.loads(line[6:])
            if d.get("usage"): usage = d["usage"]
            tf = d.get("tensorfold") or (d.get("usage") or {}).get("tensorfold") or {}
            if tf.get("token_sha256"): tsha = tf["token_sha256"]
            sp = d.get("speculative") if d.get("speculative") is not None else (d.get("usage") or {}).get("speculative")
            if sp is not None: spec = sp
            c = (d.get("choices") or [{}])[0].get("delta", {}).get("content")
            if c: first = first or time.time(); n_text += 1
    t1 = time.time(); n = (usage or {}).get("completion_tokens", 0)
    return {"prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": n, "token_sha256": tsha, "speculative": spec,
            "decode_tok_s": (n - 1) / (t1 - first) if first and t1 > first and n > 1 else None}
with open(f"{OUT}/{LABEL}.jsonl", "a") as out:
    for task, content in TASKS:
        for rep in range(4):
            r = post(content); r.update(label=LABEL, task=task, rep=rep)
            out.write(json.dumps(r) + "\n"); out.flush()
            print(LABEL, task, rep, r["prompt_tokens"], r["decode_tok_s"], (r["speculative"] or {}).get("tokens_per_round"), flush=True)
