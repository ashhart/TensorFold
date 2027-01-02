#!/usr/bin/env python3
"""Send the decode table's groups of requests to one running server and keep one JSON line a group."""
import json
import pathlib
import subprocess
import sys
import threading
import time
import types

DOCS_AT = "295d2272fb"  # the commit whose documents the long prompts are cut from
TEXTS = {"a": ("run-guide", "vision", "living-weights", "api"),
         "b": ("kernel-contract", "forced-path-sweep", "profiles", "optimization-ledger")}
QUESTIONS = ("Explain in your own words, for someone new to the project, what this document covers and which parts "
             "matter most when running a server.",
             "Write a short review of this document: what it explains well, what a new reader would still have to ask, "
             "and what you would change first.")
TOKENS = 256
SEED = 1234


def write_prompts(tokenizer_json, out):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(tokenizer_json)

    def document(name):
        shown = subprocess.run(["git", "show", f"{DOCS_AT}:docs/{name}.md"], capture_output=True, check=True)
        return shown.stdout.decode()

    ids = {key: tokenizer.encode("\n\n".join(map(document, names))).ids for key, names in TEXTS.items()}

    def item(name, key, start, count, question):
        text = tokenizer.decode(ids[key][start:start + count])
        return {"name": name, "kind": "chat", "text_tokens": len(tokenizer.encode(text).ids),
                "prompt": f"Read this document.\n\n{text}\n\n{QUESTIONS[question]}"}

    four = [item(f"four-{i}", "ab"[i % 2], 9000 + 9000 * (i // 2) + 100 * i, 8000, i % 2) for i in range(4)]
    made = json.dumps({"four": four}, ensure_ascii=False, indent=1)
    pathlib.Path(out).write_text(made, encoding="utf-8")


def load_client(tools, release=False):
    """The checkout's bench_concurrent.py; for the release's own sampling, with top_k taken out of what it sends."""
    path = pathlib.Path(tools, "bench_concurrent.py")
    source = path.read_text(encoding="utf-8")
    if release:
        assert source.count("body.update(top_k=20, top_p=0.95)") == 1
        source = source.replace("body.update(top_k=20, top_p=0.95)", "body.update(top_p=0.95)")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    client = types.ModuleType(f"bench_{release}")
    client.__file__ = str(path)
    exec(compile(source, str(path), "exec"), client.__dict__)
    return client


def groups(short, long):
    """Every group in the order it is sent: its row, its setting (or one a stream), prompts, tokens, drafts, warm-up."""
    settings, mixed = ("greedy", "top_k 20", "release"), ["greedy", "top_k 20"] * 2
    yield "warm", "greedy", short[:1], [TOKENS], True, True
    yield "warm", "top_k 20", short[:4], [TOKENS] * 4, True, True
    for i in range(0, 16, 2):
        yield "short 1 greedy", "greedy", [short[i]], [TOKENS], True, False
    for _ in range(2):
        for i in range(0, 16, 4):
            yield "short 1 top_k 20", "top_k 20", [short[i]], [TOKENS], True, False
    for streams in (2, 4):
        for i in range(0, 16, streams):
            for setting in settings:
                yield f"short {streams} {setting}", setting, short[i:i + streams], [TOKENS] * streams, True, False
            if streams == 4:
                yield "short 4 mixed", mixed, short[i:i + 4], [TOKENS] * 4, True, False
    for i in (0, 8):
        for setting in ("greedy", "release"):
            yield f"short 4 {setting}, no draft", setting, short[i:i + 4], [TOKENS] * 4, False, False
    yield "four of 32 to 256", "greedy", short[4:8], [32, 96, 160, 256], True, False
    yield "four after 8000 greedy", "greedy", long["four"], [TOKENS] * 4, True, False


def send(clients, url, start, build, row, setting, prompts, tokens, draft, warm):
    settings = setting if isinstance(setting, list) else [setting] * len(prompts)
    gate, got = threading.Barrier(len(prompts)), [None] * len(prompts)

    def one(i):
        client, temperature = clients[settings[i]]
        got[i] = client.stream(url, "ernie55", prompts[i], tokens[i], temperature, SEED + i, draft=draft, gate=gate)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if any(r is None or r.get("error") or r["tokens"] != n or not r.get("token_sha256") for r, n in zip(got, tokens)):
        sys.exit(f"failed: {row}: {[r and (r.get('error'), r.get('tokens')) for r in got]}")
    spec = [r.get("speculative") or {} for r in got]
    return {"start": start, "build": build, "row": row, "setting": setting, "draft": draft, "warm": warm,
            "prompts": [p["name"] for p in prompts], "asked": tokens,
            "tokens": sum(tokens) - len(prompts),
            "seconds": max(r["last"] for r in got) - min(r["first"] for r in got),
            "ttft_s": [r["ttft_s"] for r in got],
            **{key: [s.get(key) for s in spec] for key in ("rounds", "drafted", "accepted")},
            "token_sha256": [r["token_sha256"] for r in got]}


def run(url, tools, prompts, out, start, build):
    top_k, release = load_client(tools), load_client(tools, release=True)
    clients = {"greedy": (top_k, 0.0), "top_k 20": (top_k, 1.0), "release": (release, 1.0)}
    short = json.loads(pathlib.Path(tools, "bench_prompts.json").read_text(encoding="utf-8"))
    long = json.loads(pathlib.Path(prompts).read_text(encoding="utf-8"))
    began = time.time()
    with open(out, "x", encoding="utf-8") as lines:
        for count, group in enumerate(groups(short, long), 1):
            lines.write(json.dumps(send(clients, url, int(start), build, *group), separators=(",", ":")) + "\n")
            lines.flush()
    print(f"{count} groups in {time.time() - began:.0f} s")


if __name__ == "__main__":
    {"prompts": write_prompts, "run": run}[sys.argv[1]](*sys.argv[2:])
