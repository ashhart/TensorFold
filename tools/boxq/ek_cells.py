"""Campaign EK cells: drive one running native server with pinned token-ID prompts and write one JSON row per stream.

Each request streams with ``tensorfold_token_stream_version`` 1, so every committed token batch arrives with its offset
and arrival time; token gaps, TTFT and the exact output IDs come from those batches. Rows go to a JSONL file that
``ek_parse.py`` summarises and gates. Standard library only; run from any directory.

  ek_cells.py pin    --base URL --contexts 4096,32768 --out prompts.json
  ek_cells.py batch  --base URL --model M --prompts P --context 4096 --batch 8 --sampler greedy --draft on --out R
  ek_cells.py admit  --base URL --model M --prompts P --context 32768 --out R      (3 live decodes, then a cold 16K)
  ek_cells.py gate   --base URL --model M --prompts P --context 4096 --label solo-plain --out R
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ek_prompts  # noqa: E402

SEED = 1210
SAMPLERS = {"greedy": {"temperature": 0.0}, "seeded": {"temperature": 0.7, "top_p": 0.95, "top_k": 20}}


def body(model: str, ids: list[int], tokens: int, sampler: str, seed: int, draft: bool, logprobs: int = 0) -> dict:
    out = {"model": model, "prompt": ids, "max_tokens": tokens, "ignore_eos": True, "stream": True,
           "return_token_ids": True, **SAMPLERS[sampler],
           "stream_options": {"include_usage": True, "tensorfold_token_stream_version": 1}}
    if sampler != "greedy":
        out["seed"] = seed
    if not draft:
        out["draft"] = False
    if logprobs:
        out["logprobs"] = logprobs
    return out


def read_stream(lines, clock=time.perf_counter) -> dict:
    """Token batches (arrival, offset, ids), final runtime blocks and per-position top logprobs of one SSE reply."""
    got = {"batches": [], "usage": {}, "tensorfold": {}, "speculative": {}, "top_logprobs": [], "text": "", "error": None, "done": False}
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        now = clock()
        data = line[5:].strip()
        if data == "[DONE]":
            got["done"] = True
            break
        chunk = json.loads(data)
        if "error" in chunk:
            got["error"] = str(chunk["error"])[:200]
            break
        if chunk.get("object") == "tensorfold.token.chunk":
            got["batches"].append([now, chunk["offset"], list(chunk["token_ids"])])
            continue
        got["usage"] = chunk.get("usage") or got["usage"]
        got["tensorfold"] = chunk.get("tensorfold") or got["tensorfold"]
        got["speculative"] = chunk.get("speculative") or got["speculative"]
        for choice in chunk.get("choices") or []:
            got["text"] += choice.get("text") or ""
            top = (choice.get("logprobs") or {}).get("top_logprobs") or []
            got["top_logprobs"].extend(top)
    return got


def request(base: str, payload: dict, gate: threading.Barrier | None = None, timeout: float = 3600) -> dict:
    """One streamed completion; failures come back as a row with ``error`` set, never as an exception."""
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    sent = None
    try:
        if gate is not None:
            gate.wait(timeout=60)
        sent = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            got = read_stream(resp)
    except Exception as exc:  # noqa: BLE001 - a failed request is a reported row
        if gate is not None:
            gate.abort()
        got = {"batches": [], "usage": {}, "tensorfold": {}, "speculative": {}, "top_logprobs": [],
               "text": "", "error": type(exc).__name__, "done": False}
    got["sent"] = sent
    return got


def row(cell: dict, stream: int, prompt: str, got: dict) -> dict:
    """The JSONL row: identity, timing anchors and the exact committed token IDs."""
    ids = [t for _, _, batch in got["batches"] for t in batch]
    final = got["tensorfold"].get("token_ids")
    return {**cell, "stream": stream, "prompt": prompt, "sent": got["sent"], "error": got["error"], "done": got["done"],
            "batches": [[at, off, len(b)] for at, off, b in got["batches"]], "token_ids": ids,
            "final_ids_match": final == ids if isinstance(final, list) else None,
            "usage": got["usage"], "speculative": got["speculative"],
            "runtime": {k: got["tensorfold"].get(k) for k in ("prefill_seconds", "time_to_first_token", "seconds",
                                                               "tokens_per_second", "drafts", "token_sha256")},
            "top_logprobs": got["top_logprobs"][:64], "text_tail": got["text"][-400:]}


def together(base: str, payloads: list[dict], stagger: float = 0.0) -> list[dict]:
    """Start every payload at once (behind a barrier) or ``stagger`` seconds apart; one result per payload."""
    gate = threading.Barrier(len(payloads)) if not stagger and len(payloads) > 1 else None
    out = [None] * len(payloads)

    def run(i):
        if stagger:
            time.sleep(i * stagger)
        out[i] = request(base, payloads[i], gate)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(payloads))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def write(path: str, rows: list[dict]) -> None:
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def batch_cell(a, doc: dict) -> list[dict]:
    """B streams at once over the three cold kinds in turn; stream i uses seed SEED + i when sampled."""
    names = [f"{ek_prompts.KINDS[i % 3]}-{a.context}" for i in range(a.batch)]
    gen = doc["generate"]
    payloads = [body(a.model, doc["prompts"][n]["ids"], gen, a.sampler, SEED + i, a.draft == "on") for i, n in enumerate(names)]
    cell = {"cell": "batch", "label": a.label, "batch": a.batch, "context": a.context, "sampler": a.sampler, "draft": a.draft}
    return [row(cell, i, n, got) for i, (n, got) in enumerate(zip(names, together(a.base, payloads)))]


def admit_cell(a, doc: dict) -> list[dict]:
    """Three live decodes; ``--warm`` seconds after they start a cold 16K prompt arrives (server context >= 32K)."""
    gen = doc["generate"]
    names = [f"{k}-4096" for k in ek_prompts.KINDS]  # short prompts with 4x the reply keep three streams decoding
    live =[body(a.model, doc["prompts"][n]["ids"], gen * 4, "greedy", SEED, a.draft == "on") for n in names]
    late_name = next(n for n in doc["prompts"] if n.startswith("admit-"))
    late = body(a.model, doc["prompts"][late_name]["ids"], gen, "greedy", SEED, a.draft == "on")
    results: list = [None] * 4
    threads = [threading.Thread(target=lambda i=i: results.__setitem__(i, request(a.base, live[i]))) for i in range(3)]
    for t in threads:
        t.start()
    time.sleep(a.warm)
    admitted = time.perf_counter()
    results[3] = request(a.base, late)
    for t in threads:
        t.join()
    cell = {"cell": "admit", "label": a.label, "batch": 4, "context": a.context, "sampler": "greedy", "draft": a.draft,
            "admitted_at": admitted}
    return [row(cell, i, n, got) for i, (n, got) in enumerate(zip([*names, late_name], results))]


def gate_cell(a, doc: dict) -> list[dict]:
    """Exactness probes, one at a time: a greedy and a seeded stream per kind, recall, the tool call and a resumed turn."""
    gen, out = doc["generate"], []
    cell = {"cell": "gate", "label": a.label, "batch": a.batch, "context": a.context, "draft": a.draft}
    probes = [(f"{k}-{a.context}", s) for k in (*ek_prompts.KINDS, "recall") for s in ("greedy", "seeded")]
    for name, sampler in probes:
        payloads = [body(a.model, doc["prompts"][name]["ids"], gen, sampler, SEED, a.draft == "on")]
        # a batched gate fills the other lanes with the next kinds so the probe shares its rounds
        for j in range(1, a.batch):
            other = f"{ek_prompts.KINDS[j % 3]}-{a.context}"
            payloads.append(body(a.model, doc["prompts"][other]["ids"], gen, "greedy", SEED, a.draft == "on"))
        got = together(a.base, payloads)[0]
        out.append(row({**cell, "sampler": sampler}, 0, name, got))
    tool = body(a.model, doc["prompts"]["tool"]["ids"], 48, "greedy", SEED, a.draft == "on", logprobs=5)
    out.append(row({**cell, "sampler": "greedy"}, 0, "tool", request(a.base, tool)))
    first = out[0]
    if first["token_ids"]:
        resumed = doc["prompts"][first["prompt"]]["ids"] + first["token_ids"][: gen // 2]
        again = request(a.base, body(a.model, resumed, gen - gen // 2, "greedy", SEED, a.draft == "on"))
        out.append(row({**cell, "sampler": "greedy", "resumed_from": first["prompt"]}, 0, f"resumed-{a.context}", again))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("pin", "batch", "admit", "gate"))
    p.add_argument("--base", required=True)
    p.add_argument("--model", default="ek")
    p.add_argument("--prompts")
    p.add_argument("--contexts", default="4096,32768,65536,131072")
    p.add_argument("--generate", type=int, default=256)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--sampler", choices=tuple(SAMPLERS), default="greedy")
    p.add_argument("--draft", choices=("on", "off"), default="off")
    p.add_argument("--label", default="")
    p.add_argument("--warm", type=float, default=3.0, help="admit: seconds of live decode before the cold prompt")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.mode == "pin":
        doc = ek_prompts.pin(a.base, [int(c) for c in a.contexts.split(",")], a.generate)
        Path(a.out).write_text(json.dumps(doc) + "\n")
        return 0
    doc = ek_prompts.load(a.prompts)
    rows = {"batch": batch_cell, "admit": admit_cell, "gate": gate_cell}[a.mode](a, doc)
    write(a.out, rows)
    return 0 if all(r["done"] and not r["error"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
