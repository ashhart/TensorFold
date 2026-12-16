"""Run EK measurement cells with pinned prompts and validated stream evidence."""
import argparse
import json
import math
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ek_prompts  # noqa: E402
from ek_stream import read_stream, row_errors
from ek_campaign import oracle_requests, peer_evidence
from ek_diagnostics import WIRE_MODEL, PublicArgumentParser, diagnostic

SEED = ek_prompts.SEED
SAMPLERS = {"greedy": {"temperature": 0.0}, "seeded": {"temperature": 0.7, "top_p": 0.95, "top_k": 20}}


def _finite_number(value) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_base(base: str) -> str:
    if not isinstance(base, str) or not base or any(ord(c) <= 32 or ord(c) >= 127 for c in base):
        raise ValueError("base URL must be an http(s) origin")
    parsed = urllib.parse.urlsplit(base)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid base URL port") from exc
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment or port == 0):
        raise ValueError("base URL must be an http(s) origin without credentials, query, or fragment")
    return base.rstrip("/")


def _failed_got(error: str, expected_tokens, prompt_sha256) -> dict:
    now = time.perf_counter()
    return {"batches": [], "usage": {}, "tensorfold": {}, "speculative": {}, "top_logprobs": [],
            "text": "", "error": error, "done": False, "sent": None, "finished": now,
            "expected_tokens": expected_tokens, "prompt_sha256": prompt_sha256}


def body(model: str, ids: list[int], tokens: int, sampler: str, seed: int, draft: bool, logprobs: int = 0) -> dict:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty string")
    if not isinstance(ids, list) or not ids or not all(type(t) is int and 0 <= t <= 0xffffffff for t in ids):
        raise ValueError("prompt ids must be a nonempty list of uint32 integers")
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("tokens must be a positive integer")
    if sampler not in SAMPLERS:
        raise ValueError("unknown sampler")
    if type(seed) is not int or type(draft) is not bool or type(logprobs) is not int or logprobs < 0:
        raise ValueError("invalid sampler options")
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


def request(base: str, payload: dict, gate: threading.Barrier | None = None, timeout: float = 3600) -> dict:
    """One streamed completion; failures come back as a row with ``error`` set, never as an exception."""
    sent = None
    expected_tokens = payload.get("max_tokens") if isinstance(payload, dict) else None
    prompt_ids = payload.get("prompt") if isinstance(payload, dict) else None
    try:
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        if type(expected_tokens) is not int or expected_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if not _finite_number(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        origin = _validate_base(base)
        encoded = json.dumps(payload, allow_nan=False).encode()
        req = urllib.request.Request(origin + "/v1/completions", data=encoded,
                                     headers={"Content-Type": "application/json"})
        if gate is not None:
            gate.wait(timeout=60)
        sent = time.perf_counter()
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            got = read_stream(resp)
        if got.get("model") != WIRE_MODEL or payload.get("model") != WIRE_MODEL:
            got.update(model=None, error="changed configured wire model")
    except Exception as exc:  # noqa: BLE001 - a failed request is a reported row
        if gate is not None:
            gate.abort()
        got = {"batches": [], "usage": {}, "tensorfold": {}, "speculative": {}, "top_logprobs": [],
               "text": "", "error": diagnostic(exc, "completion request"), "done": False}
    got["sent"] = sent
    got["finished"] = time.perf_counter()
    got["expected_tokens"] = expected_tokens
    got["prompt_sha256"] = ek_prompts.digest(prompt_ids) if isinstance(prompt_ids, list) and all(
        type(t) is int and 0 <= t <= 0xffffffff for t in prompt_ids) else None
    if len([t for _, _, batch in got["batches"] for t in batch]) != expected_tokens:
        got["error"] = got["error"] or "requested completion length disagrees"
    return got


def row(cell: dict, stream: int, prompt: str, got: dict) -> dict:
    """The JSONL row: identity, timing anchors and the exact committed token IDs."""
    ids = [t for _, _, batch in got["batches"] for t in batch]
    final = got["tensorfold"].get("token_ids")
    final_match = (all(type(t) is int for t in final) and final == ids) if isinstance(final, list) else None
    return {**cell, "stream": stream, "prompt": prompt, "sent": got["sent"], "error": got["error"], "done": got["done"],
            "finished": got.get("finished"), "expected_tokens": got.get("expected_tokens"),
            "prompt_sha256": got.get("prompt_sha256"), "request_id": got.get("request_id"),
            "model": got.get("model"), "stream_version": got.get("stream_version"), "anchors": got.get("anchors", []),
            "final_token_ids": final, "batches": [[at, off, len(b)] for at, off, b in got["batches"]], "token_ids": ids,
            "final_ids_match": final_match,
            "usage": got["usage"], "speculative": got["speculative"],
            "runtime": {k: got["tensorfold"].get(k) for k in ("prefill_seconds", "time_to_first_token", "seconds",
                                                               "tokens_per_second", "drafts", "token_sha256")},
            "top_logprobs": got["top_logprobs"][:64], "text_tail": got["text"][-400:]}


def together(base: str, payloads: list[dict], stagger: float = 0.0) -> list[dict]:
    """Start every payload at once (behind a barrier) or ``stagger`` seconds apart; one result per payload."""
    if not _finite_number(stagger) or stagger < 0:
        raise ValueError("stagger must be a nonnegative finite number")
    gate = threading.Barrier(len(payloads)) if not stagger and len(payloads) > 1 else None
    out = [None] * len(payloads)

    def run(i):
        if stagger:
            time.sleep(i * float(stagger))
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
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")


def batch_cell(a, doc: dict) -> list[dict]:
    """B streams at once over the three cold kinds in turn; stream i uses seed SEED + i when sampled."""
    names = [f"{ek_prompts.KINDS[i % 3]}-{a.context}" for i in range(a.batch)]
    gen = doc["generate"]
    payloads = [body(a.model, doc["prompts"][n]["ids"], gen, a.sampler, SEED + i, a.draft == "on") for i, n in enumerate(names)]
    cell = {"cell": "batch", "label": a.label, "batch": a.batch, "context": a.context, "sampler": a.sampler, "draft": a.draft}
    return [row({**cell, "seed": SEED + i if a.sampler == "seeded" else None}, i, n, got)
            for i, (n, got) in enumerate(zip(names, together(a.base, payloads)))]


def oracle_cell(a, doc: dict) -> list[dict]:
    """One plain request at a time: the exact solo oracle of each admission or shifted-seed batch request."""
    cell, out = {"cell": "oracle", "label": a.label, "batch": a.batch, "context": a.context, "draft": a.draft}, []
    for i, (name, sampler, seed, tokens) in enumerate(oracle_requests(a.of, a.context, a.seeds, doc)):
        payload = body(a.model, doc["prompts"][name]["ids"], tokens, sampler, seed, False)
        payload["cache_salt"] = f"ek-{getattr(a, 'cell_id', a.label)}-oracle-{i}"
        out.append(row({**cell, "sampler": sampler, "seed": seed, "probe": f"oracle:{i}", "role": "oracle",
                        "peer_count": 1}, 0, name, request(a.base, payload)))
    return out


def admit_cell(a, doc: dict) -> list[dict]:
    """Three live decodes; ``--warm`` seconds after they start a cold 16K prompt arrives (server context >= 32K)."""
    if not _finite_number(a.warm) or a.warm < 0:
        raise ValueError("warm delay must be a nonnegative finite number")
    gen = doc["generate"]
    names = [f"{k}-4096" for k in ek_prompts.KINDS]  # short prompts with 4x the reply keep three streams decoding
    live = [body(a.model, doc["prompts"][n]["ids"], gen * 4, "greedy", SEED, a.draft == "on") for n in names]
    late_name = next(n for n in doc["prompts"] if n.startswith("admit-"))
    late = body(a.model, doc["prompts"][late_name]["ids"], gen, "greedy", SEED, a.draft == "on")
    results: list = [None] * 4
    threads = [threading.Thread(target=lambda i=i: results.__setitem__(i, request(a.base, live[i]))) for i in range(3)]
    for t in threads:
        t.start()
    try:
        time.sleep(float(a.warm))
        admitted = time.perf_counter()
        results[3] = request(a.base, late)
    finally:
        for t in threads:
            t.join()
    cell = {"cell": "admit", "label": a.label, "batch": 4, "context": a.context, "sampler": "greedy", "draft": a.draft,
            "admitted_at": admitted, "seed": None}
    return [row(cell, i, n, got) for i, (n, got) in enumerate(zip([*names, late_name], results))]


def gate_cell(a, doc: dict) -> list[dict]:
    """Run each fixed probe with all peers, then resume the first cold request while its state is kept."""
    gen, out = doc["generate"], []
    cell = {"cell": "gate", "label": a.label, "batch": a.batch, "context": a.context, "draft": a.draft}
    probes = [(f"{k}-{a.context}", s) for k in (*ek_prompts.KINDS, "recall") for s in ("greedy", "seeded")]
    probes.append(("tool", "greedy"))
    for name, sampler in probes:
        payloads = [body(a.model, doc["prompts"][name]["ids"], 48 if name == "tool" else gen,
                         sampler, SEED, a.draft == "on", logprobs=5 if name == "tool" else 0)]
        names = [name]
        for j in range(1, a.batch):
            other = f"{ek_prompts.KINDS[j % 3]}-{a.context}"
            names.append(other)
            payloads.append(body(a.model, doc["prompts"][other]["ids"], gen, "greedy", SEED, a.draft == "on"))
        for i, payload in enumerate(payloads):
            payload["cache_salt"] = f"ek-{getattr(a, 'cell_id', a.label)}-{name}-{sampler}-{i}"
        for i, got in enumerate(together(a.base, payloads)):
            out.append(row({**cell, "sampler": sampler if i == 0 else "greedy", "probe": f"{name}:{sampler}",
                            "seed": SEED if i == 0 and sampler == "seeded" else None,
                            "role": "probe" if i == 0 else "companion"}, i, names[i], got))
        if name == f"json-{a.context}" and sampler == "greedy":
            first = out[0]
            resume_offset = gen // 2
            source_ids = doc["prompts"][first["prompt"]]["ids"]
            if type(gen) is not int or gen < 2 or first.get("error") or len(first["token_ids"]) < resume_offset:
                again = _failed_got("initial json probe did not produce enough tokens to resume",
                                    gen - resume_offset if type(gen) is int and gen >= 2 else 0,
                                    ek_prompts.digest(source_ids))
            else:
                resumed = source_ids + first["token_ids"][:resume_offset]
                payload = body(a.model, resumed, gen - resume_offset, "greedy", SEED, a.draft == "on")
                payload["cache_salt"] = f"ek-{getattr(a, 'cell_id', a.label)}-{first['prompt']}-greedy-0"
                again = request(a.base, payload)
            out.append(row({**cell, "sampler": "greedy", "seed": None, "resumed_from": first["prompt"], "resume_offset": resume_offset,
                            "original_expected_tokens": gen,
                            "source_prompt_sha256": ek_prompts.digest(source_ids), "probe": "resumed", "role": "resumed", "peer_count": 1},
                           0, f"resumed-{a.context}", again))
    return out


def main(argv=None) -> int:
    p = PublicArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("pin", "batch", "admit", "gate", "oracle"))
    p.add_argument("--base", required=True)
    p.add_argument("--model", default=WIRE_MODEL, choices=(WIRE_MODEL,))
    p.add_argument("--prompts")
    p.add_argument("--contexts", default="4096,32768,65536,131072")
    p.add_argument("--generate", type=int, default=256)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--sampler", choices=tuple(SAMPLERS), default="greedy")
    p.add_argument("--draft", choices=("on", "off"), default="off")
    p.add_argument("--label", default="")
    p.add_argument("--of", choices=("batch", "admit"), default="batch", help="oracle: which requests to repeat alone")
    p.add_argument("--seeds", type=int, default=1, help="oracle: shifted seeds of the largest batch")
    p.add_argument("--warm", type=float, default=3.0, help="admit: seconds of live decode before the cold prompt")
    p.add_argument("--out", required=True)
    p.add_argument("--cell-id")
    a = p.parse_args(argv)
    try:
        if a.mode == "pin":
            doc = ek_prompts.pin(a.base, [int(c) for c in a.contexts.split(",")], a.generate)
            Path(a.out).write_text(json.dumps(doc) + "\n")
            return 0
        a.cell_id = a.cell_id or f"{a.label}-{a.mode}-{a.context}-{a.batch}-{a.sampler}-{a.draft}"
        doc = ek_prompts.load(a.prompts)
        rows = {"batch": batch_cell, "admit": admit_cell, "gate": gate_cell, "oracle": oracle_cell}[a.mode](a, doc)
        for r in rows:
            r["cell_id"] = a.cell_id
            r.setdefault("probe", a.mode)
            r.setdefault("role", "stream")
        write(a.out, rows)
        return 0 if rows and all(not row_errors(r) for r in rows) and not peer_evidence(rows)[0] else 1
    except Exception as exc:  # noqa: BLE001 - the CLI must not expose operator inputs
        print(diagnostic(exc, "cell input/output"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
