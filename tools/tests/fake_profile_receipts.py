"""Receipt fixtures for the qualification checker's tests: what each producer writes, small enough to mutate.

tools/conformance.py writes ``{profile, gates, rows}``, tools/bench_concurrent.py a ``{tokens, mixed, cells}``
object, tools/bench_openai.py a list of rows and tools/bench_warm_turns.py one warm-pass object. Nothing here
measures anything: the digests come from a request key, so both arms can agree, and drafting, batching or caching
never changes them, exactly as in a real receipt. Standard library only.
"""
import hashlib
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
PROFILE = TOOLS / "conformance_profiles" / "qwen35-cuda.json"
PROFILES = TOOLS / "conformance_profiles"
REAL_CONFORMANCE = Path(__file__).resolve().parent / "fixtures" / "evidence" / "glm53-conformance.json"
OLD_CONCURRENT = Path(__file__).resolve().parent / "fixtures" / "receipt-concurrent-857b11bb8.json"
META = {"family": "qwen3_5", "backend": "cuda", "checkpoint": "Org/Model@rev", "switch": "TF_QWEN_KV_PAGES=256"}
GATES = ("drafted == plain", "repeat == first", "concurrent == solo", "resumed == fresh")


def sha(key) -> str:
    """A full digest for one request, so both arms of a receipt can agree."""
    return hashlib.sha256(repr(key).encode()).hexdigest()


def conformance_receipt(family="qwen3_5 on CUDA", checkpoint="a public checkpoint Org/Model@rev",
                        levels=(1, 2, 4, 8), prompts=("poem", "copy"), modes=("greedy", "sampled"), turns=3,
                        plant=None, gates=GATES, peaks=(2, 2, 4, 8)):
    """A conformance.py receipt: one row per prompt, mode, draft setting and level, with overlap and cached turns."""
    rows = []
    for name in (*prompts, "long"):
        for mode in modes:
            for draft in (True, False):  # drafting changes no token, so both settings carry one digest
                key = [name, mode, draft]
                rows.append({"kind": "solo", "key": key, "status": 200, "sha": sha((name, mode)), "prompt": 9,
                             "cached": 0, "tokens": 8, "accepted": 2 if draft else 0, "drafted": 3 if draft else 0})
    for level in levels:
        for mode in modes:
            for draft in (True, False):
                for i in range(level):
                    key = [prompts[i % len(prompts)], mode, draft]
                    rows.append({"kind": f"concurrent{level}", "key": key, "status": 200,
                                 "sha": sha((key[0], mode)), "prompt": 9, "cached": 0, "tokens": 8, "accepted": 2,
                                 "drafted": 3})
    for mode in modes:
        for draft in (True, False):
            for name in (*prompts, "long"):
                key = [name, mode, draft]
                rows.append({"kind": "mixed", "key": key, "status": 200, "sha": sha((name, mode)), "tokens": 8})
    rows.append({"kind": "overlap", "peaks": list(peaks)})
    for mode in modes:
        for turn in range(turns):
            key = [mode, turn]
            rows.append({"kind": "fresh", "key": key, "status": 200, "sha": sha(key), "cached": 0, "tokens": 8})
            rows.append({"kind": "resumed", "key": key, "status": 200, "sha": sha(key), "tokens": 8,
                         "cached": 0 if turn == 0 else 4096})
    profile = {"name": "qwen35-cuda", "family": family, "checkpoint": checkpoint, "tokens": 8, "seed": 7,
               "levels": list(levels), "ignore_eos": True, "prompts": dict.fromkeys(prompts, "p"),
               "conversation": ["a", "b", "c"], "sampled": {"temperature": 0.8}}
    return {"profile": profile, "plant": plant, "stream": False, "servers": [], "rows": rows,
            "gates": [{"gate": name, "passed": name in gates, "counts": {}, "line": "ok"} for name in GATES]}


def concurrent_receipt(prompts=("code", "chat"), levels=(1, 2, 4, 8), tokens=8, tps=100.0):
    """A bench_concurrent.py receipt: cells, repetitions, per-stream evidence and the alone/serial comparisons."""
    cells = []
    for prompt in prompts:
        for streams in levels:
            digest = sha([prompt, streams])
            reference = {"token_sha256": digest, "complete": True, "tokens": tokens}
            compared = [{part: dict(reference) for part in ("concurrent", "alone", "serial")} for _ in range(streams)]
            rep = {"evidence": [dict(reference) for _ in range(streams)], "failed": 0, "unmeasured": 0,
                   "timing_valid": True, "overlapped": True if streams >= 2 else None,
                   "comparisons": compared}
            cells.append({"prompt": prompt, "temperature": 0.0, "streams": streams, "thinking": "not applicable",
                          "failed": 0, "unmeasured": 0, "timing_valid": True, "reps": [rep],
                          "aggregate_tps": tps * streams, "per_stream_tps": tps, "request": {"decode_tps": tps},
                          "alone": {"equal": streams, "unequal": 0, "failed": 0},
                          "serial": {"equal": streams, "unequal": 0, "failed": 0, "accepted": 2, "plain_drafted": 0}})
    return {"label": "", "tokens": tokens, "mixed": False, "cells": cells}


def solo_receipt(tps=100.0, prompts=("fibonacci-raw", "gpu-chat-no-think"), digests=None):
    """A bench_openai.py receipt: rows keyed by prompt and temperature, each with its own evidence."""
    rows = []
    for name in prompts:
        digest = (digests or {}).get(name) or sha(name)
        rows.append({"prompt": name, "temperature": 0.0, "tokens": 8, "thinking": "not applicable",
                     "decode_tps_median": tps,
                     "evidence": [{"complete": True, "tokens": 8, "token_sha256": digest}]})
    return rows


def resumed_receipt(seconds=1.0, phase="ready", qualified=True):
    """A bench_warm_turns.py receipt: a qualified warm pass with a cold first turn and a resumed continuation."""
    return {"schema_version": 1, "phase": phase, "case_id": "4k", "model": "fake", "temperature": 0,
            "continuation_prompt_tokens_tokenizer": 4097,
            "seed": 1234, "prompt_fixture_sha256": "f" * 64, "qualified": qualified,
            "assertions": {"first_turn_starts_cold": True, "continuation_cache_requirement": True},
            "first_turn": {"complete": True, "completion_tokens": 8, "cached_tokens": 0,
                           "token_sha256": sha("first"), "client_end_to_end_seconds": seconds},
            "continuation": {"complete": True, "completion_tokens": 8, "cached_tokens": 4096, "prompt_tokens": 4097,
                             "token_sha256": sha("continuation"), "client_end_to_end_seconds": seconds,
                             "client_ttft_seconds": seconds / 2}}


def clean_bundle() -> dict:
    """The receipts of a run that must pass: the same workload twice, with a faster candidate."""
    return {"stable_conformance": conformance_receipt(), "candidate_conformance": conformance_receipt(),
            "stable_concurrent": concurrent_receipt(), "candidate_concurrent": concurrent_receipt(tps=130.0)}


def full_bundle() -> dict:
    """The clean bundle plus the optional solo and warmed receipts, so one mutation reaches every rule."""
    return {**clean_bundle(), "stable_solo": solo_receipt(), "candidate_solo": solo_receipt(tps=120.0),
            "stable_resumed": resumed_receipt(), "candidate_resumed": resumed_receipt(0.8)}


def rows(receipts, name, kind):
    """One conformance receipt's rows of one kind."""
    return [row for row in receipts[name]["rows"] if row["kind"] == kind]


def cell(receipts, name, prompt, streams):
    """One concurrent receipt's cell."""
    return next(cell for cell in receipts[name]["cells"] if cell["prompt"] == prompt and cell["streams"] == streams)


def overlap(receipts, name):
    """One conformance receipt's overlap row."""
    return next(row for row in receipts[name]["rows"] if row["kind"] == "overlap")


# Each entry is valid JSON a fail-closed verifier must refuse with a named failure, never with a traceback.
MALFORMED = {
    "conformance receipt is a list": lambda r: r.update(stable_conformance=[1, 2]),
    "conformance profile is a list": lambda r: r.update(
        stable_conformance={"profile": [1, 2], "gates": [], "rows": []}),
    "profile name is a number": lambda r: r["stable_conformance"]["profile"].update(name=123),
    "profile family is a number": lambda r: r["candidate_conformance"]["profile"].update(family=123),
    "profile checkpoint is a number": lambda r: r["candidate_conformance"]["profile"].update(checkpoint=123),
    "overlap peaks is a number": lambda r: overlap(r, "stable_conformance").update(peaks=2),
    "evidence rows are not objects": lambda r: cell(r, "candidate_concurrent", "chat", 2)["reps"][0].update(
        evidence=[None, None]),
    "comparisons are not objects": lambda r: cell(r, "stable_concurrent", "code", 2)["reps"][0].update(
        comparisons=["oops", "oops"]),
    "cell request is a list": lambda r: cell(r, "candidate_concurrent", "code", 4).update(request=["decode_tps"]),
    "solo row tokens is a list": lambda r: r["candidate_solo"][0].update(tokens=[1]),
    "solo row thinking is an object": lambda r: r["candidate_solo"][0].update(thinking={"a": 1}),
    "resumed assertions is a list": lambda r: r["candidate_resumed"].update(assertions=["bad"], qualified=False),
    "gates are not records": lambda r: r["stable_conformance"].update(gates="oops"),
    "gate name is a list": lambda r: r["stable_conformance"]["gates"].append({"gate": ["oops"], "passed": True}),
    "conformance row is not an object": lambda r: r["stable_conformance"]["rows"].append(123),
    "concurrent cells are not objects": lambda r: r["candidate_concurrent"].update(cells=[123]),
    "cell reps is a number": lambda r: cell(r, "candidate_concurrent", "code", 2).update(reps=123, serial=None),
}
