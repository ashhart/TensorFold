"""Compare serial and overlapping raw-logprob streams from a running Qwen4 FP8 server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from threading import Barrier
import time
import urllib.request

PROMPTS = (
    "List the integers from 1 to 100.",
    "Describe a meadow after a spring rain.",
    "Write a small Python function that adds two integers.",
    "Explain the difference between a violin and a cello.",
)


def run(url, model, prompt, sampled, top):
    payload = dict(model=model, messages=[dict(role="user", content=prompt)], stream=True,
                   max_tokens=24, draft=False, stream_options={"include_usage": True},
                   chat_template_kwargs={"enable_thinking": False})
    payload.update(dict(temperature=0.9, top_k=20, seed=17) if sampled else dict(temperature=0))
    if top is not None:
        payload.update(logprobs=True, top_logprobs=top)
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    rows, text, times = [], [], []
    usage, runtime, done = {}, {}, False
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if line.strip() == b"data: [DONE]":
                done = True
            if not line.startswith(b"data: {"):
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            runtime.update(chunk.get("tensorfold") or {})
            for choice in chunk.get("choices", []):
                tokens = (choice.get("logprobs") or {}).get("content") or []
                rows.extend(tokens)
                delta = choice.get("delta") or {}
                if tokens or delta.get("content"):
                    times.append(time.monotonic())
                text.append(delta.get("content") or "")
    sha = (runtime or usage.get("tensorfold", {})).get("token_sha256")
    assert done and sha and times and usage["completion_tokens"] > 0
    assert len(rows) == (usage["completion_tokens"] if top is not None else 0)
    for row in rows:
        prob = row["logprob"]
        tops = row["top_logprobs"]
        assert math.isfinite(prob) and prob <= 0 and len(tops) == top
        scores = [item["logprob"] for item in tops]
        assert scores == sorted(scores, reverse=True) and all(math.isfinite(v) and v <= 0 for v in scores)
        if tops:
            assert prob <= scores[0] and (sampled or prob == scores[0])
        for item in tops:
            if item["bytes"] == row["bytes"]:
                assert item["logprob"] == prob
    return dict(sha=sha, text="".join(text), rows=rows, times=times,
                cached=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cases = [(p, bool(i % 2), top) for i, (p, top) in enumerate(zip(PROMPTS, (5, 0, None, 5), strict=True))]
    serial = []
    for p, sampled, top in cases:
        plain = run(args.url, args.model, p, sampled, None)
        logged = run(args.url, args.model, p, sampled, top)
        assert (plain["sha"], plain["text"]) == (logged["sha"], logged["text"])
        serial.append(logged)
    barrier = Barrier(len(cases))
    def together(case):
        barrier.wait(timeout=30)
        return run(args.url, args.model, *case)
    with ThreadPoolExecutor(len(cases)) as pool:
        shared = list(pool.map(together, cases))
    for solo, group in zip(serial, shared, strict=True):
        assert (solo["sha"], solo["rows"], solo["text"]) == (group["sha"], group["rows"], group["text"])
    common = min(r["times"][-1] for r in shared) - max(r["times"][0] for r in shared)
    assert common > 0, "four responses must overlap"
    receipt = dict(cases=[dict(sha=r["sha"], rows=len(r["rows"]), cached=r["cached"]) for r in shared],
                   common_overlap_seconds=common)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
