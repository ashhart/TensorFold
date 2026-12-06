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
    usage, runtime, done, models = {}, {}, False, set()
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if line.strip() == b"data: [DONE]":
                done = True
            if not line.startswith(b"data: {"):
                continue
            chunk = json.loads(line[6:])
            if chunk.get("model"):
                models.add(chunk["model"])
            usage = chunk.get("usage") or usage
            runtime.update(chunk.get("tensorfold") or {})
            for choice in chunk.get("choices", []):
                tokens = (choice.get("logprobs") or {}).get("content") or []
                rows.extend(tokens)
                delta = choice.get("delta") or {}
                if tokens or delta.get("content"):
                    times.append(time.monotonic())
                text.append(delta.get("content") or "")
    runtime = {**usage.get("tensorfold", {}), **runtime}
    sha = runtime.get("token_sha256")
    assert models == {model}, "response model must match the requested public model"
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
                cached=usage["prompt_tokens_details"]["cached_tokens"],
                request=payload, response_models=sorted(models), usage=usage, runtime=runtime)


def same(a, b, rows=True):
    keys = ("sha", "text", "rows") if rows else ("sha", "text")
    assert all(a[k] == b[k] for k in keys), "serial/shared or cache identity mismatch"


def collect(args):
    # Run once per cache setting, restarting the server between settings.
    if args.cache_gib == 0:
        fresh = run(args.url, args.model, PROMPTS[0], False, 5)
        fresh_plain = run(args.url, args.model, PROMPTS[0], False, None)
        assert fresh["cached"] == fresh_plain["cached"] == 0, "cache-disabled case must be fresh"
        same(fresh, fresh_plain, rows=False)
        cache_cases = dict(fresh_logged=fresh, fresh_plain=fresh_plain)
    else:
        long_prompt = "Summarize this numbered list: " + " ".join(
            f"Record {i}: the river flows past the village." for i in range(args.min_prefix))
        warm = run(args.url, args.model, long_prompt, False, 5)
        assert warm["usage"]["prompt_tokens"] > args.min_prefix, "prefix must exceed the cache minimum"
        retained = run(args.url, args.model, long_prompt, False, 5)
        assert retained["cached"] >= args.min_prefix > 0, "retained prefix must actually activate"
        same(warm, retained)
        cache_cases = dict(retained_warm=warm, retained=retained)
    cases = [(p, bool(i % 2), top) for i, (p, top) in enumerate(zip(PROMPTS, (5, 0, None, 5), strict=True))]
    serial = []
    for p, sampled, top in cases:
        plain = run(args.url, args.model, p, sampled, None)
        logged = run(args.url, args.model, p, sampled, top)
        same(plain, logged, rows=False)
        serial.append(logged)
    barrier = Barrier(len(cases))
    def together(case):
        barrier.wait(timeout=30)
        return run(args.url, args.model, *case)
    with ThreadPoolExecutor(len(cases)) as pool:
        shared = list(pool.map(together, cases))
    for solo, group in zip(serial, shared, strict=True):
        same(solo, group)
    common = min(r["times"][-1] for r in shared) - max(r["times"][0] for r in shared)
    assert common > 0, "four responses must overlap"
    return dict(metadata=dict(model=args.model, checkpoint=args.checkpoint, head=args.head,
                              ranks=args.ranks, cache_gib=args.cache_gib, min_prefix=args.min_prefix,
                              cache_mode="disabled" if args.cache_gib == 0 else "retained", draft=False),
                **cache_cases,
                serial=serial, shared=shared, common_overlap_seconds=common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="server endpoint with the stated cache budget")
    parser.add_argument("model", help="public served model id")
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", required=True, help="public model repository@revision")
    parser.add_argument("--head", required=True, help="public binary source commit")
    parser.add_argument("--ranks", type=int, choices=(2, 4), required=True)
    parser.add_argument("--cache-gib", type=float, default=3, help="server --prompt-cache-gib value; run with 0 and 3 in separate processes")
    parser.add_argument("--min-prefix", type=int, default=256, help="configured minimum cacheable token prefix")
    args = parser.parse_args()
    assert args.min_prefix > 0 and args.cache_gib >= 0
    receipt = collect(args)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
