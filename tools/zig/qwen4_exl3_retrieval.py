"""Verify both CUDA long-context retrievals against a running Qwen4 server."""

import argparse
import json
import re
import time
from urllib.request import Request, urlopen

TARGETS = ((132_096, "SPRUCE-4162"), (1_048_064, "COBALT-7391"))
RECORDS = "".join(f"Entry {i:04d}: routine inventory complete.\n" for i in range(256))


def post(base_url, path, body, timeout):
    request = Request(base_url.rstrip("/") + path, json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=timeout)


def exact_prompt(base_url, model, target, key):
    def body(repeats, pad):
        prefix = "This archive contains municipal records.\n" + RECORDS + f"Record KESTREL has the retrieval key {key}.\n"
        question = "\nWhat is the retrieval key for record KESTREL? Return the key alone."
        return {"model": model, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": prefix + RECORDS * repeats + " oak" * pad + question}]}

    def count(payload):
        with post(base_url, "/tokenize", payload, timeout=180) as response:
            return json.load(response)["count"]

    minimum = count(body(0, 0))
    step = count(body(1, 0)) - minimum
    repeats = (target - minimum) // step
    tokens = count(body(repeats, 0))
    if tokens > target:
        repeats -= 1
        tokens = count(body(repeats, 0))
    pad = target - tokens
    for _ in range(4):
        request = body(repeats, pad)
        delta = target - count(request)
        if not delta:
            return request
        pad += delta
    raise ValueError(f"Could not construct exactly {target} tokens")


def retrieve(base_url, model, target, key):
    body = exact_prompt(base_url, model, target, key)
    body.update(temperature=0, max_tokens=32, stream=True, return_progress=True,
                stream_options={"include_usage": True})
    text = ""
    usage = {}
    finish = None
    start = time.monotonic()
    with post(base_url, "/v1/chat/completions", body, timeout=14400) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                text += choice.get("delta", {}).get("content") or ""
                finish = choice.get("finish_reason") or finish

    recovered = re.fullmatch(r"(?:\*\*)?" + re.escape(key) + r"(?:\*\*)?[.]?", text.strip()) is not None
    passed = recovered and finish == "stop" and usage.get("prompt_tokens") == target
    return {"target": target, "key": key, "reply": text, "prompt_tokens": usage.get("prompt_tokens"),
            "exact_text": text.strip() == key, "recovered": recovered, "finish": finish,
            "seconds": round(time.monotonic() - start, 3), "usage": usage, "passed": passed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("model")
    args = parser.parse_args()
    results = []
    for length, expected in TARGETS:
        result = retrieve(args.base_url, args.model, length, expected)
        print(json.dumps(result), flush=True)
        results.append(result)
    raise SystemExit(0 if all(r["passed"] for r in results) else 1)
