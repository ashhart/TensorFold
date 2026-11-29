"""Compare bias, draft and concurrent replies; record a baseline to keep one model process at a time."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import Request, urlopen
from wire import normal


def draw(url, model, prompt, bias=None, draft=False, sampled=False, drafted=None, details=None):
    body = {"model": model, "prompt": prompt, "max_tokens": 64, "seed": 1234,
            "temperature": 0.7 if sampled else 0, "top_k": 20, "top_p": 0.95,
            "draft": draft, "return_token_ids": True}
    if bias is not None:
        body["logit_bias"] = bias
    req = Request(url.rstrip("/") + "/v1/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as response:
        raw = response.read()
        value = json.loads(raw)
        if details is not None:
            reply = normal({"status": f"HTTP/1.1 {response.status} {response.reason}",
                            "headers": list(response.headers.items()), "body": raw, "interim": b""})
            reply["headers"] = [list(h) for h in reply["headers"]]
            details.append(reply)
    runtime = value["tensorfold"]
    if drafted is not None:  # a plain-only engine's equality is no draft evidence
        rounds = value.get("speculative", {}).get("drafted", 0)
        assert runtime.get("drafts") is drafted and (rounds > 0) is drafted, ("drafts", drafted, rounds)
    return runtime["token_ids"], runtime["token_sha"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--record-baseline", type=Path)
    parser.add_argument("--revision", default="")
    parser.add_argument("--candidate")
    parser.add_argument("--model", required=True)
    parser.add_argument("--require-drafts", action="store_true", help="Require actual drafted rounds on a loaded drafter")
    args = parser.parse_args()
    prompts = ["Continue: 1, 2, 3,", "Explain matrix multiplication in three sentences."]
    key = lambda prompt, sampled, draft: json.dumps([prompt, sampled, draft])
    if args.record_baseline:
        if not args.base:
            parser.error("--record-baseline needs --base")
        saved = {}
        for sampled in [False, True]:
            for prompt in prompts:
                for draft in [False, True]:
                    draw(args.base, args.model, prompt, draft=draft, sampled=sampled)
                    details = []
                    tokens = draw(args.base, args.model, prompt, draft=draft, sampled=sampled, details=details)
                    saved[key(prompt, sampled, draft)] = {"tokens": tokens, "wire": details}
        args.record_baseline.write_text(json.dumps({"model": args.model, "revision": args.revision, "cases": saved}, indent=2) + "\n")
        print("PASS baseline recorded; stop that model process before starting the candidate")
        return
    stored = json.loads(args.baseline.read_text()) if args.baseline else None
    if not args.candidate or (stored is None and not args.base):
        parser.error("give --candidate and either --baseline or --base")
    if stored is not None:
        assert stored["model"] == args.model
    def base_draw(prompt, sampled, draft=False, details=None):
        if stored is None:
            return draw(args.base, args.model, prompt, draft=draft, sampled=sampled, details=details)
        case = stored["cases"][key(prompt, sampled, draft)]
        if details is not None:
            details.extend(case["wire"])
        return tuple(case["tokens"])
    checks = 0
    for sampled in [False, True]:
        for prompt in prompts:
            base_draw(prompt, sampled)
            draw(args.candidate, args.model, prompt, sampled=sampled)
            before, after = [], []
            base = base_draw(prompt, sampled, details=before)
            plain = draw(args.candidate, args.model, prompt, sampled=sampled, details=after)
            assert before == after, ("default response bytes changed after nonce/timing normalization", sampled, prompt)
            empty = []
            assert draw(args.candidate, args.model, prompt, {}, sampled=sampled, details=empty) == plain
            assert after == empty, ("empty bias changed response bytes", sampled, prompt)
            assert plain == base, ("default token IDs/hash changed", sampled, prompt)
            assert draw(args.candidate, args.model, prompt, draft=True, sampled=sampled) == \
                base_draw(prompt, sampled, draft=True), ("default drafted tokens changed", sampled)
            assert plain[0], "test requires at least one generated token"
            # Ban the first ordinary pick, ensuring the test changes a draw in this checkpoint.
            banned = plain[0][0]
            bias = {str(banned): -100}
            solo = draw(args.candidate, args.model, prompt, bias, sampled=sampled, drafted=False)
            assert banned not in solo[0], ("banned token drawn", banned)
            drafted = draw(args.candidate, args.model, prompt, bias, draft=True, sampled=sampled, drafted=True if args.require_drafts else None)
            assert drafted == solo, ("drafted differs from serial", sampled, prompt)
            with ThreadPoolExecutor(max_workers=2) as pool:
                biased_future = pool.submit(draw, args.candidate, args.model, prompt, bias, False, sampled)
                plain_future = pool.submit(draw, args.candidate, args.model, prompts[1], None, False, sampled)
                together = biased_future.result()
                other = plain_future.result()
            assert together == solo, "concurrent biased request differs from solo"
            assert other == draw(args.candidate, args.model, prompts[1], sampled=sampled), "bias leaked across streams"
            assert draw(args.candidate, args.model, prompt, sampled=sampled) == plain, "bias changed cached prompt logits"
            checks += 1
    print(f"PASS {checks} cases: default bytes/IDs/hash, bans, requested-draft equality, concurrency and cache reuse; "
          f"actual drafted rounds required: {args.require_drafts}")


if __name__ == "__main__":
    main()
