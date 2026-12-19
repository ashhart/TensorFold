"""Multi-turn image chats against a running native server: TTFT, cached and computed prompt tokens, replies vs fresh.

The client resends the whole history every turn, as chat clients do:

  text     the same questions with no image (the control)
  image    image A in turn 1, then text-only turns
  repeat   the image chat, then a turn that sends image A again
  changed  text opener, A opener, full A history, then the same history with B in A's place

Use different pictures of the same dimensions for changed, on a server that has not seen B. The full prompts must
have equal token counts. The text opener's length allows for template reuse without assuming an exact image boundary.
A must add and then reuse more tokens than that allowance; B must not reuse that much, even for identical replies.

Per request: prompt and cached tokens (computed = prompt - cached), time to first streamed piece, total time, the
server's prefill seconds and token hash. With --fresh-url (the same model served with --prompt-cache-gib 0), every
request is sent there too and its token hash must equal the resumed one; then each fresh reply must report 0 cached
tokens, and the text, image and repeat scenarios must each resume, on some request after their first, more tokens than
their first request did (repeat: than the image chat's first; a fresh turn may resume the template's first tokens),
or resumed == fresh compared fresh with fresh and fails by name. GET /v1/memory is recorded before and after.
Standard library only; Python 3.11+.

  python3 tools/image_cache_turns.py --url http://127.0.0.1:8080 --image a.png --image-b b.png \
      --fresh-url http://127.0.0.1:8081 --label main-qwen27 --output turns.json
"""

import argparse
import base64
import json
import mimetypes
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_auth import authorize, read_api_key  # noqa: E402
from bench_evidence import Evidence, token_equal  # noqa: E402

if sys.version_info < (3, 11):
    sys.exit("Python 3.11+ is required")

QUESTIONS = ["Describe this picture in two sentences.", "What colours stand out?", "Is there any text in it?",
             "Summarise everything you said in one sentence.", "Name one thing you are unsure about."]
REPLY = "Noted."
SCENARIO_NAMES = ("text", "image", "repeat", "changed")


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def data_url(path: Path) -> str:
    """A local picture as a data URL (PNG, JPEG or WebP)."""
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def user(text: str, image: str | None = None) -> dict:
    """A user message: the picture first when there is one, then the text."""
    if image is None:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}, {"type": "text", "text": text}]}


def ask(base: str, model: str, messages: list, tokens: int, key: str | None) -> dict:
    """One streamed greedy request; usage, runtime hashes, TTFT and total seconds."""
    body = {"model": model, "messages": messages, "max_tokens": tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    authorize(req, key)
    sent, first, usage, runtime, complete = time.perf_counter(), None, {}, {}, False
    evidence = Evidence()
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    complete = True
                    break
                chunk = json.loads(payload)
                if not isinstance(chunk, dict):
                    return {"error": "invalid_stream_chunk", "complete": False}
                if chunk.get("error") is not None:
                    return {"error": "server_stream_error", "complete": False}
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("tensorfold"), dict):
                    runtime = chunk["tensorfold"]
                choices = chunk.get("choices")
                if choices is None:
                    choices = []
                elif not isinstance(choices, list):
                    return {"error": "invalid_stream_choices", "complete": False}
                for choice in choices:
                    if not isinstance(choice, dict):
                        return {"error": "invalid_stream_choice", "complete": False}
                    evidence.add(choice)
                    delta = choice.get("delta")
                    if isinstance(delta, dict) and first is None and (delta.get("content") or delta.get("reasoning_content")):
                        first = time.perf_counter()
    except Exception as exc:  # noqa: BLE001 - a failed request is reported, not fatal
        return {"error": type(exc).__name__, "complete": False}
    done = time.perf_counter()
    out = evidence.finish(usage, runtime, complete)
    if (_nonneg_int(out["prompt_tokens"]) and _nonneg_int(out["cached_tokens"])
            and out["cached_tokens"] <= out["prompt_tokens"]):
        out["computed_tokens"] = out["prompt_tokens"] - out["cached_tokens"]
    out.update(ttft_s=None if first is None else round(first - sent, 4), elapsed_s=round(done - sent, 4),
               prefill_s=runtime.get("prefill_seconds"))
    return out


def memory(base: str, key: str | None) -> dict | None:
    """The server's memory report, unchanged (None when the route is absent)."""
    req = urllib.request.Request(base.rstrip("/") + "/v1/memory")
    authorize(req, key)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except Exception:  # noqa: BLE001 - optional evidence
        return None


def scenarios(a: str, b: str | None, turns: int) -> dict:
    """Each scenario's requests in order, each the whole conversation so far."""
    if type(turns) is not int or turns < 1:
        raise ValueError("turns must be a positive integer")
    def chat(first_image: str | None) -> list[list]:
        msgs, out = [], []
        for i in range(turns):
            msgs = msgs + ([{"role": "assistant", "content": REPLY}] if i else []) + [user(QUESTIONS[i % len(QUESTIONS)], first_image if i == 0 else None)]
            out.append(msgs)
        return out
    image = chat(a)
    out = {"text": chat(None), "image": image,
           "repeat": [image[-1] + [{"role": "assistant", "content": REPLY}, user("Here it is again: is it the same?", a)]]}
    if b:
        edited = [user(QUESTIONS[0], b), *image[-1][1:]]
        out["changed"] = [out["text"][0], image[0], image[-1], edited]
    return out


def changed_problem(rows: list[dict]) -> str | None:
    """Require observable same-image reuse and reject comparable reuse after the edit."""
    for row in rows:
        prompt, cached = row.get("prompt_tokens"), row.get("cached_tokens")
        if not (_nonneg_int(prompt) and prompt and _nonneg_int(cached) and cached <= prompt):
            return "missing or invalid prompt or cached token counts"
    text, prime, warm, edit = rows
    allowance = text["prompt_tokens"]
    if prime["prompt_tokens"] - allowance <= allowance:
        return "image A adds too few tokens to distinguish full image reuse from the text opener"
    if warm["prompt_tokens"] != edit["prompt_tokens"]:
        return "A and B have different prompt lengths; use pictures of the same dimensions"
    if warm["cached_tokens"] <= allowance:
        return f"image A did not resume beyond the text opener's {allowance} tokens"
    if edit["cached_tokens"] > allowance:
        return f"image B resumed {edit['cached_tokens']} tokens, beyond the text opener's {allowance}"
    return None


def unexercised(name: str, rows: list[dict], first: int) -> str | None:
    """Why a scenario's resumed == fresh compared nothing: a fresh reply that resumed, or no later request resumed
    more than ``first``, the cached tokens of a first turn."""
    if not rows:
        return "no turns were recorded"
    if not _nonneg_int(first):
        return "first turn cached_tokens must be a non-negative integer"
    fresh = [r.get("turn") for r in rows if not (_nonneg_int(r.get("fresh_cached_tokens")) and r["fresh_cached_tokens"] == 0)]
    if fresh:
        return f"the fresh server's replies for turns {fresh} report cached tokens other than 0 (not fresh)"
    later = rows if name == "repeat" else rows[1:]
    if name != "changed" and later and not any(_nonneg_int(r.get("cached_tokens")) and r["cached_tokens"] > first for r in later):
        return (f"no request after the first resumed more than a first turn's {first} cached tokens, so resumed == "
                "fresh compared fresh with fresh")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--fresh-url", help="the same model and flags with --prompt-cache-gib 0: the replies' reference")
    ap.add_argument("--image", required=True, type=Path, help="picture A")
    ap.add_argument("--image-b", type=Path, help="different picture of the same dimensions for the changed-image scenario")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--only", help="comma-separated scenarios (text,image,repeat,changed)")
    ap.add_argument("--label", default="")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--api-key-env", help="environment variable holding a bearer key")
    args = ap.parse_args()
    if args.turns < 1:
        ap.error("--turns must be at least 1")
    if args.tokens < 1:
        ap.error("--tokens must be at least 1")
    selected = None
    if args.only is not None:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [s for s in selected if s not in SCENARIO_NAMES]
        if not selected or unknown:
            ap.error(f"invalid --only scenarios: {unknown or args.only}")
        if "changed" in selected and not args.image_b:
            ap.error("--only changed requires --image-b")
    a = data_url(args.image)
    b = data_url(args.image_b) if args.image_b and (selected is None or "changed" in selected) else None
    if b and a.partition(",")[2] == b.partition(",")[2]:
        ap.error("--image and --image-b must contain different image bytes")
    key = read_api_key(ap, args.api_key_env)
    url = args.url.rstrip("/")
    fresh_url = args.fresh_url.rstrip("/") if args.fresh_url else None
    req = urllib.request.Request(url + "/v1/models")
    authorize(req, key)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            models_doc = json.loads(r.read())
        data = models_doc.get("data") if isinstance(models_doc, dict) else None
        model = data[0].get("id") if isinstance(data, list) and data and isinstance(data[0], dict) else None
    except (OSError, ValueError, TypeError) as exc:
        ap.error(f"failed to query /v1/models: {exc}")
    if not isinstance(model, str) or not model.strip():
        ap.error("server /v1/models returned no valid model id")
    plan = scenarios(a, b, args.turns)
    if selected is not None:
        plan = {k: v for k, v in plan.items() if k in selected}
    report = {"label": args.label, "model": model, "turns": args.turns, "tokens": args.tokens,
              "memory_before": memory(url, key), "scenarios": {}}
    failures = 0
    for name, requests in plan.items():
        rows = []
        for i, messages in enumerate(requests):
            row = {"turn": i + 1, **ask(url, model, messages, args.tokens, key)}
            if fresh_url:
                ref = ask(fresh_url, model, messages, args.tokens, key)
                row["fresh_cached_tokens"] = ref.get("cached_tokens")
                row["fresh_ttft_s"] = ref.get("ttft_s")
                row["equal_fresh"] = token_equal(ref, row)
                failures += row["equal_fresh"] is not True
            rows.append(row)
            print(f"{name:8} turn {i + 1}: prompt {row.get('prompt_tokens')} cached {row.get('cached_tokens')} "
                  f"computed {row.get('computed_tokens')} ttft {row.get('ttft_s')} s"
                  + (f" equal_fresh {row['equal_fresh']}" if 'equal_fresh' in row else "")
                  + (f" ERROR {row['error']}" if row.get("error") else ""))
            failures += bool(row.get("error")) or row.get("complete") is not True
        report["scenarios"][name] = rows
        first = (report["scenarios"].get("image") if name == "repeat" else rows) or [{}]
        first_cached = first[0].get("cached_tokens")
        problem = unexercised(name, rows, first_cached if _nonneg_int(first_cached) else 0) if fresh_url else None
        if name == "changed" and not problem:
            problem = changed_problem(rows)
        if problem:
            failures += 1
            print(f"FAIL {name}: {problem}")
    report["memory_after"] = memory(url, key)
    if args.output:
        args.output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print("PASS" if failures == 0 else f"FAIL: {failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
