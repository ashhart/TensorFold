"""Cross one natural prefill cut with a raw prompt and observe tail retention before comparing replies."""
from __future__ import annotations

import copy
import hashlib


LEGS = ("fresh", "repeat", "suffix", "prefix")


def validate_lengths(raw, total: int) -> list[int]:
    """A receipt preserves four nonempty ordered replies and exactly all its flat token IDs."""
    if not isinstance(raw, list) or len(raw) != len(LEGS):
        raise ValueError("raw tail receipt requires four reply lengths")
    if any(type(length) is not int or length < 1 for length in raw) or sum(raw) != total:
        raise ValueError("raw tail reply lengths do not partition token_ids")
    return list(raw)


def usage(reply: dict) -> tuple[int, int]:
    """The prompt and cached token counts a raw completion reports."""
    counts = reply["usage"]
    prompt, cached = counts["prompt_tokens"], counts["prompt_tokens_details"]["cached_tokens"]
    if type(prompt) is not int or type(cached) is not int or not 0 <= cached <= prompt:
        raise ValueError("raw tail scenario requires prompt_tokens and cached_tokens receipts")
    return prompt, cached


def text(sentences: int, first: str = "Ledger", last: str = "Close the ledger.") -> str:
    """A deterministic raw prompt; `first` edits its opening words and `last` its closing ones."""
    rows = " ".join(f"Item {i} records the value {i * 7 % 1000}." for i in range(sentences))
    return f"{first} of numbered items. {rows} {last}"


def run(send, body: dict, sentences: int, grid: int, check, witness: str | None = None) -> dict:
    """Fresh, repeat, edited-suffix and edited-prefix raw prompts; one reply carrying all four replies' ids."""
    if sentences < 1 or grid < 1:
        raise ValueError("raw tail scenario requires sentences and a positive grid")
    if witness not in (None, "tail-retained"):
        raise ValueError(f"unknown raw tail witness {witness}")

    def request(prompt: str) -> dict:
        request_body = copy.deepcopy(body)
        request_body["prompt"] = prompt
        reply = send(request_body)
        return {"reply": reply, "receipt": check(reply), "usage": usage(reply)}

    fresh = request(text(sentences))
    length, cached = fresh["usage"]
    if cached != 0:
        raise ValueError("raw tail scenario needs a fresh server: the first prompt reused cached tokens")
    if not grid + 256 <= length < 2 * grid:
        raise ValueError(f"raw prompt has {length} tokens; one natural cut needs {grid + 256} to {2 * grid - 1}: adjust sentences")
    repeat = request(text(sentences))
    if repeat["receipt"]["ids"] != fresh["receipt"]["ids"]:
        raise ValueError("a repeated raw prompt changed its reply under identical settings")
    suffix = request(text(sentences, last="Close the ledger twice."))
    prefix = request(text(sentences, first="Register"))
    if prefix["usage"][1] >= grid:
        raise ValueError("an edit before the natural cut reused a retained checkpoint")
    if witness == "tail-retained" and suffix["usage"][1] < grid:
        raise ValueError(f"edited suffix resumed at {suffix['usage'][1]} cached tokens, not at the {grid}-token natural cut")
    ids = [token for step in (fresh, repeat, suffix, prefix) for token in step["receipt"]["ids"]]
    result = copy.deepcopy(prefix["reply"])
    runtime = result["tensorfold"]
    runtime["token_ids"] = ids
    runtime["token_sha256"] = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    witnesses = [step["receipt"].get("witness") for step in (fresh, repeat, suffix, prefix)]
    runtime.pop("kernel_sha256", None)
    if all(witnesses):
        runtime["kernel_sha256"] = hashlib.sha256(",".join(witnesses).encode()).hexdigest()
    elif any(witnesses):
        raise ValueError("raw tail replies disagree on carrying a kernel output receipt")
    result["usage"]["completion_tokens"] = len(ids)
    runtime["tail_scenario"] = {
        "reply_lengths": [len(step["receipt"]["ids"]) for step in (fresh, repeat, suffix, prefix)],
        "grid": grid, "prompt_tokens": length, "repeat_cached": repeat["usage"][1],
        "suffix_cached": suffix["usage"][1], "prefix_cached": prefix["usage"][1], "witness": witness,
    }
    return result
