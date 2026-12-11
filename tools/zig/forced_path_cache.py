"""Exercise admitted multi-turn cache states and observe actual eviction before comparing replies."""
from __future__ import annotations

import copy


def cached(reply: dict) -> int:
    value = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
    if type(value) is not int or value < 0:
        raise ValueError("cache scenario requires a nonnegative cached_tokens receipt")
    return value


def history(prompt: str, label: str, words: int) -> list[dict]:
    messages = []
    for turn in range(6):
        messages.append({"role": "user", "content": f"{label} turn {turn}: {prompt} " + "context " * words})
        if turn < 5:
            messages.append({"role": "assistant", "content": f"Recorded context for turn {turn}."})
    return messages


def run(send, body: dict, conversations: int, words: int, check) -> dict:
    if conversations < 2 or words < 1:
        raise ValueError("cache pressure requires at least two conversations and positive history size")
    prompt = body["messages"][-1]["content"]
    target = copy.deepcopy(body)
    target["messages"] = history(prompt, "target", words)
    warm = copy.deepcopy(target)
    warm["max_tokens"] = 1

    def request(request_body):
        reply = send(request_body)
        check(reply)
        return reply

    request(warm)
    before = cached(request(warm))
    if before == 0:
        raise ValueError("cache scenario did not admit and reuse the six-turn target")
    first = None
    first_cached = 0
    admitted = 0
    for index in range(conversations):
        pressure = copy.deepcopy(warm)
        pressure["messages"] = history(prompt, f"pressure {index}", words)
        request(pressure)
        reused = cached(request(pressure))
        if reused == 0:
            raise ValueError("cache scenario did not admit a pressure conversation")
        admitted += 1
        if first is None:
            first = pressure
            first_cached = reused
    after_first = cached(request(first))
    result = request(target)
    after_target = cached(result)
    if after_first >= first_cached and after_target >= before:
        raise ValueError("cache pressure observed no evicted prefix; lower --cache-gib or increase pressure")
    result["tensorfold"]["cache_scenario"] = {
        "turns": 6, "admitted_pressure_conversations": admitted,
        "target_before": before, "target_after": after_target,
        "first_pressure_before": first_cached, "first_pressure_after": after_first,
    }
    return result
