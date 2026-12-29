"""Replay the matched chat timing and qualification checks offline."""

import argparse
import hashlib
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from statistics import mean, median
from typing import Any

Json = dict[str, Any]
NAMES = {"ferry": 1040, "workshop": 1160, "libraries": 1435}
ARMS = ("base", "head", "head", "base")
ORDER = [(r, s, arm) for r in range(1, 6) for s, arm in enumerate(ARMS, 1)]
METRICS = ("ttft_ms", "first_text_ms", "last_ms", "decode_tps")
REVISIONS = {
    "base": "2e93b2582163ac4fe348412ce6fbe1809a749171",
    "head": "1f8aac3ad5ef28d3e5f92c663e7c994961e5eb6c",
}
SHA256 = re.compile("[0-9a-f]{64}")


def require(valid: bool, message: str) -> None:
    """Reject missing or incompatible evidence."""
    if not valid:
        raise ValueError(message)


def fingerprint(value: Any) -> str:
    """Hash the canonical JSON representation used in the capture."""
    wire = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(wire.encode()).hexdigest()


def reference(case: Json, name: str, length: int) -> Json:
    """Validate the frozen request and construct its expected reply evidence."""
    body = case["body"]
    reply = case["reply_ids"]
    limit = 8 if name == "warmup" else 64
    params = dict(
        model="packed-kv-study", stream=True, draft=False, ignore_eos=True,
        return_token_ids=True, temperature=0, max_tokens=limit,
        stream_options=dict(include_usage=True, tensorfold_token_stream_version=1),
    )
    expected_ids = [(reply, limit)]
    if name == "warmup":
        expected_ids.append((body["prompt"], length))
    for ids, size in expected_ids:
        require(isinstance(ids, list) and len(ids) == size
                and all(type(i) is int and 0 <= i < 248320 for i in ids),
                "invalid token IDs")
    if name == "warmup":
        params["prompt"] = body["prompt"]
        require(fingerprint(body["prompt"]) == case["input_sha256"],
                "changed warm-up input")
    else:
        messages = body["messages"]
        require(len(messages) == 1 and set(messages[0]) == {"role", "content"}
                and messages[0]["role"] == "user"
                and isinstance(messages[0]["content"], str)
                and bool(messages[0]["content"].strip()), "invalid synthetic chat")
        params.update(messages=messages,
                      chat_template_kwargs=dict(enable_thinking=False))
    require(fingerprint(body) == fingerprint(params) == case["request_sha256"]
            and case["prompt_tokens"] == length, "changed request or prompt length")
    token_hash = hashlib.sha256(",".join(map(str, reply)).encode()).hexdigest()
    require(bool(SHA256.fullmatch(case["input_sha256"]))
            and bool(SHA256.fullmatch(case["text_sha256"])), "invalid digest")
    return dict(prompt_tokens=length, cached_tokens=0, reply_tokens=limit,
                request_sha256=case["request_sha256"],
                input_sha256=case["input_sha256"],
                token_sha256=token_hash, text_sha256=case["text_sha256"])


def response(row: Json, expected: Json) -> None:
    """Require matching evidence and consistent committed-token clocks."""
    require(all(type(row[key]) is type(value) and row[key] == value
                for key, value in expected.items()), "request, cache or reply mismatch")
    for key in (*METRICS, "last_token_ms", "done_ms"):
        elapsed = row[key]
        require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed > 0,
                "invalid request timing")
    ttft = row["ttft_ms"]
    require(ttft <= row["first_text_ms"] <= row["last_ms"] <= row["done_ms"]
            and ttft < row["last_token_ms"] <= row["done_ms"], "invalid clock order")
    rate = 1000 * (row["reply_tokens"] - 1) / (row["last_token_ms"] - ttft)
    require(math.isclose(rate, row["decode_tps"], rel_tol=1e-9),
            "inconsistent decode rate")


def sample_clock(slot: Json) -> tuple[float, float]:
    """Rebuild the active slot median and check the sampling boundaries."""
    duration = slot["duration_ns"]
    clocks = slot["clocks"]
    require(type(duration) is int and duration > 0 and bool(clocks),
            "invalid slot duration")
    previous = None
    active = []
    for when, mhz, temp, mask in clocks:
        require(all(type(v) is int for v in (when, mhz, temp, mask))
                and (previous is None or previous < when) and mhz >= 0 and temp > 0
                and mask in (0, 1), "invalid sample or unexpected clock event")
        previous = when
        if 0 <= when <= duration and mhz > 0 and mask == 0:
            active.append((when, mhz))
    require(bool(active) and clocks[-1][0] >= duration, "incomplete clock sampling")
    bounds = [0, *(sample[0] for sample in active), duration]
    max_gap = max(b - a for a, b in zip(bounds, bounds[1:])) / 1e9
    require(max_gap <= 2, "active clock coverage exceeds 2 seconds")
    return median(mhz for _, mhz in active), max_gap


def effect(values: list[float], rate: bool) -> Json:
    """Calculate five round effects against the stock variation threshold."""
    gains, gaps = [], []
    for i in range(0, len(values), 4):
        b1, h1, h2, b2 = values[i:i + 4]
        base, head = mean((b1, b2)), mean((h1, h2))
        gains.append(100 * (head - base if rate else base - head) / base)
        gaps.append(100 * abs(b1 - b2) / base)
    noise = median(gaps)
    bar = max(1, noise)
    return dict(rounds_pct=gains, median_gain_pct=median(gains),
                stock_noise_pct=noise, improved=sum(g > bar for g in gains),
                regressed=sum(g < -bar for g in gains))


def compare(data: Json) -> Json:
    """Verify the export and recover the three-chat TTFT gate."""
    guard = data["guard"]
    cfg = data["settings"]
    require(data["schema"] == 1 and cfg["context"] == 4096 and cfg["lanes"] == 1
            and cfg["wide_prefill"] is True
            and cfg["clock_policy"] == "default-applications"
            and cfg["application_clock_mhz"] == 2418
            and cfg["model"] == "Qwen/Qwen4-35B-A3B-FP8"
            and cfg["checkpoint"] == "4d35041fcd017a5608bd83bb65388757919d029c"
            and cfg["device"] == "DGX Spark GB10", "wrong protocol")
    require(guard["fresh_servers_verified"] is True and guard["cache_evicted"] is True
            and guard["profiled"] is False and guard["handback_verified"] is True
            and guard["native_completions_matched"] == 80
            and guard["rendered_inputs_matched"] == 60
            and guard["handback_checks"] == 2,
            "guard or native evidence did not qualify")
    builds = data["builds"]
    require({arm: item["revision"] for arm, item in builds.items()} == REVISIONS
            and len({item["binary_sha256"] for item in builds.values()}) == 2
            and all(SHA256.fullmatch(item["binary_sha256"]) for item in builds.values()),
            "unexpected build pair")
    slots, cases = data["slots"], data["cases"]
    require([(s["round"], s["slot"], s["arm"]) for s in slots] == ORDER,
            "wrong ABBA slot matrix")
    require(set(cases) == {*NAMES, "warmup"}, "wrong case cohort")
    refs = {name: reference(cases[name], name, length)
            for name, length in {**NAMES, "warmup": 128}.items()}
    require(len({ref["request_sha256"] for ref in refs.values()}) == 4,
            "duplicate request")
    rows: dict[str, list[Json]] = {name: [] for name in NAMES}
    mhz, sampling_gaps = [], []
    for slot in slots:
        expected_bin = builds[slot["arm"]]["binary_sha256"]
        require(type(slot["oom_delta"]) is int and slot["oom_delta"] == 0
                and slot["binary_sha256"] == expected_bin, "slot did not qualify")
        response(slot["warmup"], refs["warmup"])
        require(len(slot["rows"]) == 3, "wrong case count")
        for name, row in zip(NAMES, slot["rows"]):
            response(row, refs[name])
            rows[name].append(row)
        wall_ms = sum(r["done_ms"] for r in [slot["warmup"], *slot["rows"]])
        require(wall_ms <= slot["duration_ns"] / 1e6, "impossible slot timing")
        clock, gap = sample_clock(slot)
        mhz.append(clock)
        sampling_gaps.append(gap)
    gaps = []
    for i in range(0, len(mhz), 4):
        b1, h1, h2, b2 = mhz[i:i + 4]
        gaps.append([100 * abs(h - b) / b for b in (b1, b2) for h in (h1, h2)])
    require(all(gap <= 1 for row in gaps for gap in row),
            "cross-arm clock gap exceeds 1%")
    scores = {
        name: {k: effect([r[k] for r in group], k == "decode_tps") for k in METRICS}
        for name, group in rows.items()
    }
    first = [s["ttft_ms"] for s in scores.values()]
    gain = median(t["median_gain_pct"] for t in first)
    noise = median(t["stock_noise_pct"] for t in first)
    require(gain >= 5 and gain > noise and all(t["improved"] >= 4 for t in first),
            "chat first committed-token threshold did not pass")
    require(not any(e["regressed"] >= 4 for s in scores.values() for e in s.values()),
            "a timing metric regressed")
    return dict(measured_requests=60, median_ttft_gain_pct=gain,
                median_stock_noise_pct=noise, active_median_mhz=mhz,
                cross_arm_clock_gaps_pct=gaps,
                max_active_sample_gap_s=max(sampling_gaps), cases=scores)


def distinct(pairs: list[tuple[str, Any]]) -> Json:
    """Reject duplicate JSON keys."""
    item = dict(pairs)
    require(len(item) == len(pairs), "duplicate JSON key")
    return item


def negative_fixture(data: Json) -> None:
    """Require the same replay to reject a cached observation."""
    changed = deepcopy(data)
    changed["slots"][0]["rows"][0]["cached_tokens"] = 1
    try:
        compare(changed)
    except ValueError as exc:
        require(str(exc) == "request, cache or reply mismatch",
                "unexpected fixture failure")
    else:
        raise ValueError("cached fixture was accepted")


def main() -> None:
    """Run the replay and optionally verify fail-closed behavior."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--negative-fixture", action="store_true")
    args = parser.parse_args()
    try:
        raw = args.evidence.read_bytes()
        pin = "7046417e12b5fa96336ce0dc79e142b3debb88986d2f0710692ad02e4faf14e6"
        require(hashlib.sha256(raw).hexdigest() == pin, "evidence checksum mismatch")
        data = json.loads(raw, object_pairs_hook=distinct)
        result = compare(data)
        if args.negative_fixture:
            negative_fixture(data)
            result["negative_fixture_rejected"] = True
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
