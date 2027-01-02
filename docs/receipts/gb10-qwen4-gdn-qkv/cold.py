"""Verify cold-prompt controls and recompute first-output latency in both process orders."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean

PIN = "d5098eb5b1e6977e1c77110c7a71bc37fcdab51641af9afb814e1d7e8175cb8d"
LENGTHS = [2048, 8192, 9729, 32768, 65536]
ABBA = ["base", "head", "head", "base"]
BAAB = ["head", "base", "base", "head"]


def require(test: bool, message: str) -> None:
    """Reject incomplete or unqualified data even under optimized Python."""
    if not test:
        raise ValueError(message)


def clock_gap(slots: list[dict], first: bool = False) -> float:
    """Return the largest cross-build difference in active SM clock medians."""
    arms = {"base": [], "head": []}
    for slot in slots:
        source = slot["active_windows"][0] if first else slot
        value = source["median_mhz"]
        require(isfinite(value) and value > 0, "SM clock")
        arms[slot["arm"]].append(value)
    return 100 * max(abs(b/a - 1) for a in arms["base"] for b in arms["head"])


def times(slots: list[dict], length: int) -> list[float]:
    """Verify every cold reply before returning the first latency per invocation."""
    for s in slots:
        intervals = s["active_windows"]
        require(len(intervals) == (3 if length >= 32768 else 1), "active spans")
        require(all(w["samples"] > 0 and w["median_mhz"] > 0 for w in intervals), "samples")
        rows = s["rows"]
        require([r["phase"] for r in rows] == ["first", "repeated", "concurrent"], "phases")
        require(all(r["complete"] and r["cached_tokens"] == 0 and r["tokens"] == 64
                    and r["prompt_tokens"] == length and 0 < r["ttft_s"] < r["elapsed_s"]
                    and isfinite(r["elapsed_s"]) for r in rows), "cold replies")
    for key in ("token_sha256", "output_sha256"):
        digests = {r[key] for s in slots for r in s["rows"]}
        require(len(digests) == 1 and len(bytes.fromhex(digests.pop())) == 32, key)
    return [1000 * s["rows"][0]["ttft_s"] for s in slots]


def compare(slots: list[dict], length: int, label: str) -> None:
    """Print both order effects, pooled latency reduction and the observed stock range."""
    values = times(slots, length)
    stock, head = [], []
    for i in range(0, len(slots), 2):
        a, b = i, i + 1
        if slots[i]["arm"] == "head":
            a, b = b, a
        stock.append(values[a])
        head.append(values[b])
    base, candidate = mean(stock), mean(head)
    spread = 100 * (max(stock) - min(stock)) / base
    gap = max(clock_gap(slots), clock_gap(slots, first=True))
    print(f"{length} {label} {base:.2f} to {candidate:.2f} ms "
          f"saving {100*(1-candidate/base):+.3f}% stock range {spread:.3f}% "
          f"max SM gap {gap:.3f}%")
    if len(slots) == 4:
        if label == "BAAB":
            stock.reverse()
            head.reverse()
        print(f"  forward {100*(1-head[0]/stock[0]):+.3f}% "
              f"reverse {100*(1-head[1]/stock[1]):+.3f}%")
    require(gap <= 1, "active clock gap above 1%")


def main() -> None:
    """Qualify both matched blocks and check every input against the shared ID array."""
    raw = Path(__file__).with_name("cold.json").read_bytes()
    require(sha256(raw).hexdigest() == PIN, "recording")
    doc = json.loads(raw)
    ids = doc["request"]["prompt"]
    require(len(ids) == 65536 and all(type(i) is int and i >= 0 for i in ids), "token IDs")
    require(doc["inter_request_wait_s"] == {"32768": 25, "65536": 55}, "pacing")
    require([b["order"] for b in doc["blocks"]] == [ABBA, BAAB], "block order")
    for block in doc["blocks"]:
        cooling = block["cooling"]
        require(len(cooling) == 20 and {(r["slot"], r["prompt"]) for r in cooling} ==
                {(i, n) for i in range(1, 5) for n in LENGTHS}, "cooling coverage")
        require(all(len(r["temps"]) == 2 and set(r["temps"]) <= {54, 55}
                    and 0 <= r["to_wrapper_ms"] <= 500 for r in cooling), "start")
        require([v["n"] for v in block["measurements"]] == LENGTHS, "lengths")
    for i, n in enumerate(LENGTHS):
        combined = []
        for block, label in zip(doc["blocks"], ("ABBA", "BAAB")):
            entry = block["measurements"][i]
            require(sha256(json.dumps(ids[:n]).encode()).hexdigest() == entry["fixture_sha256"],
                    "input digest")
            slots = entry["slots"]
            require([s["arm"] for s in slots] == block["order"] and entry["comparable"], "slots")
            compare(slots, n, label)
            combined.extend(slots)
        compare(combined, n, "all")


if __name__ == "__main__":
    main()
