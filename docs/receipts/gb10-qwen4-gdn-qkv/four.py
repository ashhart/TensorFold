"""Recompute four-stream rates for both adjacent pairs of the mirrored run."""

import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import median

DIGEST = "44349b3d314d0b823c1dcebfcca038bffcc8ab491b184a399a7d88e4a81a1864"
CASES = (("code", 0), ("chat", 0), ("code", 1), ("chat", 1))


def require(condition: bool, label: str) -> None:
    """Reject an invalid observation even under optimized Python."""
    if not condition:
        raise ValueError(label)


def rates(sample: dict) -> tuple[float, float]:
    """Use the full span of token events and the full client elapsed time."""
    starts = sample["start_c"]
    require(len(starts) == 2 and set(starts) <= {53, 54}, "starting temperature")
    require(0 <= sample["age_s"] <= 0.5, "stale temperature reading")
    require(0 < sample["max_gap_s"] <= 2 and sample["sm_mhz"] > 0, "active clocks")
    times = sample["intervals_s"]
    require(len(times) == 4, "lane count")
    for start, first, last, end in times:
        require(0 <= start <= first < last <= end and math.isfinite(end), "interval order")
    starts, firsts, lasts, ends = zip(*times)
    overlap = min(lasts) - max(firsts)
    require(overlap > 0 and math.isclose(overlap, sample["overlap_s"]), "four-way overlap")
    decode = 4 * 255 / (max(lasts) - min(firsts))
    overall = 4 * 256 / (max(ends) - min(starts))
    require(math.isclose(decode, sample["decode_tps"]), "decode rate")
    require(math.isclose(overall, sample["overall_tps"]), "elapsed rate")
    return decode, overall


def check(case: int, slots: list[dict]) -> float:
    """Compare the active SM clock medians across all corresponding batches."""
    prompt, temp = CASES[case]
    groups = [slot["cases"][case] for slot in slots]
    for group in groups:
        require((group["prompt"], group["temperature"]) == (prompt, temp), "case order")
        require(len(group["reps"]) == 3, "repetitions")
    gaps = []
    for rep in range(3):
        rows = [group["reps"][rep] for group in groups]
        hashes = rows[0]["fingerprints"]
        require(len(hashes) == 4, "fingerprints")
        for length, tokens, output in hashes:
            require(length == (14 if prompt == "code" else 42), "prompt length")
            require(len(bytes.fromhex(tokens)) == len(bytes.fromhex(output)) == 32, "digest")
        for i in (0, 3):
            for j in (1, 2):
                gaps.append(abs(rows[j]["sm_mhz"] / rows[i]["sm_mhz"] - 1))
    require(max(gaps) <= 0.01, "clock difference")
    return 100 * max(gaps)


def main() -> None:
    """Print the stock spread and both orders of the mirrored comparison."""
    data = Path(__file__).with_name("four.json").read_bytes()
    require(sha256(data).hexdigest() == DIGEST, "unexpected recording")
    windows = json.loads(data)
    slots = windows["forward"] + windows["reverse"]
    require(len(windows["forward"]) == len(windows["reverse"]) == 2, "window sizes")
    require([s["build"] for s in slots] == ["stock", "candidate", "candidate", "stock"], "order")
    require(all(len(s["cases"]) == 4 for s in slots), "case count")
    losses = [0, 0]
    for i, (prompt, temp) in enumerate(CASES):
        gap = check(i, slots)
        print(f"{prompt} T={temp}   max SM gap {gap:.3f}%")
        measures = [[rates(r) for r in s["cases"][i]["reps"]] for s in slots]
        for j, key in enumerate(("decode", "elapsed")):
            a, b, c, d = [median(point[j] for point in group) for group in measures]
            print(f"  {key} forward {a:.3f} to {b:.3f} tokens/s {100*(b/a-1):+.3f}%")
            print(f"  {key} reverse {d:.3f} to {c:.3f} tokens/s {100*(c/d-1):+.3f}%")
            print(f"  {key} both {100*((b+c)/(a+d)-1):+.3f}% "
                  f"stock spread {200*abs(a-d)/(a+d):.3f}%")
            for base, head in ((0, 1), (3, 2)):
                losses[j] += sum(h[j] < s[j] for s, h in zip(measures[base], measures[head]))
    print(f"Slower paired quartets out of 24   decode {losses[0]}   elapsed {losses[1]}")


if __name__ == "__main__":
    main()
