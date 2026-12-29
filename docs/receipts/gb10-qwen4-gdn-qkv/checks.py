"""Check served replies and recompute one-lane decode changes on the matched servers."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

DIGEST = "35baaaa7ca6d4ac25ac87e21fb98ed665ab00876d36a5b7495319a3cb06e9aac"
CASES = (
    ("fibonacci-raw", 0, 14),
    ("gpu-chat-no-think", 0, 42),
    ("fibonacci-raw", 1, 14),
    ("gpu-chat-no-think", 1, 42),
)


def require(ok: bool, reason: str) -> None:
    """Reject incomplete evidence even with assertions disabled."""
    if not ok:
        raise ValueError(reason)


def same(*rows: dict) -> None:
    """Match ordered token IDs and both full digests."""
    for key in ("token_ids", "token_sha256", "text_sha256"):
        require(all(row[key] == rows[0][key] for row in rows), key)


def fingerprint(body: dict | list) -> str:
    """Hash a request or a token array in the same form as the recording."""
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def replies(data: dict) -> None:
    """Check reuse, salt misses, cancellation, concurrency, MTP and long replies."""
    names = ("serial", "reuse", "multi", "mtp", "long")
    require([len(data[k]) for k in names] == [19, 15, 16, 16, 5], "response counts")
    prompt = json.loads(Path(__file__).with_name("cold.json").read_bytes())["request"]["prompt"]
    require(len(prompt) == 65536 and fingerprint(prompt) == data["long_prompt_sha256"], "long IDs")
    seen = set()
    for name in names:
        for index, row in enumerate(data[name]):
            key = row["request_sha256"]
            if name == "long":
                body = dict(data["long_request"], prompt=prompt[:row["prompt_tokens"]])
            else:
                body = data["requests"][key]
                seen.add(key)
            require(fingerprint(body) == key, "request digest")
            if "prompt" in body:
                require(len(body["prompt"]) == row["prompt_tokens"], "input length")
            tokens = row["token_ids"]
            require(tokens and all(type(i) is int and i >= 0 for i in tokens), "token IDs")
            digest = sha256(",".join(map(str, tokens)).encode()).hexdigest()
            require(digest == row["token_sha256"], "token digest")
            if name == "serial" and index == 17:
                require(row["text_sha256"] is None and len(tokens) == 3, "cancelled stream")
            else:
                require(len(bytes.fromhex(row["text_sha256"])) == 32, "text digest")
    require(seen == set(data["requests"]), "unused requests")
    serial = data["serial"]
    same(serial[0], serial[-1])
    require(serial[-2]["token_ids"] == serial[0]["token_ids"][:3], "cancellation")
    for i, cut in enumerate((40, 40, 40, 40, 1537)):
        primer, hit, miss = data["reuse"][3*i:3*i+3]
        require(primer["prompt_tokens"] == hit["cached_tokens"] == cut, "cache hit")
        require(miss["cached_tokens"] == 0, "salt miss")
        same(hit, miss, serial[8+i])
    multi, mtp = data["multi"], data["mtp"]
    for i in range(8):
        same(serial[i], multi[i], multi[i+8], mtp[2*i], mtp[2*i+1])
    counts = [sum(row["proposals"][k] for row in mtp) for k in ("drafted", "accepted")]
    require(counts == [477, 280], "MTP counts")
    require({r["prompt_tokens"] for r in data["long"]} == {2048, 8192, 9729, 32768, 65536}, "lengths")
    print("66 paired core requests and 5 paired long requests checked")


def rates(cells: list[dict], identities: list[list[dict]]) -> list[float]:
    """Validate cell medians against the stock client's two-decimal per-request rates."""
    require(len(cells) == len(identities) == len(CASES), "cell count")
    values = []
    for case, cell, rows in zip(CASES, cells, identities):
        require((cell["prompt"], cell["temp"], cell["input_tokens"]) == case, "case order")
        require(cell["streams"] == 1 and len(cell["rates"]) == len(rows) == 3, "replies")
        for row in rows:
            require(row["complete"] and row["tokens"] == 256 and row["prompt_tokens"] == case[2]
                    and row["cached_tokens"] == 0, "decode completion")
            for field in ("output_sha256", "token_sha256"):
                require(len(bytes.fromhex(row[field])) == 32, "decode digest")
        require(all(isfinite(r) and r > 0 for r in cell["rates"]), "decode rates")
        require(abs(median(cell["rates"]) - cell["tps"]) <= 0.0050001, "rounded median")
        values.append(cell["tps"])
    return values


def describe(label: str, measurements: list[float]) -> None:
    """Summarise mirrored pairs, ordered as stock, candidate, candidate, stock."""
    a, b, c, d = measurements
    print(f"  {label} forward {100*(b/a-1):+.3f}% reverse {100*(c/d-1):+.3f}% "
          f"combined {100*((b+c)/(a+d)-1):+.3f}% stock spread {200*abs(a-d)/(a+d):.3f}%")


def matched(data: dict) -> list[dict]:
    """Check temperatures and active SM clocks across both process orders."""
    first, second = data["matched_decode"], data["counterbalanced"]
    order = ["base", "head", "head", "base"]
    require([s["arm"] for s in first] == order, "ABBA order")
    require([s["arm"] for s in second] == order[2:] + order[:2], "BAAB order")
    slots = first + second
    for slot in slots:
        require(len(slot["temps"]) == 2 and set(slot["temps"]) <= {54, 55}, "start temperature")
        require(0 <= slot["to_client_ms"] <= 500, "stale reading")
        require(slot["active"] > 0 and 0 < slot["max_gap_s"] <= 2, "active clocks")
    stock = [s["median_mhz"] for s in slots if s["arm"] == "base"]
    head = [s["median_mhz"] for s in slots if s["arm"] == "head"]
    require(all(isfinite(c) and c > 0 for c in stock + head), "SM clocks")
    require(max(abs(b/a - 1) for a in stock for b in head) <= 0.01, "clock gap")
    return slots


def main() -> None:
    """Show the unmatched pair separately, then both matched blocks and all starts."""
    raw = Path(__file__).with_name("checks.json").read_bytes()
    require(sha256(raw).hexdigest() == DIGEST, "recording")
    data = json.loads(raw)
    replies(data)
    slots = matched(data)
    hashes = data["decode_replies"]
    initial = [rates(data["decode"][arm], hashes) for arm in ("base", "head")]
    paired = [rates(slot["cells"], hashes) for slot in slots]
    for i, (prompt, temp, _) in enumerate(CASES):
        x, y = [row[i] for row in initial]
        print(f"{prompt} T={temp} initial {100*(y/x-1):+.3f}%")
        series = [row[i] for row in paired]
        describe("ABBA", series[:4])
        describe("BAAB", series[6:] + series[4:6])
        stock = [series[j] for j in (0, 3, 5, 6)]
        head = [series[j] for j in (1, 2, 4, 7)]
        spread = 100 * (max(stock) - min(stock)) / mean(stock)
        print(f"  tokens/s {mean(stock):.4f} to {mean(head):.4f} "
              f"{100*(mean(head)/mean(stock)-1):+.3f}% stock range {spread:.3f}%")
        for rep in range(3):
            values = [s["cells"][i]["rates"][rep] for s in slots]
            a = sum(values[j] for j in (0, 3, 5, 6))
            b = sum(values[j] for j in (1, 2, 4, 7))
            print(f"  seed {1234+rep} from rounded rates {100*(b/a-1):+.3f}%")


if __name__ == "__main__":
    main()
