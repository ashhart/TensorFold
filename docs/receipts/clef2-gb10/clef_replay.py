"""Replay 96 pinned synthetic BF16 records against a local TensorFold server using Python 3.10+."""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
from statistics import mean


MODEL = "Cloudflare/clef-2"
SNAPSHOT = "0fe0dd34811ce7402715d7f37ea48ae3147394df"
PROPOSED_LIMIT = 0.005
# Each tuple pins the question and option counts, request order and complete SM121 replies.
SUITES = {
    "original": (89, 210,
                 "0912706cc97d2fdf5e353c833d7ec2391d1374eaf2054d49d2e8feb589fddfe5",
                 "db8e63a8c940e2e2362a7056e95fe9e5b8c1fc4f793288fcaa708f74323e162f"),
    "holdout": (96, 240,
                "b9e3149cf15793a51d50f8748929c66a281da6019543ef9bff461a4ce0dd2163",
                "a48f1846bec7ba0bba21f21250c9a34faa0017b9bef04f40907bb0e690ccf986"),
    "fresh": (96, 272,
              "814da3759e756d20c3f358adf015d7ca005f5c84d1e53003fb0484e82501540f",
              "73ddc024d90f8a90a0b54a6a64ee005f84921f0fca204f1598ab5be8c78bedfa"),
}


def digest(value, *, ordered=True):
    return hashlib.sha256(json.dumps(value, sort_keys=not ordered, allow_nan=False).encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def labels(q):
    if q["type"] == "choice":
        return sorted(q["criteria"])
    if q["type"] == "score":
        return [str(i) for i in range(len(q["criteria"]))]
    if q["type"] == "noul":
        return ["true", "false"]
    raise ValueError("Unknown question type")


def distribution(p, options, where):
    check(isinstance(p, list) and len(p) == len(options)
          and all(type(x) in (float, int) and 0 <= x <= 1 for x in p)
          and abs(sum(p) - 1) <= 1e-5, f"{where} invalid probability vector")


def answer(q, p):
    kind = q["type"]
    if kind == "noul":
        return dict(type=kind, noul=round(p[0], 4))
    values = dict(zip(labels(q), p, strict=True))
    out = dict(type=kind, confidence=round(max(p), 4),
               probabilities={k: round(x, 4) for k, x in values.items()})
    if kind == "choice":
        out["choice"] = max(q["criteria"], key=values.get)
    else:
        out["score"] = round(sum(i * x for i, x in enumerate(p)), 4)
        out["legend"] = dict(zip(values, q["criteria"], strict=True))
    return out


def expand(state):
    if not isinstance(state, dict):
        return state
    result = state.copy()
    for key in ("notes", "history"):
        if key in state:
            recipe = state[key]
            check(0 < recipe["count"] <= 8192 and len(recipe["repeat"]) <= 64, "Bad repeat recipe")
            result[key] = recipe["repeat"] * recipe["count"] + recipe["suffix"]
    return result


def unpack(data):
    check(data["snapshot"] == SNAPSHOT and data["suites"].keys() == SUITES.keys(), "Unexpected suite")
    suites = {}
    for name, (nq, np, requests, _) in SUITES.items():
        suite = data["suites"][name]
        records, refs = [], []
        for row in suite["rows"]:
            questions = data["questions"][row["questions"]]
            records.append(dict(model=MODEL, state=expand(row["state"]), questions=questions))
            n, probs = row["tokens"], row["probs"]
            check(type(n) is int and 0 < n <= 8192, "Invalid token count")
            for q, p in zip(questions.values(), probs, strict=True):
                distribution(p, labels(q), name)
            refs.append([n, probs])
        check(len(records) == 32 and digest(records) == requests, f"{name} requests changed")
        check(digest(refs) == suite["reference_sha256"], f"{name} reference changed")
        check(sum(len(ps) for n, ps in refs) == nq and
              sum(len(p) for n, ps in refs for p in ps) == np, f"{name} incomplete reference")
        suites[name] = list(zip(records, refs, strict=True))
    return suites


def request(record):
    conn = http.client.HTTPConnection("127.0.0.1", 8888, timeout=420)
    try:
        conn.request("POST", "/v1/systemone", json.dumps(dict(record, raw=True)).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        check(response.status == 200, f"HTTP {response.status} {response.reason}")
        return json.load(response)
    finally:
        conn.close()


def evaluate(name, rows):
    replies = [request(record) for record, _ in rows]
    repeats = [i for i in (21, 3, 0) if request(rows[i][0]) != replies[i]]
    changes, crossings, errors, kl = [], [], [], []
    for i, ((record, (n, refs)), reply) in enumerate(zip(rows, replies, strict=True)):
        where = f"{name}[{i}]"
        check(reply["model"] == MODEL and reply["usage"] == dict(input_tokens=n, output_tokens=0),
              f"{where} model or usage mismatch")
        questions = record["questions"]
        check(questions.keys() == reply["answers"].keys() == reply["raw"].keys(), f"{where} keys changed")
        for (key, q), ref in zip(questions.items(), refs, strict=True):
            raw = reply["raw"][key]
            options, p = labels(q), raw["probs"]
            loc = f"{where}.{key}"
            check((raw["options"], raw["type"]) == (options, q["type"]), f"{loc} option mapping changed")
            distribution(p, options, loc)
            check(reply["answers"][key] == answer(q, p), f"{loc} answer disagrees with raw probabilities")
            if ref.index(max(ref)) != p.index(max(p)):
                changes.append(loc)
            total = 0
            for label, x, y in zip(options, ref, p, strict=True):
                errors.append((abs(x - y), loc, label, x, y))
                if (x >= 0.5) != (y >= 0.5):
                    crossings.append((loc, label))
                if x:
                    total += x * (math.log(x) - math.log(y)) if y else math.inf
            kl.append(total)
    checksum = digest(replies, ordered=False)
    exact = checksum == SUITES[name][3]
    bound = max(errors)[0] <= PROPOSED_LIMIT
    print(f"{name} {len(kl)} questions, {len(errors)} options, mean KL {mean(kl):.9g} nats")
    print("Top changes", changes, "crossings", crossings, "unstable repeats", repeats)
    print("Largest absolute error", *max(errors))
    print("Ordered replies SHA256", checksum, "MATCH" if exact else "MISMATCH")
    print("Proposed maximum shift <=", PROPOSED_LIMIT, "PASS" if bound else "FAIL", flush=True)
    return exact and bound and not (changes or crossings or repeats) and math.isfinite(max(kl))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", nargs="?", type=Path, default=Path(__file__).with_name("clef96.json"))
    args = parser.parse_args()
    payload = args.fixture.read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    check(checksum == "a0f5dc74553f5c5ddf9284146a79f438ba2aefe2636d0d7fbd5ea6fe8486e98d", "Fixture changed")
    print("Fixture SHA256", checksum, flush=True)
    suites = unpack(json.loads(payload))
    results = [evaluate(name, rows) for name, rows in suites.items()]
    return int(not all(results))


if __name__ == "__main__":
    raise SystemExit(main())
