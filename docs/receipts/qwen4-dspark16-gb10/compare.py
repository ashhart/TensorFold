"""Compare the saved GB10 requests with Python 3.10 or later."""
import json
from pathlib import Path

if not __debug__:
    raise SystemExit("Run without -O so checks are enabled")


def load(name):
    return json.loads(Path(__file__).with_name(name).read_text())


def signature(row):
    assert row["complete"]
    return tuple(row[k] for k in ("tokens", "prompt_tokens", "token_sha256", "output_sha256"))


def chat(row):
    return tuple(row[k] for k in ("completion_tokens", "prompt_tokens", "token_sha256", "text_sha256"))


def check(key, values):
    assert all(all(v) for v in values), key
    assert seen.setdefault(key, values) == values, key


seen = {}
device = load("device-results.json")
extended = load("broader-results.json")
host = load("host-comparison.json")
for side in ("base", "head"):
    assert device[side] == extended[side] == host[side + "_sha"]
    assert host[side]["golden"]
assert host["head"]["diagnostics"] == host["base"]["diagnostics"]
assert len(extended["artifacts"]) == 37
for filename, report in extended["artifacts"].items():
    tag = filename.split("/")[0].split("-")
    model, lanes = tag[1], tag[-1]
    if isinstance(report, list):
        for test in report:
            assert len(test["evidence"]) == 3
            key = model, "decode", lanes, test["temperature"], test["prompt"]
            check(key, list(map(signature, test["evidence"])))
    elif "row" in report:
        row = report["row"]
        assert report["qualified"] and row["cached_tokens"] == 0 and row["prompt_tokens"] == report["size"]
        check((model, "cold", lanes, report["size"]), [signature(row)])
    else:
        for cell in report["cells"]:
            assert cell["timing_valid"] and cell["failed"] == 0
            assert cell["alone"]["equal"] == 3 * cell["streams"] and cell["serial"]["equal"] == cell["streams"]
            key = model, "concurrent", cell["streams"], cell["temperature"]
            check(key, [signature(row) for rep in cell["reps"] for row in rep["evidence"]])

assert device["disconnects"] == 3
panels = device["panel"]
assert len(panels) == len(device["solo"]) == 12
rates = {}
for run in device["solo"]:
    model, mode, index = run["run"].split("-")
    assert mode == ("lanes" if index in ("2", "3") else "nodraftfile")
    rows = run["rows"][1:]
    assert len(rows) == 6
    for row in rows:
        assert row["cached_tokens"] == 0 and row["completion_tokens"] == 192
        check(("solo", model, row["case"]), [chat(row)])
    rates.setdefault(model, {})[index] = sum(r["completion_tokens"] - 1 for r in rows) / sum(r["decode_s"] for r in rows)
for model, rounds in rates.items():
    stock = (rounds["1"] + rounds["4"]) / 2
    draft = (rounds["2"] + rounds["3"]) / 2
    print(f"{model} {stock:.2f} -> {draft:.2f} tok/s ({draft / stock - 1:+.2%})")

for panel in panels:
    model, _, width = panel["run"].split("-")
    assert len(panel["rows"]) == (7 if width == "1" else 8)
    for row in panel["rows"]:
        case = row["case"]
        if case == "warm":
            assert row["cached_tokens"] > 0
            case = "code"
        check(("chat", model, width, case), [chat(row)])
print(len(extended["artifacts"]), "benchmark reports checked, all comparable outputs matched")
