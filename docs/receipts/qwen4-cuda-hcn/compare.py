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
assert len(extended["artifacts"]) == 36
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

assert device["disconnects"] == 4
panels = device["default"]["panel"] + device["fast"]["panel"]
assert len(panels) == 8
for mode in ("default", "fast"):
    for test in device[mode]["cold"].values():
        check(("Ultra", "cold", "1", test["size"]), [signature(test["row"])])
current = {
    "base": "a13f5a73b120d8d2b28f126ee57dcddc5b031112",
    "head": "e437a280eabcf09efdd27c95230bdd5d5381fc49",
}
assert load("default-receipt.json")["exactness_sha256"] == load("perf-receipt.json")["exactness_sha256"]
for name in ("original-default.json", "original-fast.json", "default-receipt.json", "perf-receipt.json"):
    expected = device if name.startswith("original-") else current
    receipt = load(name)
    assert receipt["control"]["diverged"] and receipt["draft_check"]["equal"]
    for side in ("base", "head"):
        assert receipt["git"][side + "_sha"] == expected[side]
    for pair in receipt["prompts"].values():
        if pair.get("token_equal") is None:
            assert all("skipped" in pair[side] for side in ("base", "head"))
        else:
            assert signature(pair["base"]) == signature(pair["head"])
    print(name, receipt["summary"])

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
