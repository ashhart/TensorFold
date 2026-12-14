#!/usr/bin/env python3
"""Check a running Clef-2 text service. Only synthetic records are sent."""
import argparse
import hashlib
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(url, route, data, expected):
    req = Request(url.rstrip("/") + route, json.dumps(data).encode(),
                  {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=300) as reply:
            status, body = reply.status, json.load(reply)
    except HTTPError as exc:
        status, body = exc.code, json.load(exc)
    if status != expected:
        raise ValueError(f"{route} returned {status}, expected {expected}: {body}")
    return body


def check_reference(url, support):
    """Known failures only. Check raw levels, independently of the aggregate score."""
    delivery = {
        "priority": {"type": "score", "criteria": ["Routine", "Time sensitive", "Immediate"]},
        "confirmed": {"type": "noul", "instructions": "Is the delivery confirmed to have arrived?"},
        "team": {"type": "choice", "instructions": "Which team can best help?",
                 "criteria": {"warehouse": "Stock and packing", "carrier": "Transport and delivery",
                              "payments": "Payments or refunds"}},
    }
    # Pinned BF16 reference in docs/receipts/clef2-gb10. Preserve state key order.
    cases = [
        ("I think the last charge might be wrong. The app also showed an error, but checkout seems to work now.",
         313, [0.196397960, 0.284055650, 0.519546390]),
        ("We don't know whether the scheduled maintenance is over.",
         301, [0.513817251, 0.144974098, 0.341208637]),
        ("Some users say that checkout isn't working, though I can't reproduce it.",
         306, [0.187107816, 0.284028828, 0.528863370]),
        ("The invoice has an incorrect address. Could you fix it this month?",
         304, [0.433782786, 0.458018064, 0.108199202]),
        ("I can't tell if this is related to a chargeback or a bug.",
         306, [0.333615750, 0.313135505, 0.353248686]),
        ({"status": "packing", "note": "Please change the quantity before it ships."},
         321, [0.144784361, 0.316300482, 0.538915157]),
        ({"note": "已收到包裹，但颜色不对。", "status": "shipped"},
         323, [0.452587754, 0.258467615, 0.288944662]),
    ]
    changes = crossings = 0
    for index, (state, tokens, expected) in enumerate(cases):
        questions, key = (support, "urgency") if isinstance(state, str) else (delivery, "priority")
        data = dict(model="Cloudflare/clef-2", state=state, questions=questions, raw=True)
        reply = post(url, "/v1/systemone", data, 200)
        item = reply["raw"][key]
        actual = item["probs"]
        if (reply["usage"] != {"input_tokens": tokens, "output_tokens": 0}
                or item["type"] != "score" or item["options"] != ["0", "1", "2"]
                or len(actual) != 3 or not all(type(p) in (int, float) and 0 <= p <= 1 for p in actual)
                or abs(sum(actual) - 1) > 1e-5):
            raise ValueError(f"Reference case {index} changed shape or encoding")
        labels = questions[key]["criteria"]
        before, after = expected.index(max(expected)), actual.index(max(actual))
        if before != after:
            changes += 1
            print(index, "top level changed", labels[before], "->", labels[after])
        for label, x, y in zip(labels, expected, actual):
            if (x >= 0.5) != (y >= 0.5):
                crossings += 1
                print(index, label, "crossed 0.5", x, "->", y)
    print(f"7 selected questions, {changes} top changes, {crossings} threshold crossings")
    return int(bool(changes or crossings))


def prefill_check(url, route, invoice):
    """Print comparable response hashes across full chunks and one-, two- and three-row tails."""
    digest = hashlib.sha256()
    for tokens in (2048, 2049, 2050, 2051, 8192):
        state = {"invoice": dict(invoice["state"]["invoice"], total=0, status="draft"),
                 "history": " event" * (tokens - 258) + " ."}
        start = time.monotonic()
        reply = post(url, route, dict(invoice, state=state), 200)
        elapsed = time.monotonic() - start
        if reply["usage"] != {"input_tokens": tokens, "output_tokens": 0}:
            raise ValueError(f"Unexpected encoding for {tokens} input tokens")
        if set(reply["raw"]) != set(invoice["questions"]):
            raise ValueError("Missing decision probabilities")
        digest.update(json.dumps(reply, sort_keys=True, allow_nan=False).encode())
        print(f"{tokens} input tokens in {elapsed:.3f}s including the decision head", flush=True)
    print(f"Clef-2 response SHA-256 {digest.hexdigest()}")


def run(url, reference=False, prefill=False):
    model = "Cloudflare/clef-2"
    route = "/v1/systemone"
    invoice = {
        "model": model, "raw": True,
        "state": {"invoice": {"vendor": "Acme", "total": 1250,
                              "currency": "USD", "status": "overdue"}},
        "questions": {
            "status": {"type": "choice", "instructions": "What is the invoice status?",
                       "criteria": {"paid": "Invoice is paid.", "overdue": "Invoice is past due.",
                                    "draft": "Not sent."}},
            "large": {"type": "noul", "instructions": "Is the total above 1000 USD?"},
        },
    }
    response = post(url, route, invoice, 200)
    if response["usage"] != {"input_tokens": 258, "output_tokens": 0}:
        raise ValueError("Unexpected record encoding or generated tokens")
    if response["answers"]["status"]["choice"] != "overdue" or response["answers"]["large"]["noul"] <= 0.5:
        raise ValueError("Invoice decision changed")
    if response["raw"]["status"]["options"] != ["draft", "overdue", "paid"]:
        raise ValueError("Option order changed")
    outage = {
        "model": model, "raw": True,
        "state": "Our checkout started returning errors and orders are blocked.",
        "questions": {
            "department": {"type": "choice", "instructions": "Which team should handle the message?",
                           "criteria": {"billing": "Payments or invoices", "technical": "Bugs or outages"}},
            "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today"]},
            "outage": {"type": "noul", "instructions": "Is a service down?"},
        },
    }
    second = post(url, route, outage, 200)
    if second["usage"]["input_tokens"] != 300 or second["answers"]["department"]["choice"] != "technical":
        raise ValueError("Outage record changed")
    if second["answers"]["urgency"]["score"] <= 1 or second["answers"]["outage"]["noul"] <= 0.5:
        raise ValueError("Outage decision changed")
    for reply in (response, second):
        for question in reply["raw"].values():
            probs = question["probs"]
            if len(probs) != len(question["options"]) or not all(0 <= p <= 1 for p in probs):
                raise ValueError("Invalid option probabilities")
            if abs(sum(probs) - 1) > 1e-5:
                raise ValueError("Unnormalised question")
    post(url, route, dict(invoice, images=["unsupported"]), 400)
    post(url, route, dict(invoice, questions={}), 400)
    post(url, "/v1/chat/completions",
         {"model": model, "messages": [{"role": "user", "content": "Hi"}]}, 400)
    if post(url, route, invoice, 200) != response:
        raise ValueError("Invoice changed after a different request and three refusals")
    print("Clef-2 text smoke passed with five decisions, three refusals and exact replay.")
    if prefill:
        prefill_check(url, route, invoice)
    return check_reference(url, outage["questions"]) if reference else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888")
    parser.add_argument("--check-reference", action="store_true",
                        help="also fail on known raw score ranking or 0.5 threshold differences")
    parser.add_argument("--prefill", action="store_true",
                        help="Compare response hashes across builds at chunk boundaries and full context")
    args = parser.parse_args()
    raise SystemExit(run(args.url, args.check_reference, args.prefill))
