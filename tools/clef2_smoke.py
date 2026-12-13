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


def run(url, prefill=False):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888")
    parser.add_argument("--prefill", action="store_true",
                        help="Compare response hashes across builds at chunk boundaries and full context")
    args = parser.parse_args()
    run(args.url, args.prefill)
