#!/usr/bin/env python3
"""Record the two-turn chat case of qwen38_27b_oracle.json from a live, single-Mac serve.

Start the serve the oracle describes on this Mac (same checkpoint, no drafter, temperature 0, seed 1234), then run
this recorder against it. It reads the serve's /health first: a serve that reports the two-Mac pair policy is refused,
because rank 0 of a pair would pass the chat-128 check below just as well, and an oracle always has to come from one
Mac; the version /health reports becomes the case's runtime, and the device it reports must be the oracle's
gpu_family (read as pair_accept.py reads each rank's). Turn 1 is the oracle's chat prompt; its reply becomes
the assistant turn, turn 2 asks the follow-up, and the reply's token_sha is checked against its own decimal token ids
before it is stored. The first turn must also reproduce chat-128's token_sha, so the new receipt cannot come from a
serve that is not the record's single-Mac run. With --write the case replaces (or appends) itself in the oracle.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

from pair_accept import DEFAULT_MODEL, load_oracle, post, reply_text, request_body, server_device, token_sha

CASE_NAME = "chat-two-turn-128"
OPENING_CASE = "chat-128"
SECOND_TURN = "Now give the same example for a 3 by 3 matrix."
_MAX_JSON_DEPTH = 128
_MAX_HEALTH_BYTES = 1 << 20
_MAX_TOKEN_ID = (1 << 32) - 1


def refuse(message):
    """Print a plain refusal on stderr and exit 2, the status the family refusal also uses."""
    print("record_oracle: " + message, file=sys.stderr)
    raise SystemExit(2)


def _valid_http_base(base):
    if type(base) is not str or not base or any(ord(c) < 32 or ord(c) == 127 for c in base):
        refuse("invalid --base-url; expected an http:// or https:// URL")
    parsed = urllib.parse.urlsplit(base)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
        refuse("--base-url must use http:// or https:// with a host: {}".format(base))
    return base.rstrip("/")


def _valid_timeout(timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        refuse("--timeout must be a positive finite number")
    try:
        value = float(timeout)
    except OverflowError:
        refuse("--timeout must be a positive finite number")
    if not math.isfinite(value) or value <= 0.0:
        refuse("--timeout must be a positive finite number")
    return value


def _check_json_depth(text, limit=_MAX_JSON_DEPTH):
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "]}":
            if depth > 0:
                depth -= 1


def _reject_constant(token):
    raise ValueError("non-finite JSON constant: {}".format(token))


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number: {}".format(token))
    return value


def _loads_json(raw):
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    if not isinstance(text, str):
        raise ValueError("expected JSON text or bytes")
    _check_json_depth(text)
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)


def served_runtime(base, timeout):
    """The serve's runtime, "tensorfold-native <version>", read from /health; a pair serve is refused.

    /health is unauthenticated and cheap, and it is the only place a serve says what it is: a pair serve names the
    two-Mac speed-up mode in its policy line, so it is refused before any completion request is sent.
    """
    base = _valid_http_base(base)
    timeout = _valid_timeout(timeout)
    url = base + "/health"
    try:
        with urllib.request.urlopen(url, timeout=min(timeout, 30.0)) as response:
            raw = response.read(_MAX_HEALTH_BYTES + 1)
            if len(raw) > _MAX_HEALTH_BYTES:
                raise ValueError("/health response exceeds 1 MiB")
            health = _loads_json(raw)
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
        refuse("{} did not answer with a /health document: {}; start the single-Mac serve first".format(url, error))
    if not isinstance(health, dict):
        refuse("{} is not a /health document".format(url))
    version = health.get("version")
    if not isinstance(version, str) or not version.strip() or any(ord(c) < 32 or ord(c) == 127 for c in version):
        refuse("{} has no valid version string, so the build that recorded the receipt is unknown".format(url))
    policy = health.get("policy")
    if isinstance(policy, str) and "pair" in policy.lower():
        refuse(
            "{} reports the two-Mac pair policy ({}); an oracle must come from a single-Mac serve".format(url, policy)
        )
    return "tensorfold-native " + version.strip()


def family_refusal(oracle, base, timeout):
    """Why this serve may not add a case to the oracle, or None when its own /health names the oracle's family."""
    recorded = oracle.get("gpu_family")
    if not isinstance(recorded, str) or not recorded:
        return "the oracle records no gpu_family, so a case recorded now could not say which GPU family made it"
    # pair_accept's reader: the serve's own /health device, not the Mac this script runs on
    family = server_device(base, timeout)
    if family is None:
        return "{} did not report its GPU family on /health; start the single-Mac serve first".format(base)
    if family == recorded:
        return None
    return (
        "the oracle was recorded on {} but the serve at {} reports {}: before the M5 the bits come from simd_qmm and"
        " on the M5 from the lane kernels, so a case recorded here could not sit beside the others."
        " Record on a Mac in the oracle's family, or re-record every case on this one"
    ).format(recorded, base, family)


def two_turn_messages(oracle, base, model, timeout):
    cases = oracle.get("cases") if isinstance(oracle, dict) else None
    if not isinstance(cases, list):
        raise SystemExit("record_oracle: the oracle has no valid cases list")
    opening = next((c for c in cases if isinstance(c, dict) and c.get("name") == OPENING_CASE), None)
    if opening is None:
        raise SystemExit("record_oracle: the oracle has no {} case to open the conversation".format(OPENING_CASE))
    expected_sha = opening.get("token_sha")
    if not isinstance(expected_sha, str) or not expected_sha:
        raise SystemExit("record_oracle: {} has no oracle token_sha".format(OPENING_CASE))
    prompt = opening.get("prompt")
    endpoint = opening.get("endpoint")
    if not isinstance(prompt, str) or not prompt or not isinstance(endpoint, str) or not endpoint:
        raise SystemExit("record_oracle: {} is missing a valid prompt or endpoint".format(OPENING_CASE))
    reply = post(base, endpoint, request_body(opening, model), timeout)
    text = reply_text(reply, endpoint)
    if not text:
        raise SystemExit("record_oracle: turn 1 returned no text")
    got_sha = token_sha(reply)
    if not got_sha or got_sha != expected_sha:
        raise SystemExit(
            "record_oracle: turn 1 token_sha {} != {}'s oracle {}; this serve is not the oracle's single-Mac run".format(
                got_sha, OPENING_CASE, expected_sha
            )
        )
    print("record_oracle: turn 1 decoded {} characters, token_sha={}".format(len(text), got_sha))
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": text},
        {"role": "user", "content": SECOND_TURN},
    ]


def _write_json_atomic(path, document):
    payload = json.dumps(document, indent=2, allow_nan=False) + "\n"
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.resolve().parent, prefix=".record-oracle-", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(payload)
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser(description="Record the two-turn chat receipt from a live single-Mac serve")
    parser.add_argument("--base-url", default="http://127.0.0.1:4100")
    parser.add_argument("--oracle", default="tools/qwen27/qwen38_27b_oracle.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--write", action="store_true", help="store the case in the oracle instead of printing it")
    args = parser.parse_args()

    base_url = _valid_http_base(args.base_url)
    timeout = _valid_timeout(args.timeout)
    oracle = load_oracle(args.oracle)
    if not isinstance(oracle, dict) or not isinstance(oracle.get("cases"), list):
        refuse("oracle file must be a JSON object with a cases list")
    # a pair serve is refused first: its rank 0 reports a GPU family too, and would pass the family check
    runtime = served_runtime(base_url, timeout)
    refusal = family_refusal(oracle, base_url, min(timeout, 30.0))
    if refusal is not None:
        print("record_oracle: " + refusal, file=sys.stderr)
        return 2
    print("record_oracle: serve reports {} at {}".format(runtime, base_url))
    messages = two_turn_messages(oracle, base_url, args.model, timeout)
    case = {
        "name": CASE_NAME,
        "endpoint": "/v1/chat/completions",
        "thinking": False,
        "messages": messages,
        "max_tokens": 128,
        "runtime": runtime,
        "token_sha": "",
    }
    body = request_body(case, args.model)
    body["return_token_ids"] = True
    reply = post(base_url, case["endpoint"], body, timeout)
    meta = reply.get("tensorfold") if isinstance(reply, dict) else None
    ids = meta.get("token_ids") if isinstance(meta, dict) else None
    if not isinstance(ids, list) or not ids or not all(type(t) is int and 0 <= t <= _MAX_TOKEN_ID for t in ids):
        raise SystemExit("record_oracle: the reply carried invalid or missing token_ids; is the serve built from this commit?")
    computed = hashlib.sha256(",".join(str(token) for token in ids).encode("utf-8")).hexdigest()[:12]
    reported = token_sha(reply)
    if not reported or computed != reported:
        raise SystemExit(
            "record_oracle: the decimal token ids hash to {} but the reply reports {}; refusing to record".format(
                computed, reported
            )
        )
    case["token_sha"] = reported
    print("record_oracle: {} token_sha={} ({} tokens, sha256 of decimal ids joined by commas)".format(
        CASE_NAME, reported, len(ids)))

    oracle["cases"] = [c for c in oracle["cases"] if not (isinstance(c, dict) and c.get("name") == CASE_NAME)] + [case]
    if args.write:
        _write_json_atomic(args.oracle, oracle)
        print("record_oracle: wrote {} to {}".format(CASE_NAME, args.oracle))
    else:
        print(json.dumps(case, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
