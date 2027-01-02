#!/usr/bin/env python3
"""Check v0 turn-chained TensorFold session receipts and print the computed chain head."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
from exact_receipt import token_sha256  # noqa: E402
from perf_receipt import canonical_json  # noqa: E402

DOMAIN = "tensorfold-session-receipt-v0"
MAX_JSON_DEPTH = 256  # session_chain_canon.zig: max_nesting_depth
SIGN_PREFIX = b"tensorfold-session-receipt-v0\n"
HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")
HEX128 = re.compile(r"\A[0-9a-f]{128}\Z")
SESSION_ID = re.compile(r"\A[A-Za-z0-9._:-]{8,128}\Z")
KV_FORK_ID = re.compile(r"\Akvf_[0-9a-f]{32}\Z")
FINISH_REASON = re.compile(r"\A[\x21-\x7e]{1,32}\Z")

CHAIN_KEYS = frozenset({"chain_version", "session_id", "head", "turns"})
TURN_KEYS = frozenset({
    "version", "session_id", "turn_index", "parent_receipt_sha256",
    "request", "response", "state", "engine", "signature", "notes",
})
REQUEST_KEYS = frozenset({"prompt_sha256", "tokens_in", "seed", "temperature"})
RESPONSE_KEYS = frozenset({"tokens_sha256", "tokens", "finish_reason", "tool_calls"})
TOOL_CALL_KEYS = frozenset({"name", "args_sha256", "args"})
STATE_KEYS = frozenset({
    "state_sha256", "parent_state_sha256", "tfsnap_sha256", "kv_fork_id", "descriptor",
})
ENGINE_KEYS = frozenset({"version", "backend", "tp_ranks", "model", "adapter_sha256"})
SIGNATURE_KEYS = frozenset({"alg", "domain", "public_key", "signature"})


def is_int(value):
    """Return True for a JSON integer, excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value):
    """Return True for a finite JSON number, excluding booleans."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def display_hex(value):
    """Return value when it is a 64-char lowercase hex digest, else a neutral placeholder."""
    return value if isinstance(value, str) and HEX64.fullmatch(value) else "<invalid>"


class Report:
    """Collect named check failures and the total number of checks run."""

    def __init__(self):
        self.failures = []
        self.checks = 0

    def check(self, ok, where, name, detail):
        """Count one check and record a failure when it does not hold."""
        self.checks += 1
        if not ok:
            self.failures.append((where, name, detail))
        return bool(ok)


def sha256_canonical(obj):
    """Return the lowercase SHA-256 hex digest of canonical_json(obj)."""
    return hashlib.sha256(canonical_json(obj)).hexdigest()


def receipt_sha256(turn):
    """Hash a turn's canonical JSON without its notes and signature fields."""
    body = {key: value for key, value in turn.items() if key not in ("notes", "signature")}
    return sha256_canonical(body)


def check_keys(rep, obj, keys, where):
    """Require an object with exactly the listed keys; return it when it is a dict."""
    if not isinstance(obj, dict):
        rep.check(False, where, "schema", "expected a JSON object")
        return None
    for key in sorted(set(obj) - keys):
        rep.check(False, where, "keys", f"unknown key {key}")
    for key in sorted(keys - set(obj)):
        rep.check(False, where, "keys", f"missing key {key}")
    return obj


def check_hex(rep, value, where, pattern=HEX64, length=64, optional=False):
    """Check a lowercase hex field, allowing null only when optional is set."""
    if optional and value is None:
        return rep.check(True, where, "hex", "null accepted")
    ok = isinstance(value, str) and bool(pattern.fullmatch(value))
    return rep.check(ok, where, "hex", f"expected {length} lowercase hex characters")


def check_request(rep, request, where):
    """Validate the request object of one turn."""
    if check_keys(rep, request, REQUEST_KEYS, where) is None:
        return
    check_hex(rep, request.get("prompt_sha256"), f"{where}.prompt_sha256")
    tokens_in = request.get("tokens_in")
    rep.check(is_int(tokens_in) and tokens_in >= 0, f"{where}.tokens_in", "field",
              "expected a non-negative integer")
    seed = request.get("seed")
    rep.check(seed is None or is_int(seed), f"{where}.seed", "field", "expected null or an integer")
    temperature = request.get("temperature")
    rep.check(temperature is None or (is_number(temperature) and temperature >= 0),
              f"{where}.temperature", "field", "expected null or a number >= 0")


def check_response(rep, response, where):
    """Validate the response object of one turn and recompute present digests."""
    if check_keys(rep, response, RESPONSE_KEYS, where) is None:
        return
    declared_tokens = response.get("tokens_sha256")
    check_hex(rep, declared_tokens, f"{where}.tokens_sha256")
    tokens = response.get("tokens")
    if tokens is not None:
        ok_tokens = isinstance(tokens, list) and all(is_int(token) for token in tokens)
        rep.check(ok_tokens, f"{where}.tokens", "field", "expected null or a list of integers")
        if ok_tokens:
            computed = token_sha256(tokens)
            rep.check(computed == declared_tokens, where, "tokens_sha256",
                      f"recomputed {computed} does not match declared {declared_tokens}")
    finish = response.get("finish_reason")
    ok_finish = isinstance(finish, str) and bool(FINISH_REASON.fullmatch(finish))
    rep.check(ok_finish, f"{where}.finish_reason", "finish_reason",
              "expected 1-32 printable ASCII characters without whitespace")
    tool_calls = response.get("tool_calls")
    if not rep.check(isinstance(tool_calls, list), f"{where}.tool_calls", "schema", "expected a list"):
        return
    for index, call in enumerate(tool_calls):
        call_where = f"{where}.tool_calls[{index}]"
        if check_keys(rep, call, TOOL_CALL_KEYS, call_where) is None:
            continue
        name = call.get("name")
        rep.check(isinstance(name, str) and bool(name), f"{call_where}.name", "field",
                  "expected a non-empty string")
        declared_args = call.get("args_sha256")
        check_hex(rep, declared_args, f"{call_where}.args_sha256")
        args = call.get("args")
        if args is not None:
            ok_args = isinstance(args, (dict, list))
            rep.check(ok_args, f"{call_where}.args", "field", "expected null, an object or a list")
            if ok_args:
                try:
                    computed = sha256_canonical(args)
                except (TypeError, ValueError) as error:
                    rep.check(False, call_where, "args_sha256", f"cannot canonicalize args: {error}")
                else:
                    rep.check(computed == declared_args, call_where, "args_sha256",
                              f"recomputed {computed} does not match declared {declared_args}")


def check_state(rep, state, where):
    """Validate the state object of one turn and recompute a present descriptor digest."""
    if check_keys(rep, state, STATE_KEYS, where) is None:
        return None
    declared_state = state.get("state_sha256")
    check_hex(rep, declared_state, f"{where}.state_sha256")
    check_hex(rep, state.get("parent_state_sha256"), f"{where}.parent_state_sha256", optional=True)
    check_hex(rep, state.get("tfsnap_sha256"), f"{where}.tfsnap_sha256", optional=True)
    kv_fork_id = state.get("kv_fork_id")
    rep.check(kv_fork_id is None or (isinstance(kv_fork_id, str) and bool(KV_FORK_ID.fullmatch(kv_fork_id))),
              f"{where}.kv_fork_id", "kv_fork_id", "expected null or kvf_ with 32 lowercase hex chars")
    descriptor = state.get("descriptor")
    if descriptor is not None:
        ok_descriptor = isinstance(descriptor, dict)
        rep.check(ok_descriptor, f"{where}.descriptor", "field", "expected null or an object")
        if ok_descriptor:
            try:
                computed = sha256_canonical(descriptor)
            except (TypeError, ValueError) as error:
                rep.check(False, where, "state_sha256", f"cannot canonicalize descriptor: {error}")
            else:
                rep.check(computed == declared_state, where, "state_sha256",
                          f"recomputed {computed} does not match declared {declared_state}")
    return state


def check_engine(rep, engine, where):
    """Validate the engine object of one turn."""
    if check_keys(rep, engine, ENGINE_KEYS, where) is None:
        return
    for key in ("version", "backend", "model"):
        value = engine.get(key)
        rep.check(isinstance(value, str) and bool(value), f"{where}.{key}", "field",
                  "expected a non-empty string")
    tp_ranks = engine.get("tp_ranks")
    rep.check(is_int(tp_ranks) and tp_ranks >= 1, f"{where}.tp_ranks", "field",
              "expected an integer >= 1")
    check_hex(rep, engine.get("adapter_sha256"), f"{where}.adapter_sha256", optional=True)


def check_signature(rep, signature, where):
    """Validate the shape of a signature field; the Ed25519 value is not verified."""
    if signature is None:
        return
    if not isinstance(signature, dict):
        rep.check(False, where, "signature.format", "expected null or an object")
        return
    check_keys(rep, signature, SIGNATURE_KEYS, where)
    rep.check(signature.get("alg") == "ed25519", where, "signature.format", 'alg must be "ed25519"')
    rep.check(signature.get("domain") == DOMAIN, where, "signature.format", f"domain must be {DOMAIN}")
    public_key = signature.get("public_key")
    rep.check(isinstance(public_key, str) and bool(HEX64.fullmatch(public_key)),
              f"{where}.public_key", "signature.format", "expected 64 lowercase hex characters")
    value = signature.get("signature")
    rep.check(isinstance(value, str) and bool(HEX128.fullmatch(value)),
              f"{where}.signature", "signature.format", "expected 128 lowercase hex characters")


def check_turn(rep, turn, index, chain_session, previous_receipt, previous_state, row):
    """Validate one turn and its links; return (receipt, state_sha256) for the next turn."""
    where = f"turn[{index}]"
    if not isinstance(turn, dict):
        rep.check(False, where, "schema", "expected a JSON object")
        return None, None
    try:
        receipt = receipt_sha256(turn)
    except (TypeError, ValueError) as error:
        rep.check(False, where, "schema", f"cannot hash turn: {error}")
        receipt = None
    row["receipt"] = receipt or "-"
    check_keys(rep, turn, TURN_KEYS, where)
    rep.check(turn.get("version") == "0", f"{where}.version", "version", 'turn version must be "0"')
    turn_session = turn.get("session_id")
    rep.check(isinstance(turn_session, str) and turn_session == chain_session,
              f"{where}.session_id", "session_id", "must equal the chain session_id")
    turn_index = turn.get("turn_index")
    rep.check(is_int(turn_index) and turn_index == index, f"{where}.turn_index", "turn_index",
              f"expected {index}")
    parent = turn.get("parent_receipt_sha256")
    parent_ok = check_hex(rep, parent, f"{where}.parent_receipt_sha256", optional=True)
    if parent_ok and isinstance(parent, str):
        row["parent"] = parent[:12]
    if index == 0:
        rep.check(parent is None, f"{where}.parent_receipt_sha256", "parent_receipt_sha256",
                  "turn 0 parent must be null")
    elif parent is None:
        rep.check(False, f"{where}.parent_receipt_sha256", "parent_receipt_sha256",
                  "parent is required after turn 0")
    else:
        rep.check(previous_receipt is not None and parent == previous_receipt,
                  f"{where}.parent_receipt_sha256", "parent_receipt_sha256",
                  f"declared {display_hex(parent)} does not match turn[{index - 1}] receipt "
                  f"{previous_receipt}")
    check_request(rep, turn.get("request"), f"{where}.request")
    check_response(rep, turn.get("response"), f"{where}.response")
    state = check_state(rep, turn.get("state"), f"{where}.state")
    state_sha = state.get("state_sha256") if isinstance(state, dict) else None
    if isinstance(state_sha, str) and HEX64.fullmatch(state_sha):
        row["state"] = state_sha[:12]
    if isinstance(state, dict):
        parent_state = state.get("parent_state_sha256")
        if index == 0:
            rep.check(parent_state is None, f"{where}.state.parent_state_sha256", "parent_state_sha256",
                      "turn 0 parent state must be null")
        elif parent_state is None:
            rep.check(False, f"{where}.state.parent_state_sha256", "parent_state_sha256",
                      "parent state is required after turn 0")
        else:
            rep.check(previous_state is not None and parent_state == previous_state,
                      f"{where}.state.parent_state_sha256", "parent_state_sha256",
                      f"declared {display_hex(parent_state)} does not match turn[{index - 1}] state "
                      f"{previous_state}")
    check_engine(rep, turn.get("engine"), f"{where}.engine")
    check_signature(rep, turn.get("signature"), f"{where}.signature")
    notes = turn.get("notes")
    rep.check(notes is None or isinstance(notes, dict), f"{where}.notes", "field",
              "expected null or an object")
    finish = turn.get("response", {}).get("finish_reason") if isinstance(turn.get("response"), dict) else None
    if isinstance(finish, str) and FINISH_REASON.fullmatch(finish):
        row["finish"] = finish
    return receipt, state_sha


def check_chain(rep, data):
    """Validate a chain document against rules R1 to R10; return output details."""
    info = {"session": "-", "turns": 0, "signatures": 0, "rows": [], "head": None}
    if not isinstance(data, dict):
        rep.check(False, "chain", "schema", "expected a JSON object")
        return info
    check_keys(rep, data, CHAIN_KEYS, "chain")
    rep.check(data.get("chain_version") == "0", "chain", "version", 'chain_version must be "0"')
    session_id = data.get("session_id")
    ok_session = isinstance(session_id, str) and bool(SESSION_ID.fullmatch(session_id))
    rep.check(ok_session, "chain.session_id", "session_id", "expected 8-128 of [A-Za-z0-9._:-]")
    if ok_session:
        info["session"] = session_id
    check_hex(rep, data.get("head"), "chain.head")
    turns = data.get("turns")
    if not rep.check(isinstance(turns, list), "chain.turns", "schema", "expected a list"):
        return info
    if not rep.check(len(turns) >= 1, "chain.turns", "schema", "expected at least one turn"):
        return info
    info["turns"] = len(turns)
    previous_receipt = None
    previous_state = None
    last_receipt = None
    for index, turn in enumerate(turns):
        row = {"index": index, "parent": "-", "receipt": "-", "state": "-", "finish": "-"}
        info["rows"].append(row)
        if isinstance(turn, dict) and turn.get("signature") is not None:
            info["signatures"] += 1
        receipt, state_sha = check_turn(
            rep, turn, index, data.get("session_id"), previous_receipt, previous_state, row)
        previous_receipt, previous_state, last_receipt = receipt, state_sha, receipt
    computed = last_receipt
    rep.check(computed is not None and data.get("head") == computed, "chain", "head",
              f"declared {data.get('head')} does not match computed {computed}")
    info["head"] = computed
    return info


def _check_json_depth(text):
    """Count containers outside strings before the recursive JSON decoder runs."""
    depth = 0
    in_string = escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise ValueError("JSON nesting too deep")
        elif ch in "}]":
            depth -= 1


def load_document(path):
    """Read a chain, refusing excessive nesting, non-finite numbers and duplicate keys."""
    def refuse(name):
        raise ValueError(f"non-finite JSON constant {name}")

    def parse_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"non-finite JSON number {text}")
        return value

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate JSON key")
            obj[key] = value
        return obj

    text = Path(path).read_text(encoding="utf-8")
    _check_json_depth(text)
    return json.loads(text, parse_constant=refuse, parse_float=parse_float,
                      object_pairs_hook=no_duplicates)


def evaluate(path):
    """Return (Report, info) for a chain file, or (None, error text) when unreadable."""
    rep = Report()
    try:
        data = load_document(path)
    except OSError as error:
        return None, f"cannot read {path}: {error.strerror or error}"
    except ValueError as error:
        rep.check(False, "document", "json", str(error))
        return rep, {"session": "-", "turns": 0, "signatures": 0, "rows": [], "head": None}
    return rep, check_chain(rep, data)


def main(argv=None):
    """Parse arguments and run --check or --head; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", metavar="FILE", help="validate a chain and print the per-turn report")
    group.add_argument("--head", metavar="FILE", help="validate a chain and print only the computed head hex")
    args = parser.parse_args(argv)
    path = args.check if args.check is not None else args.head
    rep, info = evaluate(path)
    if rep is None:
        print(f"ERROR: {info}", file=sys.stderr)
        return 2
    if args.head is not None:
        if rep.failures:
            for where, name, detail in rep.failures:
                print(f"FAIL {where} {name} {detail}")
            return 1
        print(info["head"])
        return 0
    print(f"file: {path}")
    print(f"session: {info['session']}")
    for row in info["rows"]:
        print(f"turn {row['index']}: parent={row['parent']} receipt={row['receipt']} "
              f"state={row['state']} finish_reason={row['finish']}")
    for where, name, detail in rep.failures:
        print(f"FAIL {where} {name} {detail}")
    print(f"checks: {rep.checks} run, {len(rep.failures)} failed; turns: {info['turns']}; "
          f"signatures_present: {info['signatures']} (Ed25519 not verified)")
    if rep.failures:
        print(f"RESULT: FAIL ({len(rep.failures)} failed checks)")
        return 1
    print(f"RESULT: PASS  head={info['head']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
