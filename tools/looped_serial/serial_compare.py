"""Compare two `tf-qwen35-cuda ... looped` outputs (engine vs serial reference): token ids and logit bits, per prompt.

    python3 serial_compare.py engine.jsonl serial.jsonl [--expect-mismatch]

A step is the prefill's last row (step 0) or a decode row (steps 1..). Logit bits are compared as a SHA-256 of the whole
BF16 row, so one bit anywhere in the vocabulary differs. Exit 0 when every prompt matches on tokens and every step's
bits (with --expect-mismatch: when at least one differs, for a planted fault); 1 for the other valid comparison outcome.
Invalid input, capture coverage or usage exits 2 in either mode.
"""
import json
import math
import re
import sys

USAGE = "usage: serial_compare.py engine.jsonl serial.jsonl [--expect-mismatch]"
HASH = re.compile(r"[0-9a-f]{64}")
INVALID = 2
_MAX_JSON_DEPTH = 128
_UINT32_MAX = 0xFFFFFFFF


def _check_json_depth(text: str, limit: int = _MAX_JSON_DEPTH) -> None:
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
        elif ch in "{[":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting depth exceeded")
        elif ch in "}]":
            depth -= 1


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON float")
    return value


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _unique_pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _load_json_line(line: str):
    _check_json_depth(line)
    return json.loads(
        line,
        parse_float=_finite_float,
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_pairs,
    )


def count(value) -> bool:
    """A JSON uint32 integer that is not a boolean, at 0 or above."""
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _UINT32_MAX


def load(path):
    """The file's records, one a nonblank line; raises ValueError naming the line that does not parse."""
    records = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(_load_json_line(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{number}: not JSON ({e.msg})") from None
            except ValueError as e:
                raise ValueError(f"{path}:{number}: invalid JSON ({e})") from None
    return records


def problems(path, records):
    """What makes one capture unusable: every record needs its prompt index, a prompt length and one hash a token."""
    found = [] if records else [f"{path}: no records"]
    for i, r in enumerate(records):
        where = f"{path} record {i}"
        if not isinstance(r, dict):
            found.append(f"{where}: not an object")
            continue
        if r.get("prompt") != i or not count(r.get("prompt")):
            found.append(f"{where}: prompt {r.get('prompt')!r}, expected {i} (records run in prompt order)")
        if not count(r.get("prompt_tokens")) or r["prompt_tokens"] == 0:
            found.append(f"{where}: prompt_tokens {r.get('prompt_tokens')!r} is not a positive count")
        tokens, hashes = r.get("tokens"), r.get("logit_sha256")
        if not isinstance(tokens, list) or not tokens or not all(count(t) for t in tokens):
            found.append(f"{where}: tokens must be a nonempty list of token ids")
            continue
        if not isinstance(hashes, list) or len(hashes) != len(tokens):
            have = len(hashes) if isinstance(hashes, list) else type(hashes).__name__
            found.append(f"{where}: {have} logit hashes for {len(tokens)} tokens, expected one a token")
        elif not all(isinstance(h, str) and HASH.fullmatch(h) for h in hashes):
            found.append(f"{where}: a logit hash is not 64 lowercase hex digits")
    return found


def pairing(a, b):
    """What keeps two valid captures from being compared row by row: the same prompts, lengths and step counts."""
    if len(a) != len(b):
        return [f"prompt counts differ: {len(a)} vs {len(b)}"]
    found = []
    for x, y in zip(a, b):
        if x["prompt_tokens"] != y["prompt_tokens"]:
            found.append(f"prompt {x['prompt']}: prompt tokens differ: {x['prompt_tokens']} vs {y['prompt_tokens']}")
        if len(x["tokens"]) != len(y["tokens"]):
            found.append(f"prompt {x['prompt']}: step counts differ: {len(x['tokens'])} vs {len(y['tokens'])}")
    return found


def compare(a, b) -> int:
    """Prints every prompt's tokens and all its rows (the pairing is checked); returns the differing prompts."""
    bad_prompts = steps = prefill_ok = decode_ok = decode_n = 0
    for x, y in zip(a, b, strict=True):
        n = len(x["tokens"])
        same_tokens = x["tokens"] == y["tokens"]
        same_bits = [p == q for p, q in zip(x["logit_sha256"], y["logit_sha256"], strict=True)]
        first_bad = next((i for i, ok in enumerate(same_bits) if not ok), None)
        steps += n
        prefill_ok += same_bits[0]
        decode_ok += sum(same_bits[1:])
        decode_n += n - 1
        bad_prompts += not (same_tokens and first_bad is None)
        print(f"prompt {x['prompt']:2d} ({x['prompt_tokens']:3d} prompt tokens, {n} new): "
              f"tokens {'equal' if same_tokens else 'DIFFER'}, logit rows equal {sum(same_bits)}/{n}"
              + ("" if first_bad is None else f", first difference at step {first_bad}"))
    print(f"{len(a)} prompts, {steps} steps: prefill rows equal {prefill_ok}/{len(a)}, "
          f"decode rows equal {decode_ok}/{decode_n}, prompts with any difference {bad_prompts}")
    return bad_prompts


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    paths = [a for a in argv if not a.startswith("--")]
    flags = [a for a in argv if a.startswith("--")]
    if len(paths) != 2 or len(flags) > 1 or any(f != "--expect-mismatch" for f in flags):
        print(USAGE, file=sys.stderr)
        return INVALID
    expect_mismatch = bool(flags)
    try:
        a, b = load(paths[0]), load(paths[1])
    except (OSError, UnicodeDecodeError, ValueError) as e:
        print(f"INVALID capture: {e}")
        return INVALID
    found = problems(paths[0], a) + problems(paths[1], b)
    found = found or pairing(a, b)
    if found:
        for p in found:
            print(f"INVALID capture: {p}")
        return INVALID
    bad_prompts = compare(a, b)
    if expect_mismatch:
        print("planted fault " + ("CAUGHT" if bad_prompts else "MISSED"))
        return 0 if bad_prompts else 1
    return 0 if bad_prompts == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
