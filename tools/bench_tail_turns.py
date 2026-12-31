"""Measure chat turns that add a short message to a long retained conversation; never reset server state."""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import urllib.parse
from pathlib import Path

import bench_concurrent as bench
from bench_auth import read_api_key, redact
from bench_cache import receipt
from bench_evidence import token_equal

WORDS = ("alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta", "river", "stone", "amber", "cedar")
_MAX_JSON_DEPTH = 128


def _check_json_depth(text: str, limit: int = _MAX_JSON_DEPTH) -> None:
    depth, in_string, escaped = 0, False, False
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
        elif ch in "[{":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "]}" and depth > 0:
            depth -= 1


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON number: {token}")
    return val


def _unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


def _loads_json(text: str):
    _check_json_depth(text)
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_pairs,
    )


def _valid_http_base(base: str) -> str:
    if type(base) is not str or not base or any(ord(c) <= 32 or ord(c) == 127 for c in base):
        raise ValueError("base URL must be an http(s) URL without whitespace or control characters")
    try:
        parsed = urllib.parse.urlsplit(base)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("base URL is malformed") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("base URL must use http or https with a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base URL must not embed credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("base URL must not include a query or fragment")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("base URL port is out of range")
    return base.rstrip("/")


def _valid_model(model: str) -> str:
    if type(model) is not str or not model.strip() or any(ord(c) < 32 or ord(c) == 127 for c in model):
        raise ValueError("model must be a non-empty string without control characters")
    return model


def _same_file(first: str, second: str) -> bool:
    p1, p2 = Path(first), Path(second)
    try:
        if p1.exists() and p2.exists() and os.path.samefile(p1, p2):
            return True
    except OSError:
        pass
    return p1.resolve() == p2.resolve()


def _write_text_atomic(path: str, content: str) -> None:
    target = Path(path)
    parent = target.parent if str(target.parent) else Path(".")
    fd, tmp_name = tempfile.mkstemp(prefix=".bench_tail_turns.", suffix=".tmp", dir=str(parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def words(count, state):
    """`count` fixture words from a 64-bit LCG, and the generator's next state."""
    if type(count) is not int or count < 0:
        raise ValueError("count must be a non-negative integer")
    if type(state) is not int:
        raise ValueError("state must be an integer")
    out = []
    for _ in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        out.append(WORDS[(state >> 33) % len(WORDS)])
    return " ".join(out), state


def conversation(messages, user_words, seed):
    """A reproducible chat of `messages` user turns of `user_words` words, each with a short assistant reply."""
    if type(messages) is not int or messages < 1:
        raise ValueError("messages must be a positive integer")
    if type(user_words) is not int or user_words < 1:
        raise ValueError("user_words must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    out, state = [], seed
    for _ in range(messages):
        text, state = words(user_words, state)
        reply, state = words(24, state)
        out += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
    return out, state


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _finite_nonneg(value):
    if type(value) not in (int, float):
        return False
    try:
        num = float(value)
    except OverflowError:
        return False
    return math.isfinite(num) and num >= 0.0


def _safe_median(values):
    nums = []
    for v in values:
        if _finite_nonneg(v):
            nums.append(float(v))
    if not nums:
        return None
    nums.sort()
    mid = len(nums) // 2
    if len(nums) % 2 == 1:
        return nums[mid]
    lo, hi = nums[mid - 1], nums[mid]
    out = lo + (hi - lo) / 2.0
    return out if math.isfinite(out) else None


def _sanitize_json(value):
    root_box: list = [None]
    stack: list = [(value, root_box, 0, False)]
    active: set[int] = set()
    while stack:
        node, parent, key, leaving = stack.pop()
        if leaving:
            active.discard(id(node))
            continue
        if isinstance(node, float):
            parent[key] = node if math.isfinite(node) else None
        elif isinstance(node, list):
            nid = id(node)
            if nid in active:
                raise ValueError("cyclic JSON structure")
            active.add(nid)
            copy: list = [None] * len(node)
            parent[key] = copy
            stack.append((node, None, None, True))
            for idx in range(len(node) - 1, -1, -1):
                stack.append((node[idx], copy, idx, False))
        elif isinstance(node, dict):
            nid = id(node)
            if nid in active:
                raise ValueError("cyclic JSON structure")
            active.add(nid)
            copy_dict: dict = {}
            parent[key] = copy_dict
            stack.append((node, None, None, True))
            items = list(node.items())
            for k, v in reversed(items):
                stack.append((v, copy_dict, k, False))
        else:
            parent[key] = node
    return root_box[0]


def completed_turn(row):
    return (isinstance(row, dict) and not row.get("error") and row.get("complete") is True
            and type(row.get("tokens")) is int and row["tokens"] > 0 and sha(row.get("output_sha256")))


def same_turn(a, b):
    """Completed turns must agree on length, token and output hashes, and any tool calls."""
    if not completed_turn(a) or not completed_turn(b) or a["tokens"] != b["tokens"]:
        return False
    if token_equal(a, b) is not True or a["output_sha256"] != b["output_sha256"]:
        return False
    if a.get("tool_sha256") is None and b.get("tool_sha256") is None:
        return True
    return sha(a.get("tool_sha256")) and a.get("tool_sha256") == b.get("tool_sha256")


def qualify(rows, reference=None):
    """Every turn completed with an observed output, each later turn reused a prefix, and token, output and
    tool-call hashes equal the reference report's turn by turn."""
    if not isinstance(rows, list) or not rows:
        return False
    if not all(completed_turn(r) for r in rows):
        return False
    if any(r.get("cache_state") != "reused" for r in rows[1:]):
        return False
    if reference is None:
        return True
    return isinstance(reference, list) and len(reference) == len(rows) and all(same_turn(a, b) for a, b in zip(rows, reference))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("model")
    p.add_argument("--messages", type=int, default=64, help="user turns of the retained conversation")
    p.add_argument("--user-words", type=int, default=400, help="words a retained user turn holds")
    p.add_argument("--tail-words", type=int, default=5, help="words of the user message each later turn adds")
    p.add_argument("--turns", type=int, default=8, help="turns after the first")
    p.add_argument("--tokens", type=int, default=8, help="reply tokens a turn")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--compare-file", help="an earlier report on the same fixture: hashes must be equal turn by turn")
    p.add_argument("--api-key-env", metavar="NAME", help="read the bearer API key from this environment variable")
    p.add_argument("--output")
    args = p.parse_args(argv)
    api_key = read_api_key(p, args.api_key_env)
    try:
        base = _valid_http_base(args.base)
        model = _valid_model(args.model)
    except ValueError as exc:
        p.error(str(exc))
    if min(args.messages, args.user_words, args.tail_words, args.turns, args.tokens) < 1:
        p.error("messages, user-words, tail-words, turns and tokens must be positive")
    if args.output:
        out_path = Path(args.output)
        parent = out_path.parent if str(out_path.parent) else Path(".")
        if out_path.is_dir() or not parent.is_dir():
            p.error("--output must target a file in an existing directory")
        if args.compare_file and _same_file(args.output, args.compare_file):
            p.error("--output must not overwrite --compare-file")
    messages, state = conversation(args.messages, args.user_words, args.seed)
    sent = []
    for _ in range(args.turns + 1):
        text, state = words(args.tail_words, state)
        sent.append(text)
    fixture_sha = hashlib.sha256(json.dumps([args.messages, args.user_words, args.seed, sent], allow_nan=False).encode()).hexdigest()
    reference = None
    if args.compare_file:
        try:
            with open(args.compare_file, encoding="utf-8") as f:
                other = _loads_json(f.read())
        except (OSError, ValueError):
            p.error("cannot read comparison report")
        if not isinstance(other, dict) or other.get("fixture_sha256") != fixture_sha or not isinstance(other.get("rows"), list):
            p.error("the compared report used another fixture or malformed rows")
        reference = other["rows"]
    rows = []
    for turn, text in enumerate(sent):
        messages = messages + [{"role": "user", "content": text}]
        item = {"name": f"turn{turn}", "kind": "chat", "messages": messages, "thinking_switch": True}
        run = bench.stream(base, model, item, args.tokens, 0, args.seed, api_key=api_key)
        rows.append(receipt(run, "first" if turn == 0 else "tail"))
        messages = messages + [{"role": "assistant", "content": "ok"}]
    tails = [r["ttft_s"] for r in rows[1:] if _finite_nonneg(r.get("ttft_s"))]
    report = {"schema_version": 1, "fixture_sha256": fixture_sha, "messages": args.messages,
              "user_words": args.user_words, "tail_words": args.tail_words, "requested_reply_tokens": args.tokens,
              "temperature": 0, "seed": args.seed, "rows": rows,
              "tail_ttft_median_s": _safe_median(tails),
              "equal_reference": None if reference is None else qualify(rows, reference),
              "qualified": qualify(rows, reference)}
    encoded = json.dumps(_sanitize_json(redact(report, api_key)), indent=2, allow_nan=False) + "\n"
    if args.output:
        _write_text_atomic(args.output, encoded)
    print(encoded, end="", flush=True)
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    sys.exit(main())
