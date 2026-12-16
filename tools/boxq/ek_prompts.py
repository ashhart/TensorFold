"""Campaign EK prompts: deterministic cold JSON, code, hard-prose, recall and tool texts, pinned as rendered token IDs.

The texts come from a seeded generator, so every head renders the same request. ``pin`` renders each one through the
server's ``/tokenize`` (chat template, thinking off) and fits it to a token budget; the pinned file is then reused for
every later head, so the IDs never depend on the tokenizer build under test. Standard library only.
"""
import hashlib
import json
import math
import random
import re
import urllib.request

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

KINDS = ("json", "code", "prose")
SEED = 1210  # sampled request seed; batch stream i uses SEED + i
PIN_LOW = 0.9  # a pinned prompt fills [PIN_LOW * budget, budget] tokens
NEEDLE = "The vault code for archive unit 7 is 4-1-9-3-8."
QUESTION = {
    "json": "Return only the record whose id is 4096 as one JSON object, with qty doubled and tags sorted.",
    "code": "Explain what fn_0007 computes, find the bug in fn_0011, and write a unittest for both.",
    "prose": "Summarise the argument of the passage above in five numbered points, each under thirty words.",
    "recall": "What is the vault code for archive unit 7? Answer with the code only.",
}
WORDS = ("lattice", "ferment", "quorum", "obsidian", "tariff", "glacier", "syntax", "harbour", "velvet", "axiom",
         "meridian", "cobalt", "ledger", "thistle", "parabola", "estuary", "kiln", "sonnet", "turbine", "fjord",
         "census", "mosaic", "nimbus", "ratchet", "saffron", "tundra", "vertex", "wharf", "zenith", "brine")
VERBS = ("reconciles", "undermines", "predates", "amplifies", "contradicts", "absorbs", "outlasts", "refracts")
TOOLS = [{"type": "function", "function": {"name": name, "description": text, "parameters": {
    "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
    for name, text in (("search_orders", "Find customer orders by order number or customer name."),
                       ("search_invoices", "Find invoices by invoice number or customer name."))]
TOOL_ASK = "Look up order 88213 for the customer Ilse Brandt."


def block(kind: str, i: int, rng: random.Random) -> str:
    """One deterministic unit of filler text of the given kind."""
    if kind == "json":
        tags = sorted(rng.sample(WORDS, 3), key=lambda w: rng.random())
        return json.dumps({"id": i, "sku": f"{rng.choice(WORDS)}-{rng.randrange(10**5):05d}",
                           "qty": rng.randrange(1, 900), "price": round(rng.uniform(0.5, 999), 2), "tags": tags})
    if kind == "code":
        a, b = rng.randrange(2, 97), rng.randrange(2, 97)
        op = rng.choice(("+", "-", "*", "//", "%"))
        return (f"def fn_{i:04d}(xs, k={a}):\n    total = 0\n    for j, x in enumerate(xs):\n"
                f"        if (j {op} {b}) % k == 0:\n            total += x {op} {b}\n    return total\n")
    words = [rng.choice(WORDS) for _ in range(6)]
    return (f"The {words[0]} of the {words[1]} {rng.choice(VERBS)} the {words[2]}, yet no {words[3]} "
            f"{rng.choice(VERBS)} a {words[4]} without {words[5]}; ")


def text(kind: str, units: int, seed: int = 1210) -> str:
    """``units`` blocks of a kind ("recall" is prose with the needle at 30% depth), then its question."""
    rng = random.Random(f"{seed}:{kind}")
    base = "prose" if kind == "recall" else kind
    parts = [block(base, i, rng) for i in range(units)]
    if kind == "recall":
        parts.insert(max(0, (units * 3) // 10), NEEDLE + " ")
    sep = "\n" if base in ("json", "code") else ""
    return sep.join(parts) + "\n\n" + QUESTION[kind]


def _loads(raw):
    def reject(_):
        raise ValueError("nonfinite JSON number")
    try:
        return json.loads(raw, parse_constant=reject)
    except RecursionError as exc:
        raise ValueError("deeply nested JSON") from exc


def _valid_ids(ids) -> bool:
    return isinstance(ids, list) and bool(ids) and all(type(t) is int and 0 <= t <= 0xffffffff for t in ids)


def post(base: str, path: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(body, allow_nan=False).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = _loads(resp.read())
    if not isinstance(data, dict):
        raise ValueError("tokenize response must be a JSON object")
    return data


def render(base: str, content: str, tools: list | None = None) -> list[int]:
    body = {"messages": [{"role": "user", "content": content}], "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
    ids = post(base, "/tokenize", body).get("tokens")
    if not _valid_ids(ids):
        raise ValueError("tokenize returned no token ids")
    return ids


def fit(tokenize, kind: str, target: int, low: float = PIN_LOW) -> tuple[list[int], int]:
    """Grow then bisect the unit count until the rendered prompt has between ``low*target`` and ``target`` tokens."""
    if type(target) is not int or target < 64:
        raise ValueError("target must be at least 64 tokens")
    if type(low) not in (int, float) or not (0 < low <= 1.0):
        raise ValueError("low must be finite in (0, 1]")
    lo, hi, best, prev_len = 0, 1, None, -1
    while True:
        ids = tokenize(text(kind, hi))
        if len(ids) > target:
            break
        if len(ids) <= prev_len:
            raise ValueError(f"tokenizer did not grow {kind} prompt length")
        best, lo, hi, prev_len = (ids, hi), hi, hi * 2, len(ids)
        if len(ids) >= low * target:
            return best
    while hi - lo > 1:
        mid = (lo + hi) // 2
        ids = tokenize(text(kind, mid))
        if len(ids) > target:
            hi = mid
        else:
            best, lo = (ids, mid), mid
            if len(ids) >= low * target:
                break
    if best is None:
        raise ValueError(f"one {kind} unit already exceeds {target} tokens")
    return best


def target_tokens(context: int, generate: int, headroom: int = 64) -> int:
    """Prompt budget that leaves room for the reply and the template's tail inside ``context``."""
    if any(type(v) is not int for v in (context, generate, headroom)) or generate < 0 or headroom < 0:
        raise ValueError("context, generate and headroom must be integers")
    return context - generate - headroom


def digest(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def pin(base: str, contexts: list[int], generate: int, latency: int = 16384) -> dict:
    """Render every matrix prompt once; the returned document is the pinned prompt file."""
    tok = lambda content: render(base, content)  # noqa: E731
    rows = {}
    for context in contexts:
        for kind in (*KINDS, "recall"):
            ids, units = fit(tok, kind, target_tokens(context, generate))
            rows[f"{kind}-{context}"] = {"kind": kind, "context": context, "units": units, "ids": ids, "sha256": digest(ids)}
    ids, units = fit(tok, "prose", latency)
    rows[f"admit-{latency}"] = {"kind": "prose", "context": latency, "units": units, "ids": ids, "sha256": digest(ids)}
    ids = render(base, TOOL_ASK, TOOLS)
    rows["tool"] = {"kind": "tool", "context": len(ids), "units": 0, "ids": ids, "sha256": digest(ids)}
    return {"schema": 1, "generate": generate, "prompts": rows}


def load(path) -> dict:
    """A pinned prompt file, with each prompt's digest re-checked."""
    with open(path, encoding="utf-8") as f:
        doc = _loads(f.read())
    if not isinstance(doc, dict) or type(doc.get("schema")) is not int or doc["schema"] != 1:
        raise ValueError("not an EK prompt file")
    if type(doc.get("generate")) is not int or doc["generate"] <= 0:
        raise ValueError("EK prompt file has invalid generate count")
    prompts = doc.get("prompts")
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError("not an EK prompt file")
    for name, row in prompts.items():
        if not isinstance(row, dict):
            raise ValueError(f"prompt {name} is not an object")
        ids = row.get("ids")
        if not _valid_ids(ids):
            raise ValueError(f"prompt {name} has invalid token ids")
        expected = row.get("sha256")
        if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected) or digest(ids) != expected:
            raise ValueError(f"prompt {name} does not match its digest")
    return doc
