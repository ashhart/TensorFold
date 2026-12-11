"""The quality receipt's own prompt texts (domains, tool-call probes, needles), pinned once through ``/tokenize``."""
import hashlib
import json
import random
from qr_receipt import QualityError, digest

PACK_SCHEMA = "tensorfold.quality-receipt.pack/1"
DOMAINS = {
    "code": (
        "Write a Python function merge_intervals(intervals) that merges overlapping closed intervals given as "
        "(start, end) tuples, then state its time complexity in one sentence.",
        "Here is a Zig function:\n\nfn sum(xs: []const u32) u64 {\n    var total: u64 = 0;\n"
        "    for (xs) |x| total += x;\n    return total;\n}\n\nChange it to return null once the running total "
        "passes a limit given as a second argument, and add one test.",
        "Explain step by step what this shell pipeline prints: "
        "git log --format=%ae | sort | uniq -c | sort -rn | head -5",
    ),
    "prose": (
        "Write a short paragraph about a lighthouse keeper's last night before the light is automated.",
        "In one balanced paragraph, weigh renting against buying a home in a city where prices keep rising.",
        "Explain to a curious twelve-year-old how a river delta forms.",
    ),
    "json": (
        "Return a JSON object for a made-up bookshop with keys name, city, founded (a year), genres (three strings) "
        "and open_sundays (a boolean). Output only the JSON.",
        "Turn this into a JSON array of objects with sku, qty and price: widget-7 x3 at 4.50; gasket-2 x10 at 0.35; "
        "flange-9 x1 at 12.00. Output only the JSON.",
        "Write the JSON arguments for create_event(title, date, attendees) to book a design review on 2027-03-04 "
        "with Priya and Tomas. Output only the JSON object.",
    ),
    "math": (
        "A train leaves at 09:40 and covers 214 km at an average of 82 km/h. When does it arrive? Show the working.",
        "Solve 3(x - 4) + 7 = 2x + 9 for x, one step per line.",
        "What is the sum of the first 40 odd numbers? Explain the pattern you use.",
    ),
    "multilingual": (
        "Traduisez en anglais, puis expliquez en deux phrases : « Il ne faut pas vendre la peau de l'ours avant "
        "de l'avoir tué. »",
        "Erkläre in drei Sätzen, wie eine Wärmepumpe im Winter ein Haus heizt.",
        "用三句话解释为什么天空是蓝色的。",
        "日本の四季について、短い段落で説明してください。",
    ),
}


def tool(name, about, /, **params):
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in params.items()}, "required": list(params)}}}


# Each ask leans a little towards a rival, so the right call wins by a small margin; ``expect`` is the right text.
PROBES = (
    {"name": "tool-billing", "expect": "search_invoices", "rivals": ["search_orders"],
     "ask": "Pull up billing document 2207 for Marta Kowalski; she says her order was charged twice.",
     "tools": [tool("search_orders", "Find customer orders by order number or customer name.", query="string"),
               tool("search_invoices", "Find invoices and billing documents by number or customer.", query="string")]},
    {"name": "tool-forecast", "expect": "get_forecast", "rivals": ["get_current_weather"],
     "ask": "Will I need an umbrella in Porto tomorrow afternoon?",
     "tools": [tool("get_current_weather", "Current conditions at a place.", city="string"),
               tool("get_forecast", "Hourly forecast for a place and day.", city="string", day="string")]},
    {"name": "tool-currency", "expect": "CHF", "rivals": ["EUR"],
     "ask": "I have 250 Swiss francs left from the trip. How many euros is that?",
     "tools": [tool("convert_currency", "Convert an amount between ISO 4217 currency codes.", amount="number",
                    source="string", target="string")]},
    {"name": "tool-timer", "expect": "set_timer", "rivals": ["create_reminder"],
     "ask": "Ping me in nine minutes so I take the bread out of the oven.",
     "tools": [tool("set_timer", "Start a countdown in minutes.", minutes="integer"),
               tool("create_reminder", "Remind the user with a text at a clock time.", text="string", at="string")]},
)
SUBJECTS = ("the surveyor", "a ferry clerk", "the orchard", "our committee", "the night shift", "a quarry town",
            "the archivist", "the tide table", "a glassworks", "the county road")
ACTIONS = ("revised", "postponed", "measured", "argued about", "repainted", "catalogued", "rebuilt", "inspected")
OBJECTS = ("the north fence", "a ledger of rainfall", "the pump house", "an old timetable", "the winter rota",
           "a crate of seed potatoes", "the harbour lamps", "a survey of hedges")
ADJECTIVES = ("amber", "cobalt", "silent", "northern", "crimson", "hollow", "brisk", "velvet")
NOUNS = ("falcon", "lantern", "harrow", "meadow", "anchor", "thimble", "quarry", "beacon")


def needle(length, seed=1211):
    """A cabinet number and its access phrase, fixed by the needle's token length."""
    rng = random.Random(f"{seed}:{length}")
    return rng.randrange(10, 99), f"{rng.choice(ADJECTIVES)}-{rng.choice(NOUNS)}-{rng.randrange(1000, 9999)}"


def haystack(length, units, depth):
    """``units`` filler sentences with the needle at ``depth``, then the question."""
    cabinet, answer = needle(length)
    rng = random.Random(f"filler:{length}")
    parts = [f"{rng.choice(SUBJECTS).capitalize()} {rng.choice(ACTIONS)} {rng.choice(OBJECTS)} in week "
             f"{rng.randrange(1, 53)}." for _ in range(units)]
    parts.insert(int(units * depth), f"Note for the archive: the access phrase for cabinet {cabinet} is {answer}.")
    return " ".join(parts) + (f"\n\nWhat is the access phrase for cabinet {cabinet}? "
                              "Answer with the phrase only."), answer


def fit(render, length, target, depth, low=0.9):
    """Grow then bisect the filler until the rendered prompt has between ``low*target`` and ``target`` tokens."""
    lo, hi, best = 0, 1, None
    while True:
        text, answer = haystack(length, hi, depth)
        ids = render(text)
        if len(ids) > target:
            break
        best, lo, hi = (ids, answer), hi, hi * 2
        if len(ids) >= low * target:
            return best
    while hi - lo > 1:
        mid = (lo + hi) // 2
        text, answer = haystack(length, mid, depth)
        ids = render(text)
        if len(ids) > target:
            hi = mid
        else:
            best, lo = (ids, answer), mid
            if len(ids) >= low * target:
                break
    if best is None:
        raise QualityError(f"a needle prompt does not fit {target} tokens")
    return best


def texts_sha256():
    """Identifies this file's texts, whatever tokenizer pins them."""
    texts = [DOMAINS, PROBES, SUBJECTS, ACTIONS, OBJECTS, ADJECTIVES, NOUNS, haystack(0, 2, 0.5)]
    return hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()


def pin(tokenize, tokens=64, needle_tokens=24, lengths=(4096, 16384, 32768), depth=0.4):
    """The pinned pack: ``tokenize(messages, tools)`` renders a chat prompt to ids; ``tokens`` per reply."""
    def item(name, kind, ids, n, **extra):
        return dict(name=name, kind=kind, ids=ids, sha256=digest(ids), tokens=n, **extra)

    def user(text):
        return [{"role": "user", "content": text}]
    items = [item(f"{domain}-{i}", "domain", tokenize(user(ask), None), tokens, domain=domain)
             for domain, asks in DOMAINS.items() for i, ask in enumerate(asks, 1)]
    items += [item(p["name"], "tool", tokenize(user(p["ask"]), p["tools"]), tokens, expect=p["expect"],
                   rivals=p["rivals"]) for p in PROBES]
    for length in lengths:
        ids, answer = fit(lambda text: tokenize(user(text), None), length, length - needle_tokens - 64, depth)
        items.append(item(f"needle-{length}", "needle", ids, needle_tokens, length=length, answer=answer))
    return {"schema": PACK_SCHEMA, "texts_sha256": texts_sha256(), "items": items}


def load(path):
    """A pinned pack and its file's sha256, each prompt's digest checked."""
    with open(path, "rb") as f:
        raw = f.read()
    doc = json.loads(raw)
    if doc.get("schema") != PACK_SCHEMA or not isinstance(doc.get("items"), list):
        raise QualityError("not a quality-receipt prompt pack")
    for item in doc["items"]:
        if digest(item["ids"]) != item["sha256"]:
            raise QualityError(f"pack item {item['name']} does not match its digest")
    return doc, hashlib.sha256(raw).hexdigest()
