"""Seeded agent traffic with measured assistant replies; tokenization sizes fixtures, never usage counters."""
import hashlib
import json
import math
import random
import threading
import urllib.request
from urllib.parse import urlsplit

from bench_auth import authorize

MIDPOINT_TRACES = ("agent_cohorts", "agent_edits")
SHAPES = ("agent_loops", *MIDPOINT_TRACES)
PARAGRAPH = "alpha beta gamma delta epsilon. A public cache measurement uses fixed words and recorded steps.\n"
_MAX_JSON_DEPTH = 128
_MAX_RESPONSE_BYTES = 16_777_216
_MAX_FIXTURE_TOKENS = 4_000_000


def _check_json_depth(text, limit=_MAX_JSON_DEPTH):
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
                raise ValueError("invalid_tokenizer_response")
        elif ch in "]}" and depth > 0:
            depth -= 1


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite_tokenizer_response")
    return value


def _unique_pairs(pairs):
    out = {}
    for key, val in pairs:
        if key in out:
            raise ValueError("invalid_tokenizer_response")
        out[key] = val
    return out


def _check_tree_depth(value, limit=_MAX_JSON_DEPTH):
    stack = [(value, 0, False)]
    active = set()
    while stack:
        node, depth, leaving = stack.pop()
        if leaving:
            active.discard(id(node))
            continue
        if isinstance(node, (dict, list, tuple)):
            next_depth = depth + 1
            if next_depth > limit:
                raise ValueError("nested_structure_too_deep")
            node_id = id(node)
            if node_id in active:
                raise ValueError("cyclic_structure")
            active.add(node_id)
            stack.append((node, depth, True))
            items = node.values() if isinstance(node, dict) else node
            for child in items:
                stack.append((child, next_depth, False))


def _has_control_chars(value):
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _positive_int(value, message, limit=None):
    if type(value) is not int or value < 1 or (limit is not None and value > limit):
        raise ValueError(message)
    return value


def _positive_finite(value, message):
    if type(value) not in (int, float):
        raise ValueError(message)
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(numeric) or numeric <= 0 or numeric > threading.TIMEOUT_MAX:
        raise ValueError(message)
    return numeric


def _validate_base(base):
    if not isinstance(base, str) or not base or any(ord(ch) <= 32 or ord(ch) == 127 for ch in base):
        raise ValueError("invalid_base_url")
    try:
        parsed = urlsplit(base)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid_base_url") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("invalid_base_url")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError("invalid_base_url")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("invalid_base_url")
    return base.rstrip("/")


def _validate_path(path):
    if (not isinstance(path, str) or not path.startswith("/") or path.startswith("//")
            or any(ord(ch) <= 32 or ord(ch) == 127 for ch in path)
            or "?" in path or "#" in path or ".." in path.split("/")):
        raise ValueError("invalid_tokenizer_path")
    return path


def _loads_object(raw):
    def reject(_):
        raise ValueError("nonfinite_tokenizer_response")

    if isinstance(raw, (bytes, bytearray)):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid_tokenizer_response") from exc
    elif type(raw) is str:
        text = raw
    else:
        raise ValueError("invalid_tokenizer_response")
    _check_json_depth(text)
    value = json.loads(text, parse_constant=reject, parse_float=_finite_float, object_pairs_hook=_unique_pairs)
    if type(value) is not dict:
        raise ValueError("invalid_tokenizer_response")
    return value


def _validate_settings(settings, *, need_prefix=False, need_schedule=False, need_seed=False):
    if type(settings) is not dict:
        raise ValueError("invalid_settings")
    trace = settings.get("trace")
    if trace not in SHAPES:
        raise ValueError("invalid_trace")
    if need_prefix:
        _positive_int(settings.get("prefix_tokens"), "invalid_prefix_tokens")
    if need_schedule:
        _positive_int(settings.get("conversations"), "invalid_conversations")
        rounds = _positive_int(settings.get("rounds"), "invalid_rounds")
        if trace in MIDPOINT_TRACES and rounds < 2:
            raise ValueError("midpoint_trace_requires_two_rounds")
    if need_seed and type(settings.get("seed")) is not int:
        raise ValueError("invalid_seed")


def digest(value):
    _check_tree_depth(value)
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


class Texts:
    """Build public text of a verified standalone token count using the selected server's tokenizer."""

    def __init__(self, base, model, timeout, api_key=None):
        self.base = _validate_base(base)
        if not isinstance(model, str) or not model.strip() or _has_control_chars(model):
            raise ValueError("invalid_model")
        self.model = model
        self.timeout = _positive_finite(timeout, "invalid_timeout")
        self.key = api_key
        self.cache = {}

    def post(self, path, body):
        checked_path = _validate_path(path)
        if type(body) is not dict:
            raise ValueError("invalid_tokenizer_body")
        _check_tree_depth(body)
        payload = json.dumps({"model": self.model, **body}, allow_nan=False).encode()
        request = urllib.request.Request(self.base + checked_path, payload, {"Content-Type": "application/json"})
        authorize(request, self.key)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise ValueError("invalid_tokenizer_status")
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise ValueError("tokenizer_response_too_large")
        return _loads_object(raw)

    def tokenize(self, text):
        if type(text) is not str:
            raise ValueError("invalid_tokenizer_prompt")
        ids = self.post("/tokenize", {"prompt": text, "add_special_tokens": False}).get("tokens")
        if not isinstance(ids, list) or not ids or any(type(n) is not int or not 0 <= n <= 0xffffffff for n in ids):
            raise ValueError("invalid_tokenizer_ids")
        return ids

    def text(self, count, label="fixture"):
        _positive_int(count, "invalid_fixture_count", limit=_MAX_FIXTURE_TOKENS)
        if type(label) is not str:
            raise ValueError("invalid_fixture_label")
        key = count, label
        if key not in self.cache:
            repetitions = max(1, count // 8)
            previous = None
            for _ in range(16):
                source = label + "\n" + PARAGRAPH * repetitions
                ids = self.tokenize(source)
                if len(ids) >= count:
                    break
                if previous is not None and len(ids) <= previous:
                    raise ValueError("tokenizer_cannot_size_fixture")
                previous = len(ids)
                repetitions *= 2
            else:
                raise ValueError("tokenizer_cannot_size_fixture")
            ids = ids[:count]
            text = self.post("/detokenize", {"tokens": ids}).get("prompt")
            if not isinstance(text, str) or self.tokenize(text) != ids:
                raise ValueError("fixture_token_roundtrip_failed")
            self.cache[key] = text, {"tokens": count, "text_sha256": digest(text), "ids_sha256": digest(ids)}
        return self.cache[key]


def prepare(texts, settings):
    if not callable(getattr(texts, "text", None)):
        raise ValueError("invalid_texts_client")
    _validate_settings(settings, need_prefix=True, need_seed=True)
    prefix = _positive_int(settings["prefix_tokens"], "invalid_prefix_tokens", limit=_MAX_FIXTURE_TOKENS // 2)
    trace = settings["trace"]
    phases = 2 if trace == "agent_cohorts" else 1
    fixture_trace = "agent_loops" if trace == "agent_edits" else trace
    systems = [texts.text(prefix, f"{word} public {fixture_trace} seed {settings['seed']} cohort {i}")
               for i, word in enumerate(("amber", "zeta")[:phases])]
    if phases == 2 and systems[0][1]["ids_sha256"] == systems[1][1]["ids_sha256"]:
        raise ValueError("cohort_system_prefixes_not_distinct")
    initial = [texts.text(prefix + i * max(1, prefix // 8))[0] for i in range(3)]
    growth = texts.text(max(1, prefix // 16))[0]
    sizes = [max(1, prefix // 8), max(1, prefix // 2), prefix, max(1, prefix * 375 // 256)]
    one_offs = [texts.text(size)[0] for size in sizes]
    return systems, initial, growth, one_offs


def request_schedule(settings):
    """Yield the expected identity of each request in order."""
    _validate_settings(settings, need_schedule=True)
    conversations, rounds = settings["conversations"], settings["rounds"]
    trace, midpoint = settings["trace"], rounds // 2
    serial = 0
    for round_number in range(rounds):
        phase = int(trace == "agent_cohorts" and round_number >= midpoint)
        turn = round_number - (midpoint if trace in MIDPOINT_TRACES and round_number >= midpoint else 0)
        for slot in range(conversations):
            yield {"conversation": phase * conversations + slot, "round": round_number, "turn": turn, "kind": "agent"}
            for _ in range(2):
                yield {"conversation": f"oneoff-{serial:08d}", "round": round_number, "turn": 0, "kind": "one_off"}
                serial += 1


def requests(settings, fixtures):
    """Yield scheduled prompts and let the caller append each assistant reply to its history."""
    _validate_settings(settings, need_schedule=True, need_seed=True)
    if not isinstance(fixtures, tuple) or len(fixtures) != 4:
        raise ValueError("invalid_fixtures")
    systems, initial, growth, one_offs = fixtures
    phases = 2 if settings["trace"] == "agent_cohorts" else 1
    if (not isinstance(systems, list) or len(systems) < phases
            or any(not isinstance(item, (tuple, list)) or len(item) != 2 or type(item[0]) is not str
                   for item in systems[:phases])):
        raise ValueError("invalid_system_fixtures")
    if (not isinstance(initial, list) or len(initial) < 3 or not isinstance(growth, str)
            or any(type(item) is not str for item in initial[:3])):
        raise ValueError("invalid_conversation_fixtures")
    if not isinstance(one_offs, list) or not one_offs or any(type(item) is not str for item in one_offs):
        raise ValueError("invalid_one_off_fixtures")
    rng = random.Random(settings["seed"])
    histories, previous_phase = {}, None
    for identity in request_schedule(settings):
        conversation = identity["conversation"]
        if identity["kind"] == "one_off":
            yield identity, [{"role": "user", "content": conversation + "\n" + rng.choice(one_offs)}]
            continue
        phase, slot = divmod(conversation, settings["conversations"])
        if phase != previous_phase:
            histories.clear()
            previous_phase = phase
        editing = settings["trace"] == "agent_edits" and identity["round"] == settings["rounds"] // 2
        if conversation not in histories or editing:
            opening = "begins with a revised task" if editing else "begins"
            histories[conversation] = [{"role": "system", "content": systems[phase][0]},
                                       {"role": "user", "content": f"Conversation {conversation} {opening}.\n" + initial[slot % 3]}]
        else:
            turn = identity["turn"]
            histories[conversation].append({"role": "user", "content": f"Conversation {conversation}, step {turn}.\n" + growth})
        yield identity, histories[conversation]
