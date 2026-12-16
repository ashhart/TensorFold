"""Discover explicit thinking-off support once and label the requested benchmark mode."""
import http.client
import json
import math
import os
import urllib.parse
import urllib.request

from bench_auth import authorize

CAPABILITY_FIELDS = ("thinking_switch", "thinking_applicable")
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


def _reject_nonfinite(value: str):
    raise ValueError(f"nonfinite JSON constant: {value}")


def _finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"nonfinite JSON number: {token}")
    return val


def _unique_pairs(pairs):
    out = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = val
    return out


def _loads_json(text: str):
    _check_json_depth(text)
    return json.loads(
        text,
        parse_constant=_reject_nonfinite,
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


def discover(base: str, model: str, api_key: str | None = None) -> dict:
    """Only consistent booleans for this model are trusted; older servers remain unknown."""
    out = {"thinking_switch": None, "thinking_applicable": None}
    try:
        if type(model) is not str or not model:
            return out
        checked_base = _valid_http_base(base)
        request = urllib.request.Request(checked_base + "/v1/models", headers={"Accept": "application/json"})
        authorize(request, api_key)
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read(1_048_577)
        if len(raw) > 1_048_576:
            return out
        document = _loads_json(raw.decode("utf-8"))
        if not isinstance(document, dict) or not isinstance(document.get("data"), list):
            return out
        entries = [entry.get("capabilities", {}) for entry in document["data"]
                   if isinstance(entry, dict) and entry.get("id") == model]
        for field in out:
            bits = [entry.get(field) if isinstance(entry, dict) else None for entry in entries]
            if bits and all(type(bit) is bool and bit is bits[0] for bit in bits):
                out[field] = bits[0]
    except (OSError, http.client.HTTPException, ValueError, TypeError):
        pass
    return out


def configure(items: list[dict], capabilities: dict | bool | None) -> list[dict]:
    """Keep shared prompt definitions unchanged and retain unknown applicability for older servers."""
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("items must be a list of dictionaries")
    if isinstance(capabilities, dict):
        values = {k: capabilities[k] for k in CAPABILITY_FIELDS if k in capabilities}
    elif capabilities is None or type(capabilities) is bool:
        values = {"thinking_switch": capabilities}
    else:
        raise ValueError("capabilities must be a dict, bool, or None")
    return [{**item, **values} for item in items]


def mode(item: dict) -> str:
    """Distinguish a verified off request, an unverified off request and a known unsupported switch."""
    if not isinstance(item, dict):
        raise ValueError("item must be a dictionary")
    if item.get("kind") != "chat" or item.get("thinking_applicable") is False:
        return "not applicable"
    switch = item.get("thinking_switch")
    if switch is True:
        return "off"
    return "default (thinking off unsupported)" if switch is False else "off requested (unverified)"


def request_off(item: dict) -> bool:
    if not isinstance(item, dict):
        raise ValueError("item must be a dictionary")
    return item.get("kind") == "chat" and item.get("thinking_applicable") is not False and item.get("thinking_switch") is not False


def receipt(item: dict) -> dict:
    if not isinstance(item, dict):
        raise ValueError("item must be a dictionary")
    return {"thinking": mode(item), "thinking_off_requested": request_off(item),
            "thinking_switch": item.get("thinking_switch"), "thinking_applicable": item.get("thinking_applicable")}


def load_comparison(path: str | None) -> list[dict]:
    if path is None:
        return []
    if not isinstance(path, (str, os.PathLike)) or not os.fspath(path):
        raise ValueError("comparison receipt path must be a non-empty path")
    try:
        with open(path, encoding="utf-8") as source:
            value = _loads_json(source.read())
    except UnicodeDecodeError as exc:
        raise ValueError("comparison receipt must be valid UTF-8 JSON") from exc
    rows = value.get("cells") if isinstance(value, dict) else value
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("comparison receipt must hold a row list or cells list")
    for row in rows:
        if "thinking" in row and not isinstance(row["thinking"], str):
            raise ValueError("comparison receipt thinking must be a string")
        if "thinking_modes" in row:
            modes = row["thinking_modes"]
            if not isinstance(modes, list) or not all(isinstance(m, str) for m in modes):
                raise ValueError("comparison receipt thinking_modes must be a list of strings")
    return rows


def _key_part(value):
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int:
        return ("num", value)
    if type(value) is float:
        if not math.isfinite(value):
            return ("nonfinite", object())
        return ("num", int(value)) if value.is_integer() else ("num", value)
    return ("other", value)


def comparison(row: dict, previous: list[dict]) -> dict:
    if not isinstance(row, dict):
        raise ValueError("row must be a dictionary")
    if not isinstance(previous, list) or not all(isinstance(old, dict) for old in previous):
        raise ValueError("previous must be a list of dictionaries")

    def key(value):
        prompt = value.get("prompt")
        if prompt == "gpu-chat":
            prompt = "gpu-chat-no-think"
        return prompt, _key_part(value.get("temperature")), _key_part(value.get("streams"))

    def label(value):
        modes = value.get("thinking_modes")
        if isinstance(modes, list) and modes and all(isinstance(m, str) and m for m in modes):
            return ", ".join(modes)
        thinking = value.get("thinking")
        return thinking if isinstance(thinking, str) and thinking else "unknown"

    matches = [old for old in previous if key(old) == key(row)]
    if not matches:
        return row
    same = all(label(old) == label(row) for old in matches)
    out = {**row, "thinking_comparable": same}
    if not same:
        out["comparison_warning"] = "Thinking labels differ; do not compare these rates"
        out["comparison_thinking"] = sorted({label(old) for old in matches})
    return out
