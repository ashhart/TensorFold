"""Strict JSON, canonical local-server URLs and bounded batch input validation."""
import hashlib
import ipaddress
import json
import math
import re
from urllib.parse import urlsplit

PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/embeddings",
                   "/v1/rerank", "/v2/rerank", "/v1/score", "/v1/decisions"})
MAX_LINE = 1024 * 1024
MAX_INPUT = 512 * 1024 * 1024
MAX_ROWS = 100_000
MAX_DEPTH = 64


def pairs(items):
    """Reject duplicate keys at every object depth."""
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def invalid_constant(_):
    raise ValueError("non-finite JSON number")


def loads(raw):
    """Refuse non-UTF-8, BOMs, duplicate keys, non-finite numbers, surrogates and excessive nesting."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="strict")
    elif not isinstance(raw, str):
        raise ValueError("JSON input must be str or bytes")
    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid_constant)
    except RecursionError as exc:
        raise ValueError("JSON nesting limit") from exc
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise ValueError("JSON nesting limit")
        if isinstance(item, dict):
            stack.extend((v, depth + 1) for v in item.values())
            stack.extend((k, depth + 1) for k in item)
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)
        elif isinstance(item, str):
            item.encode("utf-8", errors="strict")
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("non-finite JSON number")
    return value


def dumps(value):
    try:
        encoded = json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except RecursionError as exc:
        raise ValueError("JSON nesting limit") from exc
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise ValueError("JSON nesting limit")
        if isinstance(item, str):
            item.encode("utf-8", errors="strict")
        elif isinstance(item, dict):
            stack.extend((k, depth + 1) for k in item)
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend((v, depth + 1) for v in item)
    return encoded.encode("ascii")


def digest(value):
    return hashlib.sha256(dumps(value)).hexdigest()


def origin(value):
    """Accept an explicit HTTP(S) origin, optionally ending in /v1; no credentials, query or redirects."""
    if not isinstance(value, str) or not value or any(ord(c) <= 32 or ord(c) >= 127 for c in value):
        raise ValueError("base URL must be a printable ASCII HTTP(S) origin")
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid base URL port") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None \
            or parsed.password is not None or parsed.query or parsed.fragment or "?" in value or "#" in value \
            or "\\" in value or parsed.path not in ("", "/", "/v1", "/v1/") or port == 0 or "%" in parsed.netloc:
        raise ValueError("base URL must be an origin, with optional /v1 and no credentials or query")
    netloc = parsed.netloc
    if netloc.startswith("["):
        end = netloc.find("]")
        if end < 0:
            raise ValueError("invalid base URL host")
        host_raw, rest = netloc[1:end], netloc[end + 1:]
        if rest:
            if not rest.startswith(":") or not re.fullmatch(r"[1-9][0-9]*", rest[1:]):
                raise ValueError("invalid base URL port")
        try:
            host = ipaddress.IPv6Address(host_raw).compressed
        except ValueError as exc:
            raise ValueError("invalid base URL host") from exc
        authority = f"[{host}]"
    else:
        if "[" in netloc or "]" in netloc:
            raise ValueError("invalid base URL host")
        if ":" in netloc:
            _, port_text = netloc.split(":", 1)
            if not re.fullmatch(r"[1-9][0-9]*", port_text):
                raise ValueError("invalid base URL port")
        host = parsed.hostname.lower()
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*", host):
            raise ValueError("invalid base URL host")
        authority = host
    default = 443 if parsed.scheme == "https" else 80
    if port is not None and port != default:
        authority += f":{port}"
    return f"{parsed.scheme}://{authority}"


def entry(value):
    """One batch API request; execution is local to the selected origin and never follows an item URL."""
    if not isinstance(value, dict) or set(value) != {"custom_id", "method", "url", "body"}:
        raise ValueError("each row needs exactly custom_id, method, url and body")
    identity = value["custom_id"]
    if not isinstance(identity, str) or not 1 <= len(identity.encode()) <= 256 \
            or any(ord(c) < 32 or ord(c) == 127 for c in identity):
        raise ValueError("custom_id must be nonempty text of at most 256 UTF-8 bytes without controls")
    if value["method"] != "POST" or value["url"] not in PATHS:
        raise ValueError("batch row requires POST to a supported /v1 or /v2 inference path")
    body = value["body"]
    if not isinstance(body, dict) or not isinstance(body.get("model"), str) or not body["model"].strip() \
            or any(ord(c) < 32 or ord(c) == 127 for c in body["model"]):
        raise ValueError("body needs a nonempty model")
    if any(body.get(k) is not None and body.get(k) is not False for k in ("stream", "background")):
        raise ValueError("bulk execution requires nonstreamed, foreground replies")
    return value


_TUPLE_DONE = object()


def redact_payload(value, key):
    """Redact only untrusted payloads; protocol fields and integrity hashes are never renamed."""
    if key is None or key == "":
        return value
    if not isinstance(key, str):
        raise ValueError("redaction key must be a string")
    root = [None]
    stack = [(value, root, 0)]
    while stack:
        item, target, slot = stack.pop()
        if item is _TUPLE_DONE:
            pos, buf = slot
            target[pos] = tuple(buf)
        elif isinstance(item, str):
            target[slot] = item.replace(key, "[REDACTED]")
        elif isinstance(item, list):
            out = [None] * len(item)
            target[slot] = out
            for idx in range(len(item) - 1, -1, -1):
                stack.append((item[idx], out, idx))
        elif isinstance(item, tuple):
            buf = [None] * len(item)
            stack.append((_TUPLE_DONE, target, (slot, buf)))
            for idx in range(len(item) - 1, -1, -1):
                stack.append((item[idx], buf, idx))
        elif isinstance(item, dict):
            out = {}
            target[slot] = out
            entries = []
            for k, v in item.items():
                name = k.replace(key, "[REDACTED]") if isinstance(k, str) else k
                unique, suffix = name, 1
                while unique in out:
                    suffix += 1
                    unique = f"{name}#{suffix}"
                out[unique] = None
                entries.append((v, unique))
            for v, unique in reversed(entries):
                stack.append((v, out, unique))
        else:
            target[slot] = item
    return root[0]
