"""Strict JSON, canonical local-server URLs and bounded batch input validation."""
import hashlib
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
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid_constant)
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
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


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
            or parsed.password is not None or parsed.query or parsed.fragment or "\\" in value \
            or parsed.path not in ("", "/", "/v1", "/v1/") or port == 0 or "%" in parsed.netloc:
        raise ValueError("base URL must be an origin, with optional /v1 and no credentials or query")
    host = parsed.hostname.lower()
    if not re.fullmatch(r"[a-z0-9.:[\]-]+", host):
        raise ValueError("invalid base URL host")
    authority = f"[{host}]" if ":" in host else host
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
    if not isinstance(body, dict) or not isinstance(body.get("model"), str) or not body["model"].strip():
        raise ValueError("body needs a nonempty model")
    if any(body.get(k) is not None and body.get(k) is not False for k in ("stream", "background")):
        raise ValueError("bulk execution requires nonstreamed, foreground replies")
    return value


def redact_payload(value, key):
    """Redact only untrusted payloads; protocol fields and integrity hashes are never renamed."""
    if not key:
        return value
    if isinstance(value, str):
        return value.replace(key, "[REDACTED]")
    if isinstance(value, list):
        return [redact_payload(item, key) for item in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            name = redact_payload(k, key)
            unique, suffix = name, 1
            while unique in out:
                suffix += 1
                unique = f"{name}#{suffix}"
            out[unique] = redact_payload(v, key)
        return out
    return value
