import hashlib
import http.client
import json
import math
import os
import socket
import threading
import time

_MAX_JSON_DEPTH = 128
_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_ROWS = 100_000
_UINT32_LIMIT = 1 << 32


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
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "]}" and depth > 0:
            depth -= 1


def _reject_constant(token):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number: {token}")
    return value


def _unique_pairs(pairs):
    out = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key}")
        out[key] = val
    return out


def _loads_json(raw):
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > _MAX_JSON_BYTES:
            raise ValueError("JSON payload too large")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 JSON payload") from exc
    elif type(raw) is str:
        if len(raw.encode("utf-8")) > _MAX_JSON_BYTES:
            raise ValueError("JSON payload too large")
        text = raw
    else:
        raise ValueError("Invalid JSON payload type")
    _check_json_depth(text)
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float, object_pairs_hook=_unique_pairs)


def _load_json_response(response):
    raw = response.read(_MAX_JSON_BYTES + 1)
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > _MAX_JSON_BYTES:
        raise ValueError("JSON response too large")
    return _loads_json(raw)


def _whole(value, message, upper=None):
    if type(value) is not int or value < 0 or (upper is not None and value >= upper):
        raise ValueError(message)
    return value


def _finite_number(value, message):
    if type(value) not in (int, float):
        raise ValueError(message)
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(numeric):
        raise ValueError(message)
    return numeric


def _positive_timeout(value):
    numeric = _finite_number(value, "Invalid timeout")
    if numeric <= 0 or numeric > threading.TIMEOUT_MAX:
        raise ValueError("Invalid timeout")
    return numeric


def _valid_socket_path(path):
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError("Invalid socket path")
    text = os.fspath(path)
    if type(text) is not str or not text.strip() or "\x00" in text:
        raise ValueError("Invalid socket path")
    return text


def _valid_endpoint(endpoint):
    if (type(endpoint) is not str or not endpoint.startswith("/") or endpoint.startswith("//")
            or any(ord(ch) <= 32 or ord(ch) == 127 for ch in endpoint)
            or "?" in endpoint or "#" in endpoint):
        raise ValueError("Invalid endpoint")
    return endpoint


def digest(data):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("Invalid digest input")
    return hashlib.sha256(data).hexdigest()


def request_body(item, rows):
    if type(rows) is not int or not 1 <= rows <= _MAX_ROWS:
        raise ValueError("Invalid row count")
    if type(item) is not int or not 0 <= item < rows:
        raise ValueError("Invalid item index")
    catalog = "".join(f"Item {j} contains {13*j+7} units.\n" for j in range(rows))
    system = "Use this inventory to answer. Give just the item number.\n" + catalog
    return dict(model="burst", messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": f"Which item contains {13*item+7} units?"},
    ], max_tokens=16, temperature=0, stream=True, return_token_ids=True,
        stream_options=dict(tensorfold_token_stream_version=1, include_usage=True))


class LocalHTTP(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        checked_path = _valid_socket_path(path)
        checked_timeout = _positive_timeout(timeout)
        super().__init__("localhost", timeout=checked_timeout)
        self.path = checked_path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def exchange(path, endpoint, body=None, receive=_load_json_response, timeout=180):
    checked_path = _valid_socket_path(path)
    checked_endpoint = _valid_endpoint(endpoint)
    checked_timeout = _positive_timeout(timeout)
    if body is not None and not isinstance(body, (bytes, bytearray, str)):
        raise ValueError("Invalid request body")
    if not callable(receive):
        raise ValueError("Invalid response receiver")
    conn = LocalHTTP(checked_path, checked_timeout)
    try:
        conn.request("GET" if body is None else "POST", checked_endpoint, body,
                     headers={"Content-Type": "application/json", "Connection": "close"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{checked_endpoint} returned {response.status}")
            return receive(response)
    finally:
        conn.close()


def parse(stream, start):
    start_ts = _finite_number(start, "Invalid stream start time")
    if isinstance(stream, (bytes, bytearray, str)):
        raise ValueError("Invalid stream input")
    ids, parts = [], []
    finish = usage = first = None
    for line in stream:
        if not isinstance(line, (bytes, bytearray)):
            raise ValueError("Invalid stream line")
        if len(line) > _MAX_JSON_BYTES:
            raise ValueError("Stream line too large")
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        event = _loads_json(payload)
        if type(event) is not dict:
            raise ValueError("Invalid stream event")
        if event.get("error") is not None:
            raise ValueError("Stream failed")
        if event.get("object") == "tensorfold.token.chunk":
            if (type(event.get("version")) is not int or event["version"] != 1
                    or type(event.get("offset")) is not int or event["offset"] != len(ids)):
                raise ValueError("Discontinuous committed stream")
            tokens = event.get("token_ids")
            if not isinstance(tokens, list) or any(type(t) is not int or not 0 <= t < _UINT32_LIMIT for t in tokens):
                raise ValueError("Invalid committed tokens")
            ids.extend(tokens)
            if first is None and ids:
                delta = time.monotonic() - start_ts
                if not math.isfinite(delta):
                    raise ValueError("Invalid stream timing")
                first = max(0.0, delta)
        choices = event.get("choices")
        if choices is not None and not isinstance(choices, list):
            raise ValueError("Invalid stream choices")
        for c in choices or []:
            if not isinstance(c, dict):
                continue
            delta = c.get("delta")
            if delta is not None and not isinstance(delta, dict):
                raise ValueError("Invalid stream delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if content is not None:
                    if type(content) is not str:
                        raise ValueError("Invalid stream delta content")
                    parts.append(content)
            raw_finish = c.get("finish_reason")
            if raw_finish is not None:
                if type(raw_finish) is not str or not raw_finish:
                    raise ValueError("Invalid finish reason")
                finish = raw_finish
        raw_usage = event.get("usage")
        if raw_usage is not None:
            if type(raw_usage) is not dict:
                raise ValueError("Invalid stream usage")
            usage = raw_usage
    else:
        raise ValueError("No completion boundary")
    if not finish or first is None or type(usage) is not dict:
        raise ValueError("Incomplete receipt")
    completion_tokens = _whole(usage.get("completion_tokens"), "Incomplete receipt")
    prompt_tokens = _whole(usage.get("prompt_tokens"), "Incomplete receipt")
    details = usage.get("prompt_tokens_details")
    if type(details) is not dict:
        raise ValueError("Incomplete receipt")
    cached = _whole(details.get("cached_tokens"), "Invalid reused length")
    if len(ids) != completion_tokens:
        raise ValueError("Incomplete receipt")
    if not 0 <= cached <= prompt_tokens:
        raise ValueError("Invalid reused length")
    return dict(first=first, ids=ids, finish=finish, usage=usage, text="".join(parts))


def measure(path, item, rows, barrier):
    checked_path = _valid_socket_path(path)
    if not callable(getattr(barrier, "wait", None)):
        raise ValueError("Invalid barrier")
    body = json.dumps(request_body(item, rows), allow_nan=False).encode()
    barrier.wait(timeout=20)
    start = time.monotonic()
    result = exchange(checked_path, "/v1/chat/completions", body, lambda r: parse(r, start))
    elapsed = time.monotonic() - start
    text = result.pop("text")
    return dict(item=item, request_sha=digest(body), correct=text.strip() == str(item),
                reply_sha=digest(text.encode()), seconds=elapsed, **result)


def preload(path, item, rows):
    checked_path = _valid_socket_path(path)
    payload = request_body(item, rows)
    del payload["stream_options"]
    payload["stream"] = False
    body = json.dumps(payload, allow_nan=False).encode()
    start = time.monotonic()
    state = exchange(checked_path, "/v1/imprint/resume", body)
    if type(state) is not dict:
        raise ValueError("Invalid resume response")
    ram_tokens = _whole(state.get("ram_tokens"), "Invalid resume response")
    disk_tokens = _whole(state.get("disk_tokens"), "Invalid resume response")
    if ram_tokens or not disk_tokens:
        raise ValueError("Expected a disk-only prefix before preloading")
    disk_bytes = _whole(state.get("disk_bytes"), "Invalid resume disk_bytes")
    loaded = exchange(checked_path, "/v1/imprint/load", body)
    if type(loaded) is not dict:
        raise ValueError("Invalid preload response")
    loaded_tokens = _whole(loaded.get("loaded_tokens"), "Invalid preload response")
    if loaded_tokens != disk_tokens:
        raise ValueError("Preload fell short of the offered prefix")
    return dict(seconds=time.monotonic() - start, tokens=loaded_tokens, disk_bytes=disk_bytes)
