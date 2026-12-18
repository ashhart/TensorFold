"""Direct loopback HTTP with absolute deadlines, including headers and partial-line reads."""
from contextlib import contextmanager
import http.client
import json
import math
import re
import socket
import threading
import time
from urllib.parse import urlsplit

# Bound nesting before parsing: newer CPython json parses 12000-deep input without RecursionError.
_MAX_JSON_DEPTH = 128
_JSON_NESTING = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|([\[{])|([\]}])', re.DOTALL)


def _positive_finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and 0 < value <= threading.TIMEOUT_MAX
    except OverflowError:
        return False


def _check_depth(text):
    if text.count('[') + text.count('{') <= _MAX_JSON_DEPTH:
        return
    depth = 0
    for token in _JSON_NESTING.finditer(text):
        if token.lastindex == 1:
            depth += 1
            if depth > _MAX_JSON_DEPTH:
                raise ValueError('deeply nested JSON')
        elif token.lastindex == 2:
            depth -= 1


def _loads(raw):
    def reject(_):
        raise ValueError('nonfinite JSON number')
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode(json.detect_encoding(raw), 'surrogatepass')
    if isinstance(raw, str):
        _check_depth(raw)
    try:
        return json.loads(raw, parse_constant=reject)
    except RecursionError as exc:
        raise ValueError('deeply nested JSON') from exc


def remaining(deadline):
    if type(deadline) not in (int, float):
        raise ValueError('deadline must be a finite number')
    try:
        left = deadline - time.monotonic()
        finite = math.isfinite(left)
    except OverflowError:
        finite, left = False, 0.0
    if not finite or left <= 0:
        raise TimeoutError('absolute local HTTP deadline expired')
    return left


def endpoint(base):
    if not isinstance(base, str) or not base or any(ord(c) <= 32 or ord(c) >= 127 for c in base):
        raise ValueError('only the started server at http://127.0.0.1:PORT is allowed')
    if '?' in base or '#' in base:
        raise ValueError('only the started server at http://127.0.0.1:PORT is allowed')
    url = urlsplit(base)
    if (url.scheme != 'http' or url.hostname != '127.0.0.1' or not url.port
            or url.username is not None or url.password is not None
            or url.path or url.query or url.fragment):
        raise ValueError('only the started server at http://127.0.0.1:PORT is allowed')
    return url.port


@contextmanager
def response(base, route, body=None, *, deadline=None, timeout=1800):
    port = endpoint(base)
    if route not in ('/health', '/v1/tokenize', '/v1/completions'):
        raise ValueError('unsupported local server route')
    if not _positive_finite(timeout):
        raise ValueError('timeout must be finite and positive')
    if deadline is None:
        deadline = time.monotonic() + timeout
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=min(timeout, remaining(deadline)))
    timer = None
    reply = None
    expired = threading.Event()
    try:
        conn.connect()
        sock = conn.sock
        def expire():
            expired.set()
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        wait = remaining(deadline)
        if wait > threading.TIMEOUT_MAX:
            raise ValueError('deadline exceeds timer limit')
        timer = threading.Timer(wait, expire)
        timer.daemon = True
        timer.start()
        sock.settimeout(min(timeout, remaining(deadline)))
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        conn.request('GET' if body is None else 'POST', route, data, {'Content-Type': 'application/json'})
        reply = conn.getresponse()
        remaining(deadline)
        if not 200 <= reply.status < 300:
            raise ValueError(f'local HTTP status {reply.status}; redirects are refused')
        yield reply, sock, deadline
        remaining(deadline)
    except (OSError, http.client.HTTPException, ValueError) as error:
        if expired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError('absolute local HTTP deadline expired') from error
        raise
    finally:
        if timer is not None:
            timer.cancel()
        if reply is not None:
            reply.close()
        conn.close()


def lines(reply, sock, deadline, timeout=3600):
    if not _positive_finite(timeout):
        raise ValueError('timeout must be finite and positive')
    while True:
        sock.settimeout(min(timeout, remaining(deadline)))
        line = reply.readline()
        remaining(deadline)
        if not line:
            return
        yield line


def request(base, route, body=None, *, deadline=None, timeout=1800):
    with response(base, route, body, deadline=deadline, timeout=timeout) as (reply, sock, end):
        sock.settimeout(min(timeout, remaining(end)))
        return _loads(reply.read())
