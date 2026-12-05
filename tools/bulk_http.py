"""Direct, DNS-pinned HTTP(S) requests with no redirects, retries, proxy inheritance or unbounded bodies."""
import http.client
import errno
import queue
import select
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit

from bench_auth import validate_api_key
from bulk_json import PATHS, dumps, loads, origin


class Cancelled(Exception):
    pass


def resolve(host, port, timeout):
    """A stuck system resolver cannot hold up cancellation or process exit."""
    result = queue.Queue(maxsize=1)

    def run():
        try:
            result.put(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except Exception as exc:
            result.put(exc)

    threading.Thread(target=run, daemon=True, name="bulk-resolve").start()
    try:
        addresses = result.get(timeout=timeout)
    except queue.Empty as exc:
        raise TimeoutError("DNS deadline") from exc
    if isinstance(addresses, Exception):
        raise addresses
    if not addresses:
        raise OSError("no resolved address")
    return addresses


class Connection(http.client.HTTPConnection):
    def __init__(self, host, port, addresses, deadline, context, stopped):
        super().__init__(host, port)
        self.addresses, self.deadline, self.context = addresses, deadline, context
        self.wire_socket = None
        self.stopped = stopped

    def remaining(self):
        if self.stopped.is_set():
            raise Cancelled()
        value = self.deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("request deadline")
        return value

    def connect(self):
        error = None
        for family, kind, proto, _, address in self.addresses:
            sock = socket.socket(family, kind, proto)
            try:
                self.sock = sock
                self.wire_socket = sock
                sock.setblocking(False)
                code = sock.connect_ex(address)
                if code not in (0, errno.EINPROGRESS, errno.EWOULDBLOCK, errno.EALREADY, errno.EINTR):
                    raise OSError(code, "connection failed")
                while code:
                    if select.select([], [sock], [], min(0.05, self.remaining()))[1]:
                        code = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                        if code:
                            raise OSError(code, "connection failed")
                sock.setblocking(True)
                sock.settimeout(self.remaining())
                if self.context is not None:
                    sock.settimeout(self.remaining())
                    self.sock = self.context.wrap_socket(sock, server_hostname=self.host, do_handshake_on_connect=False)
                    self.wire_socket = self.sock
                    self.sock.do_handshake()
                return
            except Exception as exc:
                error = exc
                sock.close()
                self.sock = None
        raise error or OSError("connection failed")


def abort(connection):
    sock = connection.sock or connection.wire_socket
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    connection.close()


class Client:
    """One origin per run, one fresh connection per request; callers own result persistence."""

    def __init__(self, base, key=None, *, timeout=120, max_bytes=2 * 1024 * 1024):
        self.base, self.key = origin(base), key
        if key is not None:
            validate_api_key(key)
        if not 0 < timeout <= 86400 or not 1024 <= max_bytes <= 64 * 1024 * 1024:
            raise ValueError("invalid HTTP deadline or response limit")
        parsed = urlsplit(self.base)
        self.host, self.port = parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
        self.context = ssl.create_default_context() if parsed.scheme == "https" else None
        self.timeout, self.max_bytes = timeout, max_bytes
        self.lock, self.stopped = threading.Lock(), threading.Event()
        self.active = set()
        self.addresses = resolve(self.host, self.port, min(timeout, 30))

    def cancel(self):
        self.stopped.set()
        with self.lock:
            for connection in tuple(self.active):
                abort(connection)

    def post(self, path, body, consumer=None):
        """The consumer reads an admitted response while its deadline and cancellation are active."""
        if path not in PATHS:
            raise ValueError("unsupported request path")
        if self.stopped.is_set():
            raise Cancelled()
        connection = Connection(self.host, self.port, self.addresses, time.monotonic() + self.timeout,
                                self.context, self.stopped)
        with self.lock:
            if self.stopped.is_set():
                raise Cancelled()
            self.active.add(connection)
        timer = threading.Timer(self.timeout, abort, args=(connection,))
        timer.daemon = True
        timer.start()
        try:
            headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
            if self.key is not None:
                headers["Authorization"] = "Bearer " + self.key
            connection.request("POST", path, dumps(body), headers)
            response = connection.getresponse()
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("encoded response is not supported")
            length = response.getheader("Content-Length")
            if length is not None and (not length.isdigit() or int(length) > self.max_bytes):
                raise ValueError("response size limit")
            if consumer is not None and response.status == 200:
                return consumer(response, self.lines(response, connection))
            raw = self.read(response, connection)
            payload = loads(raw) if raw else None
            return {"status_code": response.status, "body": payload,
                    "request_id": self.request_id(response.getheader("x-request-id"))}
        finally:
            timer.cancel()
            with self.lock:
                self.active.discard(connection)
            abort(connection)

    def check(self, connection):
        if self.stopped.is_set():
            raise Cancelled()
        remaining = connection.remaining()
        if connection.sock is not None:
            connection.sock.settimeout(remaining)

    def read(self, response, connection):
        chunks, size = [], 0
        while True:
            self.check(connection)
            part = response.read(min(65536, self.max_bytes + 1 - size))
            if not part:
                if response.length not in (None, 0):
                    raise http.client.IncompleteRead(b"", response.length)
                return b"".join(chunks)
            size += len(part)
            if size > self.max_bytes:
                raise ValueError("response size limit")
            chunks.append(part)

    def lines(self, response, connection):
        """Normalize SSE multiline data, retaining event boundaries and bounding lines and whole replies."""
        total, data, event_bytes = 0, [], 0
        while True:
            self.check(connection)
            raw = response.readline(min(1024 * 1024 + 1, self.max_bytes + 1 - total))
            if not raw:
                return
            total += len(raw)
            if total > self.max_bytes or len(raw) > 1024 * 1024:
                raise ValueError("stream size limit")
            raw.decode("utf-8", errors="strict")
            line = raw.rstrip(b"\r\n")
            if not line:
                if data:
                    yield b"data: " + b"\n".join(data) + b"\n"
                data, event_bytes = [], 0
            elif line.startswith(b"data:"):
                part = line[5:]
                part = part[1:] if part.startswith(b" ") else part
                event_bytes += len(part)
                if event_bytes > 1024 * 1024:
                    raise ValueError("event size limit")
                data.append(part)

    @staticmethod
    def request_id(value):
        return value if value and len(value) <= 256 and all(33 <= ord(c) <= 126 for c in value) else None
