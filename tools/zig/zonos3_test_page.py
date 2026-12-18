#!/usr/bin/env python3
"""A browser test page for a ZONOS3 Mini server: serves the page and passes its /v1 routes to tensorfold serve."""

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
from pathlib import Path
import re

USAGE = """Start the model, then this page beside it:

    tensorfold-native serve RELEASE --parallel 1 --port 8080
    python3 tools/zig/zonos3_test_page.py --upstream 127.0.0.1:8080 --port 8081

Open http://127.0.0.1:8081/. The page speaks text with the server's voices or one cloned from an audio file, with the
sampling fields, language and normalization, condition values, speaker guidance, LACI, short texts, pause and
pronunciation markers, steering controls over the whole reply or a selected stretch, and the audio decoder; and it
edits a recording (a file or a take) by its new transcript or by the seconds to replace. The browser turns audio files
into WAVs before they are sent. The pass-through exists so the page and the API share an origin; it restricts Host to
loopback names on loopback binds, refuses cross-origin requests, requires application/json with a bounded
Content-Length on POST, and adds no authentication, so bind it only where the model's own port may be reached (--bind,
127.0.0.1 by default). Standard library only."""

PAGE = Path(__file__).with_name("zonos3_test_page.html")
ROUTES = {
    "GET": ("/v1/voices", "/v1/models", "/v1/audio/controls", "/v1/audio/decoders"),
    "POST": ("/v1/audio/speech", "/v1/audio/edit", "/v1/audio/edit/align"),
}
PASSED_HEADERS = ("X-Decoder", "X-Finish-Reason")
LOOPBACK_HOSTS = frozenset(("127.0.0.1", "localhost", "[::1]"))
# Fits a 60 s 16-bit mono WAV at 48 kHz base64-encoded inside JSON (~7.7 MiB) with headroom.
MAX_BODY_BYTES = 16 * 1024 * 1024
BAD_HOST_CHARS = re.compile(r"[^A-Za-z0-9.\-\[\]:]")
HEADER_NAME = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


class _StrictHeaders:
    def __init__(self, stream):
        self.stream = stream

    def readline(self, limit=-1):
        line = self.stream.readline(limit)
        if not line.endswith(b"\r\n"):
            raise ValueError("headers require CRLF")
        if line != b"\r\n":
            name, colon, value = line[:-2].partition(b":")
            if not colon or not HEADER_NAME.fullmatch(name):
                raise ValueError("invalid header name or folded header")
            if any(byte < 32 and byte != 9 or byte == 127 for byte in value):
                raise ValueError("invalid header value")
        return line


def _is_loopback_bind(bind):
    text = (bind or "").strip().lower()
    if text in ("localhost", "127.0.0.1", "::1", "[::1]"):
        return True
    try:
        return ipaddress.ip_address(text.strip("[]")).is_loopback
    except ValueError:
        return False


def _parse_host_header(raw):
    if not raw or BAD_HOST_CHARS.search(raw):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.startswith("["):
        end = text.find("]")
        if end < 2:
            return None
        host = text[: end + 1].lower()
        try:
            ipaddress.IPv6Address(host[1:-1])
        except ValueError:
            return None
        rest = text[end + 1 :]
        if not rest:
            return host, None
        if not rest.startswith(":") or not re.fullmatch(r"[0-9]{1,5}", rest[1:]):
            return None
        port = int(rest[1:])
        return (host, port) if 0 < port <= 65535 else None
    if text.count(":") > 1:
        return None
    if ":" in text:
        host, port_s = text.rsplit(":", 1)
        if not host or not re.fullmatch(r"[0-9]{1,5}", port_s):
            return None
        port = int(port_s)
        return (host.lower(), port) if re.fullmatch(r"[A-Za-z0-9.-]+", host) and 0 < port <= 65535 else None
    return (text.lower(), None) if re.fullmatch(r"[A-Za-z0-9.-]+", text) else None


def handler(upstream, bind="127.0.0.1", listen_port=None):
    host, _, port = upstream.rpartition(":")
    loopback_bind = _is_loopback_bind(bind)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def parse_request(self):
            stream = self.rfile
            self.rfile = _StrictHeaders(stream)
            try:
                if not super().parse_request():
                    return False
            except ValueError:
                self.send_error(400, "Malformed request headers")
                return False
            finally:
                self.rfile = stream
            if not self.raw_requestline.endswith(b"\r\n") or b"\r" in self.raw_requestline[:-2]:
                self.send_error(400, "Request line requires CRLF")
                return False
            return True

        def handle_expect_100(self):
            self.send_error(417, "Expect is not supported")
            return False

        def log_message(self, *args):
            pass

        def reply(self, status, content_type, data, headers=()):
            if status >= 400:
                self.close_connection = True
            self.send_response(status)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.send_header("Content-Type", content_type)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _guard_request(self, method):
            lengths = self.headers.get_all("Content-Length") or []
            if self.headers.get_all("Transfer-Encoding") or len(lengths) > 1:
                self.reply(400, "application/json", b'{"error": {"message": "ambiguous request framing"}}')
                return None
            size = 0
            if lengths:
                text = lengths[0].strip(" \t")
                if not re.fullmatch(r"[0-9]+", text):
                    self.reply(400, "application/json", b'{"error": {"message": "invalid Content-Length"}}')
                    return None
                digits = text.lstrip("0") or "0"
                if len(digits) > len(str(MAX_BODY_BYTES)) or int(digits) > MAX_BODY_BYTES:
                    self.reply(413, "application/json", b'{"error": {"message": "request body exceeds limit"}}')
                    return None
                size = int(digits)
            if method != "POST" and size:
                self.reply(400, "application/json", b'{"error": {"message": "unexpected request body"}}')
                return None
            hosts = self.headers.get_all("Host") or []
            if len(hosts) != 1:
                self.reply(403, "application/json", b'{"error": {"message": "missing or duplicate Host header"}}')
                return None
            host_raw = hosts[0].strip()
            parsed = _parse_host_header(host_raw)
            if parsed is None:
                self.reply(403, "application/json", b'{"error": {"message": "invalid Host header"}}')
                return None
            h_name, h_port = parsed
            expected_port = listen_port if listen_port else self.server.server_port
            if loopback_bind:
                port_ok = (h_port == expected_port) or (h_port is None and expected_port == 80)
                if h_name not in LOOPBACK_HOSTS or not port_ok:
                    self.reply(403, "application/json", b'{"error": {"message": "Host header not allowed"}}')
                    return None
            origins = self.headers.get_all("Origin") or []
            if len(origins) > 1:
                self.reply(403, "application/json", b'{"error": {"message": "duplicate Origin header"}}')
                return None
            if origins:
                expected_origin = f"http://{host_raw}".lower()
                if origins[0].strip().lower() != expected_origin:
                    self.reply(403, "application/json", b'{"error": {"message": "cross-origin request refused"}}')
                    return None
            if method != "POST":
                return 0
            types = self.headers.get_all("Content-Type") or []
            ctype = types[0].split(";", 1)[0].strip().lower() if len(types) == 1 else ""
            if ctype != "application/json":
                self.reply(415, "application/json", b'{"error": {"message": "Content-Type must be application/json"}}')
                return None
            if not lengths:
                self.reply(411, "application/json", b'{"error": {"message": "Content-Length is required"}}')
                return None
            return size

        def forward(self, method):
            size = self._guard_request(method)
            if size is None:
                return
            if self.path not in ROUTES[method]:
                return self.reply(404, "application/json", b'{"error": {"message": "not a route of this page"}}')
            body = self.rfile.read(size) if method == "POST" else None
            if body is not None and len(body) != size:
                return self.reply(400, "application/json", b'{"error": {"message": "incomplete request body"}}')
            try:
                conn = http.client.HTTPConnection(host, int(port), timeout=600)
                conn.request(method, self.path, body, {"Content-Type": "application/json"})
                response = conn.getresponse()
                data = response.read()
                conn.close()
                passed = [(h, response.getheader(h)) for h in PASSED_HEADERS if response.getheader(h)]
                self.reply(response.status, response.getheader("Content-Type", "application/octet-stream"), data, passed)
            except OSError as e:
                message = '{"error": {"message": "the speech server is not reachable: %s"}}' % str(e).replace('"', "'")
                self.reply(502, "application/json", message.encode())

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                if self._guard_request("GET") is None:
                    return
                return self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
            self.forward("GET")

        def do_POST(self):
            self.forward("POST")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", default="127.0.0.1:8080", help="the tensorfold server's host:port")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    ThreadingHTTPServer((args.bind, args.port), handler(args.upstream, bind=args.bind, listen_port=args.port)).serve_forever()


if __name__ == "__main__":
    main()
