"""Regression tests for Host, Origin, Content-Type and body-size guards in zonos3_test_page.py."""
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from pathlib import Path
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zonos3_test_page as ztp


class _StubState:
    def __init__(self):
        self.calls = []


def _make_stub_handler(state):
    class StubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _record(self, method):
            size = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(size) if size > 0 else b""
            state.calls.append((method, self.path, dict(self.headers.items()), body))
            payload = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Decoder", "keep2_plain")
            self.send_header("X-Finish-Reason", "stop")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self._record("GET")

        def do_POST(self):
            self._record("POST")

    return StubHandler


class Zonos3TestPageGuardTests(unittest.TestCase):
    def _start_pair(self, bind="127.0.0.1"):
        state = _StubState()
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _make_stub_handler(state))
        u_port = upstream.server_port
        u_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        u_thread.start()
        self.addCleanup(upstream.shutdown)
        self.addCleanup(upstream.server_close)

        proxy = ThreadingHTTPServer(("127.0.0.1", 0), ztp.handler(f"127.0.0.1:{u_port}", bind=bind))
        p_port = proxy.server_port
        p_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        p_thread.start()
        self.addCleanup(proxy.shutdown)
        self.addCleanup(proxy.server_close)
        return p_port, state

    def _raw_request(self, port, method, path, headers, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for k, v in headers:
            conn.putheader(k, v)
        conn.endheaders(body)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = dict(resp.getheaders())
        conn.close()
        return resp.status, resp_headers, data

    def test_cross_origin_and_rebound_host_and_plain_post_are_refused(self):
        port, state = self._start_pair()
        body = b'{"input": "hello"}'

        # Cross-origin POST gets 403 and never reaches upstream.
        status, _, _ = self._raw_request(
            port,
            "POST",
            "/v1/audio/speech",
            [
                ("Host", f"127.0.0.1:{port}"),
                ("Origin", "https://attacker.example"),
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(body))),
            ],
            body,
        )
        self.assertEqual(status, 403)

        # Foreign/rebound Host gets 403 on both page GET and API POST.
        status, _, _ = self._raw_request(port, "GET", "/", [("Host", f"rebind.example:{port}")])
        self.assertEqual(status, 403)
        status, _, _ = self._raw_request(
            port,
            "POST",
            "/v1/audio/speech",
            [
                ("Host", f"rebind.example:{port}"),
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(body))),
            ],
            body,
        )
        self.assertEqual(status, 403)

        # Simple text/plain POST refused before touching upstream.
        status, _, _ = self._raw_request(
            port,
            "POST",
            "/v1/audio/speech",
            [
                ("Host", f"127.0.0.1:{port}"),
                ("Content-Type", "text/plain"),
                ("Content-Length", str(len(body))),
            ],
            body,
        )
        self.assertEqual(status, 415)

        # Missing, negative and oversized Content-Length refused before reading body.
        status, _, _ = self._raw_request(
            port,
            "POST",
            "/v1/audio/speech",
            [("Host", f"127.0.0.1:{port}"), ("Content-Type", "application/json")],
        )
        self.assertEqual(status, 411)
        status, _, _ = self._raw_request(
            port,
            "POST",
            "/v1/audio/speech",
            [("Host", f"127.0.0.1:{port}"), ("Content-Type", "application/json"), ("Content-Length", "-1")],
        )
        self.assertEqual(status, 400)
        status, _, _ = self._raw_request(
            port,
            "POST",
            "/v1/audio/speech",
            [
                ("Host", f"127.0.0.1:{port}"),
                ("Content-Type", "application/json"),
                ("Content-Length", str(ztp.MAX_BODY_BYTES + 1)),
            ],
        )
        self.assertEqual(status, 413)
        self.assertEqual(state.calls, [])

    def test_same_origin_loopback_and_localhost_requests_pass_without_forwarding_origin(self):
        port, state = self._start_pair()
        status, _, page = self._raw_request(port, "GET", "/", [("Host", f"127.0.0.1:{port}")])
        self.assertEqual(status, 200)
        self.assertIn(b"<html", page.lower())

        status, hdrs, data = self._raw_request(
            port,
            "GET",
            "/v1/voices",
            [("Host", f"localhost:{port}"), ("Origin", f"http://localhost:{port}")],
        )
        self.assertEqual(status, 200)
        self.assertEqual(data, b'{"ok": true}')
        self.assertEqual(hdrs.get("X-Decoder"), "keep2_plain")
        self.assertEqual(hdrs.get("X-Finish-Reason"), "stop")

        body = b'{"input": "hi"}'
        status, hdrs, _ = self._raw_request(
            port,
            "POST",
            "/v1/audio/speech",
            [
                ("Host", f"localhost:{port}"),
                ("Origin", f"http://localhost:{port}"),
                ("Content-Type", "application/json; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ],
            body,
        )
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("X-Decoder"), "keep2_plain")
        self.assertEqual(len(state.calls), 2)
        for _, _, up_headers, _ in state.calls:
            self.assertNotIn("Origin", up_headers)

    def test_non_loopback_bind_allows_bound_host_while_still_checking_origin(self):
        port, state = self._start_pair(bind="0.0.0.0")
        status, _, _ = self._raw_request(
            port,
            "GET",
            "/v1/voices",
            [("Host", f"box.lan:{port}"), ("Origin", f"http://box.lan:{port}")],
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(state.calls), 1)
        status, _, _ = self._raw_request(
            port,
            "GET",
            "/v1/voices",
            [("Host", f"box.lan:{port}"), ("Origin", "http://evil.example")],
        )
        self.assertEqual(status, 403)
        self.assertEqual(len(state.calls), 1)


class _MemorySocket:
    def __init__(self, data):
        self.input = io.BytesIO(data)
        self.output = io.BytesIO()

    def makefile(self, *args):
        return self.input

    def sendall(self, data):
        self.output.write(data)


class Zonos3FramingTests(unittest.TestCase):
    host = b"Host: 127.0.0.1:8081"
    json = b"Content-Type: application/json"

    def _message(self, headers, body=b"", method=b"POST", path=b"/v1/audio/speech"):
        return b"\r\n".join([method + b" " + path + b" HTTP/1.1", *headers, b"", body])

    def _inner(self):
        return self._message([self.host, self.json, b"Content-Length: 2"], b"{}")

    def _run(self, data):
        sock = _MemorySocket(data)
        server = mock.Mock(server_port=8081)
        response = mock.Mock(status=200)
        response.read.return_value = b'{"ok": true}'
        response.getheader.side_effect = lambda name, default=None: default
        with mock.patch.object(ztp.http.client, "HTTPConnection") as connect:
            connect.return_value.getresponse.return_value = response
            ztp.handler("127.0.0.1:8080")(sock, ("127.0.0.1", 12345), server)
            return sock.output.getvalue(), connect.return_value.request.call_args_list

    def _assert_refused(self, data, status):
        output, calls = self._run(data)
        self.assertTrue(output.startswith(f"HTTP/1.1 {status} ".encode()), output[:100])
        self.assertEqual(output.count(b"HTTP/1.1 "), 1)
        self.assertIn(b"Connection: close\r\n", output)
        self.assertEqual(calls, [])

    def test_rejected_body_cannot_become_another_request(self):
        inner = self._inner()
        length = f"Content-Length: {len(inner)}".encode()
        cases = [
            ([self.host, b"Origin: https://attacker.example", b"Content-Type: text/plain", length], 403),
            ([b"Host: rebind.example:8081", b"Content-Type: text/plain", length], 403),
            ([self.host, b"Content-Type: text/plain", length], 415),
            ([self.host, self.json], 411),
            ([self.host, self.json, b"Content-Length: -1"], 400),
            ([self.host, self.json, b"Content-Length: 16777217"], 413),
            ([self.host, self.json, b"Content-Length: invalid"], 400),
        ]
        for headers, status in cases:
            with self.subTest(headers=headers):
                self._assert_refused(self._message(headers, inner), status)
        self._assert_refused(self._message([self.host, self.json, length], inner, path=b"/unknown"), 404)

    def test_duplicate_or_ambiguous_authority_and_content_type_are_refused(self):
        for extra, status in [
            (self.host, 403),
            (b"hOsT: rebind.example:8081", 403),
            (b"Host: 127.0.0.1:8081, rebind.example:8081", 403),
            (b"Host: 127.0.0.1:999999", 403),
            (b"Origin: http://127.0.0.1:8081\r\nOrigin: https://attacker.example", 403),
            (b"Origin: http://127.0.0.1:8081\r\noRiGiN: http://127.0.0.1:8081", 403),
            (b"Origin: http://127.0.0.1:8081 https://attacker.example", 403),
            (b"Content-Type: text/plain", 415),
        ]:
            with self.subTest(extra=extra):
                headers = [self.host, self.json, b"Content-Length: 0", extra]
                self._assert_refused(self._message(headers, self._inner()), status)
        for host in (b"127.0.0.1:999999", b"127.0.0.1:0", b"127.0.0.1:12\xb2", b"[bad]:8081"):
            self._assert_refused(self._message([b"Host: " + host, self.json, b"Content-Length: 0"]), 403)

    def test_transfer_encoding_and_multiple_lengths_are_refused(self):
        for framing in [
            [b"Transfer-Encoding: chunked"],
            [b"Transfer-Encoding: identity"],
            [b"Transfer-Encoding: chunked", b"transfer-encoding: identity"],
            [b"Transfer-Encoding: chunked", b"Content-Length: 0"],
            [b"Content-Length: 0", b"content-length: 0"],
            [b"Content-Length: 0", b"Content-Length: 2"],
        ]:
            with self.subTest(framing=framing):
                self._assert_refused(self._message([self.host, self.json, *framing], self._inner()), 400)
        for value in (b"0, 0", b"+0", b"-0", b"0x0", b"1_0", b"\xb2"):
            with self.subTest(value=value):
                headers = [self.host, self.json, b"Content-Length: " + value]
                self._assert_refused(self._message(headers, self._inner()), 400)
        headers = [self.host, self.json, b"Content-Length: " + b"9" * 5000]
        self._assert_refused(self._message(headers, self._inner()), 413)

    def test_folded_malformed_and_bare_lf_headers_are_refused(self):
        for extra in [
            b" Origin: https://attacker.example",
            b"\tOrigin: https://attacker.example",
            b"Origin : https://attacker.example",
            b"Transfer-Encoding : chunked",
            b"Content-Length : 0",
            b"Host : rebind.example:8081",
            b"X-Test: value\rhidden",
            b"X-Test: value\x00hidden",
            b"X-Test: value\x7fhidden",
            b"Invalid header without colon",
        ]:
            with self.subTest(extra=extra):
                headers = [self.host, self.json, b"Content-Length: 0", extra]
                self._assert_refused(self._message(headers, self._inner()), 400)
        request = self._message([self.host, self.json, b"Content-Length: 0"], self._inner())
        self._assert_refused(request.replace(b"\r\n", b"\n", 1), 400)
        self._assert_refused(request.replace(self.host + b"\r\n", self.host + b"\n"), 400)
        self._assert_refused(request.replace(b"\r\n\r\n", b"\r\n\n", 1), 400)
        self._assert_refused(request.replace(b"\r\n", b"\n"), 400)

    def test_get_body_expect_and_truncated_post_are_refused(self):
        inner = self._inner()
        length = f"Content-Length: {len(inner)}".encode()
        self._assert_refused(self._message([self.host, length], inner, method=b"GET", path=b"/"), 400)
        self._assert_refused(self._message([self.host, b"Transfer-Encoding: chunked"], inner, method=b"GET"), 400)
        headers = [self.host, self.json, b"Content-Length: 0", b"Expect: 100-continue"]
        self._assert_refused(self._message(headers, inner), 417)
        self._assert_refused(self._message([self.host, self.json, b"Content-Length: 3"], b"{}"), 400)

    def test_valid_persistent_requests_and_decimal_lengths_still_pass(self):
        origin = b"Origin: http://127.0.0.1:8081"
        headers = [self.host, origin, self.json, b"Content-Length: 0002"]
        output, calls = self._run(self._message(headers, b"{}") + self._inner())
        self.assertEqual(output.count(b"HTTP/1.1 200 "), 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual([call.args[2] for call in calls], [b"{}", b"{}"])
        headers = [self.host, self.json, b"Content-Length: " + b"0" * 5000 + b"2"]
        output, calls = self._run(self._message(headers, b"{}"))
        self.assertTrue(output.startswith(b"HTTP/1.1 200 "))
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
