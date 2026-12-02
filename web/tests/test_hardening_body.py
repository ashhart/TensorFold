import unittest
from unittest.mock import patch

from tensorfold_web import server_body


class BodyLimit(unittest.IsolatedAsyncioTestCase):
    async def request(self, parts, *, headers=(), path="/api/settings", method="PUT", disconnect=False):
        sent, read, called = [], [], []
        pending = [{"type": "http.request", "body": part, "more_body": i < len(parts) - 1}
                   for i, part in enumerate(parts)]
        if disconnect:
            pending = [{"type": "http.disconnect"}]

        async def receive():
            read.append(True)
            return pending.pop(0)

        async def app(scope, receive, send):
            called.append(True)
            if path.startswith("/api/") and path != "/api/access/redeem":
                message = await receive()
                self.assertFalse(message["more_body"])
                self.assertEqual(message["body"], b"".join(parts))
            await send({"type": "http.response.start", "status": 200})

        async def send(message):
            sent.append(message)

        await server_body.JSONBodyLimit(app)({"type": "http", "path": path, "method": method,
                                             "headers": headers}, receive, send)
        return sent, len(read), len(called)

    async def test_actual_bytes_stop_at_the_first_over_limit_chunk(self):
        with patch.object(server_body, "JSON_BODY_BYTES", 10):
            for headers in ((), ((b"content-length", b"1"),), ((b"content-length", b"bad"),)):
                sent, read, called = await self.request([b"123456", b"78901", b"never read"], headers=headers)
                self.assertEqual((sent[0]["status"], read, called), (413, 2, 0))
                self.assertIn(b"JSON request body", sent[1]["body"])

    async def test_length_rejection_does_not_read_the_body(self):
        with patch.object(server_body, "JSON_BODY_BYTES", 10):
            sent, read, called = await self.request([b"never read"], headers=((b"content-length", b"11"),))
            self.assertEqual((sent[0]["status"], read, called), (413, 0, 0))

    async def test_exact_boundary_empty_body_and_disconnect(self):
        with patch.object(server_body, "JSON_BODY_BYTES", 10):
            for parts in ([b"12345", b"67890"], [b""]):
                sent, _, called = await self.request(parts)
                self.assertEqual((sent[0]["status"], called), (200, 1))
            self.assertEqual(await self.request([], disconnect=True), ([], 1, 0))

    async def test_suite_cap_is_distinct_and_cannot_be_bypassed_by_a_trailing_slash(self):
        with patch.object(server_body, "JSON_BODY_BYTES", 10), patch.object(server_body, "SUITE_BODY_BYTES", 20):
            for path in ("/api/bench/suites", "/api/bench/suites/", "/api/bench/suites/custom-id",
                         "/api/bench/suites/custom-id/"):
                sent, _, called = await self.request([b"x" * 20], path=path)
                self.assertEqual((sent[0]["status"], called), (200, 1))
                sent, read, called = await self.request([b"x" * 20, b"x", b"never read"], path=path)
                self.assertEqual((sent[0]["status"], read, called), (413, 2, 0))

    async def test_relay_and_redeem_keep_their_existing_limits(self):
        with patch.object(server_body, "JSON_BODY_BYTES", 10):
            for path in ("/engine/v1/chat/completions", "/api/access/redeem"):
                sent, read, called = await self.request([b"x" * 11], path=path)
                self.assertEqual((sent[0]["status"], read, called), (200, 0, 1))


if __name__ == "__main__":
    unittest.main()
