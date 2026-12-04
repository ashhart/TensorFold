"""Bound Web JSON requests before the framework buffers or parses them."""

from __future__ import annotations

import json
import re

JSON_BODY_BYTES = 16 * 1024 * 1024
# Twenty prompts, each with twenty history turns plus system and user text, can exceed the usual cap.
SUITE_BODY_BYTES = 256 * 1024 * 1024
SUITE_PATH = re.compile(r"/api/bench/suites(?:/[^/]+)?/?$")


class JSONBodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or not path.startswith("/api/") or path == "/api/access/redeem":
            # The relay and one-time code already enforce their own 64 MiB and 1 KiB streaming limits.
            return await self.app(scope, receive, send)
        limit = SUITE_BODY_BYTES if SUITE_PATH.fullmatch(path) else JSON_BODY_BYTES

        async def too_large():
            body = json.dumps({"detail": f"JSON request body exceeds {limit // (1024 * 1024)} MiB"}).encode()
            await send({"type": "http.response.start", "status": 413,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})

        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    if int(value) > limit:
                        return await too_large()
                except ValueError:
                    pass                              # Count actual bytes even without a trustworthy length.
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            part = message.get("body", b"")
            if len(body) + len(part) > limit:
                return await too_large()
            body.extend(part)
            if not message.get("more_body", False):
                break

        pending = True

        async def replay():
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)
