import asyncio
import json

import httpx
import pytest

from tensorfold_web.proxy import Proxy


class Request:
    method = "POST"
    headers = httpx.Headers({"accept": "application/json"})
    query_params = httpx.QueryParams()

    async def stream(self):
        yield b"{}"


@pytest.mark.parametrize("message", ['refused "engine"', "first line\nsecond line", r"bad C:\engine\socket",
                                   "control\x00character", "unavailable"])
@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.ReadTimeout])
def test_upstream_failures_always_return_decodable_json(message, failure):
    async def run():
        proxy = Proxy(lambda: "http://engine.example:8080")
        await proxy._client.aclose()

        def fail(request):
            raise failure(message, request=request)

        proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(fail))
        try:
            response = await proxy.handle(Request(), "v1/chat/completions")
        finally:
            await proxy._client.aclose()
        assert response.status_code == 502
        assert response.headers["content-type"] == "application/json"
        assert json.loads(response.body) == {"error": {"message": "engine unreachable: " + message}}
        assert int(response.headers["content-length"]) == len(response.body)

    asyncio.run(run())
