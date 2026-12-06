"""Relay HTTP routes."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import (
    JSONResponse,
)

from .proxy import RELAYED
from .server_http import (
    myelin_change,
    owner_request,
    relay_refuses,
)
from .server_security import probes

OWNER_ONLY = ("Myelin's kernel changes reach the engine through this relay from this machine only (not a share link"
              " or a proxy); a tool holding the engine's own API key may call them")


def install(app, proxy, engine_key_given=lambda _request: False) -> None:
    @app.api_route("/engine/{path:path}", methods=["GET", "POST", "DELETE"])
    @probes
    async def relay(request: Request, path: str):
        # Learner routes need Web's token; decode paths as the engine does, including query delimiters.
        if request.headers.get(RELAYED):            # the engine's address is this relay itself: answering would loop
            return JSONResponse({"detail": "the engine's address in Settings points back at this TensorFold Web's relay "
                                           "(/engine): give the engine's own address"}, status_code=508)
        refused = relay_refuses(request.url.path.removeprefix("/engine"), path)
        if refused:
            return JSONResponse({"detail": refused}, status_code=403 if "teach" in refused else 400)
        raw_path = request.url.path.removeprefix("/engine")
        if (myelin_change(raw_path) or myelin_change(path)) and not (
                owner_request(request.client.host if request.client else None, request.headers)
                or engine_key_given(request)):
            return JSONResponse({"detail": OWNER_ONLY}, status_code=403)
        return await proxy.handle(request, path)
