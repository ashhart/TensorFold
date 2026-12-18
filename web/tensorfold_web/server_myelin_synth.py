"""HTTP routes for TensorFold Myelin's Autonomous Metal 4 Self-Synthesizer."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from . import settings as settings_mod
from .myelin_synth import SelfSynthesizer
from .server_http import owner_request

NOT_OWNER = "the Myelin synthesizer is configured and run from this machine only, not through a share link or a proxy"


def owner_only(request: Request) -> None:
    if not owner_request(request.client.host if request.client else None, request.headers):
        raise HTTPException(403, NOT_OWNER)


async def _body(request: Request) -> Any:
    raw = await request.body()
    try:
        return await request.json() if raw else {}
    except ValueError as exc:                         # JSONDecodeError and UnicodeDecodeError: a client's mistake
        raise HTTPException(400, "the body is not JSON") from exc


def install(app: FastAPI, s: settings_mod.Settings, eng: Any) -> SelfSynthesizer:
    def _auto_publish(kind: str, tid: int) -> None:
        hive = getattr(app.state, "myelin_hive", None)
        if hive is None or not hive.auto_publish():
            return
        if kind == "open":
            hive.publish_from_engine(open_id=tid)
        else:
            hive.publish_from_engine(shape_id=tid)

    synth = SelfSynthesizer(
        lambda: settings_mod.engine_root(s.engine_url),
        eng.key_in_use,
        on_win=_auto_publish,
        external_allowed=lambda: s.myelin_synth_external,
        allowed_endpoint=lambda: s.myelin_synth_endpoint,
    )
    app.state.myelin_synth = synth

    @app.get("/api/myelin/synth/status")
    async def myelin_synth_status():
        return synth.status()

    @app.post("/api/myelin/synth/config")
    async def myelin_synth_config(request: Request):
        owner_only(request)
        body = await _body(request)
        try:
            return synth.configure(body if isinstance(body, dict) else {})
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/myelin/synth/step")
    async def myelin_synth_step(request: Request):
        owner_only(request)
        body = await _body(request)
        kind = body.get("target_kind") if isinstance(body, dict) else None
        tid = body.get("target_id") if isinstance(body, dict) else None
        return await asyncio.to_thread(synth.trigger_once, kind, tid)

    return synth
