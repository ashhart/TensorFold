"""HTTP routes for TensorFold's Myelin Hive: off unless Settings turn it on; changes from this machine's owner only."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from . import settings as settings_mod
from .myelin_hive import OFF, MyelinHive
from .server_http import owner_request
from .server_security import probes

NOT_OWNER = "Myelin Hive changes are made from this machine only, not through a share link or a proxy"


def guard(request: Request, hive: MyelinHive) -> None:
    """Refuses a change while the Hive is off (409) or from anyone but a direct caller on this machine (403)."""
    if not hive.enabled():
        raise HTTPException(409, OFF)
    if not owner_request(request.client.host if request.client else None, request.headers):
        raise HTTPException(403, NOT_OWNER)


async def _body(request: Request) -> Any:
    raw = await request.body()
    try:
        return await request.json() if raw else {}
    except ValueError as exc:                         # JSONDecodeError and UnicodeDecodeError: a client's mistake
        raise HTTPException(400, "the body is not JSON") from exc


def _kernel_id(value: object) -> int:
    """A kernel's id, 0 when not given; int() would read true and 1.5 as kernel 1, so they are refused."""

    if value is True or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{value!r} is not a whole number")
    return int(value or 0)


def install(app: FastAPI, s: settings_mod.Settings, eng: Any, peers: Any) -> MyelinHive:
    hive = MyelinHive(
        settings_mod.config_dir() / "myelin_hive.json",
        lambda: settings_mod.engine_root(s.engine_url),
        eng.key_in_use,
        peers_fn=lambda: peers.all() if peers is not None else [],
        enabled=lambda: s.myelin_hive,
        publishers=lambda: s.myelin_hive_publishers,
    )
    app.state.myelin_hive = hive
    hive.sync_daemon()

    @app.get("/api/myelin/hive/status")
    @probes
    async def hive_status():
        return await asyncio.to_thread(hive.status)

    @app.get("/api/myelin/hive/genomes")
    async def hive_genomes(chip: str | None = None, backend: str | None = None):
        return {"genomes": hive.list_public_genomes(chip, backend)}

    @app.post("/api/myelin/hive/config")
    async def hive_config(request: Request):
        guard(request, hive)
        body = await _body(request)
        return hive.configure(body if isinstance(body, dict) else {})

    @app.post("/api/myelin/hive/publish")
    async def hive_publish(request: Request):
        guard(request, hive)
        body = await _body(request)
        if not isinstance(body, dict):
            return {"ok": False, "error": "expected JSON object"}
        if body.get("all"):
            return await asyncio.to_thread(hive.publish_all_winners)
        try:
            sid, oid = _kernel_id(body.get("shape_id")), _kernel_id(body.get("open_id"))
        except (TypeError, ValueError, OverflowError):
            return {"ok": False, "error": "shape_id and open_id must be whole numbers"}
        if sid <= 0 and oid <= 0:
            return {"ok": False, "error": "expected shape_id, open_id, or all=true"}
        return await asyncio.to_thread(hive.publish_from_engine, shape_id=sid, open_id=oid)

    @app.post("/api/myelin/hive/ingest")
    async def hive_ingest(request: Request):
        guard(request, hive)
        body = await _body(request)
        if not isinstance(body, dict):
            return {"ok": False, "error": "expected a genome JSON object"}
        ok, msg, stored = hive.ingest_pckg(body, origin="imported")
        return {"ok": ok, "message": msg, "genome_id": stored.get("genome_id") if stored else None}

    @app.post("/api/myelin/hive/verify")
    async def hive_verify(request: Request):
        guard(request, hive)
        body = await _body(request)
        gid = str(body.get("genome_id") or "") if isinstance(body, dict) else ""
        force_value = body.get("force_if_exact", False) if isinstance(body, dict) else False
        if not isinstance(force_value, bool):
            return {"ok": False, "error": "force_if_exact must be a boolean"}
        force = force_value
        if not gid:
            return {"ok": False, "error": "missing genome_id"}
        return await asyncio.to_thread(hive.verify_and_activate, gid, force_if_exact=force)

    @app.post("/api/myelin/hive/sync")
    async def hive_sync(request: Request):
        guard(request, hive)
        body = await _body(request)
        chip = str(body.get("chip") or "") if isinstance(body, dict) else ""
        backend = str(body.get("backend") or "") if isinstance(body, dict) else ""
        return await asyncio.to_thread(hive.sync_fleet_and_registry, chip or None, backend or None)

    @app.post("/api/myelin/hive/tick")
    async def hive_tick(request: Request):
        guard(request, hive)
        body = await _body(request)
        force_sync = bool(body.get("force_sync", False)) if isinstance(body, dict) else False
        return await asyncio.to_thread(hive.run_daemon_tick, force_sync=force_sync)

    return hive
