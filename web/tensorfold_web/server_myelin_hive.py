"""HTTP routes for TensorFold's Global Myelin Hive (Proof-Carrying Kernel Genomes)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, Request

from . import settings as settings_mod
from .myelin_hive import MyelinHive


def install(app: FastAPI, s: settings_mod.Settings, eng: Any, peers: Any) -> MyelinHive:
    hive = MyelinHive(
        settings_mod.config_dir() / "myelin_hive.json",
        lambda: settings_mod.engine_root(s.engine_url),
        eng.key_in_use,
        peers_fn=lambda: peers.all() if peers is not None else [],
    )
    app.state.myelin_hive = hive

    @app.get("/api/myelin/hive/status")
    async def hive_status():
        return await asyncio.to_thread(hive.status)

    @app.get("/api/myelin/hive/genomes")
    async def hive_genomes(chip: str | None = None):
        return {"genomes": hive.list_public_genomes(chip)}

    @app.post("/api/myelin/hive/config")
    async def hive_config(request: Request):
        raw = await request.body()
        body = await request.json() if raw else {}
        return hive.configure(body if isinstance(body, dict) else {})

    @app.post("/api/myelin/hive/publish")
    async def hive_publish(request: Request):
        raw = await request.body()
        body = await request.json() if raw else {}
        if not isinstance(body, dict):
            return {"ok": False, "error": "expected JSON object"}
        if body.get("all"):
            return await asyncio.to_thread(hive.publish_all_winners)
        sid = int(body.get("shape_id") or 0)
        oid = int(body.get("open_id") or 0)
        if sid <= 0 and oid <= 0:
            return {"ok": False, "error": "expected shape_id, open_id, or all=true"}
        return await asyncio.to_thread(hive.publish_from_engine, shape_id=sid, open_id=oid)

    @app.post("/api/myelin/hive/ingest")
    async def hive_ingest(request: Request):
        body = await request.json()
        if not isinstance(body, dict):
            return {"ok": False, "error": "expected PCKG JSON object"}
        ok, msg, stored = hive.ingest_pckg(body, origin="imported")
        return {"ok": ok, "message": msg, "genome_id": stored.get("genome_id") if stored else None}

    @app.post("/api/myelin/hive/verify")
    async def hive_verify(request: Request):
        body = await request.json()
        gid = str(body.get("genome_id") or "") if isinstance(body, dict) else ""
        force = bool(body.get("force_if_exact", False)) if isinstance(body, dict) else False
        if not gid:
            return {"ok": False, "error": "missing genome_id"}
        return await asyncio.to_thread(hive.verify_and_activate, gid, force_if_exact=force)

    @app.post("/api/myelin/hive/sync")
    async def hive_sync(request: Request):
        raw = await request.body()
        body = await request.json() if raw else {}
        chip = str(body.get("chip") or "") if isinstance(body, dict) else ""
        return await asyncio.to_thread(hive.sync_fleet_and_registry, chip or None)

    return hive
