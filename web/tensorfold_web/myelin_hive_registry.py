"""Standalone runnable Global/Team Myelin Hive Registry server matching hive-server/worker.js wire protocol."""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import myelin_ed25519 as ed25519
from .myelin_hive import SCHEMA, normalize_chip, verify_pckg_integrity

MAX_SOURCE_BYTES = 128 * 1024


class HiveRegistryStore:
    """Thread-safe persistent store of Ed25519-signed PCKGs and deduplicated cross-node verification votes."""

    def __init__(self, store_path: Path | None = None) -> None:
        self._path = store_path
        self._lock = threading.Lock()
        self._genomes: dict[str, dict[str, Any]] = {}
        self._voters: dict[str, set[str]] = {}
        self._load()

    def _load(self) -> None:
        if self._path is None:
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for g in data.get("genomes") or []:
            gid = str(g.get("genome_id") or "")
            if gid:
                self._genomes[gid] = g
                v = set((g.get("hive") or {}).get("voters") or [])
                if g.get("publisher_pubkey"):
                    v.add(str(g["publisher_pubkey"]))
                self._voters[gid] = v

    def _save_locked(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps({"genomes": list(self._genomes.values())}, indent=1), encoding="utf-8")

    def list_genomes(self, chip: str | None = None, arch: str | None = None) -> list[dict[str, Any]]:
        cn = normalize_chip(chip) if chip else ""
        al = arch.strip().lower() if arch else ""
        with self._lock:
            items = list(self._genomes.values())
        if cn:
            items = [g for g in items if normalize_chip(str((g.get("hardware") or {}).get("chip_norm") or "")) == cn]
        if al:
            items = [g for g in items if str((g.get("target") or {}).get("arch") or "").lower() == al]
        items.sort(key=lambda g: float((g.get("proof") or {}).get("gain_pct", 0.0)), reverse=True)
        return items

    def stats(self) -> dict[str, Any]:
        items = self.list_genomes()
        chips = sorted({str((g.get("hardware") or {}).get("chip_norm") or "") for g in items if (g.get("hardware") or {}).get("chip_norm")})
        votes = sum(int((g.get("hive") or {}).get("verifications", 1)) for g in items)
        return {"ok": True, "total_genomes": len(items), "chips": chips, "total_verifications": votes}

    def publish(self, pckg: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        src = str((pckg.get("payload") or {}).get("source") or "")
        if len(src) > MAX_SOURCE_BYTES:
            return 400, {"ok": False, "error": "kernel source exceeds 128 KiB limit"}
        if not (pckg.get("proof") or {}).get("bit_exact"):
            return 400, {"ok": False, "error": "only strict 0-ULP bit-exact genomes admitted"}
        if not pckg.get("publisher_pubkey") or not pckg.get("signature"):
            return 400, {"ok": False, "error": "Ed25519 publisher_pubkey and signature required"}
        ok, why = verify_pckg_integrity(pckg)
        if not ok:
            return 400, {"ok": False, "error": why}
        gid = str(pckg.get("genome_id") or "")
        if not gid or len(gid) > 64:
            return 400, {"ok": False, "error": "invalid genome_id"}

        pub = str(pckg["publisher_pubkey"])
        with self._lock:
            voters = self._voters.setdefault(gid, set())
            voters.add(pub)
            stored = dict(pckg)
            stored["hive"] = {
                "origin": "registry",
                "verifications": len(voters),
                "voters": sorted(voters),
                "updated_at": int(time.time() * 1000),
            }
            self._genomes[gid] = stored
            self._save_locked()
            count = len(voters)
        return 200, {"ok": True, "genome_id": gid, "verifications": count}

    def vote(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        gid = str(body.get("genome_id") or "")
        chip_norm = str(body.get("chip_norm") or "")
        gain = float(body.get("gain_pct") or 0.0)
        voter = str(body.get("voter_pubkey") or "")
        sig = str(body.get("signature") or "")
        if not (gid and voter and sig):
            return 400, {"ok": False, "error": "missing vote fields"}
        msg = f"myelin.vote.v1|{gid}|{chip_norm}|{gain:.2f}".encode()
        if not ed25519.verify_hex(voter, msg, sig):
            return 400, {"ok": False, "error": "invalid vote Ed25519 signature"}
        with self._lock:
            g = self._genomes.get(gid)
            if g is None:
                return 404, {"ok": False, "error": "genome not found"}
            voters = self._voters.setdefault(gid, set())
            voters.add(voter)
            meta = dict(g.get("hive") or {})
            meta["verifications"] = len(voters)
            meta["voters"] = sorted(voters)
            meta["updated_at"] = int(time.time() * 1000)
            g["hive"] = meta
            self._save_locked()
            count = len(voters)
        return 200, {"ok": True, "genome_id": gid, "verifications": count}


def create_registry_app(store_path: Path | None = None) -> FastAPI:
    app = FastAPI(title="TensorFold Global Myelin Hive Registry")
    store = HiveRegistryStore(store_path)
    app.state.store = store

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "tensorfold-myelin-hive", "schema": SCHEMA, "ed25519": True}

    @app.get("/v1/stats")
    def stats() -> dict[str, Any]:
        return store.stats()

    @app.get("/v1/genomes")
    def genomes(chip: str | None = None, arch: str | None = None) -> dict[str, Any]:
        return {"genomes": store.list_genomes(chip, arch)}

    @app.post("/v1/genomes")
    async def publish(request: Request) -> JSONResponse:
        body = await request.json()
        code, payload = store.publish(body if isinstance(body, dict) else {})
        return JSONResponse(payload, status_code=code)

    @app.post("/v1/votes")
    async def vote(request: Request) -> JSONResponse:
        body = await request.json()
        code, payload = store.vote(body if isinstance(body, dict) else {})
        return JSONResponse(payload, status_code=code)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run a standalone TensorFold Myelin Hive Registry server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--store", default="", help="Optional JSON store path")
    args = parser.parse_args()
    app = create_registry_app(Path(args.store) if args.store else None)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
