"""A self-hosted Myelin Hive registry with hive-server/worker.js's protocol: pinned publishers only, no re-upload."""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request  # module level: the routes' annotations are strings, read from here
from fastapi.responses import JSONResponse

from .myelin_hive import (
    _GENOME_ID,
    _KEY_HEX,
    MAX_GAIN_PCT,
    MIN_GAIN_PCT,
    SCHEMA,
    gain_in_bounds,
    normalize_backend,
    normalize_chip,
    pinned_keys,
    verify_pckg,
    vote_message,
)

_MAX_JSON_DEPTH = 128
MAX_GENOME_BODY_BYTES = 256 * 1024
MAX_VOTE_BODY_BYTES = 16 * 1024

NOT_JSON = (400, {"ok": False, "error": "the body is not JSON"})
TOO_LARGE = (413, {"ok": False, "error": "request body too large"})


class _BodyTooLarge(Exception):
    """Raised while streaming a request body before buffering past its byte cap."""


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {token}")


def _parse_finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def is_loopback_host(host: str) -> bool:
    """True when host is localhost or a loopback IP literal (IPv4/IPv6)."""
    clean = host.strip().lower().strip("[]")
    if clean == "localhost":
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


def validate_bind_host(host: str, *, allow_non_loopback: bool = False) -> str:
    """Refuses non-loopback bind hosts unless explicitly opted in."""
    if not allow_non_loopback and not is_loopback_host(host):
        raise ValueError("refusing non-loopback --host without --allow-non-loopback")
    return host


async def _body(request: Request, max_bytes: int = MAX_GENOME_BODY_BYTES) -> dict[str, Any] | None:
    """Stream-reads up to max_bytes and decodes finite JSON within _MAX_JSON_DEPTH; raises _BodyTooLarge on overflow."""
    clen = request.headers.get("content-length") if "headers" in request.scope else None
    if clen is not None:
        try:
            if int(clen) > max_bytes:
                raise _BodyTooLarge
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        if total + len(chunk) > max_bytes:
            raise _BodyTooLarge
        total += len(chunk)
        chunks.append(chunk)
    raw = b"".join(chunks)
    try:
        text = raw.decode(json.detect_encoding(raw))
        depth, quoted, escaped = 0, False, False
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
                if depth > _MAX_JSON_DEPTH:
                    return None
            elif char in "]}":
                depth -= 1
        body = json.loads(text, parse_constant=_reject_non_finite, parse_float=_parse_finite_float)
    except (ValueError, OverflowError, RecursionError):
        return None
    return body if isinstance(body, dict) else {}


def _gain(g: dict[str, Any]) -> float | None:
    """A genome's proof gain as a finite number; None for null, text, a bool, 1e400 or NaN."""
    v = (g.get("proof") or {}).get("gain_pct", 0.0)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


class HiveRegistryStore:
    """Signed genomes from pinned publisher keys and their votes; a stored genome_id never takes other content."""

    def __init__(self, store_path: Path | None = None, publishers: Iterable[str] = (), crypto: Any = None) -> None:
        self._path = store_path
        self._publishers = pinned_keys(publishers)
        self._crypto_mod = crypto
        self._lock = threading.Lock()
        self._genomes: dict[str, dict[str, Any]] = {}
        self._voters: dict[str, set[str]] = {}
        self._load()

    def _crypto(self) -> Any:
        if self._crypto_mod is None:
            from . import myelin_sign
            self._crypto_mod = myelin_sign
        return self._crypto_mod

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
                self._voters[gid] = set((g.get("hive") or {}).get("voters") or [])

    def _save_locked(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps({"genomes": list(self._genomes.values())}, indent=1), encoding="utf-8")

    def list_genomes(
        self, chip: str | None = None, arch: str | None = None, backend: str | None = None
    ) -> list[dict[str, Any]]:
        cn = normalize_chip(chip) if chip else ""
        al = arch.strip().lower() if arch else ""
        bn = normalize_backend(backend) if backend else ""
        with self._lock:
            items = list(self._genomes.values())
        if cn:
            items = [g for g in items if normalize_chip(str((g.get("hardware") or {}).get("chip_norm") or "")) == cn]
        if al:
            items = [g for g in items if str((g.get("target") or {}).get("arch") or "").lower() == al]
        if bn:
            items = [g for g in items if normalize_backend(str((g.get("hardware") or {}).get("backend") or "")) == bn]
        items.sort(key=lambda g: gain_in_bounds((g.get("proof") or {}).get("gain_pct", 0.0)) or 0.0, reverse=True)
        return items

    def get_genome(self, genome_id: str) -> tuple[int, dict[str, Any]]:
        if not _GENOME_ID.match(str(genome_id or "")):
            return 400, {"ok": False, "error": "invalid genome_id"}
        with self._lock:
            g = self._genomes.get(genome_id)
        if g is None:
            return 404, {"ok": False, "error": "genome not found"}
        return 200, {"ok": True, "genome": g}

    def stats(self) -> dict[str, Any]:
        items = self.list_genomes()
        chips = sorted({str((g.get("hardware") or {}).get("chip_norm") or "") for g in items
                        if (g.get("hardware") or {}).get("chip_norm")})
        backends: dict[str, int] = {}
        for g in items:
            b = normalize_backend(str((g.get("hardware") or {}).get("backend") or "")) or "unknown"
            backends[b] = backends.get(b, 0) + 1
        votes = sum(int((g.get("hive") or {}).get("verifications", 1)) for g in items)
        return {"ok": True, "total_genomes": len(items), "chips": chips, "backends": backends, "total_verifications": votes}

    def publish(self, pckg: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        ok, why = verify_pckg(pckg, self._publishers, self._crypto())
        if not ok:
            return 400, {"ok": False, "error": why}
        gain = _gain(pckg)
        if gain is None:
            return 400, {"ok": False, "error": "proof.gain_pct must be a finite number"}
        if not (MIN_GAIN_PCT <= gain <= MAX_GAIN_PCT):
            return 400, {"ok": False, "error": "proof.gain_pct must be between 0 and 500"}
        gid = str(pckg["genome_id"])
        pub = str(pckg["publisher_pubkey"]).lower()
        with self._lock:
            existing = self._genomes.get(gid)
            if existing is not None:
                if existing.get("signature") != pckg.get("signature"):
                    return 409, {"ok": False, "error": "genome_id already published with other content"}
                return 200, {"ok": True, "genome_id": gid, "verifications": len(self._voters.get(gid, ()))}
            voters = {pub}
            self._voters[gid] = voters
            stored = {k: v for k, v in pckg.items() if k != "hive"}
            now = int(time.time() * 1000)
            stored["hive"] = {"origin": "registry", "verifications": 1, "voters": [pub], "updated_at": now}
            self._genomes[gid] = stored
            self._save_locked()
        return 200, {"ok": True, "genome_id": gid, "verifications": 1}

    def vote(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        gid = str(body.get("genome_id") or "")
        voter = str(body.get("voter_pubkey") or "").lower()
        sig = str(body.get("signature") or "")
        if not (gid and voter and sig):
            return 400, {"ok": False, "error": "missing vote fields"}
        if not _GENOME_ID.match(gid):
            return 400, {"ok": False, "error": "invalid genome_id"}
        if gain_in_bounds(body.get("gain_pct")) is None:
            return 400, {"ok": False, "error": "gain_pct must be a finite number between 0 and 500"}
        if voter not in self._publishers:
            return 403, {"ok": False, "error": "voter key is not pinned on this registry"}
        try:
            good = self._crypto().verify(bytes.fromhex(voter), vote_message(body), bytes.fromhex(sig))
        except (ValueError, OverflowError, TypeError, RecursionError):
            good = False
        if not good:
            return 400, {"ok": False, "error": "invalid vote Ed25519 signature"}
        with self._lock:
            g = self._genomes.get(gid)
            if g is None:
                return 404, {"ok": False, "error": "genome not found"}
            expected_sha = str((g.get("payload") or {}).get("code_sha256") or "")
            if not _KEY_HEX.match(expected_sha) or str(body.get("code_sha256") or "") != expected_sha:
                return 409, {"ok": False, "error": "the vote names other code than this genome's"}
            voters = self._voters.setdefault(gid, set())
            voters.add(voter)
            meta = dict(g.get("hive") or {})
            meta.update(verifications=len(voters), voters=sorted(voters), updated_at=int(time.time() * 1000))
            g["hive"] = meta
            self._save_locked()
            count = len(voters)
        return 200, {"ok": True, "genome_id": gid, "verifications": count}


def create_registry_app(store_path: Path | None = None, publishers: Iterable[str] = (), crypto: Any = None):
    app = FastAPI(title="TensorFold Myelin Hive Registry")
    store = HiveRegistryStore(store_path, publishers, crypto)
    app.state.store = store

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "tensorfold-myelin-hive", "schema": SCHEMA,
                "pinned_publishers": len(store._publishers)}

    @app.get("/v1/stats")
    def stats() -> dict[str, Any]:
        return store.stats()

    @app.get("/v1/genomes")
    def genomes(chip: str | None = None, arch: str | None = None, backend: str | None = None) -> dict[str, Any]:
        return {"genomes": store.list_genomes(chip, arch, backend)}

    @app.get("/v1/genomes/{genome_id:path}")
    def genome_by_id(genome_id: str, request: Request) -> JSONResponse:
        raw_path = request.scope.get("raw_path")
        if isinstance(raw_path, bytes) and raw_path.startswith(b"/v1/genomes/"):
            raw_id = raw_path[len(b"/v1/genomes/"):].decode("ascii", "ignore")
            if raw_id != genome_id or not _GENOME_ID.match(raw_id):
                return JSONResponse({"ok": False, "error": "invalid genome_id"}, status_code=400)
        code, payload = store.get_genome(genome_id)
        return JSONResponse(payload, status_code=code)

    @app.post("/v1/genomes")
    async def publish(request: Request) -> JSONResponse:
        try:
            body = await _body(request, MAX_GENOME_BODY_BYTES)
        except _BodyTooLarge:
            return JSONResponse(TOO_LARGE[1], status_code=TOO_LARGE[0])
        code, payload = NOT_JSON if body is None else store.publish(body)
        return JSONResponse(payload, status_code=code)

    @app.post("/v1/votes")
    async def vote(request: Request) -> JSONResponse:
        try:
            body = await _body(request, MAX_VOTE_BODY_BYTES)
        except _BodyTooLarge:
            return JSONResponse(TOO_LARGE[1], status_code=TOO_LARGE[0])
        code, payload = NOT_JSON if body is None else store.vote(body)
        return JSONResponse(payload, status_code=code)

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run a self-hosted TensorFold Myelin Hive registry.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--allow-non-loopback", action="store_true",
                        help="Explicitly allow binding a non-loopback address (default: loopback only)")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--store", default="", help="Optional JSON store path")
    parser.add_argument("--publisher-key", action="append", default=[],
                        help="A publisher's Ed25519 public key (64 hex digits); repeat for each. None: refuse all")
    args = parser.parse_args(argv)
    try:
        host = validate_bind_host(args.host, allow_non_loopback=args.allow_non_loopback)
    except ValueError as exc:
        parser.error(str(exc))
    app = create_registry_app(Path(args.store) if args.store else None, args.publisher_key)
    uvicorn.run(app, host=host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
