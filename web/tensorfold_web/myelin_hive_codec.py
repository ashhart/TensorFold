"""Wire encoding, publisher key pinning, URL policy and gain bounds shared by the Myelin Hive client and registry."""

from __future__ import annotations

import hashlib
import ipaddress
import math
import re
import struct
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlsplit

SCHEMA = "myelin.pckg.v2"
VOTE_SCHEMA = "myelin.vote.v2"
MAX_SOURCE_BYTES = 128 * 1024
MIN_GAIN_PCT, MAX_GAIN_PCT = 0.0, 500.0
UNSIGNED = ("signature", "hive")                  # what a signature leaves out: itself and this node's own notes
_GENOME_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_KEY_HEX = re.compile(r"^[0-9a-f]{64}$")


def canonical(value: Any) -> str:
    """The signed encoding, the same in hive-server/worker.js: typed, hex strings, float64 bits, sorted ASCII keys."""
    if value is None:
        return "n"
    if value is True:
        return "t"
    if value is False:
        return "f"
    if isinstance(value, (int, float)):
        number = float(value)                    # JSON numbers are doubles to the Worker: 48 and 48.0 sign alike
        if not math.isfinite(number):
            raise ValueError("a signed number must be finite")
        return "d" + struct.pack(">d", number).hex()
    if isinstance(value, str):
        return "s" + value.encode("utf-8").hex()
    if isinstance(value, list):
        return "[" + ",".join(canonical(v) for v in value) + "]"
    if isinstance(value, dict):
        keys = sorted(value)
        if not all(isinstance(k, str) and k.isascii() for k in keys):
            raise ValueError("signed keys are ASCII strings")
        return "{" + ",".join("s" + k.encode().hex() + ":" + canonical(value[k]) for k in keys) + "}"
    raise ValueError(f"a {type(value).__name__} cannot be signed")


def signing_message(pckg: dict[str, Any]) -> bytes:
    """The bytes a publisher signs: the schema line, then every field but the signature and local notes."""
    return (SCHEMA + "\n" + canonical({k: v for k, v in pckg.items() if k not in UNSIGNED})).encode("ascii")


def vote_message(body: dict[str, Any]) -> bytes:
    """A vote names the genome and the code it ran, so it can never count for other code under the same id."""
    fields = {k: body.get(k) for k in ("genome_id", "code_sha256", "chip_norm", "gain_pct")}
    return (VOTE_SCHEMA + "\n" + canonical(fields)).encode("ascii")


def pinned_keys(raw: Iterable[Any]) -> frozenset[str]:
    """The publisher keys Settings pin: 64 hex digits each, any other entry ignored."""
    return frozenset(k.strip().lower() for k in raw if isinstance(k, str) and _KEY_HEX.match(k.strip().lower()))


def registry_url_allowed(url: str) -> bool:
    """A registry over HTTPS, or plain HTTP to this machine's loopback only; empty means none."""
    if not url:
        return True
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return True
    if parts.scheme != "http" or not parts.hostname:
        return False
    if parts.hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(parts.hostname).is_loopback
    except ValueError:
        return False


def code_sha256(pckg: dict[str, Any]) -> str:
    pay = pckg.get("payload") if isinstance(pckg, dict) else None
    src = pay.get("source") if isinstance(pay, dict) else None
    return hashlib.sha256(str(src or "").encode("utf-8")).hexdigest()


def _finite_number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def proof_gain(g: dict[str, Any]) -> float | None:
    """A genome's proof gain as a finite number, 0 when it names none; None for null, text, a bool, inf or NaN."""
    return _finite_number((g.get("proof") or {}).get("gain_pct", 0.0))


def gain_in_bounds(value: Any) -> float | None:
    """A finite gain percentage inside [MIN_GAIN_PCT, MAX_GAIN_PCT], or None if invalid or out of bounds."""
    f = _finite_number(value)
    return f if f is not None and MIN_GAIN_PCT <= f <= MAX_GAIN_PCT else None


def extract_registry_genome(data: Any, genome_id: str) -> Any:
    """Unwraps a single genome from a registry GET /v1/genomes/:id or /v1/genomes JSON payload."""
    if isinstance(data, dict):
        if "genome" in data:
            return data.get("genome")
        if isinstance(data.get("genomes"), list):
            matches = [g for g in data["genomes"] if isinstance(g, dict) and str(g.get("genome_id") or "") == genome_id]
            return matches[0] if len(matches) == 1 else None
        return data
    if isinstance(data, list):
        matches = [g for g in data if isinstance(g, dict) and str(g.get("genome_id") or "") == genome_id]
        return matches[0] if len(matches) == 1 else None
    return None


def is_authoritative_genome_404(response: Any) -> bool:
    """True only when a 404 body explicitly reports that the genome id itself was not found."""
    if getattr(response, "status_code", None) != 404:
        return False
    try:
        body = response.json()
    except (ValueError, RecursionError):
        return False
    return isinstance(body, dict) and body.get("ok") is False and body.get("error") == "genome not found"


def verify_registry_copy(
    remote: Any,
    local_pckg: dict[str, Any],
    trusted: frozenset[str],
    crypto: Any,
    verify_fn: Any,
) -> tuple[bool, str]:
    """Cross-checks a registry genome against the verified local store before trusting or re-voting on it."""
    if not isinstance(remote, dict) or not isinstance(local_pckg, dict):
        return False, "registry entry must be an object"
    gid = str(local_pckg.get("genome_id") or "")
    if not _GENOME_ID.match(gid) or str(remote.get("genome_id") or "") != gid:
        return False, "registry genome_id mismatch"
    ok, why = verify_fn(remote, trusted, crypto)
    if not ok:
        return False, why
    proof = remote.get("proof")
    if not isinstance(proof, dict) or "gain_pct" not in proof or gain_in_bounds(proof.get("gain_pct")) is None:
        return False, "registry proof.gain_pct must be a finite number between 0 and 500"
    local_pay = local_pckg.get("payload")
    if not isinstance(local_pay, dict) or not isinstance(local_pay.get("source"), str):
        return False, "local genome payload is invalid"
    local_sha = code_sha256(local_pckg)
    if local_sha != str(local_pay.get("code_sha256") or ""):
        return False, "local code_sha256 mismatch"
    remote_pay = remote["payload"]
    if code_sha256(remote) != local_sha or str(remote_pay.get("code_sha256") or "") != local_sha:
        return False, "registry code_sha256 mismatch"
    if remote_pay.get("source") != local_pay.get("source"):
        return False, "registry source mismatch"
    try:
        if signing_message(remote) != signing_message(local_pckg):
            return False, "registry signed payload differs from local genome"
    except (ValueError, TypeError, AttributeError, RecursionError):
        return False, "malformed signed fields"
    return True, "ok"
