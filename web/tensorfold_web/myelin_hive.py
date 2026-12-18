"""Myelin Hive: signed kernel genomes from pinned publishers, re-checked by this machine's engine before any install."""

from __future__ import annotations

import hashlib
import importlib
import ipaddress
import json
import math
import re
import struct
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from .myelin_hive_daemon import HiveDaemon
from .myelin_hive_match import hardware_named, normalize_backend, normalize_chip, target_matches_live

SCHEMA = "myelin.pckg.v2"
VOTE_SCHEMA = "myelin.vote.v2"
DEFAULT_HIVE_URL = ""
MAX_SOURCE_BYTES = 128 * 1024
UNSIGNED = ("signature", "hive")                  # what a signature leaves out: itself and this node's own notes
OFF = "the Myelin Hive is off: turn it on in Settings (Myelin Hive) to publish, pull or activate genomes"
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


def proof_gain(g: dict[str, Any]) -> float | None:
    """A genome's proof gain as a finite number, 0 when it names none; None for null, text, a bool, inf or NaN."""
    v = (g.get("proof") or {}).get("gain_pct", 0.0)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def verify_pckg(pckg: dict[str, Any], trusted: frozenset[str], crypto: Any) -> tuple[bool, str]:
    """A genome may be stored or installed only if every check passes; the reason names the first that fails."""
    if not isinstance(pckg, dict) or pckg.get("schema") != SCHEMA:
        return False, f"unsupported schema: {pckg.get('schema') if isinstance(pckg, dict) else None}"
    if not _GENOME_ID.match(str(pckg.get("genome_id") or "")):
        return False, "invalid genome_id"
    if any(not isinstance(pckg.get(k) or {}, dict) for k in ("hardware", "target", "payload", "proof")):
        return False, "hardware, target, payload and proof must be objects"      # read with .get() below
    src = str((pckg.get("payload") or {}).get("source") or "")
    if not src or len(src.encode("utf-8")) > MAX_SOURCE_BYTES:
        return False, "missing or oversized kernel source"
    if code_sha256(pckg) != str((pckg.get("payload") or {}).get("code_sha256") or ""):
        return False, "code_sha256 mismatch (payload tampered)"
    if (pckg.get("proof") or {}).get("bit_exact") is not True:
        return False, "only genomes whose output bytes matched their baseline are accepted"
    if proof_gain(pckg) is None:                          # sorted by it: one such genome failed every Hive listing
        return False, "proof.gain_pct must be a finite number"
    if not hardware_named(pckg):
        return False, "hardware.chip_norm and hardware.backend are required: a genome is for one chip and one backend"
    pub = str(pckg.get("publisher_pubkey") or "").lower()
    sig = str(pckg.get("signature") or "")
    if not (pub and sig):
        return False, "unsigned genome: a publisher_pubkey and signature are required"
    if pub not in trusted:
        return False, "publisher key is not pinned in Settings"
    try:
        message = signing_message(pckg)
        ok = crypto.verify(bytes.fromhex(pub), message, bytes.fromhex(sig))
    except (ValueError, UnicodeError, TypeError, AttributeError, ArithmeticError, RecursionError):
        return False, "malformed signature or signed fields"
    return (True, "ok") if ok else (False, "Ed25519 signature does not verify")


class MyelinHive:
    """Local store of signed genomes; peers and an optional registry; installs only through the engine's own gate."""

    def __init__(
        self,
        store_path: Path,
        engine_root: Callable[[], str],
        engine_key: Callable[[], str | None],
        peers_fn: Callable[[], list[dict[str, Any]]] | None = None,
        *,
        enabled: Callable[[], bool] = lambda: False,
        publishers: Callable[[], Iterable[Any]] = list,
        crypto: Any = None,
    ) -> None:
        self._path = store_path
        self._key_path = store_path.parent / "hive_ed25519.hex"
        self._engine_root = engine_root
        self._engine_key = engine_key
        self._peers_fn = peers_fn or list
        self._enabled = enabled
        self._publishers = publishers
        self._crypto_mod = crypto
        self._lock = threading.Lock()
        self._config: dict[str, Any] = {
            "registry_url": DEFAULT_HIVE_URL,
            "auto_publish": False,
            "auto_pull": False,
            "auto_activate_verified": False,
            "idle_cadence_s": 30.0,
            "thermal_budget_ms_per_min": 5000.0,
        }
        self._genomes: dict[str, dict[str, Any]] = {}
        self._verifications: list[dict[str, Any]] = []
        self._daemon = HiveDaemon(self)
        self._load()                              # a local file read only: no key, no network, Hive on or off

    def enabled(self) -> bool:
        return bool(self._enabled())

    def _crypto(self) -> Any:
        if self._crypto_mod is None:
            self._crypto_mod = importlib.import_module(f"{__package__}.myelin_sign")
        return self._crypto_mod

    def _own_key(self, *, create: bool) -> tuple[bytes, str] | None:
        """This node's seed and public key; the key file is made, owner-only, only when the Hive is on and needs it."""
        try:
            seed = bytes.fromhex(self._key_path.read_text(encoding="utf-8").strip())
            if len(seed) == 32:
                return seed, self._crypto().public_key(seed).hex()
        except (OSError, ValueError):
            pass
        if not create or not self.enabled():
            return None
        seed = self._crypto().generate_seed()
        try:
            self._crypto().create_key_file(self._key_path, seed)
        except FileExistsError:                   # another start made it first: use that one
            return self._own_key(create=False)
        return seed, self._crypto().public_key(seed).hex()

    def trusted(self) -> frozenset[str]:
        own = self._own_key(create=False)
        return pinned_keys(self._publishers()) | ({own[1]} if own else frozenset())

    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        cfg = data.get("config") if isinstance(data, dict) else None
        if isinstance(cfg, dict):
            if isinstance(cfg.get("registry_url"), str) and registry_url_allowed(cfg["registry_url"]):
                self._config["registry_url"] = cfg["registry_url"]
            if isinstance(cfg.get("auto_publish"), bool):
                self._config["auto_publish"] = cfg["auto_publish"]
        for g in data.get("genomes") or []:
            if isinstance(g, dict) and g.get("genome_id"):
                self._genomes[str(g["genome_id"])] = g
        if isinstance(data.get("verifications"), list):
            self._verifications = data["verifications"][-40:]

    def _save_locked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"config": self._config, "genomes": list(self._genomes.values()),
                   "verifications": self._verifications[-40:]}
        self._path.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    def _engine_headers(self) -> dict[str, str]:
        key = self._engine_key()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def auto_publish(self) -> bool:
        return self.enabled() and bool(self._config.get("auto_publish"))

    def configure(self, patch: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled():
            return {"ok": False, "error": OFF}
        with self._lock:
            if "registry_url" in patch and isinstance(patch["registry_url"], str):
                url = patch["registry_url"].strip().rstrip("/")
                if not registry_url_allowed(url):
                    return {"ok": False, "error": "a registry URL is https://, or http:// to this machine's loopback"}
                self._config["registry_url"] = url
            if "auto_publish" in patch and isinstance(patch["auto_publish"], bool):
                self._config["auto_publish"] = patch["auto_publish"]
            if "auto_pull" in patch and isinstance(patch["auto_pull"], bool):
                self._config["auto_pull"] = patch["auto_pull"]
            if "auto_activate_verified" in patch and isinstance(patch["auto_activate_verified"], bool):
                self._config["auto_activate_verified"] = patch["auto_activate_verified"]
            if "idle_cadence_s" in patch and isinstance(patch["idle_cadence_s"], (int, float)):
                self._config["idle_cadence_s"] = max(2.0, min(600.0, float(patch["idle_cadence_s"])))
            if "thermal_budget_ms_per_min" in patch and isinstance(patch["thermal_budget_ms_per_min"], (int, float)):
                self._config["thermal_budget_ms_per_min"] = max(200.0, min(60000.0, float(patch["thermal_budget_ms_per_min"])))
            self._save_locked()
        self.sync_daemon()
        return self.status()

    def daemon_wanted(self) -> bool:
        """Whether the Hive background daemon should run under the current Settings and Hive config."""
        if not self.enabled():
            return False
        with self._lock:
            return bool(self._config.get("auto_pull") or self._config.get("auto_publish"))

    def sync_daemon(self) -> None:
        """Start or stop the Hive background daemon so it always matches current enabled and auto flags."""
        if self.daemon_wanted():
            self._daemon.start()
            self._daemon.wake()
        else:
            self._daemon.stop()

    def start_daemon(self) -> None:
        self._daemon.start()

    def stop_daemon(self) -> None:
        self._daemon.stop()

    def run_daemon_tick(self, *, force_sync: bool = False) -> dict[str, Any]:
        return self._daemon.tick(force_sync=force_sync)

    def list_public_genomes(self, chip_norm: str | None = None, backend: str | None = None) -> list[dict[str, Any]]:
        """Serves the stored genomes to peers; nothing while the Hive is off."""
        if not self.enabled():
            return []
        with self._lock:
            items = list(self._genomes.values())
        if chip_norm:
            cn = normalize_chip(chip_norm)
            items = [g for g in items if normalize_chip(str((g.get("hardware") or {}).get("chip_norm") or "")) == cn]
        if backend:
            bn = normalize_backend(backend)
            items = [g for g in items if normalize_backend(str((g.get("hardware") or {}).get("backend") or "")) == bn]
        items.sort(key=lambda g: proof_gain(g) or 0.0, reverse=True)
        return items

    def status(self, live_status: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.enabled():
            return {"enabled": False, "message": OFF, "genomes": [], "total_genomes": 0}
        if live_status is None:
            try:
                r = httpx.get(f"{self._engine_root().rstrip('/')}/v1/myelin/status", headers=self._engine_headers(),
                              timeout=3.0, trust_env=False)
                if r.status_code == 200:
                    live_status = r.json()
            except (httpx.HTTPError, ValueError):         # an engine down, or a status that is not JSON
                live_status = None
        peers = self._peers_fn()
        own = self._own_key(create=False)
        with self._lock:
            items = list(self._genomes.values())
            verifs = list(self._verifications)
            cfg = dict(self._config)
            daemon_info = self._daemon.snapshot_locked(cfg)
        summary_list: list[dict[str, Any]] = []
        matched_count = 0
        for g in items:
            m = target_matches_live(g, live_status) if isinstance(live_status, dict) and live_status else None
            if m:
                matched_count += 1
            meta = g.get("hive") or {}
            summary_list.append({
                "genome_id": g.get("genome_id"),
                "published_at": g.get("published_at"),
                "publisher_pubkey": str(g.get("publisher_pubkey") or ""),
                "signed": bool(g.get("publisher_pubkey") and g.get("signature")),
                "hardware": g.get("hardware"),
                "target": g.get("target"),
                "dna": (g.get("payload") or {}).get("dna"),
                "code_sha256": (g.get("payload") or {}).get("code_sha256"),
                "proof": g.get("proof"),
                "verifications": int(meta.get("verifications", 1)),
                "source_origin": meta.get("origin", "local"),
                "matches_live": m is not None,
                "live_target": {"kind": m[0], "id": m[1]} if m else None,
            })
        summary_list.sort(key=lambda x: (x["matches_live"], proof_gain(x) or 0.0), reverse=True)
        return {
            "enabled": True,
            "publisher_pubkey": own[1] if own else "",
            "pinned_publishers": sorted(pinned_keys(self._publishers())),
            "config": cfg,
            "daemon": daemon_info,
            "peers_connected": len(peers),
            "total_genomes": len(summary_list),
            "matched_genomes": matched_count,
            "genomes": summary_list,
            "recent_verifications": verifs[-12:],
        }

    def ingest_pckg(self, pckg: dict[str, Any], *, origin: str = "local") -> tuple[bool, str, dict[str, Any] | None]:
        """Stores a genome that verifies; an id already stored with other content is refused, never replaced."""
        if not self.enabled():
            return False, OFF, None
        ok, why = verify_pckg(pckg, self.trusted(), self._crypto())
        if not ok:
            return False, why, None
        gid = str(pckg["genome_id"])
        with self._lock:
            existing = self._genomes.get(gid)
            if existing is not None:
                if existing.get("signature") == pckg.get("signature"):
                    return True, "unchanged", existing
                return False, "genome_id already stored with other content: a re-upload under an id is refused", None
            stored = dict(pckg)
            stored["hive"] = {"origin": origin, "verifications": 1, "ingested_at": int(time.time() * 1000)}
            self._genomes[gid] = stored
            self._save_locked()
        return True, "stored", stored

    def sign_pckg(self, pckg: dict[str, Any]) -> dict[str, Any]:
        """Signs an engine export with this node's key under the current schema."""
        key = self._own_key(create=True)
        if key is None:
            raise RuntimeError(OFF)
        seed, pub = key
        out = {k: v for k, v in pckg.items() if k not in UNSIGNED and k != "publisher_node"}
        out["schema"] = SCHEMA
        out["publisher_pubkey"] = pub
        out["signature"] = self._crypto().sign(seed, signing_message(out)).hex()
        return out

    def publish_from_engine(self, *, shape_id: int = 0, open_id: int = 0) -> dict[str, Any]:
        """Exports a kernel this engine installed, signs it and stores it; pushes it when a registry is set."""
        if not self.enabled():
            return {"ok": False, "error": OFF}
        q = f"open_id={open_id}" if open_id > 0 else f"id={shape_id}"
        root = self._engine_root().rstrip("/")
        try:
            with httpx.Client(trust_env=False) as client:
                r = client.get(f"{root}/v1/myelin/export-pckg?{q}", headers=self._engine_headers(), timeout=10.0)
                if r.status_code != 200:
                    return {"ok": False, "error": f"engine export failed (HTTP {r.status_code})"}
                pckg = r.json()
        except (httpx.HTTPError, ValueError):             # an engine down, or an export that is not JSON
            pckg = None
        if not isinstance(pckg, dict):
            return {"ok": False, "error": "engine unavailable"}
        if (pckg.get("proof") or {}).get("bit_exact") is not True:
            return {"ok": False, "error": "refused: only kernels whose output bytes matched their baseline publish"}
        pckg = self.sign_pckg(pckg)
        ok, why, stored = self.ingest_pckg(pckg, origin="local")
        if not ok or stored is None:
            return {"ok": False, "error": why}
        pushed = self._push_to_remote(stored)
        return {"ok": True, "genome_id": stored["genome_id"], "pushed_remote": pushed, "pckg": stored}

    def publish_all_winners(self) -> dict[str, Any]:
        """Publishes every kernel this engine installed whose output bytes matched its baseline."""
        if not self.enabled():
            return {"ok": False, "error": OFF}
        root = self._engine_root().rstrip("/")
        try:
            with httpx.Client(trust_env=False) as client:
                sr = client.get(f"{root}/v1/myelin/status", headers=self._engine_headers(), timeout=5.0)
                st = sr.json() if sr.status_code == 200 else None
        except (httpx.HTTPError, ValueError):             # an engine down, or a status that is not JSON
            st = None
        if not isinstance(st, dict):
            return {"ok": False, "error": "engine status unavailable"}
        published: list[str] = []
        for s in st.get("shapes") or []:
            if (int(s.get("promotions", 0)) > 0 or s.get("custom")) and s.get("bit_exact"):
                res = self.publish_from_engine(shape_id=int(s["id"]))
                if res.get("ok"):
                    published.append(str(res["genome_id"]))
        for o in st.get("open_kernels") or []:
            if o.get("evolved") and o.get("bit_exact"):
                res = self.publish_from_engine(open_id=int(o["id"]))
                if res.get("ok"):
                    published.append(str(res["genome_id"]))
        return {"ok": True, "published_count": len(published), "genome_ids": published, "hive": self.status(st)}

    def verify_and_activate(self, genome_id: str, *, force_if_exact: bool = False) -> dict[str, Any]:
        """Checks the stored genome again, then asks the engine to install it through its own byte-equality gate."""
        if not self.enabled():
            return {"ok": False, "error": OFF}
        with self._lock:
            pckg = self._genomes.get(genome_id)
        if not pckg:
            return {"ok": False, "error": "genome_id not found in Hive"}
        ok, why = verify_pckg(pckg, self.trusted(), self._crypto())
        if not ok:
            return {"ok": False, "error": f"signature check failed: {why}"}

        root = self._engine_root().rstrip("/")
        with httpx.Client(trust_env=False) as client:
            try:
                sr = client.get(f"{root}/v1/myelin/status", headers=self._engine_headers(), timeout=5.0)
                live = sr.json() if sr.status_code == 200 else None
            except (httpx.HTTPError, ValueError):         # an engine down, or a status that is not JSON
                live = None
            if not isinstance(live, dict):
                return {"ok": False, "error": "engine unavailable"}
            matched = target_matches_live(pckg, live)
            if not matched:
                return {"ok": False, "error": "the genome's chip or geometry matches no active path on this engine"}
            kind, tid = matched
            pay = pckg.get("payload") or {}
            inst_body: dict[str, Any] = {
                "source": str(pay.get("source") or ""),
                "label": f"HIVE_{str(pay.get('dna') or 'PCKG')[:16]}",
                "force_if_exact": force_if_exact,
            }
            if kind == "open":
                inst_body["open_id"] = tid
            else:
                inst_body["shape_id"] = tid
                inst_body["row_mult"] = int(pay.get("row_mult", 1) or 1)
                inst_body["tile_mult"] = int(pay.get("tile_mult", 1) or 1)
                inst_body["sg_m"] = int(pay.get("sg_m", 1) or 1)
                inst_body["compact_m1"] = bool(pay.get("compact_m1", False))
                inst_body["inline_sums"] = bool(pay.get("inline_sums", False))
            try:
                ir = client.post(f"{root}/v1/myelin/install", json=inst_body, headers=self._engine_headers(),
                                 timeout=30.0)
                res = ir.json() if ir.status_code == 200 else None
            except (httpx.HTTPError, ValueError):         # an engine gone mid-install, or an answer not JSON
                return {"ok": False, "error": "the engine did not answer the install"}
            if ir.status_code != 200:
                return {"ok": False, "error": f"the engine refused the install (HTTP {ir.status_code})"}
            if not isinstance(res, dict):
                return {"ok": False, "error": "the engine did not answer the install"}

        rec = {
            "ts": int(time.time() * 1000),
            "genome_id": genome_id,
            "target_kind": kind,
            "target_id": tid,
            "target": res.get("target"),
            "outcome": res.get("outcome"),
            "installed": bool(res.get("installed")),
            "bit_exact": bool(res.get("bit_exact")),
            "compile_ms": float(res.get("compile_ms", 0.0)),
            "total_ms": float(res.get("total_ms", 0.0)),
            "baseline_us": float(res.get("baseline_us", 0.0)),
            "candidate_us": float(res.get("candidate_us", 0.0)),
            "gain_pct": float(res.get("gain_pct", 0.0)),
            "tx_id": int(res.get("tx_id", 0)),
        }
        with self._lock:
            if res.get("bit_exact"):
                g = self._genomes.get(genome_id)
                if g is not None:
                    meta = dict(g.get("hive") or {})
                    meta["verifications"] = int(meta.get("verifications", 1)) + 1
                    g["hive"] = meta
            self._verifications.append(rec)
            self._save_locked()
        if res.get("bit_exact"):
            chip = normalize_chip(str(live.get("chip") or ""))
            self._push_verify_vote(genome_id, str(pay.get("code_sha256") or ""), chip, float(res.get("gain_pct", 0.0)))
        return {"ok": True, "verification": rec, "install": res}

    def sync_fleet_and_registry(self, chip_norm: str | None = None, backend: str | None = None) -> dict[str, Any]:
        """Pulls genomes from Fleet peers and the registry; each is stored only if it verifies here."""
        if not self.enabled():
            return {"ok": False, "error": OFF}
        imported = 0
        rejected = 0
        sources_checked: list[str] = []
        qparts: list[str] = []
        if chip_norm:
            qparts.append(f"chip={normalize_chip(chip_norm)}")
        if backend:
            bn = normalize_backend(backend)
            if bn:
                qparts.append(f"backend={bn}")
        query = f"?{'&'.join(qparts)}" if qparts else ""
        with self._lock:
            reg_url = str(self._config.get("registry_url") or "")
        urls: list[tuple[str, str, dict[str, str]]] = []
        if reg_url and registry_url_allowed(reg_url):
            urls.append(("registry", f"{reg_url}/v1/genomes{query}", {}))
        for p in self._peers_fn():
            purl = str(p.get("url") or "").rstrip("/")
            if not purl:
                continue
            hdrs = {"x-studio-token": str(p["token"])} if p.get("token") else {}
            urls.append((f"peer:{p.get('name', purl)}", f"{purl}/api/myelin/hive/genomes{query}", hdrs))

        with httpx.Client(trust_env=False, timeout=6.0) as client:
            for origin, url, hdrs in urls:
                sources_checked.append(origin)
                try:
                    r = client.get(url, headers=hdrs)
                    if r.status_code != 200:
                        continue
                    data = r.json()
                except (httpx.HTTPError, ValueError, RecursionError):
                    continue
                items = data.get("genomes") if isinstance(data, dict) else data
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        rejected += 1
                        continue
                    try:
                        ok, why, _ = self.ingest_pckg(item, origin=origin)
                    except (ValueError, TypeError, AttributeError, ArithmeticError, RecursionError):
                        rejected += 1
                        continue
                    if ok and why == "stored":
                        imported += 1
                    elif not ok:
                        rejected += 1
        return {"ok": True, "sources_checked": sources_checked, "imported": imported, "rejected_tampered": rejected}

    def _push_to_remote(self, pckg: dict[str, Any]) -> bool:
        with self._lock:
            reg_url = str(self._config.get("registry_url") or "")
        if not reg_url or not registry_url_allowed(reg_url):
            return False
        body = {k: v for k, v in pckg.items() if k != "hive"}
        try:
            r = httpx.post(f"{reg_url}/v1/genomes", json=body, timeout=6.0, trust_env=False)
            return r.status_code < 300
        except httpx.HTTPError:
            return False

    def _push_verify_vote(self, genome_id: str, code_sha: str, chip_norm: str, gain_pct: float) -> bool:
        with self._lock:
            reg_url = str(self._config.get("registry_url") or "")
        key = self._own_key(create=True)
        if not reg_url or not registry_url_allowed(reg_url) or key is None:
            return False
        seed, pub = key
        body: dict[str, Any] = {"genome_id": genome_id, "code_sha256": code_sha, "chip_norm": chip_norm,
                                "gain_pct": round(gain_pct, 2)}
        body["voter_pubkey"] = pub
        body["signature"] = self._crypto().sign(seed, vote_message(body)).hex()
        try:
            r = httpx.post(f"{reg_url}/v1/votes", json=body, timeout=6.0, trust_env=False)
            return r.status_code < 300
        except httpx.HTTPError:
            return False
