"""Global Myelin Hive: Proof-Carrying Kernel Genomes (PCKG) with zero-trust <200ms local 0-ULP re-verification."""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from . import myelin_ed25519 as ed25519

SCHEMA = "myelin.pckg.v1"
DEFAULT_HIVE_URL = ""


def signing_message(pckg: dict[str, Any]) -> bytes:
    """Canonical bytes signed by the publisher's Ed25519 private key."""
    pay = pckg.get("payload") or {}
    bsha = compute_bundle_sha(pckg)
    return f"{SCHEMA}|{bsha}|{pay.get('code_sha256', '')}".encode()


def sign_pckg(pckg: dict[str, Any], seed_hex: str) -> dict[str, Any]:
    """Attaches Ed25519 `publisher_pubkey` and `signature` over the canonical bundle hash."""
    out = dict(pckg)
    prf = dict(out.get("proof") or {})
    prf.setdefault("bundle_sha256", compute_bundle_sha(out))
    out["proof"] = prf
    pub_hex, sig_hex = ed25519.sign_hex(seed_hex, signing_message(out))
    out["publisher_pubkey"] = pub_hex
    out["signature"] = sig_hex
    return out


def normalize_chip(raw: str) -> str:
    """Canonical Hive partition key for any Apple, NVIDIA, or AMD silicon (e.g. 'apple-m5-max')."""
    out: list[str] = []
    prev_dash = True
    for ch in raw.strip().lower():
        if ch.isalnum():
            out.append(ch)
            prev_dash = False
        elif not prev_dash:
            out.append("-")
            prev_dash = True
    return "".join(out).strip("-") or "unknown-chip"


def compute_bundle_sha(pckg: dict[str, Any]) -> str:
    """Recomputes the cryptographic SHA-256 binding hardware, target, payload, and receipt proof."""
    hw = pckg.get("hardware") or {}
    tgt = pckg.get("target") or {}
    pay = pckg.get("payload") or {}
    prf = pckg.get("proof") or {}
    bit_exact_str = "true" if prf.get("bit_exact") else "false"
    raw = (
        f"{SCHEMA}|{hw.get('chip_norm', '')}|{tgt.get('arch', '')}|{tgt.get('kind', '')}|"
        f"{tgt.get('role', '')}|{pay.get('dna', '')}|{pay.get('code_sha256', '')}|"
        f"{prf.get('receipt_hash', '')}|{float(prf.get('gain_pct', 0.0)):.2f}|{bit_exact_str}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def verify_pckg_integrity(pckg: dict[str, Any]) -> tuple[bool, str]:
    """Zero-trust cryptographic check before a downloaded kernel is ever allowed near the Metal compiler."""
    if pckg.get("schema") != SCHEMA:
        return False, f"unsupported schema: {pckg.get('schema')}"
    pay = pckg.get("payload") or {}
    prf = pckg.get("proof") or {}
    src = str(pay.get("source") or "")
    if not src:
        return False, "missing kernel source"
    actual_code_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    if actual_code_sha != str(pay.get("code_sha256") or ""):
        return False, "code_sha256 mismatch (payload tampered)"
    expected_bundle_sha = compute_bundle_sha(pckg)
    given_bundle_sha = str(prf.get("bundle_sha256") or "")
    if given_bundle_sha and expected_bundle_sha != given_bundle_sha:
        return False, "bundle_sha256 mismatch (proof tampered)"
    pub = str(pckg.get("publisher_pubkey") or "")
    sig = str(pckg.get("signature") or "")
    if pub or sig:
        if not (pub and sig):
            return False, "incomplete Ed25519 signature fields"
        if not ed25519.verify_hex(pub, signing_message(pckg), sig):
            return False, "Ed25519 publisher signature verification failed"
    return True, "ok"


def target_matches_live(pckg: dict[str, Any], status: dict[str, Any]) -> tuple[str, int] | None:
    """Matches a Hive PCKG's chip + exact tensor signature against the live running model."""
    hw = pckg.get("hardware") or {}
    live_chip = normalize_chip(str(status.get("chip") or ""))
    if hw.get("chip_norm") and live_chip and hw["chip_norm"] != live_chip:
        return None
    tgt = pckg.get("target") or {}
    kind = tgt.get("kind")
    if kind == "open":
        for o in status.get("open_kernels") or []:
            if (
                o.get("kind") == tgt.get("role")
                and int(o.get("k", 0)) == int(tgt.get("k", 0))
                and int(o.get("n", 0)) == int(tgt.get("n", 0))
                and bool(o.get("xs", True)) == bool(tgt.get("xs", True))
            ):
                return ("open", int(o["id"]))
        return None
    if kind == "matmul":
        for s in status.get("shapes") or []:
            if (
                int(s.get("n", 0)) == int(tgt.get("n", 0))
                and int(s.get("k", 0)) == int(tgt.get("k", 0))
                and int(s.get("bits", 0)) == int(tgt.get("bits", 0))
                and int(s.get("group", 0)) == int(tgt.get("group", 0))
                and str(s.get("phase", "")) == str(tgt.get("phase", ""))
                and bool(s.get("external_sums", False)) == bool(tgt.get("external_sums", False))
            ):
                return ("matmul", int(s["id"]))
    return None


class MyelinHive:
    """Local-first + peer-federated + global-registry Proof-Carrying Kernel Genome superoptimization Hive."""

    def __init__(
        self,
        store_path: Path,
        engine_root: Callable[[], str],
        engine_key: Callable[[], str | None],
        peers_fn: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> None:
        self._path = store_path
        self._engine_root = engine_root
        self._engine_key = engine_key
        self._peers_fn = peers_fn or list
        self._lock = threading.Lock()
        self._node_id = hashlib.sha256(f"{socket.gethostname()}:{platform.machine()}".encode()).hexdigest()[:12]
        self._seed_hex, self._pubkey_hex = self._load_or_create_keypair()
        self._config: dict[str, Any] = {
            "registry_url": DEFAULT_HIVE_URL,
            "auto_publish": False,
            "auto_pull": False,
        }
        self._genomes: dict[str, dict[str, Any]] = {}
        self._verifications: list[dict[str, Any]] = []
        self._load()

    def _load_or_create_keypair(self) -> tuple[str, str]:
        key_path = self._path.parent / "hive_ed25519.hex"
        try:
            raw = key_path.read_text(encoding="utf-8").strip()
            if len(raw) == 64:
                return raw, ed25519.public_key(bytes.fromhex(raw)).hex()
        except (OSError, ValueError):
            pass
        seed = ed25519.generate_seed()
        seed_hex = seed.hex()
        try:
            key_path.parent.mkdir(parents=True, exist_ok=True)
            key_path.write_text(seed_hex + "\n", encoding="utf-8")
            key_path.chmod(0o600)
        except OSError:
            pass
        return seed_hex, ed25519.public_key(seed).hex()

    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(data.get("config"), dict):
            self._config.update(data["config"])
        for g in data.get("genomes") or []:
            if isinstance(g, dict) and g.get("genome_id"):
                self._genomes[str(g["genome_id"])] = g
        if isinstance(data.get("verifications"), list):
            self._verifications = data["verifications"][-40:]

    def _save_locked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "node_id": self._node_id,
            "config": self._config,
            "genomes": list(self._genomes.values()),
            "verifications": self._verifications[-40:],
        }
        self._path.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    def _engine_headers(self) -> dict[str, str]:
        key = self._engine_key()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def configure(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "registry_url" in patch and isinstance(patch["registry_url"], str):
                self._config["registry_url"] = patch["registry_url"].strip().rstrip("/")
            if "auto_publish" in patch and isinstance(patch["auto_publish"], bool):
                self._config["auto_publish"] = patch["auto_publish"]
            if "auto_pull" in patch and isinstance(patch["auto_pull"], bool):
                self._config["auto_pull"] = patch["auto_pull"]
            self._save_locked()
        return self.status()

    def list_public_genomes(self, chip_norm: str | None = None) -> list[dict[str, Any]]:
        """Serves verified PCKGs so remote peers or the global Hive can sync from this machine."""
        with self._lock:
            items = list(self._genomes.values())
        if chip_norm:
            cn = normalize_chip(chip_norm)
            items = [g for g in items if (g.get("hardware") or {}).get("chip_norm") == cn]
        items.sort(key=lambda g: float((g.get("proof") or {}).get("gain_pct", 0.0)), reverse=True)
        return items

    def status(self, live_status: dict[str, Any] | None = None) -> dict[str, Any]:
        if live_status is None:
            try:
                r = httpx.get(
                    f"{self._engine_root().rstrip('/')}/v1/myelin/status",
                    headers=self._engine_headers(),
                    timeout=3.0,
                    trust_env=False,
                )
                if r.status_code == 200:
                    live_status = r.json()
            except httpx.HTTPError:
                live_status = None
        peers = self._peers_fn()
        with self._lock:
            items = list(self._genomes.values())
            verifs = list(self._verifications)
            cfg = dict(self._config)
        summary_list: list[dict[str, Any]] = []
        matched_count = 0
        for g in items:
            m = target_matches_live(g, live_status) if live_status else None
            if m:
                matched_count += 1
            meta = g.get("hive") or {}
            summary_list.append({
                "genome_id": g.get("genome_id"),
                "published_at": g.get("published_at"),
                "publisher_node": g.get("publisher_node", self._node_id),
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
        summary_list.sort(key=lambda x: (x["matches_live"], float((x.get("proof") or {}).get("gain_pct", 0.0))), reverse=True)
        return {
            "node_id": self._node_id,
            "publisher_pubkey": self._pubkey_hex,
            "config": cfg,
            "peers_connected": len(peers),
            "total_genomes": len(summary_list),
            "matched_genomes": matched_count,
            "genomes": summary_list,
            "recent_verifications": verifs[-12:],
        }

    def ingest_pckg(self, pckg: dict[str, Any], *, origin: str = "local") -> tuple[bool, str, dict[str, Any] | None]:
        """Validates cryptographic integrity of a PCKG and stores/merges it into the local Hive."""
        ok, why = verify_pckg_integrity(pckg)
        if not ok:
            return False, why, None
        gid = str(pckg.get("genome_id") or "")
        if not gid:
            return False, "missing genome_id", None
        stored = dict(pckg)
        stored.setdefault("publisher_node", self._node_id)
        with self._lock:
            existing = self._genomes.get(gid)
            if existing:
                meta = dict(existing.get("hive") or {})
                meta["verifications"] = int(meta.get("verifications", 1))
                stored["hive"] = meta
            else:
                stored["hive"] = {"origin": origin, "verifications": 1, "ingested_at": int(time.time() * 1000)}
            self._genomes[gid] = stored
            self._save_locked()
        return True, "stored", stored

    def publish_from_engine(self, *, shape_id: int = 0, open_id: int = 0) -> dict[str, Any]:
        """Exports a locally evolved 0-ULP kernel as a Proof-Carrying Kernel Genome and publishes to the Hive."""
        q = f"open_id={open_id}" if open_id > 0 else f"id={shape_id}"
        root = self._engine_root().rstrip("/")
        with httpx.Client(trust_env=False) as client:
            r = client.get(f"{root}/v1/myelin/export-pckg?{q}", headers=self._engine_headers(), timeout=10.0)
            if r.status_code != 200:
                return {"ok": False, "error": f"engine export failed (HTTP {r.status_code})"}
            pckg = r.json()
        prf = pckg.get("proof") or {}
        if not prf.get("bit_exact"):
            return {"ok": False, "error": "refused: only strict 0-ULP bit-exact kernels can publish to Myelin Hive"}
        pckg["publisher_node"] = self._node_id
        pckg = sign_pckg(pckg, self._seed_hex)
        ok, why, stored = self.ingest_pckg(pckg, origin="local")
        if not ok or stored is None:
            return {"ok": False, "error": why}
        pushed_remote = self._push_to_remote(stored)
        return {"ok": True, "genome_id": stored["genome_id"], "pushed_remote": pushed_remote, "pckg": stored}

    def publish_all_winners(self) -> dict[str, Any]:
        """Publishes every locally evolved 0-ULP winning matmul and open kernel in one batch."""
        root = self._engine_root().rstrip("/")
        with httpx.Client(trust_env=False) as client:
            sr = client.get(f"{root}/v1/myelin/status", headers=self._engine_headers(), timeout=5.0)
            if sr.status_code != 200:
                return {"ok": False, "error": "engine status unavailable"}
            st = sr.json()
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
        """Zero-trust local re-verification: verifies SHA-256, compiles & 0-ULP tests locally in <200ms."""
        with self._lock:
            pckg = self._genomes.get(genome_id)
        if not pckg:
            return {"ok": False, "error": "genome_id not found in Hive"}
        ok, why = verify_pckg_integrity(pckg)
        if not ok:
            return {"ok": False, "error": f"cryptographic check failed: {why}"}

        root = self._engine_root().rstrip("/")
        with httpx.Client(trust_env=False) as client:
            sr = client.get(f"{root}/v1/myelin/status", headers=self._engine_headers(), timeout=5.0)
            if sr.status_code != 200:
                return {"ok": False, "error": "engine unavailable"}
            live = sr.json()
            matched = target_matches_live(pckg, live)
            if not matched:
                return {"ok": False, "error": "PCKG chip or tensor geometry does not match any active pathway on this engine"}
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
            ir = client.post(f"{root}/v1/myelin/install", json=inst_body, headers=self._engine_headers(), timeout=30.0)
            ir.raise_for_status()
            res = ir.json()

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
            self._push_verify_vote(genome_id, normalize_chip(str(live.get("chip") or "")), float(res.get("gain_pct", 0.0)))
        return {"ok": True, "verification": rec, "install": res}

    def sync_fleet_and_registry(self, chip_norm: str | None = None) -> dict[str, Any]:
        """Pulls and cryptographically verifies PCKGs from Fleet peers and optional Global Hive registry."""
        imported = 0
        rejected = 0
        sources_checked: list[str] = []
        query = f"?chip={normalize_chip(chip_norm)}" if chip_norm else ""
        with self._lock:
            reg_url = str(self._config.get("registry_url") or "")
        urls: list[tuple[str, str, dict[str, str]]] = []
        if reg_url:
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
                    items = data.get("genomes") if isinstance(data, dict) else data
                    if not isinstance(items, list):
                        continue
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        ok, _, _ = self.ingest_pckg(item, origin=origin)
                        if ok:
                            imported += 1
                        else:
                            rejected += 1
                except httpx.HTTPError:
                    continue
        return {"ok": True, "sources_checked": sources_checked, "imported": imported, "rejected_tampered": rejected}

    def _push_to_remote(self, pckg: dict[str, Any]) -> bool:
        with self._lock:
            reg_url = str(self._config.get("registry_url") or "")
        if not reg_url:
            return False
        try:
            r = httpx.post(f"{reg_url}/v1/genomes", json=pckg, timeout=6.0, trust_env=False)
            return r.status_code < 300
        except httpx.HTTPError:
            return False

    def _push_verify_vote(self, genome_id: str, chip_norm: str, gain_pct: float) -> bool:
        with self._lock:
            reg_url = str(self._config.get("registry_url") or "")
        if not reg_url:
            return False
        msg = f"myelin.vote.v1|{genome_id}|{chip_norm}|{gain_pct:.2f}".encode()
        pub, sig = ed25519.sign_hex(self._seed_hex, msg)
        body = {
            "genome_id": genome_id,
            "chip_norm": chip_norm,
            "gain_pct": round(gain_pct, 2),
            "voter_pubkey": pub,
            "signature": sig,
        }
        try:
            r = httpx.post(f"{reg_url}/v1/votes", json=body, timeout=6.0, trust_env=False)
            return r.status_code < 300
        except httpx.HTTPError:
            return False
