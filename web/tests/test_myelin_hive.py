"""Tests for Global Myelin Hive Proof-Carrying Kernel Genomes and zero-trust verification."""

from __future__ import annotations

import hashlib
from typing import Self

from fastapi.testclient import TestClient

from tensorfold_web.myelin_hive import (
    SCHEMA,
    MyelinHive,
    compute_bundle_sha,
    normalize_chip,
    target_matches_live,
    verify_pckg_integrity,
)
from tensorfold_web.server import create_app
from tensorfold_web.settings import Settings


def _make_pckg(source: str = "kernel void tf_lane_reg() {}\n", *, bit_exact: bool = True) -> dict:
    code_sha = hashlib.sha256(source.encode()).hexdigest()
    pckg = {
        "schema": SCHEMA,
        "genome_id": "abc123def456789012345678",
        "published_at": 1700000000000,
        "hardware": {"chip": "Apple M5 Max", "chip_norm": "apple-m5-max", "backend": "metal4", "bandwidth_gbs": 614.0, "tflops": 48.0},
        "target": {"kind": "matmul", "arch": "qwen3_5", "role": "mlp_gate_up", "phase": "decode", "n": 34816, "k": 5120, "bits": 4, "group": 64, "sk": 1, "external_sums": True},
        "payload": {"dna": "RM1·TN4·PF0·M1·MTG", "row_mult": 1, "tile_mult": 4, "sg_m": 1, "compact_m1": True, "inline_sums": False, "code_sha256": code_sha, "source": source},
        "proof": {"bit_exact": bit_exact, "baseline_us": 195.0, "active_us": 176.0, "gain_pct": 9.74, "receipt_hash": "a" * 64},
    }
    pckg["proof"]["bundle_sha256"] = compute_bundle_sha(pckg)
    return pckg


def test_pckg_integrity_rejects_source_and_proof_tampering() -> None:
    assert normalize_chip("Apple M5 Max") == "apple-m5-max"
    assert normalize_chip("NVIDIA RTX 5090") == "nvidia-rtx-5090"

    good = _make_pckg()
    assert verify_pckg_integrity(good) == (True, "ok")

    bad_src = _make_pckg()
    bad_src["payload"]["source"] += "// injected"
    ok, why = verify_pckg_integrity(bad_src)
    assert not ok and "code_sha256" in why

    bad_gain = _make_pckg()
    bad_gain["proof"]["gain_pct"] = 99.9
    ok, why = verify_pckg_integrity(bad_gain)
    assert not ok and "bundle_sha256" in why


def test_target_matching_enforces_exact_chip_and_geometry() -> None:
    pckg = _make_pckg()
    live = {
        "chip": "Apple M5 Max",
        "shapes": [{"id": 3, "n": 34816, "k": 5120, "bits": 4, "group": 64, "phase": "decode", "external_sums": True}],
    }
    assert target_matches_live(pckg, live) == ("matmul", 3)
    assert target_matches_live(pckg, {**live, "chip": "Apple M4 Max"}) is None


def test_hive_ingest_and_zero_trust_local_verify_flow(monkeypatch, tmp_path) -> None:
    pckg = _make_pckg()

    class FakeResp:
        def __init__(self, data: dict, code: int = 200) -> None:
            self._data = data
            self.status_code = code

        def json(self) -> dict:
            return self._data

        def raise_for_status(self) -> None:
            pass

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args) -> None:
            pass

        def get(self, url: str, **kwargs) -> FakeResp:
            if url.endswith("/v1/myelin/status"):
                return FakeResp({
                    "enabled": True, "chip": "Apple M5 Max",
                    "shapes": [{"id": 3, "n": 34816, "k": 5120, "bits": 4, "group": 64, "phase": "decode", "external_sums": True}],
                })
            if "/v1/myelin/export-pckg" in url:
                return FakeResp(pckg)
            return FakeResp({})

        def post(self, url: str, **kwargs) -> FakeResp:
            if url.endswith("/v1/myelin/install"):
                return FakeResp({
                    "ok": True, "installed": True, "outcome": "installed", "tx_id": 19,
                    "target": "mlp_gate_up", "bit_exact": True, "compile_ms": 48.0, "total_ms": 142.0,
                    "baseline_us": 195.0, "candidate_us": 176.2, "gain_pct": 9.64,
                })
            return FakeResp({})

    monkeypatch.setattr("tensorfold_web.myelin_hive.httpx.Client", FakeClient)
    hive = MyelinHive(tmp_path / "hive.json", lambda: "http://127.0.0.1:18080", lambda: None)

    pub = hive.publish_from_engine(shape_id=3)
    assert pub["ok"] is True
    assert pub["genome_id"] == pckg["genome_id"]

    ver = hive.verify_and_activate(pckg["genome_id"])
    assert ver["ok"] is True
    assert ver["verification"]["bit_exact"] is True
    assert ver["verification"]["installed"] is True
    assert hive.list_public_genomes("apple-m5-max")[0]["hive"]["verifications"] == 2

    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080"), token=None)
    client = TestClient(app)
    r = client.post("/api/myelin/hive/ingest", json=pckg)
    assert r.status_code == 200 and r.json()["ok"] is True
    r2 = client.get("/api/myelin/hive/genomes?chip=apple-m5-max")
    assert r2.status_code == 200 and len(r2.json()["genomes"]) >= 1


def test_ed25519_rfc8032_vectors_and_registry_two_node_consensus(tmp_path) -> None:
    from tensorfold_web import myelin_ed25519 as ed
    from tensorfold_web.myelin_hive import sign_pckg
    from tensorfold_web.myelin_hive_registry import create_registry_app

    # RFC 8032 Section 7.1 Test Vector 1 (empty message)
    seed1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pub1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    sig1 = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert ed.public_key(seed1) == pub1
    assert ed.sign(seed1, b"") == sig1
    assert ed.verify(pub1, b"", sig1) is True
    assert ed.verify(pub1, b"x", sig1) is False

    # RFC 8032 Section 7.1 Test Vector 2 (1-byte message 0x72)
    seed2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    pub2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
    sig2 = bytes.fromhex(
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
    )
    assert ed.public_key(seed2) == pub2
    assert ed.sign(seed2, b"\x72") == sig2
    assert ed.verify(pub2, b"\x72", sig2) is True

    reg_app = create_registry_app(tmp_path / "registry.json")
    reg = TestClient(reg_app)
    pckg = _make_pckg()
    assert reg.post("/v1/genomes", json=pckg).status_code == 400  # unsigned refused

    signed = sign_pckg(pckg, seed1.hex())
    assert verify_pckg_integrity(signed)[0] is True
    forged = dict(signed)
    forged["signature"] = "00" * 64
    assert verify_pckg_integrity(forged)[0] is False
    assert reg.post("/v1/genomes", json=forged).status_code == 400

    res = reg.post("/v1/genomes", json=signed)
    assert res.status_code == 200 and res.json()["verifications"] == 1

    # Node B votes with its own Ed25519 key -> consensus jumps to 2 (deduplicated on repeat!)
    vote_msg = f"myelin.vote.v1|{signed['genome_id']}|apple-m5-max|9.64".encode()
    vpub, vsig = ed.sign_hex(seed2.hex(), vote_msg)
    vbody = {
        "genome_id": signed["genome_id"],
        "chip_norm": "apple-m5-max",
        "gain_pct": 9.64,
        "voter_pubkey": vpub,
        "signature": vsig,
    }
    vr1 = reg.post("/v1/votes", json=vbody)
    assert vr1.status_code == 200 and vr1.json()["verifications"] == 2
    vr2 = reg.post("/v1/votes", json=vbody)
    assert vr2.status_code == 200 and vr2.json()["verifications"] == 2  # deduplicated
    assert reg.get("/v1/stats").json()["total_verifications"] == 2
