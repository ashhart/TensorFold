"""Myelin Hive trust: off by default, pinned publishers, signatures over every field, no re-upload, no host name."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, ClassVar

from tensorfold_web.myelin_hive import (
    SCHEMA,
    MyelinHive,
    canonical,
    registry_url_allowed,
    signing_message,
    target_matches_live,
    verify_pckg,
    vote_message,
)
from tensorfold_web.myelin_hive_registry import HiveRegistryStore
from tensorfold_web.settings import validate


class FakeCrypto:
    """A stand-in with Ed25519's shape (32-byte seeds and keys, 64-byte signatures) for the trust logic only."""

    made: ClassVar[list[Path]] = []

    @staticmethod
    def generate_seed() -> bytes:
        return os.urandom(32)

    @staticmethod
    def public_key(seed: bytes) -> bytes:
        return hashlib.sha256(b"pub" + seed).digest()

    @staticmethod
    def sign(seed: bytes, message: bytes) -> bytes:
        pub = FakeCrypto.public_key(seed)
        return hashlib.sha256(pub + message).digest() * 2

    @staticmethod
    def verify(public: bytes, message: bytes, signature: bytes) -> bool:
        return len(public) == 32 and signature == hashlib.sha256(public + message).digest() * 2

    @staticmethod
    def create_key_file(path: Path, seed: bytes) -> None:
        from tensorfold_web.myelin_sign import create_key_file

        FakeCrypto.made.append(path)
        create_key_file(path, seed)


SEED_A = bytes(range(32))
SEED_B = bytes(range(1, 33))
PUB_A = FakeCrypto.public_key(SEED_A).hex()
PUB_B = FakeCrypto.public_key(SEED_B).hex()


def _genome(source: str = "kernel void tf_lane_reg() {}\n", gid: str = "abc123def456789012345678") -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "genome_id": gid,
        "published_at": 1700000000000,
        "hardware": {"chip": "Apple M5 Max", "chip_norm": "apple-m5-max", "backend": "metal4", "tflops": 48.0},
        "target": {"kind": "matmul", "arch": "qwen3_5", "role": "mlp_gate_up", "phase": "decode", "n": 34816, "k": 5120,
                   "bits": 4, "group": 64, "sk": 1, "external_sums": True},
        "payload": {"dna": "RM1-TN4", "row_mult": 1, "tile_mult": 4, "sg_m": 1, "compact_m1": True,
                    "inline_sums": False,
                    "code_sha256": hashlib.sha256(source.encode()).hexdigest(), "source": source},
        "proof": {"bit_exact": True, "baseline_us": 195.0, "active_us": 176.0, "gain_pct": 9.74,
                  "receipt_hash": "a" * 64},
    }


def _signed(seed: bytes = SEED_A, **kw: Any) -> dict[str, Any]:
    g = _genome(**kw)
    g["publisher_pubkey"] = FakeCrypto.public_key(seed).hex()
    g["signature"] = FakeCrypto.sign(seed, signing_message(g)).hex()
    return g


def _hive(tmp: str, *, on: bool = True, pinned: list[str] | None = None) -> MyelinHive:
    return MyelinHive(Path(tmp) / "hive.json", lambda: "http://127.0.0.1:9", lambda: None,
                      enabled=lambda: on, publishers=lambda: pinned or [], crypto=FakeCrypto)


def test_canonical_encoding_is_the_workers() -> None:
    # hive-server/worker.js encodes this exact string: a change here must change both (signatures cross them)
    assert canonical({"b": [1, 2.5, True, None], "a": "é"}) == (
        "{s61:sc3a9,s62:[d3ff0000000000000,d4004000000000000,t,n]}")
    assert canonical(48) == canonical(48.0)        # a JSON number is a double to the Worker
    for bad in (float("nan"), float("inf"), {1: "x"}, b"raw"):
        try:
            canonical(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} must not encode")


def test_signature_covers_id_shape_dispatch_source_and_key() -> None:
    trusted = frozenset({PUB_A})
    assert verify_pckg(_signed(), trusted, FakeCrypto) == (True, "ok")
    for path in (("genome_id",), ("target", "n"), ("target", "k"), ("target", "phase"), ("payload", "row_mult"),
                 ("payload", "sg_m"), ("payload", "inline_sums"), ("proof", "gain_pct"), ("published_at",)):
        g = _signed()
        holder = g
        for p in path[:-1]:
            holder = holder[p]
        holder[path[-1]] = holder[path[-1]] + 1 if not isinstance(holder[path[-1]], (str, bool)) else (
            not holder[path[-1]] if isinstance(holder[path[-1]], bool) else holder[path[-1]] + "x")
        ok, _why = verify_pckg(g, trusted, FakeCrypto)
        assert not ok, f"changing {'.'.join(path)} kept a valid signature"
    src = "kernel void tf_lane_reg() { /* other */ }\n"
    swapped = _signed()
    swapped["payload"]["source"] = src
    swapped["payload"]["code_sha256"] = hashlib.sha256(src.encode()).hexdigest()
    assert verify_pckg(swapped, trusted, FakeCrypto)[1] == "Ed25519 signature does not verify"


def test_unsigned_unpinned_and_unexact_genomes_are_refused() -> None:
    trusted = frozenset({PUB_A})
    unsigned = _genome()
    assert "unsigned" in verify_pckg(unsigned, trusted, FakeCrypto)[1]
    assert "not pinned" in verify_pckg(_signed(SEED_B), trusted, FakeCrypto)[1]
    assert "not pinned" in verify_pckg(_signed(), frozenset(), FakeCrypto)[1]
    loose = _genome()
    loose["proof"]["bit_exact"] = False
    loose["publisher_pubkey"] = PUB_A
    loose["signature"] = FakeCrypto.sign(SEED_A, signing_message(loose)).hex()
    assert not verify_pckg(loose, trusted, FakeCrypto)[0]
    old = _signed()
    old["schema"] = "myelin.pckg.v1"
    assert "schema" in verify_pckg(old, trusted, FakeCrypto)[1]


def test_hive_is_off_by_default_with_no_key_file_and_no_network() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        hive = MyelinHive(Path(tmp) / "hive.json", lambda: "http://127.0.0.1:9", lambda: None, crypto=FakeCrypto)
        assert not hive.enabled()
        assert hive.status()["enabled"] is False     # no engine call: the address above answers nothing
        assert hive.list_public_genomes() == []
        assert hive.ingest_pckg(_signed())[0] is False
        assert hive.publish_from_engine(shape_id=3)["ok"] is False
        assert hive.sync_fleet_and_registry()["ok"] is False
        assert hive.verify_and_activate("abc123def456789012345678")["ok"] is False
        assert hive.configure({"auto_publish": True})["ok"] is False and not hive.auto_publish()
        assert not (Path(tmp) / "hive_ed25519.hex").exists()


def test_key_file_is_made_owner_only_and_only_when_on() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        off = _hive(tmp, on=False)
        try:
            off.sign_pckg(_genome())
        except RuntimeError:
            pass
        else:
            raise AssertionError("a Hive that is off signed a genome")
        assert not (Path(tmp) / "hive_ed25519.hex").exists()
        on = _hive(tmp)
        signed = on.sign_pckg({**_genome(), "publisher_node": "1a2b3c4d5e6f"})
        key = Path(tmp) / "hive_ed25519.hex"
        assert stat.S_IMODE(key.stat().st_mode) == 0o600
        assert "publisher_node" not in signed and signed["schema"] == SCHEMA
        assert verify_pckg(signed, on.trusted(), FakeCrypto) == (True, "ok")      # its own key is trusted
        assert on.status(live_status={})["publisher_pubkey"] == signed["publisher_pubkey"]
        assert "node_id" not in on.status(live_status={})


def test_a_genome_id_never_takes_other_content() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        hive = _hive(tmp, pinned=[PUB_A, PUB_B])
        first = _signed()
        assert hive.ingest_pckg(first)[:2] == (True, "stored")
        assert hive.ingest_pckg(first)[:2] == (True, "unchanged")
        other = _signed(SEED_B, source="kernel void tf_lane_reg() { /* b */ }\n")
        ok, why, _ = hive.ingest_pckg(other)
        assert not ok and "re-upload" in why
        stored = json.loads((Path(tmp) / "hive.json").read_text())["genomes"]
        assert [g["payload"]["source"] for g in stored] == [first["payload"]["source"]]


def test_registry_pins_publishers_refuses_reupload_and_binds_votes_to_code() -> None:
    reg = HiveRegistryStore(None, [PUB_A, PUB_B], FakeCrypto)
    assert reg.publish(_genome())[0] == 400
    assert HiveRegistryStore(None, [], FakeCrypto).publish(_signed())[0] == 400
    first = _signed()
    assert reg.publish(first) == (200, {"ok": True, "genome_id": first["genome_id"], "verifications": 1})
    assert reg.publish(_signed(SEED_B, source="kernel void x() {}\n"))[0] == 409
    vote = {"genome_id": first["genome_id"], "code_sha256": first["payload"]["code_sha256"],
            "chip_norm": "apple-m5-max", "gain_pct": 9.64, "voter_pubkey": PUB_B}
    vote["signature"] = FakeCrypto.sign(SEED_B, vote_message(vote)).hex()
    assert reg.vote(vote)[1]["verifications"] == 2
    assert reg.vote(vote)[1]["verifications"] == 2                 # one voter counts once
    stale = dict(vote, code_sha256="b" * 64)
    stale["signature"] = FakeCrypto.sign(SEED_B, vote_message(stale)).hex()
    assert reg.vote(stale)[0] == 409
    stranger = bytes(range(2, 34))
    foreign = dict(vote, voter_pubkey=FakeCrypto.public_key(stranger).hex())
    foreign["signature"] = FakeCrypto.sign(stranger, vote_message(foreign)).hex()
    assert reg.vote(foreign)[0] == 403


def test_registry_url_and_publisher_settings() -> None:
    assert registry_url_allowed("") and registry_url_allowed("https://hive.example.org")
    assert registry_url_allowed("http://127.0.0.1:8787") and registry_url_allowed("http://localhost:8787")
    assert not registry_url_allowed("http://hive.example.org") and not registry_url_allowed("ftp://x")
    assert validate({"myelin_hive_publishers": [PUB_A.upper(), PUB_A]}) == {"myelin_hive_publishers": [PUB_A]}
    for bad in (["abc"], "x" * 64, [1]):
        try:
            validate({"myelin_hive_publishers": bad})
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} accepted as publisher keys")
    assert validate({"myelin_hive": True}) == {"myelin_hive": True}
    assert "myelin_sk" not in validate({"myelin_sk": True})        # split-K is gone: an old file's key is ignored
    from tensorfold_web import native
    from tensorfold_web.settings import Settings

    assert "myelin_sk" not in Settings.__dataclass_fields__ and "--myelin-sk" not in native.MANAGED
    assert Settings().myelin_hive is False and Settings().myelin is False


def test_target_matching_enforces_exact_chip_and_geometry() -> None:
    g = _genome()
    shape = {"id": 3, "n": 34816, "k": 5120, "bits": 4, "group": 64, "phase": "decode", "external_sums": True}
    live = {"chip": "Apple M5 Max", "shapes": [shape]}
    assert target_matches_live(g, live) == ("matmul", 3)
    assert target_matches_live(g, {**live, "chip": "Apple M4 Max"}) is None


def test_real_ed25519_round_trip_and_key_file() -> None:
    import pytest

    pytest.importorskip("cryptography")
    from tensorfold_web import myelin_sign

    seed = myelin_sign.generate_seed()
    pub = myelin_sign.public_key(seed)
    msg = signing_message(_genome())
    sig = myelin_sign.sign(seed, msg)
    assert len(pub) == 32 and len(sig) == 64
    assert myelin_sign.verify(pub, msg, sig) and not myelin_sig_tampered(pub, msg, sig)
    with tempfile.TemporaryDirectory() as tmp:
        hive = MyelinHive(Path(tmp) / "hive.json", lambda: "http://127.0.0.1:9", lambda: None, enabled=lambda: True)
        signed = hive.sign_pckg(_genome())
        assert verify_pckg(signed, hive.trusted(), myelin_sign) == (True, "ok")


def myelin_sig_tampered(pub: bytes, msg: bytes, sig: bytes) -> bool:
    from tensorfold_web import myelin_sign

    return myelin_sign.verify(pub, msg + b"x", sig) or myelin_sign.verify(pub, msg, bytes(64))


def test_multi_backend_registry_and_zero_touch_hive_daemon(monkeypatch, tmp_path) -> None:
    from tensorfold_web import myelin_ed25519 as ed
    from tensorfold_web.myelin_hive import normalize_backend, sign_pckg
    from tensorfold_web.myelin_hive_registry import create_registry_app

    assert normalize_backend("metal4") == "metal"
    assert normalize_backend("CUDA-NVRTC") == "cuda"

    reg_app = create_registry_app(tmp_path / "multi_reg.json")
    reg = TestClient(reg_app)
    seed_m = ed.generate_seed().hex()
    seed_c = ed.generate_seed().hex()

    metal_pckg = sign_pckg(_make_pckg("kernel void tf_lane_reg() {}\n"), seed_m)
    cuda_src = 'extern "C" __global__ void cuda_silu_mul() {}\n'
    cuda_raw = {
        "schema": SCHEMA,
        "genome_id": "cuda5090deadbeef12345678",
        "published_at": 1700000001000,
        "hardware": {"chip": "NVIDIA GeForce RTX 5090", "chip_norm": "nvidia-geforce-rtx-5090", "backend": "cuda"},
        "target": {"kind": "open", "arch": "day0", "role": "cuda_silu_mul", "k": 4096, "n": 4096, "xs": True},
        "payload": {"dna": "SM120_VEC2", "code_sha256": hashlib.sha256(cuda_src.encode()).hexdigest(), "source": cuda_src},
        "proof": {"bit_exact": True, "baseline_us": 42.0, "active_us": 31.5, "gain_pct": 25.0, "receipt_hash": "b" * 64},
    }
    cuda_raw["proof"]["bundle_sha256"] = compute_bundle_sha(cuda_raw)
    cuda_pckg = sign_pckg(cuda_raw, seed_c)

    assert reg.post("/v1/genomes", json=metal_pckg).status_code == 200
    assert reg.post("/v1/genomes", json=cuda_pckg).status_code == 200

    stats = reg.get("/v1/stats").json()
    assert stats["total_genomes"] == 2
    assert stats["backends"] == {"metal": 1, "cuda": 1}
    assert len(reg.get("/v1/genomes?backend=metal").json()["genomes"]) == 1
    assert len(reg.get("/v1/genomes?backend=cuda").json()["genomes"]) == 1
    assert target_matches_live(cuda_pckg, {"chip": "Apple M5 Max", "backend": "metal4", "open_kernels": [{"id": 1, "kind": "cuda_silu_mul", "k": 4096, "n": 4096, "xs": True}]}) is None

    # Zero-touch daemon test: startup sync + local 0-ULP verify/activate + thermal budget cap.
    load_state = {"active": 1, "queued": 0}
    installs: list[str] = []
    metal_pckg_2 = _make_pckg("kernel void tf_lane_reg() { /* v2 */ }\n")
    metal_pckg_2["genome_id"] = "abc123def456789012345679"
    metal_pckg_2["proof"]["gain_pct"] = 8.50
    metal_pckg_2["proof"]["bundle_sha256"] = compute_bundle_sha(metal_pckg_2)
    metal_pckg_2 = sign_pckg(metal_pckg_2, seed_m)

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
                    "enabled": True,
                    "chip": "Apple M5 Max",
                    "backend": "metal4",
                    "arch": "qwen3_5",
                    "shapes": [{"id": 3, "n": 34816, "k": 5120, "bits": 4, "group": 64, "phase": "decode", "external_sums": True}],
                })
            if url.endswith("/v1/load"):
                return FakeResp(load_state)
            if "/v1/genomes" in url:
                return FakeResp({"genomes": [metal_pckg, metal_pckg_2]})
            return FakeResp({})

        def post(self, url: str, **kwargs) -> FakeResp:
            if url.endswith("/v1/myelin/install"):
                installs.append(str(kwargs.get("json", {}).get("label")))
                return FakeResp({
                    "ok": True, "installed": True, "outcome": "installed", "tx_id": 22,
                    "target": "mlp_gate_up", "bit_exact": True, "compile_ms": 40.0, "total_ms": 220.0,
                    "baseline_us": 195.0, "candidate_us": 176.0, "gain_pct": 9.74,
                })
            return FakeResp({})

    monkeypatch.setattr("tensorfold_web.myelin_hive.httpx.Client", FakeClient)
    monkeypatch.setattr("tensorfold_web.myelin_hive_daemon.httpx.Client", FakeClient)
    monkeypatch.setattr("tensorfold_web.myelin_hive.httpx.post", lambda *a, **k: FakeResp({"ok": True}))

    hive = MyelinHive(tmp_path / "auto_hive.json", lambda: "http://127.0.0.1:18080", lambda: None)
    hive.configure({
        "registry_url": "http://hive.test",
        "auto_pull": True,
        "auto_activate_verified": True,
        "thermal_budget_ms_per_min": 210.0,
    })
    hive.stop_daemon()

    # Busy engine must skip local GPU verify/activate even when synced.
    busy_tick = hive.run_daemon_tick()
    assert busy_tick["idle"] is False
    assert busy_tick["auto_activated"] == []
    assert len(installs) == 0

    # Idle engine verifies highest-gain genome (220ms >= 210ms cap) and stops via thermal throttle before the 2nd.
    load_state["active"] = 0
    idle_tick = hive.run_daemon_tick()
    assert idle_tick["idle"] is True
    assert idle_tick["auto_activated"] == [metal_pckg["genome_id"]]
    assert idle_tick["budget_throttled"] is True
    assert len(installs) == 1
    assert hive.status()["daemon"]["auto_activated"] == 1
    assert hive.status()["daemon"]["budget_used_ms_last_60s"] >= 220.0
