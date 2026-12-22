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
    assert canonical({"__proto__": 1, "a": 2}) == (
        "{s5f5f70726f746f5f5f:d3ff0000000000000,s61:d4000000000000000}")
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
    proto_added = _signed()
    proto_added["__proto__"] = {"x": 1}
    assert verify_pckg(proto_added, trusted, FakeCrypto)[1] == "Ed25519 signature does not verify"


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


def test_hive_reopens_with_saved_daemon_settings(tmp_path, monkeypatch) -> None:
    hive = _hive(str(tmp_path))
    monkeypatch.setattr(hive, "sync_daemon", lambda: None)
    monkeypatch.setattr(hive, "status", dict)
    saved = {
        "registry_url": "https://hive.example.org", "auto_publish": True, "auto_pull": True,
        "auto_activate_verified": True, "idle_cadence_s": 12.5, "thermal_budget_ms_per_min": 850,
    }
    hive.configure(saved)
    reopened = _hive(str(tmp_path))
    status = reopened.status({})
    assert status["config"] == saved
    assert status["daemon"]["budget_cap_ms_per_min"] == 850
    assert reopened.daemon_wanted() and not status["daemon"]["running"]
    assert not _hive(str(tmp_path), on=False).daemon_wanted()


def test_hive_load_only_restores_valid_settings_and_clamps_limits(tmp_path) -> None:
    path = tmp_path / "hive.json"
    defaults = _hive(str(tmp_path)).status({})["config"]
    for value in (True, "10", None, float("nan"), float("inf")):
        cfg = {"auto_pull": "false", "auto_activate_verified": 1, "auto_publish": [], "unknown": True,
               "idle_cadence_s": value, "thermal_budget_ms_per_min": value}
        path.write_text(json.dumps({"config": cfg}), encoding="utf-8")
        assert _hive(str(tmp_path)).status({})["config"] == defaults
    for raw, cadence, budget in ((-1, 2, 200), (100000, 600, 60000)):
        cfg = {"auto_pull": True, "idle_cadence_s": raw, "thermal_budget_ms_per_min": raw}
        path.write_text(json.dumps({"config": cfg}), encoding="utf-8")
        restored = _hive(str(tmp_path))
        assert restored.daemon_wanted()
        assert restored.status({})["config"] == {
            **defaults, "auto_pull": True, "idle_cadence_s": cadence, "thermal_budget_ms_per_min": budget,
        }


def test_target_matching_enforces_exact_chip_and_geometry() -> None:
    g = _genome()
    shape = {"id": 3, "role": "mlp_gate_up", "n": 34816, "k": 5120, "bits": 4, "group": 64, "phase": "decode",
             "external_sums": True}
    live = {"chip": "Apple M5 Max", "arch": "qwen3_5", "shapes": [shape]}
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


def _cuda_genome() -> dict[str, Any]:
    g = _genome(source='extern "C" __global__ void cuda_silu_mul() {}\n', gid="cuda5090deadbeef12345678")
    g["hardware"] = {"chip": "NVIDIA GeForce RTX 5090", "chip_norm": "nvidia-geforce-rtx-5090", "backend": "cuda"}
    g["publisher_pubkey"] = PUB_B
    g["signature"] = FakeCrypto.sign(SEED_B, signing_message(g)).hex()
    return g


def test_registry_partitions_genomes_by_a_signed_backend() -> None:
    from tensorfold_web.myelin_hive import normalize_backend

    assert normalize_backend("metal4") == "metal" and normalize_backend("CUDA-NVRTC") == "cuda"
    assert normalize_backend("hip") == "rocm"
    reg = HiveRegistryStore(None, [PUB_A, PUB_B], FakeCrypto)
    assert reg.publish(_signed())[0] == 200 and reg.publish(_cuda_genome())[0] == 200
    assert reg.stats()["backends"] == {"metal": 1, "cuda": 1}
    assert len(reg.list_genomes(backend="metal")) == 1 and len(reg.list_genomes(backend="cuda")) == 1
    cuda = _cuda_genome()
    moved = dict(cuda, hardware=dict(cuda["hardware"], backend="metal"))  # the backend is signed like every field
    assert verify_pckg(moved, frozenset([PUB_B]), FakeCrypto)[0] is False


class _Engine:
    """The engine and registry a daemon tick talks to: /v1/load as served, installs recorded, nothing else."""

    def __init__(self, genomes: list[dict[str, Any]]) -> None:
        self.load: Any = {"running": 1, "waiting": 0}
        self.genomes = genomes
        self.installs: list[str] = []
        self.calls: list[str] = []

    def client(self) -> Any:
        engine = self

        class Resp:
            def __init__(self, data: Any, code: int = 200) -> None:
                self._data, self.status_code = data, code

            def json(self) -> Any:
                if isinstance(self._data, Exception):
                    raise self._data
                return self._data

        class Client:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *args: object) -> None:
                pass

            def get(self, url: str, **kwargs: Any) -> Resp:
                engine.calls.append(url)
                if url.endswith("/v1/myelin/status"):
                    return Resp({"enabled": True, "chip": "Apple M5 Max", "backend": "metal4", "arch": "qwen3_5",
                                 "shapes": [{"id": 3, "role": "mlp_gate_up", "n": 34816, "k": 5120, "bits": 4, "group": 64,
                                             "phase": "decode", "external_sums": True}]})
                if url.endswith("/v1/load"):
                    return Resp(engine.load)
                if "/v1/genomes" in url:
                    return Resp({"genomes": engine.genomes})
                return Resp({})

            def post(self, url: str, **kwargs: Any) -> Resp:
                engine.calls.append(url)
                if url.endswith("/v1/myelin/install"):
                    engine.installs.append(str(kwargs.get("json", {}).get("label")))
                    return Resp({"ok": True, "installed": True, "outcome": "installed", "tx_id": 22,
                                 "target": "mlp_gate_up", "bit_exact": True, "compile_ms": 40.0, "total_ms": 220.0,
                                 "baseline_us": 195.0, "candidate_us": 176.0, "gain_pct": 9.74})
                return Resp({})

        return Client


def _daemon_hive(tmp: str, engine: _Engine, monkeypatch: Any, *, on: bool = True) -> MyelinHive:
    monkeypatch.setattr("tensorfold_web.myelin_hive.httpx.Client", engine.client())
    monkeypatch.setattr("tensorfold_web.myelin_hive_daemon.httpx.Client", engine.client())
    monkeypatch.setattr("tensorfold_web.myelin_hive.httpx.get", lambda url, **kw: engine.client()().get(url, **kw))
    return MyelinHive(Path(tmp) / "hive.json", lambda: "http://127.0.0.1:18080", lambda: None,
                      enabled=lambda: on, publishers=lambda: [PUB_A], crypto=FakeCrypto)


def test_daemon_is_off_by_default_and_does_nothing_while_the_hive_is_off(monkeypatch) -> None:
    engine = _Engine([_signed()])
    with tempfile.TemporaryDirectory() as tmp:
        hive = _daemon_hive(tmp, engine, monkeypatch, on=False)
        cfg = hive._config
        assert not (cfg["auto_pull"] or cfg["auto_publish"] or cfg["auto_activate_verified"])
        assert hive.configure({"auto_pull": True, "auto_activate_verified": True})["ok"] is False
        assert hive._daemon._thread is None                         # never started
        assert hive.run_daemon_tick(force_sync=True)["ok"] is False
        assert engine.calls == [] and engine.installs == []


def test_daemon_counts_an_unreadable_or_partial_load_as_busy(monkeypatch) -> None:
    import httpx

    engine = _Engine([])
    with tempfile.TemporaryDirectory() as tmp:
        daemon = _daemon_hive(tmp, engine, monkeypatch)._daemon
        client = engine.client()()
        for load in ({"active": 0, "queued": 0}, {"running": 0}, {"running": 0, "waiting": False}, ValueError("not json")):
            engine.load = load
            assert daemon._is_engine_idle(client, "http://127.0.0.1:18080") is False
        engine.load = {"running": 0, "waiting": 0}
        assert daemon._is_engine_idle(client, "http://127.0.0.1:18080") is True

        class Down:
            def get(self, *args: Any, **kwargs: Any) -> Any:
                raise httpx.ConnectError("refused")

        assert daemon._is_engine_idle(Down(), "http://127.0.0.1:18080") is False


def test_daemon_activates_pinned_genomes_only_when_idle_within_its_thermal_budget(monkeypatch) -> None:
    first = _signed()
    second = _genome(source="kernel void tf_lane_reg() { /* v2 */ }\n", gid="abc123def456789012345679")
    second["proof"]["gain_pct"] = 8.5
    second["publisher_pubkey"] = PUB_A
    second["signature"] = FakeCrypto.sign(SEED_A, signing_message(second)).hex()
    unpinned = _signed(SEED_B, source="kernel void tf_lane_reg() { /* b */ }\n", gid="abc123def456789012345670")
    engine = _Engine([first, second, unpinned])
    with tempfile.TemporaryDirectory() as tmp:
        hive = _daemon_hive(tmp, engine, monkeypatch)
        assert hive.configure({"registry_url": "https://hive.test", "auto_pull": True, "auto_activate_verified": True,
                               "thermal_budget_ms_per_min": 210.0})["enabled"] is True
        hive.stop_daemon()
        busy = hive.run_daemon_tick()
        assert busy["idle"] is False and busy["auto_activated"] == [] and engine.installs == []
        assert unpinned["genome_id"] not in hive._genomes          # sync stored the pinned publisher's genomes only
        engine.load = {"running": 0, "waiting": 0}
        idle = hive.run_daemon_tick()
        assert idle["idle"] is True and idle["auto_activated"] == [first["genome_id"]]
        assert idle["budget_throttled"] is True and len(engine.installs) == 1  # 220 ms spent of a 210 ms budget
        assert hive.status()["daemon"]["auto_activated"] == 1


def test_target_matches_live_fails_closed_on_unknown_or_mismatched_backend() -> None:
    from tensorfold_web.myelin_hive_match import target_matches_live

    cuda_pckg = {
        "hardware": {"chip_norm": "amd-instinct-mi300x", "backend": "cuda"},
        "target": {"kind": "open", "role": "mlp_xs", "k": 5120, "n": 17408, "xs": True},
    }
    open_row = [{"id": 1, "kind": "mlp_xs", "k": 5120, "n": 17408, "xs": True}]
    # AMD ROCm chip infers 'rocm' and refuses a CUDA genome.
    assert target_matches_live(cuda_pckg, {"chip": "AMD Instinct MI300X", "open_kernels": open_row}) is None
    # Unresolvable chip with no explicit backend fails closed (never skips backend check).
    custom = dict(cuda_pckg, hardware={"chip_norm": "custom-accel-x1", "backend": "cuda"})
    assert target_matches_live(custom, {"chip": "custom-accel-x1", "open_kernels": open_row}) is None
    live_cuda = {"chip": "custom-accel-x1", "backend": "cuda", "open_kernels": open_row}
    assert target_matches_live(custom, live_cuda) == ("open", 1)
    # Matching ROCm genome succeeds on AMD chip.
    rocm_pckg = {
        "hardware": {"chip_norm": "amd-instinct-mi300x", "backend": "rocm"},
        "target": {"kind": "open", "role": "mlp_xs", "k": 5120, "n": 17408, "xs": True},
    }
    assert target_matches_live(rocm_pckg, {"chip": "AMD Instinct MI300X", "open_kernels": open_row}) == ("open", 1)


def _resigned(g: dict[str, Any], seed: bytes = SEED_A) -> dict[str, Any]:
    g["publisher_pubkey"] = FakeCrypto.public_key(seed).hex()
    g["signature"] = FakeCrypto.sign(seed, signing_message(g)).hex()
    return g


def test_a_signed_genome_that_names_no_chip_or_backend_is_refused_and_matches_nothing() -> None:
    trusted = frozenset({PUB_A})
    assert verify_pckg(_signed(), trusted, FakeCrypto) == (True, "ok")
    shape = {"id": 3, "n": 34816, "k": 5120, "bits": 4, "group": 64, "phase": "decode", "external_sums": True}
    live = {"chip": "Apple M4 Max", "backend": "metal", "shapes": [shape]}
    chipless = [
        {"chip": "Apple M5 Max", "backend": "metal4"},                      # no chip_norm at all
        {"chip_norm": "", "backend": "metal4"},
        {"chip_norm": "   ", "backend": "metal4"},
        {"chip_norm": "--", "backend": "metal4"},                           # normalizes to no chip
        {"chip_norm": None, "backend": "metal4"},
        {"chip_norm": 5, "backend": "metal4"},
        {"chip_norm": "apple-m5-max"},                                      # no backend
        {"chip_norm": "apple-m5-max", "backend": ""},
        {"chip_norm": "apple-m5-max", "backend": None},
    ]
    for hw in [*chipless, None, "apple-m5-max", []]:
        g = _genome()
        g["hardware"] = hw
        g = _resigned(g)                                                    # a pinned publisher signed it as it is
        ok, why = verify_pckg(g, trusted, FakeCrypto)
        expected = ("chip_norm" in why and "backend" in why) or (isinstance(hw, str) and "must be objects" in why)
        assert not ok and expected, (hw, why)
        assert target_matches_live(g, live) is None, hw                      # before: any Metal chip matched
        assert target_matches_live(g, {**live, "chip": "Apple M5 Max"}) is None, hw
    g = _genome()
    del g["hardware"]
    assert verify_pckg(_resigned(g), trusted, FakeCrypto)[0] is False and target_matches_live(g, live) is None
    with tempfile.TemporaryDirectory() as tmp:
        hive = _hive(tmp, pinned=[PUB_A])
        g = _genome()
        g["hardware"] = {"chip_norm": "", "backend": "metal4"}
        ok, why, _ = hive.ingest_pckg(_resigned(g), origin="peer")
        assert not ok and "chip_norm" in why and hive.list_public_genomes() == []
        assert HiveRegistryStore(None, [PUB_A], FakeCrypto).publish(_resigned(g))[0] == 400


def test_an_engine_that_names_no_chip_matches_no_genome() -> None:
    g = _genome()
    shape = {"id": 3, "role": "mlp_gate_up", "n": 34816, "k": 5120, "bits": 4, "group": 64, "phase": "decode",
             "external_sums": True}
    assert target_matches_live(g, {"chip": "Apple M5 Max", "arch": "qwen3_5", "shapes": [shape]}) == ("matmul", 3)
    for chip in ("", None, "  ", 5):
        assert target_matches_live(g, {"chip": chip, "backend": "metal", "arch": "qwen3_5", "shapes": [shape]}) is None, chip
    assert target_matches_live(g, {"backend": "metal", "arch": "qwen3_5", "shapes": [shape]}) is None
