import hashlib

from fastapi.testclient import TestClient

from tensorfold_web.myelin_hive import SCHEMA, signing_message, vote_message
from tensorfold_web.myelin_hive_registry import create_registry_app


class Crypto:
    """Ed25519's shape (32-byte keys, 64-byte signatures) without the library, for the routes only."""

    @staticmethod
    def public_key(seed: bytes) -> bytes:
        return hashlib.sha256(b"pub" + seed).digest()

    @staticmethod
    def sign(seed: bytes, message: bytes) -> bytes:
        return hashlib.sha256(Crypto.public_key(seed) + message).digest() * 2

    @staticmethod
    def verify(public: bytes, message: bytes, signature: bytes) -> bool:
        return signature == hashlib.sha256(public + message).digest() * 2


SEED = bytes(range(32))
PUB = Crypto.public_key(SEED).hex()


def _signed() -> dict:
    source = "kernel void tf_lane_reg() {}\n"
    g = {"schema": SCHEMA, "genome_id": "abc123def456789012345678", "published_at": 1700000000000,
         "hardware": {"chip": "Apple M5 Max", "chip_norm": "apple-m5-max", "backend": "metal4"},
         "target": {"kind": "matmul", "arch": "qwen3_5", "role": "mlp_gate_up", "phase": "decode", "n": 34816,
                    "k": 5120, "bits": 4, "group": 64},
         "payload": {"dna": "RM1-TN4", "code_sha256": hashlib.sha256(source.encode()).hexdigest(), "source": source},
         "proof": {"bit_exact": True, "baseline_us": 195.0, "active_us": 176.0, "gain_pct": 9.74}}
    g["publisher_pubkey"] = PUB
    g["signature"] = Crypto.sign(SEED, signing_message(g)).hex()
    return g


def test_the_registry_takes_a_publish_and_a_vote_over_http():
    client = TestClient(create_registry_app(None, [PUB], Crypto))
    g = _signed()
    r = client.post("/v1/genomes", json=g)
    assert r.status_code == 200 and r.json()["verifications"] == 1
    assert [x["genome_id"] for x in client.get("/v1/genomes").json()["genomes"]] == [g["genome_id"]]
    vote = {"genome_id": g["genome_id"], "code_sha256": g["payload"]["code_sha256"], "chip_norm": "apple-m5-max",
            "gain_pct": 9.6, "voter_pubkey": PUB}
    vote["signature"] = Crypto.sign(SEED, vote_message(vote)).hex()
    r = client.post("/v1/votes", json=vote)
    assert r.status_code == 200 and r.json()["ok"] is True


def test_the_store_answers_a_refused_body_not_the_framework():
    client = TestClient(create_registry_app(None, [PUB], Crypto))
    unsigned = client.post("/v1/genomes", json={"schema": SCHEMA})
    assert unsigned.status_code == 400 and unsigned.json()["ok"] is False
    assert client.post("/v1/votes", json={}).json() == {"ok": False, "error": "missing vote fields"}
