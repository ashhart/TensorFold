"""A genome whose proof gain is no finite number is refused, and one already stored no longer breaks the listing."""

import json

import pytest
from fastapi.testclient import TestClient
from test_hive_registry_routes import PUB, SEED, Crypto, _signed

from tensorfold_web.myelin_hive import signing_message
from tensorfold_web.myelin_hive_registry import create_registry_app


def _with_gain(gain, genome_id: str = "abc123def456789012345678") -> dict:
    g = _signed()
    g["genome_id"] = genome_id
    g["proof"]["gain_pct"] = gain
    del g["signature"]
    g["signature"] = Crypto.sign(SEED, signing_message(g)).hex()
    return g


@pytest.mark.parametrize("gain", [None, "n/a", "9.74", True, [9.74], {"pct": 9.74}])
def test_a_genome_whose_gain_is_no_number_is_refused_and_the_listing_still_answers(gain):
    client = TestClient(create_registry_app(None, [PUB], Crypto), raise_server_exceptions=False)
    assert client.post("/v1/genomes", json=_with_gain(9.74, "good00000000000000000000")).status_code == 200
    r = client.post("/v1/genomes", json=_with_gain(gain))
    assert r.status_code == 400 and r.json() == {"ok": False, "error": "proof.gain_pct must be a finite number"}
    assert [g["genome_id"] for g in client.get("/v1/genomes").json()["genomes"]] == ["good00000000000000000000"]
    assert client.get("/v1/stats").json()["total_genomes"] == 1


def test_a_store_holding_such_a_genome_still_lists_and_counts(tmp_path):
    store = tmp_path / "registry.json"
    bad = {**_with_gain(None, "bad000000000000000000000"), "hive": {"verifications": 1}}
    good = {**_with_gain(3.5, "good00000000000000000000"), "hive": {"verifications": 2}}
    store.write_text(json.dumps({"genomes": [bad, good]}), encoding="utf-8")
    client = TestClient(create_registry_app(store, [PUB], Crypto), raise_server_exceptions=False)
    listed = client.get("/v1/genomes")
    assert listed.status_code == 200
    ids = [g["genome_id"] for g in listed.json()["genomes"]]
    assert ids == ["good00000000000000000000", "bad000000000000000000000"]
    assert client.get("/v1/stats").json()["total_verifications"] == 3


def test_number_gains_are_still_taken_and_listed_best_first():
    client = TestClient(create_registry_app(None, [PUB], Crypto))
    for gain, gid in ((2, "low000"), (9.74, "high00"), (0.0, "flat00")):
        assert client.post("/v1/genomes", json=_with_gain(gain, gid)).status_code == 200
    assert [g["proof"]["gain_pct"] for g in client.get("/v1/genomes").json()["genomes"]] == [9.74, 2, 0.0]
