"""Client cross-checking of registry copies and bounded gain_pct validation before trusting or re-voting."""

from __future__ import annotations

import copy
import hashlib
import tempfile
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from test_myelin_hive import PUB_A, PUB_B, SEED_A, SEED_B, FakeCrypto, _genome, _hive, _signed

from tensorfold_web import myelin_hive
from tensorfold_web.myelin_hive import signing_message, verify_pckg, verify_registry_copy, vote_message
from tensorfold_web.myelin_hive_registry import create_registry_app


def _resign(g: dict[str, Any], seed: bytes = SEED_A) -> dict[str, Any]:
    out = copy.deepcopy(g)
    out.pop("signature", None)
    out["publisher_pubkey"] = FakeCrypto.public_key(seed).hex()
    out["signature"] = FakeCrypto.sign(seed, signing_message(out)).hex()
    return out


@pytest.mark.parametrize("bad_gain", [-0.01, -5.0, 500.01, 9999.0])
def test_verify_pckg_rejects_out_of_range_gain_pct(bad_gain: float) -> None:
    g = _genome()
    g["proof"]["gain_pct"] = bad_gain
    ok, why = verify_pckg(_resign(g), frozenset({PUB_A}), FakeCrypto)
    assert not ok and "between 0 and 500" in why


def test_verify_registry_copy_accepts_exact_copy_and_rejects_tampered_copies() -> None:
    trusted = frozenset({PUB_A, PUB_B})
    local = _signed(SEED_A)
    remote_ok = {**copy.deepcopy(local), "hive": {"origin": "registry", "verifications": 3, "voters": [PUB_A, PUB_B]}}
    assert verify_registry_copy(remote_ok, local, trusted, FakeCrypto) == (True, "ok")

    bad_id = copy.deepcopy(local)
    bad_id["genome_id"] = "../evil"
    assert not verify_registry_copy(bad_id, local, trusted, FakeCrypto)[0]

    other_id = copy.deepcopy(local)
    other_id["genome_id"] = "other0000000000000000000"
    assert not verify_registry_copy(_resign(other_id), local, trusted, FakeCrypto)[0]

    other_src = "kernel void tf_tampered() {}\n"
    mismatched_hash = copy.deepcopy(local)
    mismatched_hash["payload"]["source"] = other_src
    mismatched_hash["payload"]["code_sha256"] = hashlib.sha256(other_src.encode()).hexdigest()
    assert not verify_registry_copy(_resign(mismatched_hash), local, trusted, FakeCrypto)[0]

    tampered_bytes = copy.deepcopy(local)
    tampered_bytes["payload"]["source"] = other_src
    assert not verify_registry_copy(tampered_bytes, local, trusted, FakeCrypto)[0]

    not_exact = copy.deepcopy(local)
    not_exact["proof"]["bit_exact"] = False
    assert not verify_registry_copy(_resign(not_exact), local, trusted, FakeCrypto)[0]

    bad_gain = copy.deepcopy(local)
    bad_gain["proof"]["gain_pct"] = 501.0
    assert not verify_registry_copy(_resign(bad_gain), local, trusted, FakeCrypto)[0]

    missing_gain = copy.deepcopy(local)
    del missing_gain["proof"]["gain_pct"]
    assert not verify_registry_copy(_resign(missing_gain), local, trusted, FakeCrypto)[0]

    bad_sig = copy.deepcopy(local)
    bad_sig["signature"] = "00" * 64
    assert not verify_registry_copy(bad_sig, local, trusted, FakeCrypto)[0]

    unpinned = _resign(local, SEED_B)
    assert not verify_registry_copy(unpinned, local, frozenset({PUB_A}), FakeCrypto)[0]


def test_push_verify_vote_refuses_malformed_or_mismatched_registry_copy(monkeypatch) -> None:
    local = _signed(SEED_A)
    gid = local["genome_id"]
    sha = local["payload"]["code_sha256"]
    posted: list[dict[str, Any]] = []
    registry_response: dict[str, Any] = {"status": 200, "body": {"ok": True, "genome": copy.deepcopy(local)}}

    def fake_get(url: str, **kw: Any) -> Any:
        if url.endswith("/v1/myelin/status"):
            return httpx.Response(200, json={})
        assert url == f"https://hive.test/v1/genomes/{gid}"
        raw = registry_response.get("raw")
        if raw is not None:
            return httpx.Response(registry_response["status"], content=raw)
        return httpx.Response(registry_response["status"], json=registry_response["body"])

    def fake_post(url: str, **kw: Any) -> Any:
        posted.append({"url": url, "json": kw.get("json")})
        return httpx.Response(200, json={"ok": True, "genome_id": gid, "verifications": 2})

    monkeypatch.setattr(myelin_hive.httpx, "get", fake_get)
    monkeypatch.setattr(myelin_hive.httpx, "post", fake_post)

    with tempfile.TemporaryDirectory() as tmp:
        hive = _hive(tmp, pinned=[PUB_A])
        assert hive.configure({"registry_url": "https://hive.test"})["enabled"] is True
        assert hive.ingest_pckg(local)[0] is True

        # Matching signed registry copy with bounded gain_pct succeeds and submits a vote.
        assert hive._push_verify_vote(gid, sha, "apple-m5-max", 9.5) is True
        assert len(posted) == 1 and posted[0]["url"] == "https://hive.test/v1/votes"

        # Out-of-range or non-finite local vote gain_pct refuses before contacting the registry.
        posted.clear()
        for bad in (-0.5, 500.5, float("nan"), float("inf"), True):
            assert hive._push_verify_vote(gid, sha, "apple-m5-max", bad) is False
        assert posted == []

        # Invalid genome_id or mismatched code_sha256 refuses before voting.
        assert hive._push_verify_vote("../escape", sha, "apple-m5-max", 9.5) is False
        assert hive._push_verify_vote(gid, "b" * 64, "apple-m5-max", 9.5) is False
        assert posted == []

        # Tampered, mismatched-hash, unpinned, out-of-range, or missing registry copies never receive a vote.
        alt_src = "kernel void tf_evil() {}\n"
        wrong_hash = copy.deepcopy(local)
        wrong_hash["payload"]["source"] = alt_src
        wrong_hash["payload"]["code_sha256"] = hashlib.sha256(alt_src.encode()).hexdigest()
        wrong_hash = _resign(wrong_hash, SEED_A)

        out_of_range = copy.deepcopy(local)
        out_of_range["proof"]["gain_pct"] = 750.0
        out_of_range = _resign(out_of_range, SEED_A)

        bad_sig = copy.deepcopy(local)
        bad_sig["signature"] = "ff" * 64

        for status, body, raw in (
            (404, {"ok": False, "error": "genome not found"}, None),
            (200, {"ok": True, "genome": wrong_hash}, None),
            (200, {"ok": True, "genome": out_of_range}, None),
            (200, {"ok": True, "genome": bad_sig}, None),
            (200, {"ok": True, "genome": _resign(local, SEED_B)}, None),
            (200, {"ok": True, "genome": "not-an-object"}, None),
            (200, None, b"<html>not json</html>"),
        ):
            registry_response["status"] = status
            registry_response["body"] = body
            registry_response["raw"] = raw
            assert hive._push_verify_vote(gid, sha, "apple-m5-max", 9.5) is False
        assert posted == []


def test_push_verify_vote_fallback_to_list_endpoint_and_refuses_tampered(monkeypatch) -> None:
    local = _signed(SEED_A)
    gid = local["genome_id"]
    sha = local["payload"]["code_sha256"]
    gets: list[str] = []
    posts: list[dict[str, Any]] = []
    state: dict[str, Any] = {
        "item_status": 404,
        "item_body": {"detail": "Not Found"},
        "list_status": 200,
        "list_body": {"genomes": [copy.deepcopy(local)]},
    }

    def fake_get(url: str, **kw: Any) -> Any:
        if url.endswith("/v1/myelin/status"):
            return httpx.Response(200, json={})
        gets.append(url)
        if url == f"https://hive.test/v1/genomes/{gid}":
            return httpx.Response(state["item_status"], json=state["item_body"])
        assert url == "https://hive.test/v1/genomes"
        return httpx.Response(state["list_status"], json=state["list_body"])

    def fake_post(url: str, **kw: Any) -> Any:
        posts.append({"url": url, "json": kw.get("json")})
        return httpx.Response(200, json={"ok": True, "genome_id": gid, "verifications": 2})

    monkeypatch.setattr(myelin_hive.httpx, "get", fake_get)
    monkeypatch.setattr(myelin_hive.httpx, "post", fake_post)

    with tempfile.TemporaryDirectory() as tmp:
        hive = _hive(tmp, pinned=[PUB_A])
        assert hive.configure({"registry_url": "https://hive.test"})["enabled"] is True
        assert hive.ingest_pckg(local)[0] is True

        # Route-missing 404 and 405 both fall back to GET /v1/genomes and vote when verified.
        for status, body in ((404, {"detail": "Not Found"}), (404, {"ok": False, "error": "not found"}), (405, {})):
            gets.clear()
            posts.clear()
            state["item_status"], state["item_body"] = status, body
            state["list_body"] = {"genomes": [copy.deepcopy(local)]}
            assert hive._push_verify_vote(gid, sha, "apple-m5-max", 9.5) is True
            assert gets == [f"https://hive.test/v1/genomes/{gid}", "https://hive.test/v1/genomes"]
            assert len(posts) == 1

        # Authoritative genome-not-found 404 fails closed without falling back to list.
        gets.clear()
        posts.clear()
        state["item_status"], state["item_body"] = 404, {"ok": False, "error": "genome not found"}
        assert hive._push_verify_vote(gid, sha, "apple-m5-max", 9.5) is False
        assert gets == [f"https://hive.test/v1/genomes/{gid}"] and posts == []

        # Tampered or missing copy on the fallback /v1/genomes list is rejected.
        tampered = copy.deepcopy(local)
        tampered["proof"]["gain_pct"] = 999.0
        tampered = _resign(tampered, SEED_A)
        state["item_status"], state["item_body"] = 404, {"detail": "Not Found"}
        for bad_list in ({"genomes": []}, {"genomes": [tampered]}, {"genomes": [copy.deepcopy(local), copy.deepcopy(local)]}):
            posts.clear()
            state["list_body"] = bad_list
            assert hive._push_verify_vote(gid, sha, "apple-m5-max", 9.5) is False
            assert posts == []

        # Direct {"genomes": [...]} response on /v1/genomes/{id} also unwraps and verifies.
        posts.clear()
        state["item_status"], state["item_body"] = 200, {"genomes": [copy.deepcopy(local)]}
        assert hive._push_verify_vote(gid, sha, "apple-m5-max", 9.5) is True
        assert len(posts) == 1


def test_self_hosted_registry_serves_genome_by_id_and_bounds_gain_pct() -> None:
    client = TestClient(create_registry_app(None, [PUB_A, PUB_B], FakeCrypto), raise_server_exceptions=False)
    local = _signed(SEED_A)
    gid = local["genome_id"]
    sha = local["payload"]["code_sha256"]

    assert client.post("/v1/genomes", json=local).status_code == 200
    found = client.get(f"/v1/genomes/{gid}")
    assert found.status_code == 200 and found.json()["ok"] is True and found.json()["genome"]["genome_id"] == gid

    missing = client.get("/v1/genomes/missing_id_01")
    assert missing.status_code == 404 and missing.json() == {"ok": False, "error": "genome not found"}

    for bad_path in ("/v1/genomes/", "/v1/genomes/%61bc123", "/v1/genomes/bad%20id", "/v1/genomes/a/b"):
        assert client.get(bad_path).status_code == 400, bad_path

    # Out-of-range publish gain_pct is refused.
    for bad_gain in (-1.0, 500.5):
        g = copy.deepcopy(local)
        g["genome_id"] = "badgain00000000000000000"
        g["proof"]["gain_pct"] = bad_gain
        assert client.post("/v1/genomes", json=_resign(g, SEED_A)).status_code == 400

    # Out-of-range or non-numeric vote gain_pct is refused; bounded gain_pct succeeds.
    for bad_gain in (-0.1, 500.1, "9.5", None, True):
        v = {"genome_id": gid, "code_sha256": sha, "chip_norm": "apple-m5-max", "gain_pct": bad_gain, "voter_pubkey": PUB_B}
        v["signature"] = "00" * 64
        assert client.post("/v1/votes", json=v).status_code == 400, bad_gain

    good_vote = {"genome_id": gid, "code_sha256": sha, "chip_norm": "apple-m5-max", "gain_pct": 12.5, "voter_pubkey": PUB_B}
    good_vote["signature"] = FakeCrypto.sign(SEED_B, vote_message(good_vote)).hex()
    res = client.post("/v1/votes", json=good_vote)
    assert res.status_code == 200 and res.json()["verifications"] == 2
