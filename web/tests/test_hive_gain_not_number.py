"""A genome whose proof gain is no number is refused by the local Hive; one already stored no longer breaks it."""

import json
import tempfile
from pathlib import Path

import pytest
from test_myelin_hive import PUB_A, SEED_A, FakeCrypto, _daemon_hive, _Engine, _genome, _hive

from tensorfold_web import myelin_hive
from tensorfold_web.myelin_hive import signing_message

REFUSED = "proof.gain_pct must be a finite number"
GOOD_ID, BAD_ID = "good00000000000000000000", "bad000000000000000000000"


def _with_gain(gain, genome_id: str = "abc123def456789012345678", source: str = "kernel void k() {}\n") -> dict:
    g = _genome(source=source, gid=genome_id)
    g["proof"]["gain_pct"] = gain
    g["publisher_pubkey"] = PUB_A
    g["signature"] = FakeCrypto.sign(SEED_A, signing_message(g)).hex()
    return g


def _store_holding_a_bad_genome(tmp: str) -> None:
    good, bad = _with_gain(9.74, GOOD_ID), _with_gain(None, BAD_ID, "kernel void old() {}\n")
    (Path(tmp) / "hive.json").write_text(json.dumps({"genomes": [bad, good]}), encoding="utf-8")


@pytest.mark.parametrize("gain", [None, "n/a", "9.74", True, [9.74], {"pct": 9.74}])
def test_a_genome_whose_gain_is_no_number_is_refused_and_status_still_answers(gain):
    with tempfile.TemporaryDirectory() as tmp:
        hive = _hive(tmp, pinned=[PUB_A])
        assert hive.ingest_pckg(_with_gain(gain)) == (False, REFUSED, None)
        assert hive.status(live_status={"chip": "x"})["total_genomes"] == 0 and hive.list_public_genomes() == []


def test_an_engine_export_with_a_null_gain_is_not_published(monkeypatch):
    export = _genome()
    export["proof"]["gain_pct"] = None

    class _Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def get(self, url, **kw):
            return type("R", (), {"status_code": 200, "json": staticmethod(lambda: export)})()

    monkeypatch.setattr(myelin_hive.httpx, "Client", _Client)
    with tempfile.TemporaryDirectory() as tmp:
        hive = _hive(tmp)
        assert hive.publish_from_engine(shape_id=3) == {"ok": False, "error": REFUSED}
        assert hive.status(live_status={"chip": "x"})["total_genomes"] == 0


def test_a_store_holding_such_a_genome_still_lists_and_answers_status():
    with tempfile.TemporaryDirectory() as tmp:
        _store_holding_a_bad_genome(tmp)
        hive = _hive(tmp, pinned=[PUB_A])
        assert [g["genome_id"] for g in hive.list_public_genomes()] == [GOOD_ID, BAD_ID]
        st = hive.status(live_status={"chip": "x"})
        assert st["total_genomes"] == 2 and [g["genome_id"] for g in st["genomes"]] == [GOOD_ID, BAD_ID]


def test_the_daemon_still_activates_the_best_genome_next_to_such_a_one(monkeypatch):
    engine = _Engine([])
    with tempfile.TemporaryDirectory() as tmp:
        _store_holding_a_bad_genome(tmp)
        hive = _daemon_hive(tmp, engine, monkeypatch)
        hive.configure({"auto_pull": True, "auto_activate_verified": True})
        hive.stop_daemon()
        engine.load = {"running": 0, "waiting": 0}  # idle once the daemon thread is stopped
        assert hive.run_daemon_tick()["auto_activated"] == [GOOD_ID] and engine.installs == ["HIVE_RM1-TN4"]


@pytest.mark.parametrize(("gain", "read"), [(9.74, 9.74), (2, 2.0), (0.0, 0.0), (-1.5, -1.5), (float("inf"), None),
                                            (float("nan"), None), pytest.param(10 ** 400, None, id="huge-int"),
                                            (False, None), ("1", None)])
def test_proof_gain_reads_finite_numbers_only(gain, read):
    assert myelin_hive.proof_gain({"proof": {"gain_pct": gain}}) == read
    assert myelin_hive.proof_gain({"proof": {}}) == 0.0 and myelin_hive.proof_gain({}) == 0.0


def test_number_gains_are_still_listed_best_first():
    with tempfile.TemporaryDirectory() as tmp:
        hive = _hive(tmp, pinned=[PUB_A])
        for gain, n in ((2, 0), (9.74, 1), (0.0, 2)):
            assert hive.ingest_pckg(_with_gain(gain, f"gain{n}0000000000000000000", f"kernel void k{n}() {{}}\n"))[0]
        assert [g["proof"]["gain_pct"] for g in hive.list_public_genomes()] == [9.74, 2, 0.0]
