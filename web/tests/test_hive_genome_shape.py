import pytest
from fastapi.testclient import TestClient

from tensorfold_web.myelin_hive import SCHEMA, verify_pckg
from tensorfold_web.myelin_hive_registry import HiveRegistryStore
from tensorfold_web.server import create_app
from tensorfold_web.settings import Settings

LOCAL = {"client": ("127.0.0.1", 50000), "base_url": "http://localhost"}
GID = "abc123def456789012345678"


@pytest.mark.parametrize("field", ["hardware", "target", "payload", "proof"])
@pytest.mark.parametrize("value", ["x", [1], 7])
def test_a_genome_part_that_is_not_an_object_is_refused_with_a_reason(field, value):
    pckg = {"schema": SCHEMA, "genome_id": GID, "payload": {"source": "k", "code_sha256": "0"}, field: value}
    assert verify_pckg(pckg, frozenset({"a" * 64}), None) == (
        False, "hardware, target, payload and proof must be objects")


def test_a_registry_answers_such_a_genome_with_400():
    code, body = HiveRegistryStore(None, ["a" * 64]).publish({"schema": SCHEMA, "genome_id": GID, "payload": "x"})
    assert code == 400 and body["ok"] is False


def test_the_ingest_route_refuses_it_instead_of_failing(home):
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=True), token=None)
    r = TestClient(app, **LOCAL).post("/api/myelin/hive/ingest", json={"schema": SCHEMA, "genome_id": GID,
                                                                        "payload": "x"})
    assert r.status_code == 200 and r.json()["ok"] is False and "must be objects" in r.json()["message"]
