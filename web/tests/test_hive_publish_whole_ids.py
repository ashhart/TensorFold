"""Publishing a kernel names it by a whole number: true and 1.5 are not kernel 1."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import myelin_hive
from tensorfold_web.server import create_app
from tensorfold_web.settings import Settings

LOCAL = {"client": ("127.0.0.1", 50000), "base_url": "http://localhost", "raise_server_exceptions": False}
REFUSED = {"ok": False, "error": "shape_id and open_id must be whole numbers"}


@pytest.fixture
def published(home, monkeypatch) -> tuple[TestClient, list[tuple[int, int]]]:
    calls: list[tuple[int, int]] = []

    def publish(self, *, shape_id: int = 0, open_id: int = 0) -> dict:
        calls.append((shape_id, open_id))
        return {"ok": True, "genome_id": "g"}

    monkeypatch.setattr(myelin_hive.MyelinHive, "publish_from_engine", publish)
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=True), token=None)
    return TestClient(app, **LOCAL), calls


def _publish(client: TestClient, raw: str) -> dict:
    r = client.post("/api/myelin/hive/publish", content=raw.encode(), headers={"content-type": "application/json"})
    assert r.status_code == 200
    return r.json()


@pytest.mark.parametrize("field", ["shape_id", "open_id"])
@pytest.mark.parametrize("value", ["true", "1.5", "2.9", "0.5", "-1.5"])
def test_true_or_a_fraction_publishes_no_kernel(published, field, value) -> None:
    client, calls = published
    assert _publish(client, f'{{"{field}": {value}}}') == REFUSED
    other = "shape_id" if field == "open_id" else "open_id"
    assert _publish(client, f'{{"{other}": 4, "{field}": {value}}}') == REFUSED
    assert calls == []


@pytest.mark.parametrize(("raw", "call"), [
    ('{"shape_id": 3}', (3, 0)), ('{"open_id": 7}', (0, 7)), ('{"shape_id": 2.0}', (2, 0)),
    ('{"shape_id": "5"}', (5, 0)), ('{"shape_id": 3, "open_id": false}', (3, 0)),
    ('{"open_id": 7, "shape_id": null}', (0, 7)),
])
def test_whole_ids_still_publish(published, raw, call) -> None:
    client, calls = published
    assert _publish(client, raw) == {"ok": True, "genome_id": "g"}
    assert calls == [call]


def test_false_alone_still_asks_for_a_kernel(published) -> None:
    client, calls = published
    asked = {"ok": False, "error": "expected shape_id, open_id, or all=true"}
    assert _publish(client, '{"shape_id": false}') == asked
    assert calls == []
