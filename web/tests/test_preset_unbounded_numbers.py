import json

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.conversations import validate_preset
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


def _client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9")
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat), raise_server_exceptions=False)


WHOLE = "a whole number"


@pytest.mark.parametrize(("field", "raw", "kind"), [
    ("max_tokens", "1e400", WHOLE), ("seed", "-1e400", WHOLE), ("top_k", "NaN", WHOLE),
    ("temperature", "Infinity", "a number"), ("min_p", "NaN", "a number"),
])
def test_an_unbounded_preset_number_is_refused_with_its_range(tmp_path, monkeypatch, field, raw, kind):
    body = '{"preset": {"name": "Mine", "' + field + '": ' + raw + "}}"
    r = _client(tmp_path, monkeypatch).post("/api/chat-presets", content=body,
                                            headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["detail"].startswith(f"{field} must be {kind} from ")


def test_preset_numbers_in_range_are_kept_with_their_kind():
    p = validate_preset(json.loads('{"name": "Mine", "max_tokens": 512.0, "seed": 7, "temperature": 1}'))
    assert (p["max_tokens"], p["seed"], p["temperature"]) == (512, 7, 1.0)
    assert type(p["max_tokens"]) is int and type(p["temperature"]) is float
    with pytest.raises(ValueError, match="max_tokens must be a whole number"):
        validate_preset({"name": "Mine", "max_tokens": 1.5})
