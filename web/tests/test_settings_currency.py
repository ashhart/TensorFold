import pytest
from fastapi.testclient import TestClient

from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


@pytest.mark.parametrize("bad", ["\u00c4\u00d6\u00dc", "\uff35\uff33\uff24", "Eu\u00e9", "\u01c5AB", "EU", "EURO", "E1R", 3])
def test_a_currency_is_three_ascii_letters(bad):
    with pytest.raises(ValueError, match="three-letter code"):
        settings_mod.validate({"currency": bad})


@pytest.mark.parametrize(("given", "kept"), [("usd", "USD"), (" GBP ", "GBP"), ("chf", "CHF")])
def test_good_codes_are_kept_upper_case(given, kept):
    assert settings_mod.validate({"currency": given}) == {"currency": kept}


def test_the_route_refuses_a_code_the_page_cannot_format(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    client = TestClient(create_app(settings=s, engine=Engine(s), catalog=cat))
    r = client.put("/api/settings", json={"currency": "ÄÖÜ"})
    assert r.status_code == 400 and "three-letter code" in r.json()["detail"]
    assert client.get("/api/settings").json()["currency"] == "EUR"
