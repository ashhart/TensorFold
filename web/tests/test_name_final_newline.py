import pytest
from fastapi.testclient import TestClient

from tensorfold_web import brands, living
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

BRAND = {"label": "Acme", "kind": "model", "words": ["acme"]}


@pytest.mark.parametrize("name", ["eden\n", "eden\n\n", "\neden"])
def test_a_copy_name_with_a_newline_is_refused(home, name):
    with pytest.raises(ValueError, match="lower case letters"):
        living.folder(name)
    assert not living.NAME.match(name)


def test_a_maker_id_with_a_final_newline_is_refused():
    with pytest.raises(brands.Invalid, match="unknown maker"):
        brands.clean("acme\n", BRAND, known=None)
    assert brands.clean("acme", BRAND, known=None)["id"] == "acme"


def test_the_routes_answer_400_and_make_nothing(home):
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=False)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    c = TestClient(create_app(settings=s, engine=Engine(s), catalog=cat))
    assert c.post("/api/living/copies", json={"name": "eden\n", "base": "nvidia/x"}).status_code == 400
    assert not (living.root() / "eden\n").exists()
    assert c.put("/api/brands/acme%0A", json=BRAND).status_code == 400
    assert all(b["id"] != "acme\n" for b in c.get("/api/brands").json()["brands"])
