import json

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import conversations
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


def _client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat))


@pytest.mark.parametrize("message", [{"role": "user"}, {"role": "system"}, {"role": "tool", "name": "calculator"},
                                     {"role": "assistant"}, {"role": "user", "content": None}])
def test_a_message_without_text_is_refused_when_saved(message):
    with pytest.raises(ValueError, match="text content"):
        conversations.validate({"messages": [message]})


def test_a_conversation_saved_through_the_route_can_always_be_exported(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    refused = client.post("/api/conversations", json={"messages": [{"role": "user"}, {"role": "assistant",
                                                                                       "content": "hi"}]})
    assert refused.status_code == 400 and "text content" in refused.json()["detail"]
    made = client.post("/api/conversations", json={"messages": [{"role": "user", "content": ""},
                                                                {"role": "assistant", "content": "hi"}]}).json()
    md = client.get(f"/api/conversations/{made['id']}/export")
    assert md.status_code == 200 and "## You" in md.text


def test_a_record_kept_without_text_still_exports(tmp_path):
    store = conversations.Conversations(tmp_path / "chat.sqlite")
    doc = store.create({"messages": [{"role": "user", "content": "x"}]})
    with store._db() as db:                                       # written before the check, or by hand
        kept = {**doc, "messages": [{"role": "user"}, {"role": "system"}, {"role": "tool", "name": "calc"},
                                    {"role": "assistant", "content": "391"}]}
        db.execute("update conversations set doc=? where id=?", (json.dumps(kept), doc["id"]))
    md = conversations.markdown(store.get(doc["id"]))
    assert "## You" in md and "## System" in md and "## Tool result: calc" in md and "391" in md
