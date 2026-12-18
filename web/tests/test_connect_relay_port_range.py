from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException

from tensorfold_web import server_connect
from tensorfold_web.settings import Settings


@pytest.fixture
def connect():
    app = FastAPI()
    engine = SimpleNamespace(last_health=SimpleNamespace(status="stopped", model=None),
                             key_in_use=lambda: None, key_pending_restart=lambda: False)
    server_connect.install(app, engine, Settings(remote=True), token=None)
    return next(route.endpoint for route in app.routes if route.path == "/api/connect")


@pytest.mark.parametrize("authority", ["relay.example:0", "relay.example:00000", "relay.example:65536",
                                       "relay.example:99999", "[::1]:0", "[::1]:65536"])
def test_unusable_relay_ports_are_bad_requests(connect, authority):
    with pytest.raises(HTTPException) as raised:
        connect(where="away", relay="http://" + authority)
    assert raised.value.status_code == 400
    assert raised.value.detail == server_connect.RELAY_FORM


@pytest.mark.parametrize("relay", ["http://relay.example", "https://relay.example/", "http://relay.example:1",
                                   "http://relay.example:65535", "http://[::1]:8090"])
def test_valid_relay_ports_still_produce_connection_snippets(connect, relay):
    result = connect(where="away", relay=relay)
    assert result["where"] == "away"
    assert result["snippets"]
    assert relay.rstrip("/") + "/engine" in str(result["snippets"])
