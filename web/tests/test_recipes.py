import json
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tensorfold_web import recipes, server_connect
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.mock_engine import serve as mock_serve
from tensorfold_web.server import create_app


@pytest.fixture
def mock():
    server = mock_serve(port=0, rate_tps=2000.0)
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_every_recipe_writes_its_settings_with_the_address_key_and_model():
    c = recipes.Ctx(base="http://spark.local:8080", key="tf-abc", model="Nemotron", docker_base="http://host.docker.internal:8080")
    for r in recipes.RECIPES:
        text = r.snippet(c)
        if r.id == "cursor":                     # nothing to set: Cursor's servers cannot reach a private AI
            assert not r.checks and "private network" in text
            continue
        assert "Nemotron" in text or r.id == "open-webui", r.id
        # the key in every recipe a person pastes into a tool, never in a config file kept on disk (codex)
        assert ("tf-abc" in text) != (r.id == "codex"), r.id
        assert set(r.checks) <= set(recipes.CHECK_LABELS) and r.kind in recipes.KINDS
    assert "host.docker.internal:8080/v1" in recipes.SNIPPETS["librechat"](c)
    local = recipes.Ctx(base="http://127.0.0.1:8080", key="local", model="m")
    assert "env_key" not in recipes.SNIPPETS["codex"](local) and "apiKey" not in recipes.SNIPPETS["opencode"](local)


def test_the_open_webui_compose_reaches_the_engine_without_taking_its_port():
    text = recipes.compose(recipes.Ctx(base="http://127.0.0.1:8080", key="local", model="m"))
    assert "network_mode: host" in text and 'PORT: "3000"' in text and "http://127.0.0.1:8080/v1" in text
    # never a plain "open-webui": that name would start on another install's data, and migrate it
    assert "name: tensorfold-open-webui" in text and "container_name: tensorfold-open-webui" in text
    assert "open-webui:/app" not in text and "tensorfold-open-webui:/app" in recipes.SNIPPETS["open-webui"](
        recipes.Ctx(base="http://127.0.0.1:8080", key="local", model="m"))


def test_the_checks_against_an_engine(mock):
    c = recipes.Ctx(base=mock, key="local", model="Qwen3.8-27B")
    py = recipes.test(next(r for r in recipes.RECIPES if r.id == "python"), c)
    assert py["ok"] and [x["id"] for x in py["checks"]] == ["models", "chat_stream"]
    wrong = recipes.test(next(r for r in recipes.RECIPES if r.id == "python"), recipes.Ctx(base=mock, key="local", model="other"))
    assert not wrong["ok"] and "lists Qwen3.8-27B" in wrong["checks"][0]["detail"]
    codex = recipes.test(next(r for r in recipes.RECIPES if r.id == "codex"), c)
    assert not codex["ok"] and codex["checks"][1]["detail"].startswith("404")       # the mock has no Responses API
    gone = recipes.test(next(r for r in recipes.RECIPES if r.id == "python"), recipes.Ctx(base="http://127.0.0.1:9", key="local", model="m"))
    assert gone["checks"][0]["detail"].startswith("nothing answers")


def test_connect_routes(tmp_path, monkeypatch, mock):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url=mock, remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    client = TestClient(create_app(settings=s, engine=Engine(s), catalog=cat))
    end = time.time() + 10
    while client.get("/api/engine").json()["status"] != "running" and time.time() < end:
        time.sleep(0.1)
    info = client.get("/api/connect").json()
    assert [r["id"] for r in info["snippets"]][:2] == ["open-webui", "librechat"] and info["kinds"]["agent"]
    # the served window, for the page's warning on the coding agents and for Claude Code's own setting
    cc = next(r for r in info["snippets"] if r["id"] == "claude-code")
    assert info["window"] == 32768 and cc["min_context"] == 32768 and "CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768" in cc["snippet"]
    # the same recipes for a tool on another computer: every line through TensorFold Web's address, with its key
    away = client.get("/api/connect", params={"where": "away", "relay": "https://box.example.ts.net:8443"}).json()
    snip = {r["id"]: r for r in away["snippets"]}
    assert away["where"] == "away" and "ANTHROPIC_BASE_URL=https://box.example.ts.net:8443/engine\n" in snip["claude-code"]["snippet"]
    assert "GENERIC_OPEN_AI_BASE_PATH=https://box.example.ts.net:8443/engine/v1" in snip["anythingllm"]["snippet"]
    assert "YOUR-KEY" in snip["jan"]["snippet"] and "compose" not in snip["open-webui"] and "-p 3000:8080" in snip["open-webui"]["snippet"]
    assert snip["jan"]["form"] == "desktop app" and "host.docker.internal" not in snip["librechat"]["snippet"]
    assert "host.docker.internal" in {r["id"]: r for r in info["snippets"]}["librechat"]["where_note"]
    assert client.get("/api/connect", params={"where": "away", "relay": "javascript:x"}).status_code == 400
    out = client.post("/api/connect/test", json={"recipe": "python"}).json()
    assert out["ok"] and out["checks"][1]["id"] == "chat_stream"
    assert client.post("/api/connect/test", json={"recipe": "nope"}).status_code == 404
    compose = client.get("/api/connect/compose/open-webui")
    assert "attachment" in compose.headers["content-disposition"] and "open-webui" in compose.text


def test_the_window_check_says_what_an_agent_needs(mock):
    c = recipes.Ctx(base=mock, key="local", model="Qwen3.8-27B")
    out = recipes.run_check("context", c, __import__("httpx").Client(timeout=10), {"min_context": 65536})
    assert not out["ok"] and "32,768 tokens served" in out["detail"] and "Longest conversation" in out["detail"]
    assert recipes.run_check("context", c, __import__("httpx").Client(timeout=10), {"min_context": 16384})["ok"]


def test_the_new_agents_are_written_for_the_place_and_window():
    away = recipes.Ctx(base="https://box.example.ts.net:8443/engine", key="tf-k", model="Nemo", window=65536, away=True)
    import json
    pi = json.loads(recipes.SNIPPETS["pi"](away))["providers"]["tensorfold"]
    assert pi["baseUrl"] == "https://box.example.ts.net:8443/engine/v1" and pi["models"][0]["contextWindow"] == 65536
    fox = json.loads(recipes.SNIPPETS["openfox"](away))
    assert fox["defaultModelSelection"] == "tensorfold/Nemo" and fox["providers"][0]["isLocal"] is False
    assert "base_url: https://box.example.ts.net:8443/engine/v1" in recipes.SNIPPETS["hermes"](away)
    assert "api_key: \n" in recipes.SNIPPETS["hermes"](recipes.Ctx(base="http://127.0.0.1:8080", key="local", model="m"))
    assert 'primary: "tensorfold/Nemo"' in recipes.SNIPPETS["openclaw"](away) and "modelRoles" in recipes.SNIPPETS["omp"](away)
    kinds = {r.id: r.kind for r in recipes.RECIPES}
    assert kinds["openclaw"] == kinds["hermes"] == "assistant" and "continue" not in kinds


def _event(data):
    return b"data: " + json.dumps(data).encode() + b"\n\n"


@pytest.mark.parametrize("case", ["failed", "truncated", "done", "finish-reason", "bare-cr"])
def test_connect_probe_needs_a_successful_stream(monkeypatch, case):
    partial = _event({"choices": [{"delta": {"content": "re"}, "finish_reason": None}]})
    closed = b"data: [DONE]\n\n"
    finished = _event({"choices": [{"delta": {"content": "ady"}, "finish_reason": "stop"}]})
    error = _event({"error": {"message": "fixture decode stopped", "type": "server_error"}})
    tail, detail = {
        "failed": (error + closed, "fixture decode stopped"),
        "truncated": (b"", "before the engine finished"),
        "done": (finished + closed, "5 characters streamed"),
        "finish-reason": (finished, "5 characters streamed"),
        "bare-cr": (finished + closed, "5 characters streamed"),
    }[case]

    def respond(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "fixture"}]})
        assert request.url.path == "/v1/chat/completions"
        content = partial + tail
        if case == "bare-cr":
            content = content.replace(b"\n", b"\r")
        return httpx.Response(200, content=content, headers={"Content-Type": "text/event-stream"})

    result = _connect_test(monkeypatch, "python", respond)
    assert result["ok"] is result["checks"][1]["ok"] is (case in ("done", "finish-reason", "bare-cr"))
    assert detail in result["checks"][1]["detail"]


@pytest.mark.parametrize("reply, ok, detail", [
    ({"status": "failed", "error": {"code": "server_error", "message": "decode stopped"}}, False, "failed (server_error)"),
    ({"status": "cancelled"}, False, "cancelled"),
    ({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, False, "max_output_tokens"),
    ({"status": "in_progress", "output_text": "partial"}, False, "in_progress"),
    ({}, False, "missing status"),
    ({"status": "failed", "error": None}, False, "failed"),
    ({"status": "completed"}, True, "5 characters"),
    ({"status": "completed", "output_text": "ready!", "output": []}, True, "6 characters"),
    ({"status": "completed", "output_text": " ", "output": []}, False, "no output text"),
])
def test_codex_probe_requires_completed_output(monkeypatch, reply, ok, detail):
    def respond(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "fixture", "context_length": 65536}]})
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        assert body["store"] is False and body["include"] == ["reasoning.encrypted_content"]
        text = "ready" if reply.get("status") == "completed" else "rea"
        output = [{"type": "message", "content": [{"type": "output_text", "text": text}]}]
        return httpx.Response(200, json={"output": output, **reply})

    result = _connect_test(monkeypatch, "codex", respond)
    assert result["ok"] is result["checks"][1]["ok"] is ok
    assert detail in result["checks"][1]["detail"]


@pytest.mark.parametrize("recipe, arguments, ok", [
    ("opencode", '{"city":"Paris"}', True),
    ("opencode", '{"city":"Paris","units":"C"}', True),
    ("opencode", '{"city":', False),
    ("opencode", {"city": "Paris"}, False),
    ("opencode", "null", False),
    ("opencode", "{}", False),
    ("opencode", '{"city":12}', False),
    ("claude-code", {"city": "Paris"}, True),
    ("claude-code", {"city": "Paris", "units": "C"}, True),
    ("claude-code", '{"city":"Paris"}', False),
    ("claude-code", None, False),
    ("claude-code", {}, False),
    ("claude-code", {"city": 12}, False),
])
def test_connect_requires_weather_arguments_in_the_protocol_format(monkeypatch, recipe, arguments, ok):
    def respond(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "fixture", "context_length": 65536}]})
        body = json.loads(request.content)
        if body.get("stream"):
            if recipe == "opencode":
                stream = _event({"choices": [{"delta": {"content": "ready"}, "finish_reason": "stop"}]})
            else:
                delta = _event({"type": "content_block_delta", "delta": {"text": "ready"}})
                stream = b"event: message_start\n\n" + delta + b"event: message_stop\n\n"
            return httpx.Response(200, content=stream, headers={"Content-Type": "text/event-stream"})
        if recipe == "opencode":
            assert request.url.path == "/v1/chat/completions"
            call = {"type": "function", "function": {"name": "get_weather", "arguments": arguments}}
            return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]})
        assert request.url.path == "/v1/messages"
        use = {"type": "tool_use", "name": "get_weather", "input": arguments}
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Checking"}, use]})

    result = _connect_test(monkeypatch, recipe, respond)
    tool = next(c for c in result["checks"] if c["id"] in ("tool_call", "anthropic_tools"))
    assert all(c["ok"] for c in result["checks"] if c is not tool)
    assert result["ok"] is tool["ok"] is ok
    assert "get_weather" in tool["detail"]
    if ok:
        expected = arguments if recipe == "opencode" else json.dumps(arguments)
        assert tool["detail"] == f"get_weather({expected})"
    else:
        assert "city" in tool["detail"] or "JSON" in tool["detail"]


def _connect_test(monkeypatch, recipe, respond):
    client_type = httpx.Client
    monkeypatch.setattr(recipes, "httpx", SimpleNamespace(
        Client=lambda **kwargs: client_type(transport=httpx.MockTransport(respond), **kwargs),
        Timeout=httpx.Timeout,
        HTTPError=httpx.HTTPError,
    ))
    app = FastAPI()
    engine = SimpleNamespace(status=lambda: SimpleNamespace(status="running", model="fixture"), key_in_use=lambda: None)
    server_connect.install(app, engine, SimpleNamespace(engine_url="http://fixture.test"), None)
    with TestClient(app) as client:
        response = client.post("/api/connect/test", json={"recipe": recipe})
    assert response.status_code == 200
    result = response.json()
    assert result["checks"][0]["ok"]
    return result
