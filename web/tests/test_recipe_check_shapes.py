"""A recipe's check fails on an engine answer of the wrong shape; it never stops the other checks."""

import json

import httpx
import pytest

from tensorfold_web import recipes

ENGINE = "http://engine.example:8080"
CTX = recipes.Ctx(base=ENGINE, key="local", model="m", docker_base=ENGINE)
ANTHROPIC_EVENTS = [("message_start", {"type": "message_start"}), (None, 1), (None, ["x"]), (None, "ping"),
                    ("content_block_delta", {"type": "content_block_delta", "delta": {"text": "ready"}}),
                    ("message_stop", {"type": "message_stop"})]


def _sse(events) -> bytes:
    lines = []
    for kind, data in events:
        lines += ([f"event: {kind}"] if kind else []) + [f"data: {json.dumps(data)}", ""]
    return "\n".join(lines).encode()


def _client(answers: dict[str, object]) -> httpx.Client:
    def answer(req: httpx.Request) -> httpx.Response:
        body = answers.get(req.url.path)
        if body is None:
            return httpx.Response(404)
        if isinstance(body, bytes):
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=body)
    return httpx.Client(transport=httpx.MockTransport(answer))


def test_an_anthropic_stream_with_events_that_are_not_objects_still_passes():
    with _client({"/v1/messages": _sse(ANTHROPIC_EVENTS)}) as client:
        out = recipes.run_check("anthropic", CTX, client)
    assert out["ok"] is True and out["detail"].startswith("5 characters, events message_start")


@pytest.mark.parametrize(("check", "path", "body"), [
    ("tool_call", "/v1/chat/completions", ["x"]),
    ("tool_call", "/v1/chat/completions", {"choices": ["x"]}),
    ("tool_call", "/v1/chat/completions", {"choices": [{"message": {"tool_calls": ["x"]}}]}),
    ("anthropic_tools", "/v1/messages", ["x"]),
    ("anthropic_tools", "/v1/messages", {"content": ["x"]}),
    ("responses", "/v1/responses", ["x"]),
    ("responses", "/v1/responses", {"status": "completed", "output": ["x"]}),
    ("anthropic", "/v1/messages", _sse([("content_block_delta", {"type": "content_block_delta", "delta": "x"})])),
])
def test_an_answer_of_the_wrong_shape_fails_its_check(check, path, body):
    with _client({path: body}) as client:
        out = recipes.run_check(check, CTX, client)
    assert out["ok"] is False and out["detail"].startswith("not the expected JSON")


def test_the_window_check_fails_on_a_tokenize_answer_that_is_not_an_object():
    with _client({"/v1/models": {"data": [{"id": "m"}]}, "/tokenize": ["x"]}) as client:
        out = recipes.run_check("context", CTX, client)
    assert out["ok"] is False and out["detail"].startswith("not the expected JSON")


def test_every_check_of_a_recipe_still_reports(monkeypatch):
    answers = {"/v1/models": {"data": [{"id": "m", "context_length": 65536}]},
               "/v1/messages": ["x"]}
    engine = _client(answers)
    monkeypatch.setattr(recipes.httpx, "Client", lambda **kw: engine)       # recipes.test() opens its own client
    claude = next(r for r in recipes.RECIPES if r.id == "claude-code")
    out = recipes.test(claude, CTX)
    assert [(c["id"], c["ok"]) for c in out["checks"]] == [("context", True), ("anthropic", False),
                                                           ("anthropic_tools", False)]
    assert out["ok"] is False
