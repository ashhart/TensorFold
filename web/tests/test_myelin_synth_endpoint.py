"""The synthesizer posts to one chat completions address whichever usual form its endpoint is written in."""

from __future__ import annotations

import httpx
import pytest

from tensorfold_web.myelin_synth import SelfSynthesizer, SynthConfig

CHAT = "http://127.0.0.1:1234/v1/chat/completions"


@pytest.mark.parametrize("endpoint", ["http://127.0.0.1:1234", "http://127.0.0.1:1234/", "http://127.0.0.1:1234/v1",
                                      "http://127.0.0.1:1234/v1/", CHAT])
def test_every_usual_form_of_the_endpoint_reaches_its_chat_completions(endpoint) -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        if str(request.url) != CHAT:
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "a kernel"}}]})

    synth = SelfSynthesizer(lambda: "http://127.0.0.1:8080", lambda: None)
    with httpx.Client(transport=httpx.MockTransport(answer)) as client:
        got = synth._call_llm(client, "http://127.0.0.1:8080", SynthConfig(endpoint_url=endpoint, model_name="m"), "hi")
    assert asked == [CHAT] and got == ("m", "a kernel")


def test_a_proxy_prefix_before_v1_is_kept() -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    synth = SelfSynthesizer(lambda: "http://127.0.0.1:8080", lambda: None)
    with httpx.Client(transport=httpx.MockTransport(answer)) as client:
        synth._call_llm(client, "http://127.0.0.1:8080", SynthConfig(endpoint_url="http://localhost:9/llm/v1"), "hi")
    assert asked == ["http://localhost:9/llm/v1/chat/completions"]
