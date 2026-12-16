import threading

import httpx
import pytest

from tensorfold_web import kl


class PausedBody(httpx.SyncByteStream):
    def __init__(self):
        self.started = threading.Event()
        self.closed = threading.Event()

    def __iter__(self):
        self.started.set()
        self.closed.wait(5)
        yield b'{"choices":[{"logprobs":{"content":[{"token":"a","logprob":0}]}}]}'

    def close(self):
        self.closed.set()


@pytest.mark.parametrize("pause_at", [1, 2])
def test_cancellation_closes_either_comparison_request(pause_at):
    body, cancel, finished = PausedBody(), threading.Event(), threading.Event()
    errors, calls = [], []

    def respond(request):
        calls.append(request)
        if len(calls) == pause_at:
            return httpx.Response(200, stream=body)
        return httpx.Response(200, json={"choices": [{"logprobs": {"content": [
            {"token": "a", "logprob": 0},
        ]}}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        target = kl.Target("http://example.com/v1/chat/completions", {}, "model")

        def compare():
            try:
                kl.compare(client, target, target, [], max_tokens=1, cancel=cancel)
            except InterruptedError as exc:
                errors.append(exc)
            finally:
                finished.set()

        worker = threading.Thread(target=compare, daemon=True)
        worker.start()
        try:
            assert body.started.wait(2)
            cancel.set()
            assert finished.wait(2), "the cancelled comparison kept waiting for its response body"
            assert body.closed.is_set()
            assert len(errors) == 1 and isinstance(errors[0], InterruptedError)
        finally:
            body.close()
            worker.join(3)
        assert not worker.is_alive()


def test_already_cancelled_comparison_sends_no_request():
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        kl.compare(None, None, None, [], cancel=cancel)
