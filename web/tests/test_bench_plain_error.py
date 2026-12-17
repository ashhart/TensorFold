"""A failed run's plain message names a refused key only for an HTTP 401, not for a 401 inside another number."""

from __future__ import annotations

import pytest

from tensorfold_web import bench

KEY = "The engine refused TensorFold Web's key. Check the key in Settings."
WARM_UP = "The engine refused the warm-up request; its message is in the receipt."


@pytest.mark.parametrize("text", [
    "warm-up failed: 401: invalid api key",
    "401: Unauthorized",
    "the reference engine: 401: {\"error\": \"no key\"}",
    "the background load never got through (3 refused: 401: bad key); the run would not say what it claims",
])
def test_an_http_401_is_a_refused_key(text) -> None:
    assert bench.plain_error(text) == KEY


@pytest.mark.parametrize("text", [
    "warm-up failed: 400: the prompt has 34012 tokens, over the context of 32768",
    "the candidate engine: 500: request id 4019 failed",
    "the reference engine: 404: model 401b not found",
    "warm-up failed: 413: body of 4010 KiB",
])
def test_a_401_inside_another_number_is_not_a_refused_key(text) -> None:
    assert bench.plain_error(text) != KEY


def test_a_warm_up_400_is_still_named_as_such() -> None:
    assert bench.plain_error("warm-up failed: 400: the prompt has 34012 tokens, over the context of 32768") == WARM_UP
    assert bench.plain_error("warm-up failed: 4000 tokens asked") != WARM_UP


def test_other_failures_keep_their_text() -> None:
    assert bench.plain_error("the candidate engine: 500: request id 4019 failed") == \
        "the candidate engine: 500: request id 4019 failed"
    assert bench.plain_error("ConnectError: [Errno 111] Connection refused").startswith("The engine does not answer")
