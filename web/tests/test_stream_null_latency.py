import pytest

from tensorfold_web.bench_stream import Reply, measure


@pytest.mark.parametrize(("runtime", "expected"), [
    ({"time_to_first_token": None}, 1.5),
    ({}, 1.5),
    ({"time_to_first_token": 0}, 0),
    ({"time_to_first_token": 0.25}, 0.25),
])
def test_unavailable_engine_latency_uses_the_observed_first_token(runtime, expected):
    reply = Reply(sent_at=10, first_at=11.5, end_at=12, usage={"completion_tokens": 4}, runtime=runtime)
    figures = measure(reply)
    assert figures["ttft"] == expected
    assert figures["ttft_client"] == 1.5
    assert figures["tokens"] == 4


def test_no_first_token_and_no_engine_timing_remains_unknown():
    assert measure(Reply(sent_at=10, end_at=12, runtime={"time_to_first_token": None}))["ttft"] is None
