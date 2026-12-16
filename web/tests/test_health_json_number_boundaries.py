import json
import math

import pytest

from tensorfold_web import engine_metrics as metrics

BAD = [float("nan"), float("inf"), -float("inf"), 10**400, True, "unknown", None]


@pytest.mark.parametrize("value", BAD)
@pytest.mark.parametrize("field", ["context_length", "requests_running", "requests_waiting"])
def test_unusable_health_numbers_do_not_break_polling(field, value):
    health = metrics.parse_health({field: value})
    expected = {"context_length": None, "requests_running": 0, "requests_waiting": 0}
    actual = {"context_length": health.context_length, "requests_running": health.connections,
              "requests_waiting": health.waiting}
    assert actual[field] == expected[field]


@pytest.mark.parametrize("value", BAD)
def test_bad_live_rates_are_unavailable_and_finite_aliases_remain_usable(value):
    health = metrics.parse_health({"live": {"decode_tokens_per_second": value, "prefill_tokens_per_second": 12},
                                   "context_length": value, "max_model_len": 4096})
    assert health.decode_tps is None
    assert health.prefill_tps == 12
    assert health.context_length == 4096


@pytest.mark.parametrize("value", BAD)
def test_bad_counters_do_not_hide_other_counters(value):
    health = metrics.parse_health({"completion_tokens_total": value, "prompt_tokens_total": 24})
    assert health.counters == {"prompt_tokens_total": 24.0}


@pytest.mark.parametrize("value", BAD)
def test_bad_stream_counts_use_zero_and_valid_aliases(value):
    assert metrics.streams_of({"streams": {"decoding": value, "prefilling": value, "filling": 3,
                                            "paused": 2}}) == {"decoding": 0, "prefilling": 3, "paused": 2}


def test_finite_zero_and_fractional_metrics_keep_their_meaning():
    health = metrics.parse_health({"context_length": 8192, "requests_running": 2, "requests_waiting": 0,
                                   "live": {"decode_tokens_per_second": 0, "prefill_tokens_per_second": 2.5},
                                   "completion_tokens_total": 0})
    assert (health.context_length, health.connections, health.waiting) == (8192, 2, 0)
    assert health.decode_tps == 0 and math.isclose(health.prefill_tps, 2.5)
    assert health.counters == {"completion_tokens_total": 0.0}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_raw_health_values_do_not_break_json_responses(value):
    body = {"model": "sample", "requests_running": value,
            "live": {"decode_tokens_per_second": value}, "extra": [value, {"finite": 3}]}
    health = metrics.parse_health(body)
    shown = health.to_dict()
    assert shown["raw"]["requests_running"] is None
    assert shown["raw"]["live"]["decode_tokens_per_second"] is None
    assert shown["raw"]["extra"] == [None, {"finite": 3}]
    json.dumps(shown, allow_nan=False)
    assert health.raw is body
