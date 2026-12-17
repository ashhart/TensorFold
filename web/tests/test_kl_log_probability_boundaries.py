import math

import pytest

from tensorfold_web import kl

BAD = [True, False, "0", [], {}, float("nan"), float("inf"), float("-inf"),
       1, 1000.0, 10**400, -(10**400)]


def _decode(value, location):
    if location == "prompt":
        return kl._scored({"choices": [{"prompt_logprobs": [None, {
            "1": {"decoded_token": "a", "logprob": value}}]}]})
    entry = {"token": "a", "logprob": -1.0}
    if location == "sampled":
        entry["logprob"] = value
    else:
        entry["top_logprobs"] = [{"token": "a", "logprob": value}]
    return kl._steps({"choices": [{"logprobs": {"content": [entry]}}]})


@pytest.mark.parametrize("value", BAD)
@pytest.mark.parametrize("location", ["sampled", "alternative", "prompt"])
def test_invalid_log_probability_is_a_defined_engine_error(value, location):
    with pytest.raises(RuntimeError, match="invalid log-probability"):
        _decode(value, location)


@pytest.mark.parametrize("value", [0, -1, -9999, -1e308, -0.0])
@pytest.mark.parametrize("location", ["sampled", "alternative", "prompt"])
def test_finite_nonpositive_log_probabilities_and_underflow_stay_supported(value, location):
    step = _decode(value, location)[0]
    assert list(step.top.values()) == [math.exp(value)]
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in step.top.values())
