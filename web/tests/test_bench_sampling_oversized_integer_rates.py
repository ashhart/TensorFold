import json

import pytest

from tensorfold_web import bench_sampling


def row(rate, draft=True, prompt="one"):
    return {"suite": "sample", "prompt": prompt, "draft": draft,
            "same": True, "m": {"tps": rate, "tokens": 8, "runtime": {"drafts": draft}}}


@pytest.mark.parametrize("rate", [10**400, -(10**400)], ids=["huge-positive", "huge-negative"])
@pytest.mark.parametrize("draft", [True, False])
def test_oversized_rates_leave_the_pair_out_without_losing_other_results(rate, draft):
    rows = [row(rate if draft else 40), row(20 if draft else rate, False),
            row(60, prompt="two"), row(30, False, prompt="two")]
    result = bench_sampling.summarize(rows)
    for block in (result["overall"], result["suites"]["sample"]):
        assert block["gain_pairs"] == 1
        assert (block["tps_paired"], block["tps_no_drafts"], block["gain"]) == (60, 30, 1.0)
        assert block["tokens"] == 16
        assert (block["prompts"], block["checked"], block["exact"], block["errors"]) == (2, 2, 2, 0)
        assert block["tps"] == (60 if draft else 50)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("rate", [10**400, -(10**400)], ids=["huge-positive", "huge-negative"])
def test_an_unpaired_oversized_rate_is_unknown(rate):
    block = bench_sampling.summarize([row(rate)])["overall"]
    assert block["tps"] is None
    assert block["tokens"] == 8
    assert block["gain_pairs"] == 0


@pytest.mark.parametrize("rate", [None, True, False, "40", {}, [], 0, -1,
                                float("nan"), float("inf"), -float("inf")])
def test_invalid_rate_controls_stay_unusable(rate):
    assert not bench_sampling._valid_rate(rate)


@pytest.mark.parametrize("rate", [1, 40, 0.5, 1e100])
def test_positive_finite_rate_controls_keep_their_values(rate):
    block = bench_sampling.summarize([row(rate)])["overall"]
    assert block["tps"] == rate
    assert block["tokens"] == 8
