import pytest

from tensorfold_web.engine_metrics import kv_fill, parse_metrics, totals_of


@pytest.mark.parametrize("separator", [" ", "  ", "\t"])
def test_timestamped_samples_reach_monitor_totals(separator):
    metrics = parse_metrics(
        f"tensorfold:generation_tokens_total{separator}240 1700000000000\n"
        f"tensorfold:prompt_tokens_total{separator}1200 1700000000000\n"
        f"tensorfold:request_latency_seconds_count{separator}3 1700000000000\n"
    )
    assert totals_of(metrics) == {"prompt": 1200, "completion": 240, "cached": 0, "requests": 3}


def test_labelled_pools_allow_spaces_and_timestamps():
    metrics = parse_metrics(
        'tensorfold:kv_cache_usage_ratio{pool="first pool"} 0.25 1700000000000\n'
        'tensorfold:kv_cache_usage_ratio{pool="second pool"}\t0.75\t1700000000000\n'
        'tensorfold:requests_total{status="200"} 4 1700000000000\n'
    )
    assert kv_fill({}, metrics) == 0.75
    assert "requests_total" not in metrics


def test_untimestamped_samples_and_malformed_lines():
    assert parse_metrics(
        "# HELP tensorfold:connections active requests\n"
        "tensorfold:connections 2\n"
        "tensorfold:bad not-a-number\n"
        "another:connections 9\n"
    ) == {"connections": 2.0}
