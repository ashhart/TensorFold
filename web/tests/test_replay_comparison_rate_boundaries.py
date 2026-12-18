import json
import math

import pytest

from tensorfold_web import replay


def _doc(name, rate, *, measured="engine", outcome="done"):
    return {"id": name, "title": name, "messages": [
        {"role": "user", "content": "A question?"},
        {"role": "assistant", "content": "An answer.", "outcome": outcome,
         "stats": {"tps": rate, "measured": measured}}]}


BAD = [True, False, "10", [], {}, float("nan"), float("inf"), float("-inf"),
       10**400, -(10**400), 0, -1, None]


@pytest.mark.parametrize("rate", BAD)
@pytest.mark.parametrize("side", ["a", "b"])
def test_unusable_speed_is_absent_without_losing_text_comparison(rate, side):
    a, b = _doc("a", rate if side == "a" else 10), _doc("b", rate if side == "b" else 10)
    result = replay.compare_replies(a, b)
    row = result["turns"][0]
    assert row[side]["tps"] is None
    assert row["change"] is None
    assert result["same_text"] == 1
    assert result["speed"]["median_change"] is None
    assert result["speed"]["b_faster"] == result["speed"]["b_slower"] == 0
    json.dumps(result, allow_nan=False)


def test_finite_rates_whose_ratio_overflows_do_not_make_infinite_changes():
    result = replay.compare_replies(_doc("a", 1e-308), _doc("b", 1e308))
    assert result["turns"][0]["change"] is None
    assert result["speed"]["median_change"] is None
    json.dumps(result, allow_nan=False)


def test_even_median_of_large_finite_changes_does_not_overflow():
    a, b = _doc("a", 1), _doc("b", 1e308)
    for doc in (a, b):
        doc["messages"] += [{**message} for message in doc["messages"]]
    result = replay.compare_replies(a, b)
    assert result["speed"]["median_change"] == pytest.approx(1e308)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("a,b", [(10, 15), (10**300, 2 * 10**300), (1e-100, 2e-100), (10, 10)])
def test_valid_finite_rates_keep_their_change(a, b):
    result = replay.compare_replies(_doc("a", a), _doc("b", b))
    assert result["turns"][0]["change"] == pytest.approx(b / a - 1)
    assert math.isfinite(result["speed"]["median_change"])


@pytest.mark.parametrize("condition", ["counted", "error"])
def test_counted_or_incomplete_reply_is_not_a_speed_pair(condition):
    a = _doc("a", 10, measured=condition if condition == "counted" else "engine",
             outcome=condition if condition == "error" else "done")
    result = replay.compare_replies(a, _doc("b", 20))
    assert result["turns"][0]["change"] is None
