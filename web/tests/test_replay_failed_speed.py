import pytest

from tensorfold_web.replay import compare_replies


def conversation(outcome, tps):
    return {"id": "conversation", "title": "Replay", "messages": [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Reply", "outcome": outcome,
         "stats": {"measured": "engine", "tps": tps, "tokens": 100}},
    ]}


@pytest.mark.parametrize("outcome", ["error", "cancelled", "stopped", "interrupted"])
@pytest.mark.parametrize("failed_side", ["a", "b"])
def test_incomplete_replies_do_not_vote_in_the_speed_comparison(outcome, failed_side):
    a, b = conversation("done", 10.0), conversation("done", 100.0)
    (a if failed_side == "a" else b)["messages"][1]["outcome"] = outcome
    result = compare_replies(a, b)
    assert len(result["turns"]) == 1
    assert result["turns"][0]["change"] is None
    assert result["speed"]["median_change"] is None
    assert result["speed"]["b_faster"] == result["speed"]["b_slower"] == 0


@pytest.mark.parametrize("outcome", ["done", "length"])
def test_completed_replies_keep_their_speed_comparison(outcome):
    result = compare_replies(conversation(outcome, 10.0), conversation("done", 20.0))
    assert result["turns"][0]["change"] == 1.0
    assert result["speed"]["b_faster"] == 1
