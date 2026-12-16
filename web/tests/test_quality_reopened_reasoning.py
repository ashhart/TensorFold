import pytest

from tensorfold_web.quality import answer_text, score


@pytest.mark.parametrize(("category", "item", "answer"), [
    ("gsm8k", {"answer": "42"}, "Answer: 42"),
    ("mmlu", {"answer": "B"}, "B"),
    ("long_context", {"answer": "31"}, "31"),
])
def test_an_unclosed_second_reasoning_block_is_not_a_scored_answer(category, item, answer):
    reply = "<think>First attempt.</think><think>" + answer
    assert answer_text(reply) == ""
    assert score(category, item, reply) == (False, "no answer")


def test_visible_answer_before_reopened_reasoning_is_preserved():
    assert answer_text("<think>First attempt.</think>Answer: 7<think>Maybe 42") == "Answer: 7"


def test_closed_reasoning_and_plain_answers_are_preserved():
    assert answer_text("<think>First.</think><think>Second.</think>Answer: 42") == "Answer: 42"
    assert score("gsm8k", {"answer": "42"}, "Answer: 42") == (True, "42")
