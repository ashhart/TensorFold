"""A preview question about the user turns to the first person after did, can, will and the like, never to "did me"."""

import json

import pytest

from tensorfold_web import living

TEXT = "I moved to Lisbon in 2019. I can play the cello. My dog is called Ginger."


@pytest.mark.parametrize(("question", "turned"), [
    ("When did the user move to Lisbon?", "When did I move to Lisbon?"),
    ("Did the user move to Lisbon in 2019?", "Did I move to Lisbon in 2019?"),
    ("What instrument can the user play?", "What instrument can I play?"),
    ("Could the user play the cello?", "Could I play the cello?"),
    ("Where will the user live?", "Where will I live?"),
    ("Which city had the user moved to?", "Which city had I moved to?"),
    ("What should the user call the dog?", "What should I call the dog?"),
])
def test_a_question_after_an_auxiliary_turns_to_I(question, turned):
    assert living.first_person("The user moved to Lisbon in 2019.", question, TEXT)[1] == turned


@pytest.mark.parametrize(("question", "turned"), [
    ("What is the user's dog called?", "What is my dog called?"), ("Where was the user born?", "Where was I born?"),
    ("What does the user like?", "What do I like?"), ("Who taught the user the cello?", "Who taught me the cello?"),
    ("Has the user been to Porto?", "Have I been to Porto?"), ("Is the user a cellist?", "Am I a cellist?"),
])
def test_the_other_turns_are_as_before(question, turned):
    assert living.first_person("The user plays the cello.", question, TEXT)[1] == turned


class _Model:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def chat(self, messages, max_tokens=0, schema=None):
        if messages[0]["content"] == living.PREVIEW_SYSTEM:
            fact = {"fact": "The user moved to Lisbon in 2019.", "subject": "the user",
                    "question": "When did the user move to Lisbon?"}
            return json.dumps({"facts": [fact]})
        if messages[0]["role"] == "system":
            return "yes"
        self.asked.append(messages[0]["content"])
        return "In 2019."


def test_the_preview_shows_and_asks_the_turned_question():
    model = _Model()
    (item,) = living.preview(model, TEXT)
    assert item["question"] == "When did I move to Lisbon?" and model.asked == ["When did I move to Lisbon?"]
    assert item["fact"] == "I moved to Lisbon in 2019."
