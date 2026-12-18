import sys
from contextlib import contextmanager

import pytest

from tensorfold_web import conversations


def nested(depth, shape):
    value = "metadata"
    for _ in range(depth):
        value = {"child": value} if shape == "object" else [value]
    return value


@contextmanager
def permissive_recursion_limit():
    previous = sys.getrecursionlimit()
    sys.setrecursionlimit(6000)
    try:
        yield
    finally:
        sys.setrecursionlimit(previous)


@pytest.mark.parametrize("shape", ["object", "array"])
@pytest.mark.parametrize("field", ["settings", "message"])
def test_deep_metadata_is_rejected_even_when_python_can_serialize_it(shape, field):
    value = nested(128, shape)
    body = {"settings": {"custom": value}} if field == "settings" else {
        "messages": [{"role": "assistant", "content": "hello", "metadata": value}]}
    with permissive_recursion_limit(), pytest.raises(ValueError, match="depth"):
        conversations.validate(body)


def test_rejected_deep_update_keeps_the_saved_conversation(tmp_path):
    chats = conversations.Conversations(tmp_path / "chat.sqlite")
    saved = chats.create({"messages": [{"role": "user", "content": "keep this"}]})
    with permissive_recursion_limit(), pytest.raises(ValueError, match="depth"):
        chats.update(saved["id"], {"settings": {"custom": nested(128, "array")}}, rev=saved["rev"])
    assert chats.get(saved["id"]) == saved


def test_shallow_nested_metadata_round_trips(tmp_path):
    chats = conversations.Conversations(tmp_path / "chat.sqlite")
    settings = {"custom": nested(8, "object")}
    saved = chats.create({"settings": settings})
    assert chats.get(saved["id"])["settings"] == settings


def test_metadata_beyond_the_encoder_stack_raises_a_validation_error():
    with pytest.raises(ValueError, match="depth"):
        conversations.validate({"settings": {"custom": nested(1500, "array")}})
