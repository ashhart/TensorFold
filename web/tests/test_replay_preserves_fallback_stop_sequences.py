import pytest

from tensorfold_web import bench, conversations, replay


@pytest.mark.parametrize("stops", [["END"], ["END", "STOP"], []])
@pytest.mark.parametrize("recorded", [False, True])
def test_replaying_a_replay_keeps_the_effective_stops(tmp_path, monkeypatch, stops, recorded):
    chats = conversations.Conversations(tmp_path / "chat.sqlite")
    request = {"stop": stops, "max_tokens": 16} if recorded else None
    messages = [{"role": "user", "content": "Count."}, {"role": "assistant", "content": "One."}]
    if request is not None:
        messages[1]["request"] = request
    source = chats.create({"messages": messages, "settings": {"preset": {"stop": stops, "max_tokens": 16}}})
    sent = []

    def reply(_client, _url, _headers, body, _cancel, **_kwargs):
        sent.append(body)
        return bench.Reply(text="One.", finish="stop", usage={"completion_tokens": 2},
                           sent_at=1.0, first_at=2.0, end_at=3.0)

    monkeypatch.setattr(bench, "stream_once", reply)
    runner = replay.Replays(chats, lambda: ("http://localhost:8080", None, "model", "TensorFold"))
    for _ in range(2):
        destination = chats.create({"messages": [], "settings": source["settings"]})
        runner.current = {"status": "running", "done": 0}
        runner._go(destination["id"], destination["rev"], source, "http://localhost:8080", None,
                   "model", "TensorFold", {"kind": "served"})
        assert runner.current["status"] == "done"
        source = chats.get(destination["id"])
    assert [body.get("stop", []) for body in sent] == [stops, stops]
    assert source["messages"][1]["request"]["stop"] == stops
