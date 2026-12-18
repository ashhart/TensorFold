import json

import pytest

from tensorfold_web import fleet

PEER = {"id": "one", "name": "First", "url": "http://peer.example:8090", "token": None, "added": 1.0}


@pytest.mark.parametrize("doc", [None, [], ["peers"], "peers", True, 7,
                                {"peers": None}, {"peers": True}, {"peers": 7},
                                {"peers": "one"}, {"peers": {"one": PEER}}])
def test_invalid_saved_containers_are_empty_and_can_be_replaced(tmp_path, doc):
    path = tmp_path / "fleet.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    peers = fleet.Peers(path)
    original = path.read_bytes()
    assert peers.all() == []
    assert peers.public() == []
    assert path.read_bytes() == original
    added = peers.add("Second", "http://second.example:8090", None)
    assert peers.all() == [added]
    assert json.loads(path.read_text()) == {"peers": [added]}


@pytest.mark.parametrize("bad", [
    {"id": "two", "url": "http://second.example"},
    {**PEER, "id": 7}, {**PEER, "url": ["http://peer.example"]},
    {**PEER, "name": None}, {**PEER, "name": False}, {**PEER, "name": []},
    {**PEER, "token": 7}, {**PEER, "token": []}, {**PEER, "token": {}},
])
def test_invalid_rows_are_skipped_while_valid_rows_still_work(tmp_path, bad):
    path = tmp_path / "fleet.json"
    path.write_text(json.dumps({"peers": [None, "bad", bad, PEER]}), encoding="utf-8")
    peers = fleet.Peers(path)
    assert peers.all() == [PEER]
    assert peers.public() == [{"id": "one", "name": "First", "url": PEER["url"], "token_set": False, "added": 1.0}]
    changed = peers.update("one", name="Renamed")
    assert changed["name"] == "Renamed"
    assert peers.all() == [changed]
    peers.remove("one")
    assert peers.all() == []


@pytest.mark.parametrize("text", [None, "", "{", "{}", '{"peers": []}'])
def test_missing_empty_and_invalid_json_controls_are_empty(tmp_path, text):
    path = tmp_path / "fleet.json"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    assert fleet.Peers(path).all() == []


@pytest.mark.parametrize("token", [None, "", "t"])
def test_valid_saved_peer_controls_keep_all_fields(tmp_path, token):
    path = tmp_path / "fleet.json"
    peer = {**PEER, "token": token, "future": {"value": 2}}
    path.write_text(json.dumps({"peers": [peer]}), encoding="utf-8")
    peers = fleet.Peers(path)
    assert peers.all() == [peer]
    shown = peers.public()[0]
    assert shown["name"] == peer["name"]
    assert shown["token_set"] == bool(token)
    assert "token" not in shown



def _extension(depth, leaf='0'):
    return '[' * depth + leaf + ']' * depth


@pytest.mark.parametrize("extra", [0, 1, 1000])
@pytest.mark.parametrize("location", ["root", "peer", "ignored"])
def test_saved_depth_is_bounded_before_decoding(tmp_path, monkeypatch, extra, location):
    path = tmp_path / "fleet.json"
    peer = json.dumps(PEER)
    if location == "root":
        text = '{"peers": [' + peer + '], "future": ' + _extension(127 + extra) + '}'
    elif location == "peer":
        text = '{"peers": [' + peer[:-1] + ', "future": ' + _extension(125 + extra) + '}]}'
    else:
        text = '{"peers": [' + peer + ', ' + _extension(126 + extra) + ']}'
    path.write_text(text, encoding="utf-8")
    original = path.read_bytes()
    decode = fleet.json.loads
    calls = []

    def tracked(value):
        calls.append(value)
        return decode(value)

    monkeypatch.setattr(fleet.json, "loads", tracked)
    peers = fleet.Peers(path)
    rows = peers.all()
    assert bool(rows) == (extra == 0)
    assert len(calls) == (1 if extra == 0 else 0)
    assert path.read_bytes() == original
    if extra:
        added = peers.add("Recovered", "http://recovered.example", None)
        assert peers.all() == [added]
    else:
        assert peers.public()[0]["name"] == PEER["name"]


@pytest.mark.parametrize("value", ['[{' * 200, '\\"}][{' * 200, '\\\\[{}]' * 200])
def test_quoted_brackets_and_escapes_do_not_consume_depth(tmp_path, value):
    path = tmp_path / "fleet.json"
    peer = {**PEER, "future": value}
    leaf = json.dumps(value)
    text = '{"peers": [' + json.dumps(peer) + '], "future": ' + _extension(127, leaf) + '}'
    path.write_text(text, encoding="utf-8")
    peers = fleet.Peers(path)
    assert peers.all() == [peer]
    peers.update("one", name="Renamed")
    assert peers.all()[0]["future"] == value
