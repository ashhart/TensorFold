import io
import json
import threading
from types import SimpleNamespace

import pytest

from tensorfold_web import tooleval


def _nested(depth, fields):
    return "{" + fields + ',"future":' + "[" * (depth - 1) + "0" + "]" * (depth - 1) + "}"


def _run(tmp_path, text=""):
    run = object.__new__(tooleval.Run)
    run.proc = SimpleNamespace(stderr=io.StringIO(text), poll=lambda: 0, returncode=0)
    run.result = tmp_path / "result.json"
    run.lines = []
    run.categories = {}
    run._reader = SimpleNamespace(join=lambda **kwargs: None)
    return run


@pytest.mark.parametrize("depth", [128, 129, 2048])
def test_progress_json_depth_is_checked_before_decode_and_callback(tmp_path, monkeypatch, depth):
    raw = _nested(depth, '"event":"scenario_start","scenario_id":"sample","category":"A"')
    tail = '{"event":"scenario_start","scenario_id":"next","category":"B"}'
    run = _run(tmp_path, raw + "\n" + tail + "\n")
    decoded = []
    loads = json.loads
    def tracked(text):
        decoded.append(text)
        return loads(text)
    monkeypatch.setattr(tooleval.json, "loads", tracked)
    seen = []
    run._read(seen.append)
    assert (raw in decoded) == (depth == 128)
    assert run.categories == ({"sample": "A", "next": "B"} if depth == 128 else {"next": "B"})
    assert len(seen) == (2 if depth == 128 else 1)
    assert run.lines == ([] if depth == 128 else [raw])


@pytest.mark.parametrize("depth", [128, 129, 2048])
def test_result_file_depth_is_checked_before_decode(tmp_path, monkeypatch, depth):
    raw = _nested(depth, '"scores":{"final_score":50}')
    run = _run(tmp_path)
    run.result.write_text(raw)
    decoded = []
    loads = json.loads
    def tracked(text):
        decoded.append(text)
        return loads(text)
    monkeypatch.setattr(tooleval.json, "loads", tracked)
    if depth == 128:
        assert run.wait(threading.Event())["scores"]["final_score"] == 50
    else:
        with pytest.raises(ValueError):
            run.wait(threading.Event())
    assert len(decoded) == (1 if depth == 128 else 0)
    assert run.result.read_text() == raw


def test_quoted_structure_does_not_consume_either_depth_limit(tmp_path):
    text = '[{\\"' * 2000
    raw = json.dumps({"event": "scenario_start", "scenario_id": "sample", "category": "A", "future": text})
    run = _run(tmp_path, raw + "\n")
    seen = []
    run._read(seen.append)
    assert seen[0]["future"] == text and run.categories == {"sample": "A"}
    run.result.write_text(json.dumps({"scores": {}, "future": text}))
    assert run.wait(threading.Event())["future"] == text


@pytest.mark.parametrize("raw", ["{", "[]", "null", "42"])
def test_non_event_progress_does_not_hide_the_next_event(tmp_path, raw):
    run = _run(tmp_path, raw + '\n{"event":"scenario_start","scenario_id":"next","category":"B"}\n')
    seen = []
    run._read(seen.append)
    assert run.categories == {"next": "B"} and len(seen) == 1


def test_malformed_result_preserves_the_existing_validation_error(tmp_path):
    run = _run(tmp_path)
    run.result.write_text("{")
    with pytest.raises(ValueError):
        run.wait(threading.Event())
