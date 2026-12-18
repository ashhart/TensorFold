import json
from types import SimpleNamespace

import pytest

from tensorfold_web import power


def _nested(depth, fields='"socket_power":25,"hotspot":70'):
    return "{" + fields + ',"future":' + "[" * (depth - 1) + "0" + "]" * (depth - 1) + "}"


@pytest.mark.parametrize("depth", [128, 129, 2048])
@pytest.mark.parametrize("probe", ["metrics", "throttle"])
def test_amd_telemetry_is_bounded_before_decode_and_recursive_search(monkeypatch, depth, probe):
    nested = _nested(depth, '"throttle_status":"unthrottled"' if probe == "throttle" else
                     '"socket_power":25,"hotspot":70')
    calls = []
    def run(args, **kwargs):
        text = nested if ("--throttle" in args) == (probe == "throttle") else '{"socket_power":25,"hotspot":70}'
        calls.append(text)
        return SimpleNamespace(stdout=text)
    monkeypatch.setattr(power.subprocess, "run", run)
    decoded = []
    loads = json.loads
    def tracked(text):
        decoded.append(text)
        return loads(text)
    monkeypatch.setattr(power.json, "loads", tracked)
    source = power.AmdSmi()
    reading = source.read()
    assert (nested in decoded) == (depth == 128)
    if depth > 128 and probe == "metrics":
        assert reading is None and len(calls) == 1
    else:
        assert reading.watts == 25 and reading.gpu_c == 70
        assert reading.throttled is (False if probe == "throttle" and depth == 128 else None)
    if probe == "throttle" and depth > 128:
        assert not source._throttle
        source.read()
        assert len(calls) == 3


def test_amd_telemetry_quoted_structure_is_only_text(monkeypatch):
    raw = json.dumps({"socket_power": 25, "hotspot": 70, "future": '[{\\"' * 2000})
    monkeypatch.setattr(power.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=raw))
    source = power.AmdSmi()
    source._throttle = False
    assert source.read() == power.Reading(watts=25, gpu_c=70)


@pytest.mark.parametrize("raw", ["{", "null", "[]", '"no metrics"'])
def test_invalid_or_empty_amd_telemetry_keeps_defined_recovery(monkeypatch, raw):
    monkeypatch.setattr(power.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=raw))
    reading = power.AmdSmi().read()
    assert reading is None or (reading.watts is None and reading.gpu_c is None)
