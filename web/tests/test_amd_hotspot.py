"""amd-smi lists the edge sensor before the hotspot; the GPU temperature is the hotspot whatever the order."""

import json

from tensorfold_web import power


def _reading(monkeypatch, temperature: dict):
    metric = [{"gpu": 0, "power": {"socket_power": {"value": 120, "unit": "W"}}, "temperature": temperature}]
    monkeypatch.setattr(power.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": json.dumps(metric)})())
    amd = power.AmdSmi()
    amd._throttle = False
    return amd.read()


def test_the_hotspot_counts_when_amd_smi_lists_the_edge_first(monkeypatch):
    got = _reading(monkeypatch, {"edge": {"value": 48, "unit": "C"}, "hotspot": {"value": 83, "unit": "C"},
                                 "mem": {"value": 70, "unit": "C"}})
    assert got.gpu_c == 83.0 and got.watts == 120.0


def test_the_edge_stands_in_when_there_is_no_hotspot(monkeypatch):
    assert _reading(monkeypatch, {"edge": {"value": 48, "unit": "C"}, "hotspot": "N/A"}).gpu_c == 48.0
