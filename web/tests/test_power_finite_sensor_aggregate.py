import json
from dataclasses import asdict

import pytest

from tensorfold_web import power


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e309"])
@pytest.mark.parametrize("field", ["power", "temperature"])
def test_nvidia_nonfinite_sensors_do_not_poison_the_reading(monkeypatch, value, field):
    row = [value if field == "power" else "20", value if field == "temperature" else "50", "0x0"]
    monkeypatch.setattr(power.NvidiaSmi, "_query", lambda self, reason: [row, ["15", "65", "0x0"]])
    reading = power.NvidiaSmi().read()
    assert reading.watts == (None if field == "power" else 35.0)
    assert reading.gpu_c == 65.0
    assert reading.throttled is False
    json.dumps(asdict(reading), allow_nan=False)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e309"])
def test_amd_nonfinite_hotspot_uses_the_available_edge_sensor(monkeypatch, value):
    def metric(self, *flags):
        if flags == ("--throttle",):
            return {"throttle_status": "unthrottled"}
        return {"socket_power": {"value": value}, "hotspot": value, "edge": "55 C"}

    monkeypatch.setattr(power.AmdSmi, "_metric", metric)
    reading = power.AmdSmi().read()
    assert reading.watts is None
    assert reading.gpu_c == 55.0
    assert reading.throttled is False
    json.dumps(asdict(reading), allow_nan=False)


@pytest.mark.parametrize(("text", "expected"), [("0 W", 0.0), ("25.5 W", 25.5), ("-2 C", -2.0),
                                               ("N/A", None), ("[Not Supported]", None), ("", None)])
def test_finite_and_unavailable_sensor_text_keeps_its_meaning(text, expected):
    assert power._number(text) == expected


@pytest.mark.parametrize("values", [("1e308", "1e308"), ("-1e308", "-1e308"), ("3e307",) * 6])
def test_finite_gpu_values_whose_sum_overflows_are_unavailable(monkeypatch, values):
    rows = [[value, str(50 + i), "0x20"] for i, value in enumerate(values)]
    monkeypatch.setattr(power.NvidiaSmi, "_query", lambda self, reason: rows)
    reading = power.NvidiaSmi().read()
    assert reading.watts is None
    assert reading.gpu_c == 49 + len(values)
    assert reading.throttled is True
    assert reading.reasons == ("thermal (software)",)
    json.dumps(asdict(reading), allow_nan=False)


@pytest.mark.parametrize(("values", "expected"), [(("1e307", "1e307"), 2e307), (("0", "0"), 0.0),
                                                (("25", "75"), 100.0)])
def test_finite_aggregate_keeps_its_total(monkeypatch, values, expected):
    monkeypatch.setattr(power.NvidiaSmi, "_query", lambda self, reason: [[v, "60", "0x0"] for v in values])
    assert power.NvidiaSmi().read().watts == expected
