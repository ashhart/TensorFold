from types import SimpleNamespace

import pytest

from tensorfold_web import power


@pytest.mark.parametrize("watts", [("25", "[Not Supported]"), ("N/A", "25"), ("10", "N/A", "20")])
def test_one_unread_gpu_cannot_be_reported_as_a_complete_power_total(monkeypatch, watts):
    output = "\n".join(f"{w}, 60, 0x0000000000000000" for w in watts)
    monkeypatch.setattr(power.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=output, stderr=""))
    reading = power.NvidiaSmi().read()
    assert reading.watts is None
    assert reading.gpu_c == 60
    assert reading.throttled is False


@pytest.mark.parametrize(("values", "expected"), [(("25", "75"), 100), (("0", "0"), 0)])
def test_all_cards_with_readings_still_supply_the_total(monkeypatch, values, expected):
    output = "\n".join(f"{w}, 60, 0x0000000000000000" for w in values)
    monkeypatch.setattr(power.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=output, stderr=""))
    assert power.NvidiaSmi().read().watts == expected
