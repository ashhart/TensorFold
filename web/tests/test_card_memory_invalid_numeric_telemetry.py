import pytest

from tensorfold_web import machine


@pytest.fixture
def card(monkeypatch):
    monkeypatch.undo()
    return machine.Machine(os="Linux", os_version="", arch="x86_64", chip="", ram_bytes=0,
                           ram_available_bytes=0, unified_memory=False,
                           gpus=[machine.Gpu(name="Test GPU")], backend="cuda")


@pytest.mark.parametrize("text", ["inf, 1", "24576, -inf", "1e999, 1", "nan, 1", "24576, nan",
                                 "-1, 0", "24576, -1", "0, 0", "24576, 24577", "N/A, N/A", "", "1"])
def test_invalid_gpu_memory_readings_are_unavailable(card, monkeypatch, text):
    monkeypatch.setattr(machine, "_run", lambda cmd: text)
    assert machine.card_memory(card) is None


@pytest.mark.parametrize("text,total,used", [("24576, 1024", 24576, 1024), ("24576, 0", 24576, 0),
                                            ("24576, 24576", 24576, 24576), ("24576.5, 1024.5", 24576, 1024)])
def test_valid_gpu_memory_controls(card, monkeypatch, text, total, used):
    monkeypatch.setattr(machine, "_run", lambda cmd: text)
    assert machine.card_memory(card) == {"name": "Test GPU", "total": total * 1024**2, "used": used * 1024**2}
    card.unified_memory = True
    assert machine.card_memory(card) is None
