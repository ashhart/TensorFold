import pytest

from tensorfold_web import diagnostic


@pytest.mark.parametrize("note", ["AMD GPU: build the HIP engine from source.", ""])
def test_a_detected_hip_backend_is_not_reported_as_unsupported(monkeypatch, note):
    monkeypatch.setattr(diagnostic, "_amd_gpu", lambda: None)
    check = diagnostic.backend_check({"backend": "hip", "chip": "AMD GPU", "backend_note": note})
    assert check.id == "backend" and check.status == "pass"
    assert check.detail == (note or "HIP")


@pytest.mark.parametrize(("backend", "status"), [("cuda", "pass"), ("none", "fail")])
def test_other_backend_verdicts_remain_available(monkeypatch, backend, status):
    monkeypatch.setattr(diagnostic, "_amd_gpu", lambda: None)
    assert diagnostic.backend_check({"backend": backend}).status == status
