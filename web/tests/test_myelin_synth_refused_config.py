"""A synthesizer config refused for its endpoint changes nothing: it is not enabled, retargeted or keyed."""

import pytest

from tensorfold_web.myelin_synth import SelfSynthesizer

PINNED = "https://llm.example/v1"


def _synth(external: bool = False) -> SelfSynthesizer:
    return SelfSynthesizer(lambda: "http://127.0.0.1:9", lambda: None,
                           external_allowed=lambda: external, allowed_endpoint=lambda: PINNED)


@pytest.mark.parametrize(("endpoint", "external", "refusal"), [
    (PINNED, False, PermissionError),                     # external endpoints are not allowed in Settings
    ("https://other.example/v1", True, PermissionError),  # allowed, but not the one pinned in Settings
    ("ftp://llm.example/v1", True, ValueError),
])
def test_a_refused_patch_applies_nothing(endpoint, external, refusal):
    synth = _synth(external)
    before = synth.status()["config"]
    patch = {"enabled": True, "target_kind": "matmul", "target_id": 3, "cadence_s": 30, "endpoint_url": endpoint,
             "model_name": "coder", "api_key": "sk-example", "temperature": 0.9, "force_if_exact": True}
    with pytest.raises(refusal):
        synth.configure(patch)
    assert synth.status()["config"] == before
    assert synth.status()["config"]["enabled"] is False and synth._thread is None


def test_an_allowed_patch_still_applies_in_full():
    synth = _synth(external=True)
    got = synth.configure({"target_kind": "open", "target_id": 2, "endpoint_url": PINNED + "/", "model_name": " coder ",
                           "api_key": "sk-example"})["config"]
    assert got["target_kind"] == "open" and got["target_id"] == 2 and got["endpoint_url"] == PINNED
    assert got["model_name"] == "coder" and got["has_api_key"] is True and got["enabled"] is False
    local = synth.configure({"endpoint_url": "http://127.0.0.1:1234/v1", "cadence_s": 1})["config"]
    assert local["endpoint_url"] == "http://127.0.0.1:1234/v1" and local["cadence_s"] == 2.0
