import io
from types import SimpleNamespace

import pytest

from tensorfold_web import tooleval


@pytest.mark.parametrize("key", [None, "", "current-key"])
def test_the_tool_environment_uses_only_the_selected_target_key(monkeypatch, key):
    monkeypatch.setenv("TOOL_EVAL_API_KEY", "previous-key")
    monkeypatch.setenv("TOOL_EVAL_TEST_SETTING", "kept")
    calls = []

    def launch(command, **kwargs):
        calls.append(kwargs["env"])
        return SimpleNamespace(stderr=io.StringIO(""))

    monkeypatch.setattr(tooleval.subprocess, "Popen", launch)
    run = tooleval.Run("tool-eval-bench", "http://127.0.0.1:8080", key, "model", full=False,
                       on_event=lambda event: None)
    try:
        run._reader.join(timeout=1)
        assert not run._reader.is_alive()
        assert calls[0].get("TOOL_EVAL_API_KEY") == (key or None)
        assert calls[0]["TOOL_EVAL_TEST_SETTING"] == "kept"
    finally:
        run.close()
    assert not run.dir.exists()
