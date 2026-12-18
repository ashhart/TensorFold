import pytest

from tensorfold_web.engine import Engine
from tensorfold_web.settings import Settings


@pytest.mark.parametrize("name", ["Example Model", "Example at Home", "Example Model (local)", "Example"])
@pytest.mark.parametrize("context", ["32768", "unlimited"])
def test_engine_reads_startup_for_model_names_with_spaces(name, context):
    line = (f"[tensorfold] serving {name} at http://127.0.0.1:8080/v1 "
            f"(sampling: temperature 0.0; drafts: off; context: {context}; loaded in 2.5s)")
    engine = Engine(Settings())
    engine._emit(line)
    assert engine.startup["loaded_s"] == 2.5
    assert engine.startup["drafts"] == 0.0
    if context == "unlimited":
        assert "context_tokens" not in engine.startup
    else:
        assert engine.startup["context_tokens"] == 32768
