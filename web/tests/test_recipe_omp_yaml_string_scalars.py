import json

import pytest

from tensorfold_web import recipes


@pytest.mark.parametrize("value", ["true", "FALSE", "null", "yes", "NO", "on", "Off", "123", "0123", "1.5",
                                    "1e3", "0xFF", "2026-12-16"])
def test_omp_model_ids_and_keys_remain_strings_in_yaml(value):
    context = recipes.Ctx(base="http://engine.example", key=value, model=value)
    snippet = recipes.SNIPPETS["omp"](context)
    values = {line.strip().split(": ", 1)[0]: line.strip().split(": ", 1)[1]
              for line in snippet.splitlines() if ": " in line}
    assert json.loads(values["apiKey"]) == value
    assert json.loads(values["- id"]) == value


def test_ordinary_yaml_strings_keep_the_readable_recipe():
    context = recipes.Ctx(base="http://engine.example", key="local", model="org/model")
    snippet = recipes.SNIPPETS["omp"](context)
    assert "apiKey: local" in snippet
    assert "- id: org/model" in snippet
    assert "default: tensorfold/org/model" in snippet
