import json

import pytest

from tensorfold_web import settings


def saved(tmp_path, monkeypatch, raw):
    path = tmp_path / "settings.json"
    path.write_text(raw, encoding="utf-8")
    monkeypatch.setattr(settings, "path", lambda: path)
    return path


@pytest.mark.parametrize("depth", [65, 1200])
@pytest.mark.parametrize("kind", ["array", "object"])
def test_deep_saved_settings_use_defaults_before_decoding(tmp_path, monkeypatch, depth, kind):
    nested = "[" * (depth - 1) + "0" + "]" * (depth - 1) if kind == "array" else (
        '{"x":' * (depth - 1) + "0" + "}" * (depth - 1))
    raw = '{"theme":"dark","unknown":' + nested + "}"
    path = saved(tmp_path, monkeypatch, raw)
    assert settings.load() == settings.Settings()

    def no_decode(*args, **kwargs):
        pytest.fail("over-depth settings reached the JSON decoder")

    monkeypatch.setattr(settings.json, "loads", no_decode)
    assert settings.load() == settings.Settings()
    assert path.read_text(encoding="utf-8") == raw


def test_deep_saved_settings_do_not_raise_recursion_errors(tmp_path, monkeypatch):
    raw = '{"unknown":' + "[" * 1200 + "0" + "]" * 1200 + "}"
    saved(tmp_path, monkeypatch, raw)
    assert settings.load() == settings.Settings()


@pytest.mark.parametrize("depth", [1, 63, 64])
def test_settings_at_or_below_depth_limit_keep_known_fields(tmp_path, monkeypatch, depth):
    raw = '{"theme":"dark","unknown":' + "[" * (depth - 1) + "0" + "]" * (depth - 1) + "}"
    saved(tmp_path, monkeypatch, raw)
    assert settings.load() == settings.Settings(theme="dark")


def test_brackets_quotes_and_backslashes_in_strings_do_not_count_as_nesting(tmp_path, monkeypatch):
    model = '[{"quoted": "value\\"}]' * 200
    raw = json.dumps({"model": model, "unknown": {model: model}, "theme": "dark"})
    saved(tmp_path, monkeypatch, raw)
    assert settings.load() == settings.Settings(model=model, theme="dark")


@pytest.mark.parametrize("raw", ['{"theme":"dark",', '{"model":"unterminated\\', '{"x":]}'])
def test_malformed_shallow_settings_still_use_defaults(tmp_path, monkeypatch, raw):
    saved(tmp_path, monkeypatch, raw)
    assert settings.load() == settings.Settings()
