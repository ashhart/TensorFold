import plistlib

import pytest

from tensorfold_web import service, settings


@pytest.mark.parametrize("encoded,expected", [
    ('"folder\'"', "folder'"),
    ("'folder\"'", 'folder"'),
    ('"\'folder\'"', "'folder'"),
    ("'\"folder\"'", '"folder"'),
    ('""', ""),
    ("''", ""),
    ("plain", "plain"),
])
def test_service_environment_removes_one_matching_quote_pair(tmp_path, encoded, expected):
    env = tmp_path / "web.env"
    env.write_text(f"CACHE={encoded}\n")
    assert service.read_env(env) == {"CACHE": expected}


def test_macos_agent_uses_the_exact_quoted_cache_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(service, "platform_name", lambda: "macos")
    (tmp_path / "web.env").write_text('HF_HUB_CACHE="/srv/models\'"\n')
    agent = plistlib.loads(service.plan().content.encode())
    assert agent["EnvironmentVariables"]["HF_HUB_CACHE"] == "/srv/models'"
