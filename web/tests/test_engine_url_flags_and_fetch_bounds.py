"""Engine addresses stay one plain line, extra flags stay the owner's, and a peer's copy is fetched within bounds."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from living_fixtures import _snapshot

from tensorfold_web import living, native, recipes
from tensorfold_web import living_versions as lv
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

INJECTED = "http://127.0.0.1:8080/\nrm -rf ~"


@pytest.mark.parametrize("url", [
    INJECTED, "http://127.0.0.1:8080\r\nX: y", "http://127.0.0.1:8080/\tx", "http://127.0.0.1:8080/ x",
    "http://127.0.0.1:8080/\x00", "http://spärk.local:8080", "http://127.0.0.1:8080/?q=1", "http://127.0.0.1:8080/#f", "http://127.0.0.1:8080/?",
    "http://a'b.local:8080", "http://127.0.0.1:8080/$(id)",
])
def test_engine_url_with_control_characters_or_shell_text_is_refused(url):
    with pytest.raises(ValueError, match="engine_url"):
        settings_mod.validate({"engine_url": url})


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080", "https://spark.local:8443/prefix/", "http://[::1]:8080"])
def test_plain_engine_urls_still_validate(url):
    assert settings_mod.validate({"engine_url": url})["engine_url"] == url.rstrip("/")


def test_a_saved_engine_url_edited_by_hand_falls_back_to_the_default(tmp_path, monkeypatch):
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"engine_url": INJECTED, "theme": "dark"}), encoding="utf-8")
    monkeypatch.setattr(settings_mod, "path", lambda: config)
    s = settings_mod.load()
    assert s.engine_url == settings_mod.Settings().engine_url and s.theme == "dark"


def test_snippet_comments_name_the_port_from_the_parsed_address_only():
    assert recipes._port("http://127.0.0.1:8080") == "8080"
    assert recipes._port("https://spark.local/prefix/") == "443/prefix"
    c = recipes.Ctx(base=INJECTED, key="tf-key", model="m")
    assert not [line for line in recipes.compose(c).splitlines() if line.startswith("rm ")]
    assert "# and use http://host.docker.internal:8080/v1 as OPENAI_API_BASE_URL." in recipes.compose(c)
    assert "http://host.docker.internal:8080/v1 instead of --network host" in recipes.SNIPPETS["open-webui"](c)


def test_extra_args_naming_engine_files_or_control_characters_are_refused():
    for flags in (["--session-dir", "/tmp/s"], ["--keys-file=/tmp/k"], ["--prompt-cache-disk", "/x"],
                  ["--unix-socket", "/tmp/sock"], ["--host", "::"], ["--keep-warm", "600\n--host"]):
        with pytest.raises(ValueError):
            settings_mod.validate({"extra_args": flags})
    assert native.managed("--learn-dir") and native.managed("--router-config")
    assert native.safe_extra(["--keys-file", "/k", "--keep-warm", "600"]) == (["--keep-warm", "600"], ["--keys-file"])
    assert settings_mod.validate({"extra_args": ["--keep-warm", "600"]})["extra_args"] == ["--keep-warm", "600"]


def test_extra_args_change_from_this_machine_only(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True, share=True, api_key="tf-k")
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    client = TestClient(create_app(settings=s, engine=Engine(s), catalog=cat), raise_server_exceptions=False)
    monkeypatch.setattr("tensorfold_web.server_settings.owner_request", lambda *_a, **_k: False)
    r = client.put("/api/settings", json={"extra_args": ["--keep-warm", "600"]}, headers={"Authorization": "Bearer tf-k"})
    assert r.status_code == 403 and s.extra_args == []


def _copy(home, monkeypatch):
    snap = _snapshot(home)
    monkeypatch.setattr(living, "snapshot_of", lambda _repo: snap)
    living.create("eden", "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit")
    (living.folder("eden") / "model.safetensors").write_text("weights + lessons")
    return lv.current("eden")


def _file(rel):
    yield (living.folder("eden") / rel).read_bytes()


def test_a_peer_sending_more_than_it_declared_is_stopped_at_the_declared_size(home, monkeypatch):
    source = _copy(home, monkeypatch)
    sent = []

    def endless(rel):
        while True:
            sent.append(rel)
            yield b"x" * 1024
    with pytest.raises(RuntimeError, match="larger than declared"):
        lv.fetch(lambda: source, endless, "eden-big", "x")
    assert len(sent) <= 2 and not living.folder("eden-big").exists()


@pytest.mark.parametrize("size", [-1, "17", 1.5, True, lv.MAX_FETCH_FILE + 1])
def test_a_declared_size_that_is_not_a_bounded_integer_is_refused_before_anything_is_made(home, monkeypatch, size):
    source = _copy(home, monkeypatch)
    bad = {**source, "files": {k: {**v, "size": size} for k, v in source["files"].items()}}
    with pytest.raises(ValueError, match="size"):
        lv.fetch(lambda: bad, _file, "eden-size", "x")
    assert not living.folder("eden-size").exists()


def test_a_copy_larger_than_the_free_room_is_refused(home, monkeypatch):
    _copy(home, monkeypatch)
    (living.folder("eden") / "model.safetensors").write_bytes(b"x" * 4096)
    source = lv.current("eden")
    monkeypatch.setattr(lv.shutil, "disk_usage", lambda _p: type("U", (), {"free": lv.KEEP_FREE + 1024})())
    with pytest.raises(RuntimeError, match="not that much room"):
        lv.fetch(lambda: source, _file, "eden-room", "x")
    assert not living.folder("eden-room").exists()


@pytest.mark.parametrize("lessons", ['{"not": "a list"}', "[1, 2]", '[{"fact": 7}]', "[" * 200 + "]" * 200,
                                     "x" * (lv.MAX_FETCH_EXTRA + 1), 17])
def test_a_lessons_file_that_is_not_teachs_format_is_refused(home, monkeypatch, lessons):
    source = _copy(home, monkeypatch)
    bad = {**source, "extras": {**source["extras"], "lessons": lessons}}
    with pytest.raises(ValueError, match="lessons file"):
        lv.fetch(lambda: bad, _file, "eden-lessons", "x")
    assert not living.folder("eden-lessons").exists()


def test_valid_lessons_are_kept_as_canonical_json(home, monkeypatch):
    source = _copy(home, monkeypatch)
    good = {**source, "extras": {**source["extras"], "lessons": '[ {"fact": "B is 2.", "outcome": "kept"} ]'}}
    lv.fetch(lambda: good, _file, "eden-ok", "x")
    saved = (living.meta_dir("eden-ok") / "lessons.json").read_text()
    assert json.loads(saved) == [{"fact": "B is 2.", "outcome": "kept"}] and saved.startswith('[{"fact"')
