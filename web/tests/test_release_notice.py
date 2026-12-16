from fastapi.testclient import TestClient

from tensorfold_web import machine, release
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

RELEASES = [
    {"tag_name": "app-v2.0.0", "html_url": "https://github.com/ashhart/TensorFold/releases/tag/app-v2.0.0"},
    {"tag_name": "v1.5.0-rc1", "prerelease": True},
    {"tag_name": "v1.6.0", "draft": True},
    {"tag_name": "v1.4.3", "html_url": "https://github.com/ashhart/TensorFold/releases/tag/v1.4.3"},
    {"tag_name": "v1.4.2", "html_url": "https://github.com/ashhart/TensorFold/releases/tag/v1.4.2"},
]


class Fake:
    def __init__(self, answer=RELEASES):
        self.answer, self.calls = answer, 0

    def __call__(self):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def notice(get, on=True, clock=None):
    return release.Notice(lambda: on, get=get, clock=clock or Clock(), background=False)


def test_newer_release_shows_with_its_tag_and_notes():
    get = Fake()
    v = notice(get).view("1.4.2")
    assert v == {"running": "v1.4.2", "latest": "v1.4.3",
                 "url": "https://github.com/ashhart/TensorFold/releases/tag/v1.4.3", "checked_at": 1000.0}
    assert get.calls == 1


def test_same_or_later_release_shows_nothing():
    n = notice(Fake())
    assert n.view("v1.4.3") is None and n.view("1.4.3.0") is None and n.view("1.5.0") is None


def test_only_app_tags_drafts_and_prereleases_show_nothing():
    only = [r for r in RELEASES if r["tag_name"] not in ("v1.4.3", "v1.4.2")]
    assert notice(Fake(only)).view("1.0.0") is None


def test_offline_or_malformed_shows_nothing_and_retries_next_interval():
    clock = Clock()
    get = Fake(OSError("offline"))
    n = notice(get, clock=clock)
    assert n.view("1.4.2") is None and n.view("1.4.2") is None and get.calls == 1
    get.answer = {"message": "API rate limit exceeded"}
    clock.t += release.EVERY_S
    assert n.view("1.4.2") is None and get.calls == 2
    get.answer = RELEASES
    clock.t += release.EVERY_S
    assert n.view("1.4.2")["latest"] == "v1.4.3" and get.calls == 3


def test_checks_at_most_once_per_interval():
    clock = Clock()
    get = Fake()
    n = notice(get, clock=clock)
    for _ in range(5):
        n.view("1.4.2")
    clock.t += release.EVERY_S - 1
    n.view("1.4.2")
    assert get.calls == 1
    clock.t += 1
    n.view("1.4.2")
    assert get.calls == 2


def test_unknown_engine_version_shows_nothing():
    n = notice(Fake())
    assert n.view(None) is None and n.view("not installed") is None


def test_switch_off_makes_no_request():
    get = Fake()
    n = notice(get, on=False)
    n.kick()
    assert n.view("1.0.0") is None and get.calls == 0


def test_foreign_release_link_is_replaced_by_the_github_page():
    bad = [{"tag_name": "v9.0.0", "html_url": "javascript:alert(1)"}]
    assert notice(Fake(bad)).view("1.0.0")["url"] == "https://github.com/ashhart/TensorFold/releases/tag/v9.0.0"


def _app(tmp_path, monkeypatch, *, flag, setting):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(machine, "_tensorfold_version", lambda: "1.4.2")
    get = Fake()
    monkeypatch.setattr(release, "fetch", get)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True, release_notice=setting)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    app = create_app(settings=s, engine=Engine(s), catalog=cat, release_notice=flag)
    app.state.release.background = False
    return TestClient(app), get


def test_machine_payload_carries_the_notice_only_with_flag_and_setting(tmp_path, monkeypatch):
    for flag, setting in ((False, False), (True, False), (False, True)):
        client, get = _app(tmp_path, monkeypatch, flag=flag, setting=setting)
        assert client.get("/api/machine").json()["release"] is None and get.calls == 0
    client, get = _app(tmp_path, monkeypatch, flag=True, setting=True)
    assert client.get("/api/machine").json()["release"]["latest"] == "v1.4.3" and get.calls == 1


def test_setting_is_a_boolean():
    assert settings_mod.validate({"release_notice": True}) == {"release_notice": True}
    try:
        settings_mod.validate({"release_notice": "yes"})
    except ValueError as exc:
        assert "release_notice" in str(exc)
    else:
        raise AssertionError("a string was accepted")
