import pytest

from tensorfold_web.release import Notice


def notice():
    return Notice(lambda: True, get=lambda: [{"tag_name": "v1.4.3"}], clock=lambda: 1000, background=False)


@pytest.mark.parametrize("running", ["v1.4.3-rc1", "1.4.3-dev.2", "1.4.3-beta.1+build.2"])
def test_the_stable_release_is_newer_than_its_running_prerelease(running):
    shown = notice().view(running)
    assert shown is not None
    assert shown["latest"] == "v1.4.3"
    assert shown["running"] == (running if running.startswith("v") else "v" + running)


@pytest.mark.parametrize("running", ["v1.4.3", "1.4.3+build.2", "1.4.4-rc1", "1.5.0", None])
def test_equal_stable_newer_and_unknown_versions_are_not_offered_an_update(running):
    assert notice().view(running) is None
