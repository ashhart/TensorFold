import pytest

from tensorfold_web import release


@pytest.mark.parametrize("version", ["v" + "9" * 65, "1." + "9" * 65, "1.0." + "9" * 5000],
                         ids=["major", "minor", "patch-past-integer-limit"])
def test_oversized_numeric_components_are_unreadable_versions(version):
    assert release.numbers(version) is None


@pytest.mark.parametrize("first", [True, False])
def test_a_bad_tag_does_not_hide_valid_release_candidates(first):
    bad = {"tag_name": "v1.0." + "9" * 5000}
    good = {"tag_name": "v1.4.3"}
    rows = [bad, good] if first else [good, bad]
    assert release.newest(rows) == {"tag": "v1.4.3",
                                  "url": "https://github.com/ashhart/TensorFold/releases/tag/v1.4.3"}
    notice = release.Notice(lambda: True, get=lambda: rows, background=False, clock=lambda: 1000.0)
    assert notice.view("1.4.2")["latest"] == "v1.4.3"


@pytest.mark.parametrize("running", ["1." + "9" * 65, "1.0." + "9" * 5000], ids=["long", "past-int-limit"])
def test_an_unreadable_running_version_shows_no_notice(running):
    notice = release.Notice(lambda: True, get=lambda: [{"tag_name": "v1.4.3"}],
                            background=False, clock=lambda: 1000.0)
    assert notice.view(running) is None


@pytest.mark.parametrize(("version", "expected"), [
    (None, None), ("", None), ("unknown", None), ("v1.4.2", (1, 4, 2)),
    (" 1.4.2 (Python)", (1, 4, 2)), ("v1.4.2-rc1", (1, 4, 2)), ("1.4.0.0", (1, 4)),
    ("v" + "9" * 64, (int("9" * 64),)), ("1.2.3 " + "x" * 5000, (1, 2, 3)),
])
def test_release_number_controls_keep_existing_normalization(version, expected):
    assert release.numbers(version) == expected
