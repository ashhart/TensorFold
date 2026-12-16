from tensorfold_web.usage import HOUR, Usage

NOW = 1_791_600_000 // HOUR * HOUR + 1800
DAY = 86400


def _reading(count: int) -> dict:
    return {"status": "running", "model": "M", "totals": {"prompt": count, "completion": count, "requests": count}}


def test_since_is_the_first_hour_kept_not_the_first_in_the_window(tmp_path):
    u = Usage(tmp_path / "usage.sqlite")
    first = NOW - 60 * DAY
    u.record(_reading(0), first)
    u.record(_reading(100), first + 10)
    u.record(_reading(150), NOW - 2 * DAY)
    for days in (1, 7, 30, 90):
        assert u.summary(days, now=NOW)["since"] == first // HOUR * HOUR, days
    assert [d["models"]["M"]["completion"] for d in u.summary(30, now=NOW)["days"]] == [50]


def test_since_is_kept_when_nothing_was_served_in_the_window(tmp_path):
    u = Usage(tmp_path / "usage.sqlite")
    u.record(_reading(0), NOW - 60 * DAY)
    u.record(_reading(100), NOW - 60 * DAY + 10)
    out = u.summary(30, now=NOW)
    assert out["days"] == [] and out["models"] == [] and out["since"] == (NOW - 60 * DAY) // HOUR * HOUR


def test_since_is_none_before_anything_is_kept(tmp_path):
    assert Usage(tmp_path / "usage.sqlite").summary(30, now=NOW)["since"] is None
