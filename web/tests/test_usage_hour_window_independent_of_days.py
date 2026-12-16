import pytest

from tensorfold_web.usage import HOUR, Usage

NOW = 1000 * HOUR


def reading(model, tokens):
    return {"status": "running", "model": model, "totals": {"completion": tokens, "requests": tokens}}


@pytest.mark.parametrize("days", [1, 3])
def test_hourly_chart_keeps_its_own_window(tmp_path, days):
    usage = Usage(tmp_path / "usage.sqlite")
    older = NOW - 36 * HOUR
    usage.record(reading("older", 0), older)
    usage.record(reading("older", 10), older + 5)
    usage.record(reading("recent", 0), NOW - HOUR)
    usage.record(reading("recent", 7), NOW - HOUR + 5)
    result = usage.summary(days=days, hours=48, now=NOW)
    assert [row["hour"] for row in result["hours"]] == [older, NOW - HOUR]
    models = {row["model"] for row in result["models"]}
    assert models == ({"recent"} if days == 1 else {"older", "recent"})
    assert sum(row["requests"] for row in result["days"]) == (7 if days == 1 else 17)


def test_hourly_chart_keeps_the_bucket_overlapping_its_start(tmp_path):
    usage = Usage(tmp_path / "usage.sqlite")
    start = NOW - 48 * HOUR
    usage.record(reading("model", 0), start)
    usage.record(reading("model", 11), start + 3 * HOUR // 4)
    usage.record(reading("outside", 20), start - 2 * HOUR)
    result = usage.summary(days=3, hours=48, now=NOW + HOUR // 2)
    assert [row["hour"] for row in result["hours"]] == [start]
    assert result["hours"][0]["models"]["model"]["completion"] == 11
