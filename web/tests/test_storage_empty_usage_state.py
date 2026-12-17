import sqlite3

import pytest

from tensorfold_web import storage
from tensorfold_web.usage import Usage

NOW = 1_800_000_000


def reading(completion):
    return {"status": "running", "model": "model", "totals": {"completion": completion, "requests": completion}}


@pytest.mark.parametrize("dry_run", [False, True])
def test_full_usage_cleanup_clears_state_even_after_age_cleanup(tmp_path, dry_run):
    usage = Usage(tmp_path / "usage.sqlite")
    usage.record(reading(10), NOW - 3 * storage.DAY)
    usage.record(reading(20), NOW - 3 * storage.DAY + 1)
    assert storage.clean(tmp_path, "usage", 1, dry_run=False, now=NOW)["removed"] == 1
    assert usage.last_served() is not None

    result = storage.clean(tmp_path, "usage", None, dry_run=dry_run, now=NOW)
    assert result["matched"] == result["removed"] == 0
    with sqlite3.connect(usage.path) as db:
        state_count = db.execute("select count(*) from state").fetchone()[0]
    assert bool(state_count) is dry_run
    assert (usage.last_served() is not None) is dry_run


def test_first_reading_after_empty_cleanup_starts_a_fresh_baseline(tmp_path):
    usage = Usage(tmp_path / "usage.sqlite")
    usage.record(reading(10), NOW - 3 * storage.DAY)
    storage.clean(tmp_path, "usage", 1, dry_run=False, now=NOW)
    storage.clean(tmp_path, "usage", None, dry_run=False, now=NOW)
    usage.record(reading(50), NOW)
    assert usage.summary(now=NOW)["models"][0]["completion"] == 0
