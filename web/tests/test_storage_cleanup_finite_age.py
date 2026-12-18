import sqlite3

import pytest

from tensorfold_web import storage

NOW = 2_000_000.0


@pytest.fixture
def archive(tmp_path):
    with sqlite3.connect(tmp_path / "history.sqlite") as db:
        db.execute("create table history (t real primary key)")
        db.executemany("insert into history values (?)", [(NOW - 2 * storage.DAY,), (NOW,)])
    return tmp_path


@pytest.mark.parametrize("days", [float("nan"), float("inf"), 1e308, 10**400],
                         ids=["nan", "infinity", "seconds-overflow", "integer-overflow"])
@pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "delete"])
def test_invalid_cleanup_age_is_refused_without_changing_rows(archive, days, dry_run):
    with pytest.raises(ValueError, match="older_than_days"):
        storage.clean(archive, "history", days, dry_run=dry_run, now=NOW)
    with sqlite3.connect(archive / "history.sqlite") as db:
        assert db.execute("select t from history order by t").fetchall() == [(NOW - 2 * storage.DAY,), (NOW,)]


@pytest.mark.parametrize("days", [0, -1, float("-inf")])
def test_non_positive_ages_remain_invalid(archive, days):
    with pytest.raises(ValueError, match="older_than_days"):
        storage.clean(archive, "history", days, dry_run=False, now=NOW)


@pytest.mark.parametrize("days", [0.5, 1, 2])
def test_finite_cleanup_ages_keep_the_strict_cutoff(archive, days):
    count = int(days < 2)
    assert storage.clean(archive, "history", days, dry_run=True, now=NOW)["matched"] == count
    assert storage.clean(archive, "history", days, dry_run=False, now=NOW)["removed"] == count
    with sqlite3.connect(archive / "history.sqlite") as db:
        assert db.execute("select count(*) from history").fetchone()[0] == 2 - count


def test_null_age_still_removes_every_row(archive):
    assert storage.clean(archive, "history", None, dry_run=False, now=NOW)["removed"] == 2
