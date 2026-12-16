import json
import sqlite3
from types import SimpleNamespace as Item

import huggingface_hub
import pytest

from tensorfold_web import storage


@pytest.mark.parametrize("depth", [128, 129, 2048])
def test_all_metadata_readers_bound_depth(tmp_path, monkeypatch, depth):
    raw = '{"status":"done","runs":["gone"],"extension":' + '[' * (depth - 1) + '0' + ']' * (depth - 1) + '}'
    loads, calls = json.loads, []

    def decode(text):
        assert depth <= 128
        calls.append(text)
        return loads(text)

    monkeypatch.setattr(storage.json, "loads", decode)
    assert storage._pinned(raw) is (depth > 128)
    with sqlite3.connect(tmp_path / "bench.sqlite") as db:
        db.execute("create table runs(id text)")
        db.execute("create table series(id text, doc text)")
        db.execute("insert into series values ('s', ?)", (raw,))
        assert storage._drop_empty_series(db, None) == (1 if depth == 128 else 0)
        if depth > 128:
            assert db.execute("select doc from series").fetchone()[0] == raw
    assert len(calls) == (2 if depth == 128 else 0)


@pytest.mark.parametrize("raw", ["{broken", "[]", "null", "true", b"\xff", None])
def test_corrupt_metadata_is_kept(raw):
    assert storage._pinned(raw) is True


def test_quoted_extensions_are_not_counted_as_nesting():
    raw = json.dumps({"pinned": False, "extension": '[]{}\\"' * 256})
    assert storage._pinned(raw) is False


@pytest.mark.parametrize("bad", [True, False, -1, float("nan"), float("inf"), "2", None, 10**400])
def test_cache_sizes_are_nonnegative_finite_numbers(tmp_path, monkeypatch, bad):
    good = Item(repo_type="model", repo_id="TFQ/Good", size_on_disk=12, last_accessed=100)
    broken = Item(repo_type="model", repo_id="TFQ/Bad", size_on_disk=bad, last_accessed=100)
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda _: Item(repos=[None, {}, broken, good]))
    assert storage.models(tmp_path, {"TFQ/Good", "TFQ/Bad"}) == [
        {"repo": "TFQ/Good", "bytes": 12, "last_used": 100}]


@pytest.mark.parametrize("bad", [True, -1, float("inf"), float("nan"), "2"])
def test_cache_timestamps_are_checked(tmp_path, monkeypatch, bad):
    item = Item(repo_type="model", repo_id="TFQ/Model", size_on_disk=12, last_accessed=bad)
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda _: Item(repos=[item]))
    assert storage.models(tmp_path, {"TFQ/Model"})[0]["last_used"] is None


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), "2", [], 10**400])
def test_cleanup_rejects_bad_age_before_mutation(tmp_path, bad):
    with pytest.raises(ValueError):
        storage.clean(tmp_path, "history", bad, dry_run=False)


def test_summary_ignores_symlink_and_unrelated_prefix_files(tmp_path):
    outside = tmp_path / "TFQ-other.sqlite"
    with sqlite3.connect(outside) as db:
        db.execute("create table history(t real)")
        db.execute("insert into history values (100)")
    (tmp_path / "history.sqlite").symlink_to(outside)
    assert next(r for r in storage.summary(tmp_path) if r["id"] == "history")["count"] == 0
    with pytest.raises(ValueError):
        storage.clean(tmp_path, "history", None, dry_run=False)
    (tmp_path / "history.sqlite").unlink()
    outside.rename(tmp_path / "history.sqlite")
    (tmp_path / "history.sqlite.extra").write_bytes(b"x" * 2048)
    row = next(r for r in storage.summary(tmp_path) if r["id"] == "history")
    assert row["count"] == 1 and row["oldest"] == 100
    assert row["bytes"] == (tmp_path / "history.sqlite").stat().st_size


@pytest.mark.parametrize("bad", [True, -1, float("nan"), float("inf"), "2"])
def test_removal_does_not_execute_invalid_size(tmp_path, monkeypatch, bad):
    own = tmp_path / "models--TFQ--Model"
    calls = []
    plan = Item(repos=[own], snapshots=[], refs=[], expected_freed_size=bad, execute=lambda: calls.append(True))
    repo = Item(repo_type="model", repo_id="TFQ/Model", repo_path=own, revisions=[])
    info = Item(repos=[repo], delete_revisions=lambda *args: plan)
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda _: info)
    with pytest.raises(ValueError):
        storage.remove_model(tmp_path, "TFQ/Model", dry_run=False)
    assert not calls


def test_model_root_must_stay_in_cache(tmp_path, monkeypatch):
    calls = []
    own = tmp_path.parent / "TFQ-other-model"
    repo = Item(repo_type="model", repo_id="TFQ/Model", repo_path=own, revisions=[])
    plan = Item(repos=[own], snapshots=[], refs=[], expected_freed_size=10, execute=lambda: calls.append(True))
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda _: Item(repos=[repo], delete_revisions=lambda: plan))
    with pytest.raises(ValueError):
        storage.remove_model(tmp_path, "TFQ/Model", dry_run=False)
    assert not calls


@pytest.mark.parametrize("bad", [0, 1, "false", [], {}])
def test_malformed_pin_is_preserved(bad):
    assert storage._pinned(json.dumps({"pinned": bad})) is True


def test_unreadable_cache_listing_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda _: Item(repos=None))
    assert storage.models(tmp_path, {"TFQ/Model"}) == []
