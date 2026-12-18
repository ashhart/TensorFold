import hashlib
import json

import pytest

from tensorfold_web import living_versions as versions


@pytest.fixture
def cache(tmp_path, monkeypatch):
    folder, meta = tmp_path / "copy", tmp_path / "meta"
    folder.mkdir()
    meta.mkdir()
    shard = folder / "weights.bin"
    shard.write_bytes(b"weights")
    monkeypatch.setattr(versions.living, "folder", lambda _: folder)
    monkeypatch.setattr(versions.living, "meta_dir", lambda _: meta)
    monkeypatch.setattr(versions.living, "graph_path", lambda _: meta / "facts.json")
    versions_dir = meta / "versions"
    versions_dir.mkdir()
    return shard, versions_dir / "current.json"


BAD_ENTRIES = [1, True, "bad", [7], [7, 0], {}, [None, 0, None],
               [7, 0, 8], [7, 0, "wrong"], [7, 0, "a" * 64, "extra"]]


@pytest.mark.parametrize("entry", BAD_ENTRIES)
def test_malformed_cache_entry_is_rehashed(cache, entry):
    shard, saved = cache
    if isinstance(entry, list) and len(entry) >= 3:
        entry[:2] = [shard.stat().st_size, shard.stat().st_mtime_ns]
    saved.write_text(json.dumps({"weights.bin": entry}))
    doc = versions.current("garden")
    want = hashlib.sha256(shard.read_bytes()).hexdigest()
    assert doc["files"]["weights.bin"]["sha"] == want
    assert json.loads(saved.read_text())["weights.bin"][2] == want


@pytest.mark.parametrize("raw", ["{", "null", "[]", '"text"',
                                  '{"extension":' + "[" * 128 + "0" + "]" * 128 + "}",
                                  '{"extension":' + "[" * 2000 + "0" + "]" * 2000 + "}"])
def test_unreadable_cache_rebuilds(cache, raw):
    shard, saved = cache
    saved.write_text(raw)
    assert versions.current("garden")["files"]["weights.bin"]["sha"] == hashlib.sha256(shard.read_bytes()).hexdigest()


def test_valid_limit_cache_and_quoted_extensions_reuse_hash(cache, monkeypatch):
    shard, saved = cache
    want = hashlib.sha256(shard.read_bytes()).hexdigest()
    fields = json.dumps({"weights.bin": [shard.stat().st_size, shard.stat().st_mtime_ns, want],
                         "quoted": '[{' * 200 + ' quote " and slash \\'})[:-1]
    saved.write_text(fields + ',"extension":' + "[" * 127 + "0" + "]" * 127 + "}")

    def forbidden(_path):
        pytest.fail("a valid cached entry was unnecessarily rehashed")

    monkeypatch.setattr(versions, "_sha", forbidden)
    assert versions.current("garden")["files"]["weights.bin"]["sha"] == want


def test_excessive_cache_is_rejected_before_decode(cache, monkeypatch):
    shard, saved = cache
    saved.write_text('{"extension":' + "[" * 128 + "0" + "]" * 128 + "}")

    def forbidden(*_args, **_kwargs):
        pytest.fail("the decoder received excessive nesting")

    monkeypatch.setattr(versions.json, "loads", forbidden)
    assert versions.current("garden")["files"]["weights.bin"]["sha"] == hashlib.sha256(shard.read_bytes()).hexdigest()


def test_boolean_file_size_is_not_reused(cache):
    shard, saved = cache
    shard.write_bytes(b"a")
    saved.write_text(json.dumps({"weights.bin": [True, shard.stat().st_mtime_ns, "0" * 64]}))
    assert versions.current("garden")["files"]["weights.bin"]["sha"] == hashlib.sha256(b"a").hexdigest()
