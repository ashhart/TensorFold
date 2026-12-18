import hashlib
import os

import pytest

from tensorfold_web import living, living_versions


@pytest.mark.parametrize("first_content", [b"original", b"lesson-a"])
def test_version_hashes_current_bytes_when_size_and_timestamp_are_preserved(home, monkeypatch, first_content):
    base = home / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"original")
    folder = living.folder("example-copy")
    folder.mkdir(parents=True)
    shard = folder / "model.safetensors"
    shard.write_bytes(first_content)
    monkeypatch.setattr(living_versions, "_base_dir", lambda name: base)
    old = living_versions.save("example-copy", "first")
    stamp = shard.stat()
    shard.write_bytes(b"lesson-b")
    os.utime(shard, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    new = living_versions.save("example-copy", "second")
    manifest = living_versions._manifest("example-copy", new["id"])
    expected = hashlib.sha256(b"lesson-b").hexdigest()
    assert manifest["stat"]["model.safetensors"][2] == expected
    assert manifest["files"]["model.safetensors"] == expected
    living_versions.restore("example-copy", old["id"])
    assert shard.read_bytes() == first_content
    living_versions.restore("example-copy", new["id"])
    assert shard.read_bytes() == b"lesson-b"
