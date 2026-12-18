import builtins
from pathlib import Path

import pytest

from tensorfold_web import instance


def _link(path, target):
    try:
        path.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("host does not permit symlink creation")


@pytest.mark.parametrize("existing", [True, False])
def test_symlink_lock_files_are_refused_without_modifying_the_target(existing, tmp_path):
    target = tmp_path / "other.txt"
    if existing:
        target.write_text("keep this file", encoding="utf-8")
    path = tmp_path / "web.lock"
    _link(path, target)
    opened = None
    try:
        with pytest.raises(ValueError, match="symlink"):
            opened = instance.hold(wait=0, path=path)
    finally:
        if opened is not None:
            opened.close()
    assert path.is_symlink()
    assert target.read_text(encoding="utf-8") == "keep this file" if existing else not target.exists()


def test_symlink_refusal_does_not_require_host_symlink_support(tmp_path, monkeypatch):
    path = tmp_path / "web.lock"
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda value: value == path or original(value))
    opened = None
    try:
        with pytest.raises(ValueError, match="symlink"):
            opened = instance.hold(wait=0, path=path)
    finally:
        if opened is not None:
            opened.close()
    assert not path.exists()


def test_regular_lock_files_can_be_reused_after_release(tmp_path):
    path = tmp_path / "nested" / "web.lock"
    first = instance.hold(wait=0, path=path)
    assert first is not None
    first.close()
    second = instance.hold(wait=0, path=path)
    assert second is not None
    second.close()


def test_a_symlink_inserted_at_open_is_refused_when_supported(tmp_path, monkeypatch):
    if not hasattr(instance.os, "O_NOFOLLOW"):
        pytest.skip("host has no atomic final-symlink refusal flag")
    target = tmp_path / "other.txt"
    target.write_text("keep this file", encoding="utf-8")
    path = tmp_path / "web.lock"

    def open_with_link(name, *args, **kwargs):
        _link(path, target)
        return builtins.open(name, *args, **kwargs)

    monkeypatch.setattr(instance, "open", open_with_link, raising=False)
    opened = None
    try:
        with pytest.raises(OSError):
            opened = instance.hold(wait=0, path=path)
    finally:
        if opened is not None:
            opened.close()
    assert target.read_text(encoding="utf-8") == "keep this file"
