
from __future__ import annotations

import os
import time
from pathlib import Path

from . import settings as settings_mod

try:
    import fcntl
except ImportError:                                # Windows: msvcrt's byte lock instead
    fcntl = None
    import msvcrt


def _try_lock(f) -> bool:
    try:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        return True
    except OSError:
        return False


def lock_path() -> Path:
    return settings_mod.config_dir() / "web.lock"


def hold(wait: float = 15.0, path: Path | None = None):

    if path is None:
        settings_mod.secure_config_dir()
    path = path or lock_path()
    if path.is_symlink():
        raise ValueError("the instance lock file must not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)

    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)

    f = open(path, "a+", opener=opener)  # noqa: SIM115 - the open file holds the process lock
    deadline = time.monotonic() + wait
    while not _try_lock(f):
        if time.monotonic() >= deadline:
            f.close()
            return None
        time.sleep(0.5)
    if fcntl is not None:                          # Windows locks the first byte: the pid is not written over it
        f.seek(0)
        f.truncate()
        f.write(str(os.getpid()))
        f.flush()
    return f


def holder(path: Path | None = None) -> str:
    try:
        return (path or lock_path()).read_text().strip()
    except OSError:
        return ""
