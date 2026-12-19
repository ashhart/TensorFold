"""Private, atomic, content-addressed response storage; no serialized Python objects."""
import hashlib
import json
import os
import stat
from pathlib import Path
import tempfile


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class ResponseCache:
    def __init__(self, directory=None):
        self.root = Path(directory).resolve() if directory else None
        if self.root:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            getuid = getattr(os, "getuid", None)
            if getuid is not None:
                if self.root.stat().st_uid != getuid():
                    raise ValueError("cache directory must belong to the current user")
                self.root.chmod(0o700)

    def key(self, model, revision, prompt, sampling):
        prompt_hash = hashlib.sha256(canonical(prompt).encode()).hexdigest()
        return hashlib.sha256(canonical([model, revision, prompt_hash, sampling]).encode()).hexdigest()

    def get(self, key):
        if not self.root:
            return None
        try:
            path = self.root / (key + ".json")
            if path.is_symlink():
                return None
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(path, flags)
            with os.fdopen(fd, "r", encoding="utf-8") as source:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size > 64 << 20:
                    return None
                record = json.load(source)
            value = record["value"]
            digest = hashlib.sha256(canonical(value).encode()).hexdigest()
            if record["key"] == key and record["sha256"] == digest and isinstance(value, dict):
                return value
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            pass
        return None

    def put(self, key, value):
        if not self.root:
            return
        payload = canonical({"key": key, "value": value,
                             "sha256": hashlib.sha256(canonical(value).encode()).hexdigest()})
        temporary = None
        try:
            fd, temporary = tempfile.mkstemp(prefix=".response-", dir=self.root)
            with os.fdopen(fd, "w", encoding="utf-8") as target:
                target.write(payload)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, self.root / (key + ".json"))
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
