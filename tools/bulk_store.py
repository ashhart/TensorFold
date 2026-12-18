"""Disk-backed input preflight and exclusively locked, integrity-checked result prefixes."""
import hashlib
import hmac
import math
import os
import sqlite3
import stat
import tempfile
import uuid
from pathlib import Path

from bulk_json import MAX_INPUT, MAX_LINE, MAX_ROWS, digest, dumps, entry, loads, redact_payload


def _nonneg_finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _valid_status_code(value):
    return type(value) is int and 100 <= value <= 599


def regular_fd(path, flags, mode=0o600):
    fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), mode)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("input and output must be regular files")
    return fd


class Plan:
    """Validate every row before execution; SQLite bounds RAM and rejects IDs duplicated late in a large file."""

    def __init__(self, path, directory):
        self.temp = tempfile.TemporaryDirectory(prefix=".tf-bulk-", dir=directory)
        self.db = None
        self.count, self.sha256, self.identity = 0, None, None
        try:
            self.db = sqlite3.connect(str(Path(self.temp.name) / "plan.sqlite"))
            self.db.execute("CREATE TABLE items (seq INTEGER PRIMARY KEY, id TEXT UNIQUE, sha TEXT, payload BLOB)")
            self.load(path)
        except BaseException:
            self.close()
            raise

    def load(self, path):
        hasher, total = hashlib.sha256(), 0
        with os.fdopen(regular_fd(path, os.O_RDONLY), "rb") as source:
            before = os.fstat(source.fileno())
            self.identity = (before.st_dev, before.st_ino)
            while True:
                raw = source.readline(MAX_LINE + 1)
                if not raw:
                    break
                total += len(raw)
                self.count += 1
                if len(raw) > MAX_LINE or total > MAX_INPUT or self.count > MAX_ROWS:
                    raise ValueError("input byte, line or row limit exceeded")
                try:
                    item = entry(loads(raw))
                    self.db.execute("INSERT INTO items VALUES (?, ?, ?, ?)",
                                    (self.count - 1, item["custom_id"], hashlib.sha256(raw).hexdigest(), dumps(item)))
                except (ValueError, UnicodeError, RecursionError, sqlite3.IntegrityError, TypeError) as exc:
                    raise ValueError(f"invalid or duplicate input at line {self.count}") from exc
                hasher.update(raw)
            after = os.fstat(source.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != \
                    (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("input changed during preflight")
        if not self.count:
            raise ValueError("input must contain a request")
        self.sha256 = hasher.hexdigest()
        self.db.commit()

    def row(self, index):
        if type(index) is not int or index < 0:
            raise ValueError("invalid row index")
        found = self.db.execute("SELECT sha, payload FROM items WHERE seq = ?", (index,)).fetchone()
        if found is None:
            raise ValueError("result prefix exceeds input length")
        return found[0], loads(found[1])

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        self.temp.cleanup()


class Ledger:
    """A complete prefix may resume; no committed record, including a failure, is automatically retried."""

    def __init__(self, path, plan, base, key, max_bytes, resume=False, repair_tail=False):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        if not isinstance(base, str) or not base.strip():
            raise ValueError("base origin must be a nonempty string")
        if key is not None and not isinstance(key, str):
            raise ValueError("credential key must be a string or None")
        if type(resume) is not bool or type(repair_tail) is not bool:
            raise ValueError("resume and repair_tail must be booleans")
        self.plan, self.base, self.key = plan, base, key
        self.max_line = max_bytes * 16 + 65536
        self.count, self.failed, self.salt = 0, 0, uuid.uuid4().hex
        fd = regular_fd(path, os.O_RDWR if resume else os.O_RDWR | os.O_CREAT | os.O_EXCL)
        self.file = os.fdopen(fd, "r+b")
        try:
            info = os.fstat(fd)
            if (info.st_dev, info.st_ino) == plan.identity:
                raise ValueError("output aliases input")
            self.lock()
            if resume:
                self.verify(repair_tail)
            self.file.seek(0, os.SEEK_END)
        except BaseException:
            self.file.close()
            raise

    def lock(self):
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def scope(self):
        return hmac.new(self.salt.encode(), (self.key or "").encode(), hashlib.sha256).hexdigest()

    def binding(self, index, row_sha):
        return {"schema": 1, "index": index, "input_sha256": self.plan.sha256, "row_sha256": row_sha,
                "origin": self.base, "scope_salt": self.salt, "credential_scope": self.scope()}

    def verify(self, repair_tail):
        while True:
            position = self.file.tell()
            raw = self.file.readline(self.max_line + 1)
            if not raw:
                break
            if len(raw) > self.max_line:
                raise ValueError("result record exceeds limit")
            if not raw.endswith(b"\n"):
                if not repair_tail:
                    raise ValueError("incomplete result tail; --repair-tail explicitly discards it")
                self.file.truncate(position)
                self.file.flush()
                os.fsync(self.file.fileno())
                break
            try:
                record = loads(raw)
            except (ValueError, UnicodeError, RecursionError) as exc:
                raise ValueError("invalid result JSON") from exc
            if not isinstance(record, dict) or set(record) != \
                    {"id", "custom_id", "response", "error", "elapsed_s", "_failed", "_tensorfold", "_sha256"}:
                raise ValueError("invalid result record")
            checksum = record.pop("_sha256")
            if not isinstance(checksum, str) or not hmac.compare_digest(checksum, digest(record)):
                raise ValueError("result integrity mismatch")
            context = record["_tensorfold"]
            if not isinstance(context, dict):
                raise ValueError("invalid result binding")
            if self.count == 0:
                salt = context.get("scope_salt")
                if not isinstance(salt, str) or len(salt) != 32 or any(c not in "0123456789abcdef" for c in salt):
                    raise ValueError("invalid credential binding")
                self.salt = salt
            if record["id"] != f"batch_req_{self.salt}_{self.count}":
                raise ValueError("invalid result record id")
            row_sha, item = self.plan.row(self.count)
            if context != self.binding(self.count, row_sha) \
                    or record["custom_id"] != redact_payload(item["custom_id"], self.key):
                raise ValueError("result prefix belongs to different input, credentials or endpoint")
            elapsed = record["elapsed_s"]
            if not _nonneg_finite(elapsed) or (record["response"] is None) == (record["error"] is None):
                raise ValueError("invalid result outcome")
            if type(record["_failed"]) is not bool:
                raise ValueError("invalid recorded failure outcome")
            if record["response"] is not None:
                response = record["response"]
                if not isinstance(response, dict) or not _valid_status_code(response.get("status_code")):
                    raise ValueError("invalid response status")
                if not 200 <= response["status_code"] < 300 and not record["_failed"]:
                    raise ValueError("inconsistent recorded failure outcome")
            elif not record["_failed"]:
                raise ValueError("inconsistent recorded failure outcome")
            self.count += 1
            self.failed += record["_failed"]

    @staticmethod
    def failure(record):
        return record["error"] is not None or not 200 <= record["response"]["status_code"] < 300 \
            or isinstance(record["response"].get("body"), dict) and record["response"]["body"].get("error") is not None

    def append(self, index, response, error, elapsed):
        if type(index) is not int or index != self.count:
            raise ValueError("result order violated")
        if not _nonneg_finite(elapsed):
            raise ValueError("elapsed time must be finite and nonnegative")
        if (response is None) == (error is None):
            raise ValueError("exactly one of response or error is required")
        if response is not None and (
            not isinstance(response, dict) or not _valid_status_code(response.get("status_code"))
        ):
            raise ValueError("invalid response status")
        failed = self.failure({"response": response, "error": error})
        row_sha, item = self.plan.row(index)
        if response is not None:
            response = {"status_code": response["status_code"],
                        "body": redact_payload(response.get("body"), self.key),
                        "request_id": redact_payload(response.get("request_id"), self.key)}
        record = {"id": f"batch_req_{self.salt}_{index}",
                  "custom_id": redact_payload(item["custom_id"], self.key),
                  "response": response, "error": error, "elapsed_s": elapsed, "_failed": failed,
                  "_tensorfold": self.binding(index, row_sha)}
        record["_sha256"] = digest(record)
        raw = dumps(record) + b"\n"
        if len(raw) > self.max_line:
            raise ValueError("serialized result exceeds limit")
        self.file.write(raw)
        self.file.flush()
        os.fsync(self.file.fileno())
        self.count += 1
        self.failed += failed

    def close(self):
        self.file.close()
