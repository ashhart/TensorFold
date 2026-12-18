"""Figures kept by the server for a few hours, so Monitor draws its charts as soon as a page opens."""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

EVERY_S = 5.0
KEEP_S = 8 * 3600.0
FIELDS = ("decode_tps", "prefill_tps", "connections", "kv_fill", "engine_bytes", "available_bytes")


_MAX_JSON_DEPTH = 128


def _check_json_depth(text: str) -> None:
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > _MAX_JSON_DEPTH:
                raise ValueError("JSON nesting exceeds 128 levels")
        elif char in "]}":
            depth -= 1


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _reading(info: object) -> dict:
    if isinstance(info, (str, bytes, bytearray)):
        try:
            if not isinstance(info, str):
                info = info.decode(json.detect_encoding(info), "surrogatepass")
            _check_json_depth(info)
            info = json.loads(info)
        except (ValueError, TypeError, UnicodeError):
            return {}
    return info if isinstance(info, dict) else {}


def _field(key: str, value: object) -> float | None:
    number = _number(value)
    if number is None or number < 0:
        return None
    if key == "kv_fill" and number > 1:
        return None
    if key == "connections" and not number.is_integer():
        return None
    return number


def row_of(info: dict) -> dict:
    """The figures of one reading; None where the engine is down or did not report them."""

    info = _reading(info)
    if info.get("status") != "running":
        return dict.fromkeys(FIELDS)
    mem = info.get("memory") if isinstance(info.get("memory"), dict) else {}
    mm = info.get("machine_memory") if isinstance(info.get("machine_memory"), dict) else {}
    engine = next((mem[k] for k in ("active", "footprint") if _field("engine_bytes", mem.get(k)) is not None), None)
    values = {"decode_tps": info.get("decode_tps"), "prefill_tps": info.get("prefill_tps"),
            "connections": info.get("connections"), "kv_fill": info.get("kv_fill"),
            "engine_bytes": engine if engine is not None else mm.get("engine"),
            "available_bytes": mm.get("available")}
    return {key: _field(key, value) for key, value in values.items()}


class History:
    def __init__(self, path: Path, read: Callable[[], dict], every: float = EVERY_S, keep: float = KEEP_S,
                 then: Callable[[dict], None] | None = None) -> None:
        if any(_number(x) is None or x <= 0 for x in (every, keep)):
            raise ValueError("history intervals must be finite and positive")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.read, self.every, self.keep, self.then = path, read, every, keep, then
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            self._initialize()
        except sqlite3.DatabaseError as exc:
            if getattr(exc, "sqlite_errorcode", None) not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                raise
            backup = path.with_name(path.name + ".corrupt-" + uuid.uuid4().hex)
            path.replace(backup)
            for suffix in ("-wal", "-shm"):
                sidecar = path.with_name(path.name + suffix)
                if sidecar.exists():
                    sidecar.replace(backup.with_name(backup.name + suffix))
            self._initialize()

    def _initialize(self) -> None:
        with contextlib.closing(self._db()) as db, db:
            db.execute(f"create table if not exists history (t real primary key, {', '.join(f + ' real' for f in FIELDS)})")
            if db.execute("pragma quick_check").fetchone()[0] != "ok":
                error = sqlite3.DatabaseError("history database is corrupt")
                error.sqlite_errorcode = sqlite3.SQLITE_CORRUPT
                raise error

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, info: dict, t: float | None = None) -> None:
        r = row_of(info)
        t = _number(time.time() if t is None else t)
        if t is None or t < 0:
            raise ValueError("history timestamp must be finite and non-negative")
        with self._db() as db:
            db.execute(f"insert or replace into history (t, {', '.join(FIELDS)}) values (?{', ?' * len(FIELDS)})",
                       (t, *(r[f] for f in FIELDS)))
            db.execute("delete from history where t < ?", (t - self.keep,))

    def since(self, seconds: float) -> dict:
        """Columns for a chart: the times, then each figure, oldest first; `every` lets the page see gaps."""

        if _number(seconds) is None or seconds < 0:
            raise ValueError("history window must be finite and non-negative")
        start = time.time() - seconds
        with self._db() as db:
            rows = db.execute(f"select t, {', '.join(FIELDS)} from history where t >= ? order by t", (start,)).fetchall()
        rows = [(t, *(_field(f, v) for f, v in zip(FIELDS, values, strict=True)))
                for t, *values in rows if _number(t) is not None and t >= 0]
        cols = list(zip(*rows, strict=True)) if rows else [()] * (len(FIELDS) + 1)
        return {"every": self.every, "from": start, "t": list(cols[0]),
                **{f: list(cols[i + 1]) for i, f in enumerate(FIELDS)}}

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            with contextlib.suppress(Exception):       # a missed reading leaves a gap in the chart
                info = self.read()
                self.add(info)
                if self.then:
                    self.then(info)                    # the same reading feeds the usage history

    def start(self) -> None:
        if self._thread is not None and self._stop.is_set():
            self._thread.join()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="history", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
