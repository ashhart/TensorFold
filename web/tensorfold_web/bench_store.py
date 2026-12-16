"""Bench store."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from pathlib import Path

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


def _document(text: str) -> dict:
    _check_json_depth(text)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise TypeError("saved receipt must be an object")
    return value


def _number(value: object) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _result(text: str) -> dict:
    row = _document(text)
    if not all(isinstance(row.get(k), str) for k in ("suite", "prompt")) or type(row.get("draft")) is not bool:
        raise ValueError("saved result needs a suite, prompt and draft flag")
    metrics = row.get("m")
    if row.get("error") and metrics is None:
        return row
    if not isinstance(metrics, dict):
        raise TypeError("saved metrics must be an object")
    runtime = metrics.get("runtime")
    if runtime is not None and not isinstance(runtime, dict):
        raise ValueError("saved runtime must be an object")
    for key in ("tps", "tokens", "ttft", "ttft_answer", "prefill_s", "gap_p50", "gap_p95"):
        value = metrics.get(key)
        if value is not None and (not _number(value) or value < 0 or
                                  (key == "tokens" and not isinstance(value, int))):
            raise ValueError("invalid saved result number")
    acceptance = (runtime or {}).get("acceptance_rate")
    if acceptance is not None and (not _number(acceptance) or not 0 <= acceptance <= 1):
        raise ValueError("invalid saved acceptance rate")
    if row.get("same") is not None and type(row["same"]) is not bool:
        raise ValueError("invalid saved exactness flag")
    return row


def _run(text: str) -> dict:
    run = _document(text)
    summary = run.get("summary")
    if summary is None:
        return run
    if not isinstance(summary, dict):
        raise TypeError("saved summary must be an object")
    overall, suites = summary.get("overall", {}), summary.get("suites", {})
    if not isinstance(overall, dict):
        raise TypeError("saved overall summary must be an object")
    blocks = [overall, *(v for v in suites.values() if isinstance(v, dict))] if isinstance(suites, dict) else [overall]
    for block in blocks:
        for key in ("tps", "tps_paired", "tps_no_drafts", "gain", "gain_pairs", "tokens", "ttft", "checked", "exact"):
            value = block.get(key)
            count = key in ("gain_pairs", "tokens", "checked", "exact")
            if value is not None and (not _number(value) or (key != "gain" and value < 0) or
                                      (count and not isinstance(value, int))):
                raise ValueError("invalid saved summary number")
    return run


class Store:
    """Runs and their results in one SQLite file; a run's receipt is built from both."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        with self._db() as db:
            db.executescript("""
                create table if not exists runs (id text primary key, created real not null, finished real,
                    mode text not null, status text not null, model text, doc text not null);
                create table if not exists results (run_id text not null references runs(id) on delete cascade,
                    seq integer not null, suite text not null, prompt text not null, draft integer not null,
                    doc text not null, primary key (run_id, seq));
            """)
            # a TensorFold Web stopped mid-run leaves it running in the file: it is not anymore
            for rid, doc in db.execute("select id, doc from runs where status='running'").fetchall():
                try:
                    run = {**_run(doc), "status": "interrupted", "progress": None}
                except (ValueError, TypeError):
                    continue
                db.execute("update runs set status='interrupted', doc=? where id=?", (json.dumps(run), rid))

            self._update_legacy_speeds(db)

    @staticmethod
    def _update_legacy_speeds(db: sqlite3.Connection) -> None:
        """Recover draft speed comparisons from the prompt rows in older quick and profile receipts."""
        from .bench_sampling import summarize

        query = "select id, doc from runs where mode in ('quick','profile')"
        for rid, saved in db.execute(query).fetchall():
            try:
                run = _run(saved)
                summary = run.get("summary")
                if not isinstance(summary, dict) or not isinstance(summary.get("overall"), dict):
                    continue
                if "gain_pairs" in summary["overall"]:
                    continue
                rows = [_result(doc) for (doc,) in db.execute(
                    "select doc from results where run_id=? order by seq", (rid,))]
                fresh = summarize(rows)
            except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
                continue
            blocks = [(summary["overall"], fresh["overall"])]
            suites = summary.get("suites")
            for suite, block in (suites if isinstance(suites, dict) else {}).items():
                if isinstance(block, dict):
                    blocks.append((block, fresh["suites"].get(suite, {})))
            for block, source in blocks:
                for key in ("tps_paired", "tps_no_drafts", "gain", "gain_pairs"):
                    block[key] = source.get(key, 0 if key == "gain_pairs" else None)
            db.execute("update runs set doc=? where id=? and doc=?", (json.dumps(run), rid, saved))

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("pragma foreign_keys = on")
        return db

    def save_run(self, run: dict) -> None:
        with self._lock, self._db() as db:
            db.execute("insert into runs (id, created, finished, mode, status, model, doc) values (?,?,?,?,?,?,?) "
                       "on conflict(id) do update set finished=excluded.finished, status=excluded.status, "
                       "doc=excluded.doc",
                       (run["id"], run["created"], run.get("finished"), run["mode"], run["status"], run.get("model"),
                        json.dumps(run)))

    def add_result(self, run_id: str, seq: int, r: dict) -> None:
        with self._lock, self._db() as db:
            db.execute("insert into results values (?,?,?,?,?,?)",
                       (run_id, seq, r["suite"], r["prompt"], 1 if r["draft"] else 0, json.dumps(r)))

    def run(self, run_id: str) -> dict | None:
        with self._db() as db:
            row = db.execute("select doc from runs where id=?", (run_id,)).fetchone()
            if not row:
                return None
            try:
                run = _run(row[0])
                results = [_result(d) for (d,) in db.execute(
                    "select doc from results where run_id=? order by seq", (run_id,))]
            except (ValueError, TypeError):
                return None
        return {**run, "results": results}

    def runs(self, limit: int = 50) -> list[dict]:
        with self._db() as db:
            rows = db.execute("select doc from runs order by created desc limit ?", (limit,)).fetchall()
        out = []
        for (d,) in rows:
            try:
                run = _run(d)
            except (ValueError, TypeError):
                continue
            out.append({k: run.get(k) for k in ("id", "created", "finished", "mode", "status", "model", "engine",
                                                "summary", "error")})
            if isinstance(run.get("kl"), dict) and run["kl"]:
                out[-1]["kl"] = {"mean_kl": run["kl"].get("mean_kl")}     # the list's figure for a KL run
        return out

    def delete(self, run_id: str) -> bool:
        with self._lock, self._db() as db:
            return db.execute("delete from runs where id=?", (run_id,)).rowcount > 0
