
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

DAY = 86400.0


def _number(value: object) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _safe_file(path: Path, parent: Path) -> bool:
    try:
        return not path.is_symlink() and path.resolve().is_relative_to(parent.resolve()) and path.is_file()
    except (OSError, ValueError, RuntimeError):
        return False


@dataclass(frozen=True)
class Kind:
    id: str
    label: str
    file: str
    table: str
    column: str            # the time a row is judged by
    keep: str = ""         # rows never removed (a running Bench run)


KINDS = (
    Kind("bench", "Bench runs", "bench.sqlite", "runs", "created", "status = 'running'"),
    Kind("conversations", "Conversations", "chat.sqlite", "conversations", "updated"),   # pinned rows kept
    Kind("usage", "Usage history", "usage.sqlite", "usage", "hour"),
    Kind("history", "Monitor readings (8 h)", "history.sqlite", "history", "t"),
)
BY_ID = {k.id: k for k in KINDS}


def _connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=10)
    db.execute("pragma foreign_keys = on")         # a run's results go with it
    return db


def _where(k: Kind, cutoff: float | None) -> tuple[str, tuple]:
    parts, args = [], []
    if cutoff is not None:
        parts.append(f"{k.column} < ?")
        args.append(cutoff)
    if k.keep:
        parts.append(f"not ({k.keep})")
    return (" where " + " and ".join(parts)) if parts else "", tuple(args)


def summary(conf: Path) -> list[dict]:
    out = []
    for k in KINDS:
        p = conf / k.file
        row = {"id": k.id, "label": k.label, "bytes": 0, "count": 0, "oldest": None}
        if _safe_file(p, conf):
            try:
                files = [p, p.with_name(p.name + "-wal"), p.with_name(p.name + "-shm")]
                sizes = [f.stat().st_size for f in files if _safe_file(f, conf)]
                row["bytes"] = sum(s for s in sizes if _number(s) and s >= 0)
                with _connect(p) as db:
                    n, oldest = db.execute(f"select count(*), min({k.column}) from {k.table}").fetchone()
                if isinstance(n, int) and not isinstance(n, bool) and n >= 0:
                    row["count"] = n
                if _number(oldest) and oldest >= 0:
                    row["oldest"] = oldest
            except (sqlite3.Error, OSError):
                pass
        out.append(row)
    return out


def clean(conf: Path, kind: str, older_than_days: float | None, *, dry_run: bool, now: float | None = None) -> dict:
    """Remove (or count, on a dry run) the rows of ``kind`` older than the days given, or all of them."""

    k = BY_ID.get(kind) if isinstance(kind, str) else None
    if k is None:
        raise ValueError(f"unknown kind {kind!r}; one of {', '.join(BY_ID)}")
    if older_than_days is not None:
        try:
            valid = _number(older_than_days) and older_than_days > 0 and _number(older_than_days * DAY)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("older_than_days must be positive and finite in seconds, or null for everything")
    if type(dry_run) is not bool or (now is not None and (not _number(now) or now < 0)):
        raise ValueError("invalid cleanup options")
    cutoff = None if older_than_days is None else (time.time() if now is None else now) - older_than_days * DAY
    if cutoff is not None and not _number(cutoff):
        raise ValueError("cleanup cutoff must be finite")
    p = conf / k.file
    if not p.exists():
        return {"kind": kind, "matched": 0, "removed": 0, "dry_run": dry_run}
    if not _safe_file(p, conf):
        raise ValueError("store path must be a regular file in the settings directory")
    where, args = _where(k, cutoff)
    with _connect(p) as db:
        if k.id == "bench" and not dry_run:
            db.execute("begin immediate")
        if k.id == "conversations":
            # The deleting statement sees the current age and pin, including updates from another connection.
            db.create_function("tf_pinned", 1, _pinned)
            where += (" and " if where else " where ") + "not tf_pinned(doc)"
            if not dry_run:
                removed = db.execute(f"delete from conversations{where}", args).rowcount
                n = removed
            else:
                n = db.execute(f"select count(*) from conversations{where}", args).fetchone()[0]
                removed = 0
            series_removed = 0
        else:
            n = db.execute(f"select count(*) from {k.table}{where}", args).fetchone()[0]
            removed = series_removed = 0
            if not dry_run and (n or (k.id == "bench" and cutoff is None)):
                if k.id == "bench":
                    ids = None if cutoff is None else {r[0] for r in db.execute(f"select id from runs{where}", args)}
                    removed = db.execute(f"delete from runs{where}", args).rowcount
                    series_removed = _drop_empty_series(db, ids)
                else:
                    removed = db.execute(f"delete from {k.table}{where}", args).rowcount
            if not dry_run and k.id == "usage" and cutoff is None:
                db.execute("delete from state")    # the baseline goes too: the next reading starts afresh
    if removed or series_removed:
        with sqlite3.connect(p, timeout=10) as db:
            db.execute("vacuum")                   # give the space back
    return {"kind": kind, "matched": n, "removed": removed, "dry_run": dry_run}


def _pinned(doc: str) -> bool:
    value = _saved_document(doc)
    if value is None or type(value.get("pinned", False)) is not bool:
        return True
    return value.get("pinned", False)


_MAX_JSON_DEPTH = 128


def _saved_document(raw: object) -> dict | None:
    try:
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode(json.detect_encoding(raw), "surrogatepass")
        if not isinstance(raw, str):
            return None
        depth, quoted, escaped = 0, False, False
        for char in raw:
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
                    return None
            elif char in "]}":
                depth -= 1
        doc = json.loads(raw)
        return doc if isinstance(doc, dict) else None
    except (ValueError, TypeError, UnicodeError):
        return None


def _drop_empty_series(db: sqlite3.Connection, deleted_ids: set[str] | None) -> int:
    """Remove finished comparisons with no retained runs, limited to affected comparisons for age cleanup."""

    try:
        rows = db.execute("select id, doc from series").fetchall()
    except sqlite3.Error:
        return 0
    retained_ids = {r[0] for r in db.execute("select id from runs")}
    removed = 0
    for sid, raw in rows:
        doc = _saved_document(raw)
        if doc is None or not isinstance(doc.get("runs"), list):
            continue
        if any(r is not None and (not isinstance(r, str) or not r) for r in doc["runs"]):
            continue
        runs = [r for r in doc["runs"] if r]
        if not runs or doc.get("status") == "running":
            continue
        if deleted_ids is not None and deleted_ids.isdisjoint(runs):
            continue
        if retained_ids.isdisjoint(runs):
            removed += db.execute("delete from series where id = ?", (sid,)).rowcount
    return removed


# Models in the Hugging Face cache.

def models(cache: Path, catalog_ids: set[str]) -> list[dict]:
    """The catalog's models in the cache, with their size on disk as huggingface_hub counts it."""

    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir(cache)
    except Exception:  # noqa: BLE001 - no cache yet, or one the library cannot read
        return []
    out = []
    repos = getattr(info, "repos", ())
    if not isinstance(repos, (list, tuple, set, frozenset)):
        return []
    for r in repos:
        repo = getattr(r, "repo_id", None)
        size, used = getattr(r, "size_on_disk", None), getattr(r, "last_accessed", None)
        if (getattr(r, "repo_type", None) != "model" or not isinstance(repo, str) or repo not in catalog_ids
                or not _number(size) or size < 0):
            continue
        out.append({"repo": repo, "bytes": int(size), "last_used": used if _number(used) and used >= 0 else None})
    return sorted(out, key=lambda m: -m["bytes"])


def remove_model(cache: Path, repo: str, *, dry_run: bool) -> dict:
    from huggingface_hub import scan_cache_dir

    if not isinstance(repo, str) or type(dry_run) is not bool:
        raise ValueError("invalid model removal options")
    info = scan_cache_dir(cache)
    found = next((r for r in info.repos if getattr(r, "repo_type", None) == "model"
                  and getattr(r, "repo_id", None) == repo), None)
    if found is None:
        raise KeyError(repo)
    plan = info.delete_revisions(*[rev.commit_hash for rev in found.revisions])
    # the library finds revisions by commit hash across the whole cache: a fork or a copy sharing one would go too
    own = Path(found.repo_path).resolve()
    if own == cache.resolve() or not own.is_relative_to(cache.resolve()):
        raise ValueError("model path must stay inside the cache")
    stray = [str(x) for x in (*getattr(plan, "repos", ()), *getattr(plan, "snapshots", ()), *getattr(plan, "refs", ()))
             if not Path(x).resolve().is_relative_to(own)]
    covered = any(Path(x).resolve().is_relative_to(own) for x in (*getattr(plan, "repos", ()),
                                                                   *getattr(plan, "snapshots", ())))
    if not covered:
        stray = stray or [f"no file of {repo} itself"]
    if stray:
        raise RuntimeError(f"removing {repo} would also touch {stray[0]} (another model sharing a revision); "
                           "nothing was removed")
    size = plan.expected_freed_size
    if not _number(size) or size < 0:
        raise ValueError("model removal size must be finite and non-negative")
    freed = int(size)
    if not dry_run:
        plan.execute()
    return {"repo": repo, "freed": freed, "dry_run": dry_run}
