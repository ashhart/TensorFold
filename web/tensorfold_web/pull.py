"""Download checkpoints into the Hugging Face cache with progress the page can follow."""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

MARGIN_BYTES = 2 * 1024**3        # left free beside a download: TensorFold Web's own files, the engine's log, a copy


@dataclass
class Progress:
    repo: str
    state: str = "idle"          # "idle", "running", "done", "failed", "cancelled"
    done_bytes: int = 0
    total_bytes: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    path: str | None = None
    revision: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fraction"] = min(1.0, self.done_bytes / self.total_bytes) if self.total_bytes else 0.0
        return d


class NoRoom(RuntimeError):
    """The disk cannot hold the download."""


class SnapshotUnavailable(RuntimeError):
    """The hub did not resolve one immutable snapshot with complete file sizes."""


def repo_id(value: object) -> str:
    """The native engine's owner/name rule, before a repository reaches a cache path."""

    if not isinstance(value, str) or len(value) > 193:
        raise ValueError("repo must be owner/name with valid repository components")
    parts = value.split("/")
    part = r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?"
    if len(parts) != 2 or any(not re.fullmatch(part, p) or "--" in p or ".." in p for p in parts):
        raise ValueError("repo must be owner/name with valid repository components")
    return value


def _snapshot(repo: str) -> tuple[str, int]:
    """Resolve the commit SHA and total bytes; files_metadata=True populates integer sizes on every sibling, fail-closed."""

    from huggingface_hub import HfApi

    try:
        info = HfApi().model_info(repo, files_metadata=True, timeout=15.0)
        if not isinstance(info.sha, str) or not re.fullmatch(r"[0-9a-f]{40}", info.sha):
            raise ValueError("no resolved commit")
        sizes = [s.size for s in info.siblings or []]
        if not sizes or any(type(n) is not int or n < 0 for n in sizes):
            raise ValueError("incomplete file sizes")
        return info.sha, sum(sizes)
    except Exception as exc:
        raise SnapshotUnavailable("could not resolve the checkpoint revision and its file sizes; retry later") from exc


def cache_root() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def blobs_dir(repo: str) -> Path:
    valid = repo_id(repo)
    return cache_root() / f"models--{valid.replace('/', '--')}" / "blobs"


def bytes_on_disk(repo: str) -> int:
    """Bytes of the repository's blobs in the cache, counting partial downloads."""

    d = blobs_dir(repo)
    if not d.is_dir():
        return 0
    total = 0
    for p in d.iterdir():
        try:
            total += p.stat().st_size
        except OSError:
            continue
    return total


def free_bytes() -> int:
    """Free space where the cache lives, or where it will (its nearest existing parent before the first download)."""

    p = cache_root()
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(p).free


def command(repo: str, revision: str) -> list[str]:
    """The download as its own process: the hub library in this interpreter, the path printed at the end."""

    repo_id(repo)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("download revision must be a resolved commit")
    return [sys.executable, "-c",
            ("import sys; from huggingface_hub import snapshot_download; "
             "print(snapshot_download(sys.argv[1], revision=sys.argv[2]))"), repo, revision]


def _gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


class Downloads:
    def __init__(self) -> None:
        self.jobs: dict[str, Progress] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._epochs: dict[str, int] = {}
        self._lock = threading.Lock()

    def get(self, repo: str) -> Progress:
        repo_id(repo)
        with self._lock:
            job = self.jobs.get(repo) or Progress(repo)        # a status read adds no job to the list
        if job.state != "running":
            job.done_bytes = bytes_on_disk(repo)
        return job

    def list(self) -> list[dict]:
        with self._lock:
            jobs = list(self.jobs.values())
        return [j.to_dict() for j in jobs]

    def running_or_epoch(self, repo: str) -> tuple[Progress | None, int]:
        """Return the active job (if running) and the repo's attempt epoch under one lock."""

        repo_id(repo)
        with self._lock:
            old = self.jobs.get(repo)
            active = old if old is not None and old.state == "running" else None
            return active, self._epochs.get(repo, 0)

    def resolve(self, repo: str) -> tuple[str, int]:
        """The revision and size a start pins: the hub round-trip, which callers make outside the engine gate."""

        return _snapshot(repo_id(repo))

    def start(self, repo: str, *, resolved: tuple[str, int], total_bytes: int | None = None,
              expected_epoch: int | None = None) -> Progress:
        """Start one job for ``repo`` from a pre-resolved ``(revision, size)``; a running job wins and discards ``resolved``."""

        repo_id(repo)
        revision, measured = resolved
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("download revision must be a resolved commit")
        if type(measured) is not int or measured < 0:
            raise ValueError("resolved download size must be a non-negative integer")
        total_bytes = max(int(total_bytes or 0), measured)
        with self._lock:
            old = self.jobs.get(repo)
            if old is not None and old.state == "running":
                # An active download for this repo always wins over a concurrent caller's newly resolved snapshot.
                return old
            if expected_epoch is not None and self._epochs.get(repo, 0) != expected_epoch:
                raise SnapshotUnavailable("download state changed while resolving the checkpoint; retry")
            # each attempt its own record: a stopped attempt's worker, finishing late, writes only to its own
            job = Progress(repo, revision=revision)
            on_disk = bytes_on_disk(repo)
            need, free = max(0, total_bytes - on_disk) + MARGIN_BYTES, free_bytes()
            if free < need:
                raise NoRoom(f"not enough room on disk: this download needs {_gb(need)} more "
                             f"(a {_gb(MARGIN_BYTES)} margin included) and {_gb(free)} are free")
            self._epochs[repo] = self._epochs.get(repo, 0) + 1
            self.jobs[repo] = job
            job.state, job.error, job.started_at, job.finished_at = "running", None, time.time(), None
            job.total_bytes, job.done_bytes = int(total_bytes or 0), on_disk
            env = {**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
            try:
                proc = subprocess.Popen(command(repo, revision), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                        env=env, start_new_session=True)
            except OSError as exc:
                job.state, job.error, job.finished_at = "failed", str(exc)[:300], time.time()
                return job
            self._procs[repo] = proc
        threading.Thread(target=self._run, args=(job, proc), name=f"pull-{repo}", daemon=True).start()
        threading.Thread(target=self._watch, args=(job,), name=f"pull-watch-{repo}", daemon=True).start()
        return job

    def cancel(self, repo: str) -> bool:
        """Ends a running download; what reached the disk stays, and the next start resumes it."""

        repo_id(repo)
        with self._lock:
            job, proc = self.jobs.get(repo), self._procs.get(repo)
            if job is None or job.state != "running" or proc is None:
                return False
            job.state, job.error = "cancelled", None
            self._epochs[repo] = self._epochs.get(repo, 0) + 1
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5)
        return True

    def _run(self, job: Progress, proc: subprocess.Popen) -> None:
        try:
            out, err = proc.communicate()
            if job.state == "cancelled":
                return
            if proc.returncode == 0:
                said = [x for x in (out or "").strip().splitlines() if x.strip()]
                job.path, job.state = (said[-1].strip() if said else None), "done"
                job.done_bytes = max(job.done_bytes, bytes_on_disk(job.repo))
                if not job.total_bytes:
                    job.total_bytes = job.done_bytes
            else:
                said = [x for x in (err or out or "").strip().splitlines() if x.strip()]
                job.state = "failed"
                job.error = (said[-1].strip() if said else f"exit code {proc.returncode}")[:300]
        finally:
            job.finished_at = time.time()
            with self._lock:
                if self._procs.get(job.repo) is proc:
                    del self._procs[job.repo]

    def _watch(self, job: Progress) -> None:
        while job.state == "running":
            job.done_bytes = bytes_on_disk(job.repo)
            time.sleep(1.0)
