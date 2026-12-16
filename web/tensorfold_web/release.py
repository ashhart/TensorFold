"""An opt-in notice when GitHub lists a TensorFold engine release newer than the one this machine runs."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable

RELEASES_URL = "https://api.github.com/repos/ashhart/TensorFold/releases"
EVERY_S = 6 * 3600
TIMEOUT_S = 10.0


def numbers(version: str | None) -> tuple[int, ...] | None:
    """The leading release numbers of a version such as `v1.4.2` or `1.4.2 (Python)`, or None."""

    found = re.match(r"\s*v?(\d+(?:\.\d+)*)", version or "")
    if not found:
        return None
    components = found.group(1).split(".")
    if any(len(x) > 64 for x in components):
        return None
    parts = [int(x) for x in components]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def newest(releases: object) -> dict | None:
    """The highest published engine release (`v*`, not draft or prerelease; the Mac app's `app-v*` skipped)."""

    best: tuple[tuple[int, ...], dict] | None = None
    for r in releases if isinstance(releases, list) else []:
        tag = r.get("tag_name") if isinstance(r, dict) else None
        if not isinstance(tag, str) or not tag.startswith("v") or r.get("draft") or r.get("prerelease"):
            continue
        n = numbers(tag)
        if n is not None and (best is None or n > best[0]):
            url = r.get("html_url")
            if not isinstance(url, str) or not url.startswith("https://github.com/"):
                url = f"https://github.com/ashhart/TensorFold/releases/tag/{tag}"
            best = (n, {"tag": tag, "url": url})
    return best[1] if best else None


def fetch() -> object:
    """The releases list from GitHub's public API, without a token."""

    import httpx

    r = httpx.get(RELEASES_URL, params={"per_page": 30}, timeout=TIMEOUT_S, follow_redirects=True,
                  headers={"Accept": "application/vnd.github+json", "User-Agent": "tensorfold-web"})
    r.raise_for_status()
    return r.json()


class Notice:
    """The newest release, read in the background at most once per interval; a failure shows nothing."""

    def __init__(self, enabled: Callable[[], bool], *, get: Callable[[], object] | None = None, every: float = EVERY_S,
                 clock: Callable[[], float] = time.time, background: bool = True):
        self.enabled, self.get, self.every, self.clock, self.background = enabled, get, every, clock, background
        self.latest: dict | None = None
        self.checked_at: float | None = None
        self.tried_at: float | None = None
        self.lock = threading.Lock()

    def refresh(self) -> None:
        """Ask GitHub now; on any failure the previous answer is dropped and the next interval asks again."""

        try:
            found = newest((self.get or fetch)())
        except Exception:  # noqa: BLE001 - offline, refused, rate-limited or malformed: no notice
            found = None
        with self.lock:
            self.latest = found
            self.checked_at = self.clock() if found else None

    def kick(self) -> None:
        """Start a check when the switches are on and the last one is older than the interval; never waits."""

        if not self.enabled():
            return
        with self.lock:
            now = self.clock()
            if self.tried_at is not None and now - self.tried_at < self.every:
                return
            self.tried_at = now
        if self.background:
            threading.Thread(target=self.refresh, name="release-notice", daemon=True).start()
        else:
            self.refresh()

    def view(self, running: str | None) -> dict | None:
        """`{running, latest, url, checked_at}` when a newer release is known, else None."""

        if not self.enabled():
            return None
        self.kick()
        with self.lock:
            latest, checked = self.latest, self.checked_at
        have, want = numbers(running), numbers(latest["tag"]) if latest else None
        prerelease = bool(re.match(r"\s*v?\d+(?:\.\d+)*-", running or ""))
        if not latest or have is None or want is None or want < have or (want == have and not prerelease):
            return None
        shown = running.strip() if running else ""
        return {"running": shown if shown.startswith("v") else f"v{shown}", "latest": latest["tag"],
                "url": latest["url"], "checked_at": checked}
