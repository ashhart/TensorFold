"""Zero-touch autonomous Myelin Hive daemon: startup sync, bounded thermal-budget 0-ULP activation, and idle publish."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from .myelin_hive import MyelinHive


class HiveDaemon:
    """Background coordinator that keeps a TensorFold node synchronized with the Global Myelin Hive while idle."""

    def __init__(self, hive: MyelinHive) -> None:
        self._hive = hive
        self._tick_lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._ticks = 0
        self._last_tick_ts = 0
        self._last_sync_ts = 0
        self._auto_activated = 0
        self._auto_published = 0
        self._budget_throttled = False
        self._last_error = ""
        self._last_model_key = ""
        self._attempted: set[tuple[str, str]] = set()
        self._published: set[tuple[str, int, str]] = set()
        self._budget_window: list[tuple[float, float]] = []

    def start(self) -> None:
        with self._hive._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="myelin-hive-daemon", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)

    def wake(self) -> None:
        self._wake.set()

    def _budget_used_ms(self, now: float) -> float:
        self._budget_window = [(t, ms) for t, ms in self._budget_window if now - t < 60.0]
        return sum(ms for _, ms in self._budget_window)

    def snapshot_locked(self, cfg: dict[str, Any]) -> dict[str, Any]:
        return {
            "running": bool(self._thread is not None and self._thread.is_alive()),
            "ticks": self._ticks,
            "last_tick_ts": self._last_tick_ts,
            "last_sync_ts": self._last_sync_ts,
            "auto_activated": self._auto_activated,
            "auto_published": self._auto_published,
            "budget_used_ms_last_60s": round(self._budget_used_ms(time.monotonic()), 2),
            "budget_cap_ms_per_min": float(cfg.get("thermal_budget_ms_per_min", 5000.0)),
            "budget_throttled": self._budget_throttled,
            "last_error": self._last_error,
            "last_model_key": self._last_model_key,
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            on = self._hive.enabled()
            with self._hive._lock:
                active = on and bool(self._hive._config.get("auto_pull") or self._hive._config.get("auto_publish"))
                cadence = float(self._hive._config.get("idle_cadence_s", 30.0))
            if not active:
                self._wake.wait(timeout=2.0)
                self._wake.clear()
                continue
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - keep daemon resilient
                with self._hive._lock:
                    self._last_error = str(exc)[:200]
            self._wake.wait(timeout=cadence)
            self._wake.clear()

    def _is_engine_idle(self, client: httpx.Client, root: str) -> bool:
        """Idle only when /v1/load shows `running` and `waiting` present and zero; an error or a gap is busy."""
        from .myelin_synth import load_is_idle

        try:
            r = client.get(f"{root}/v1/load", headers=self._hive._engine_headers(), timeout=3.0)
            return r.status_code == 200 and load_is_idle(r.json())
        except (httpx.HTTPError, ValueError):
            return False

    def tick(self, *, force_sync: bool = False) -> dict[str, Any]:
        """Executes one startup/idle Hive cycle with strict rolling thermal budget."""
        with self._tick_lock:
            return self._tick_serialized(force_sync=force_sync)

    def _tick_serialized(self, *, force_sync: bool = False) -> dict[str, Any]:
        from .myelin_hive import OFF, normalize_backend, normalize_chip, proof_gain, target_matches_live

        if not self._hive.enabled():
            return {"ok": False, "error": OFF}
        now_s = time.monotonic()
        now_ms = int(time.time() * 1000)
        root = self._hive._engine_root().rstrip("/")
        with self._hive._lock:
            cfg = dict(self._hive._config)
        try:
            with httpx.Client(trust_env=False, timeout=4.0) as client:
                sr = client.get(f"{root}/v1/myelin/status", headers=self._hive._engine_headers())
                if sr.status_code != 200:
                    return {"ok": True, "skipped": "engine_unavailable"}
                live = sr.json()
                if not isinstance(live, dict):
                    return {"ok": True, "skipped": "engine_unavailable"}
                live = self._hive._attach_graph_model_type(live, client)
                idle = self._is_engine_idle(client, root)
        except (httpx.HTTPError, ValueError):     # a status that is not JSON is no engine's answer
            return {"ok": True, "skipped": "engine_unavailable"}

        live_chip = normalize_chip(str(live.get("chip") or ""))
        live_backend = normalize_backend(
            str(live.get("backend") or ("metal" if "apple" in live_chip else "cuda" if "nvidia" in live_chip else ""))
        )
        live_arch = live.get("arch") or live.get("model_type") or live.get("model") or ""
        model_key = (
            f"{live_chip}|{live_backend}|{live_arch}|"
            f"{len(live.get('shapes') or [])}|{len(live.get('open_kernels') or [])}"
        )
        synced = None
        activated: list[str] = []
        published: list[str] = []
        throttled = False

        if cfg.get("auto_pull") or force_sync:
            synced = self._hive.sync_fleet_and_registry(live_chip or None, live_backend or None)
            with self._hive._lock:
                self._last_sync_ts = now_ms

        if cfg.get("auto_pull") and cfg.get("auto_activate_verified") and idle:
            budget_cap = float(cfg.get("thermal_budget_ms_per_min", 5000.0))
            with self._hive._lock:
                candidates = list(self._hive._genomes.values())
            candidates.sort(key=lambda g: proof_gain(g) or 0.0, reverse=True)
            for g in candidates:
                gid = str(g.get("genome_id") or "")
                if not gid or target_matches_live(g, live) is None:
                    continue
                with self._hive._lock:
                    if (model_key, gid) in self._attempted:
                        continue
                    used = self._budget_used_ms(time.monotonic())
                    if used >= budget_cap:
                        throttled = True
                        break
                    self._attempted.add((model_key, gid))
                res = self._hive.verify_and_activate(gid, require_idle=True)
                if res.get("skipped") == "engine_busy":
                    with self._hive._lock:
                        self._attempted.discard((model_key, gid))
                    idle = False
                    break
                spent = float(((res.get("verification") or {}).get("total_ms")) or 0.0)
                with self._hive._lock:
                    self._budget_window.append((time.monotonic(), max(spent, 1.0)))
                if res.get("ok") and (res.get("verification") or {}).get("installed"):
                    activated.append(gid)

        if cfg.get("auto_publish") and idle:
            for s in live.get("shapes") or []:
                if (int(s.get("promotions", 0)) > 0 or s.get("custom")) and s.get("bit_exact"):
                    pk = ("matmul", int(s["id"]), str(s.get("active_dna") or s.get("promotions", 0)))
                    with self._hive._lock:
                        already = pk in self._published
                    if not already:
                        res = self._hive.publish_from_engine(shape_id=int(s["id"]))
                        if res.get("ok"):
                            with self._hive._lock:
                                self._published.add(pk)
                            published.append(str(res["genome_id"]))
            for o in live.get("open_kernels") or []:
                if o.get("evolved") and o.get("bit_exact"):
                    pk = ("open", int(o["id"]), str(o.get("active_label") or "evolved"))
                    with self._hive._lock:
                        already = pk in self._published
                    if not already:
                        res = self._hive.publish_from_engine(open_id=int(o["id"]))
                        if res.get("ok"):
                            with self._hive._lock:
                                self._published.add(pk)
                            published.append(str(res["genome_id"]))

        with self._hive._lock:
            self._ticks += 1
            self._last_tick_ts = now_ms
            self._last_model_key = model_key
            self._auto_activated += len(activated)
            self._auto_published += len(published)
            self._budget_throttled = throttled
            used_now = round(self._budget_used_ms(now_s), 2)
        return {
            "ok": True,
            "idle": idle,
            "chip": live_chip,
            "backend": live_backend,
            "synced": synced,
            "auto_activated": activated,
            "auto_published": published,
            "budget_throttled": throttled,
            "budget_used_ms": used_now,
        }
