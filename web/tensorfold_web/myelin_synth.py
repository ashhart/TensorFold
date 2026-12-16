"""Autonomous Metal 4 self-synthesizer: the running engine reads and rewrites its own hot GPU kernels while idle."""

from __future__ import annotations

import difflib
import ipaddress
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from .myelin_hive import registry_url_allowed

SYSTEM_PROMPT = (
    "You are TensorFold Myelin's autonomous Apple Silicon Metal 4 kernel engineer.\n"
    "You optimize live GPU Metal 4 kernels running on Apple Silicon (32-lane simdgroups, "
    "high-bandwidth unified memory, NAX tensor units, 32 KiB threadgroup memory).\n"
    "HARD RULES:\n"
    "1. Preserve the EXACT kernel entry point name, signature, and every [[buffer(N)]] binding.\n"
    "2. Preserve strict 0-ULP bit-exact output (exact FP32 accumulation order where group sums or bf16 rounding apply).\n"
    "3. Output ONLY a complete, self-contained, directly compilable Metal 4 source file.\n"
    "4. YOU CONTROL LAUNCH GEOMETRY: You may add top-level comment directives inside the Metal source:\n"
    "   // MYELIN_TG: <x>, <y>, <z>   (override threadsPerThreadgroup, e.g. 32, 64, 128, 256)\n"
    "   // MYELIN_TGEM: <bytes>       (override dynamic [[threadgroup(0)]] memory, multiple of 16, <= 32768)\n"
    "   Use this to tune occupancy, simdgroup count, and register pressure alongside code optimizations.\n"
    "5. Focus on real Apple Silicon GPU wins: tuning // MYELIN_TG:, vectorized loads/stores "
    "(bfloat4/half4/float4/uint4), loop unrolling, shrinking static TGEM, hoisting invariants, and ILP.\n"
    "6. Learn from any prior compiler errors, exactness failures, or speed regressions listed below — never repeat them.\n"
    "FORMAT YOUR RESPONSE EXACTLY AS:\n"
    "HYPOTHESIS: <one concise sentence describing your optimization>\n"
    "LABEL: <short_alnum_tag_max_20_chars>\n"
    "```metal\n<complete Metal 4 shader source>\n```"
)

_CODE_RE = re.compile(r"```(?:metal|cpp|c\+\+|c)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_HYP_RE = re.compile(r"^\s*HYPOTHESIS\s*:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
_LBL_RE = re.compile(r"^\s*LABEL\s*:\s*([A-Za-z0-9_.-]+)", re.MULTILINE | re.IGNORECASE)


@dataclass
class SynthConfig:
    enabled: bool = False
    target_kind: str = "auto"
    target_id: int = 0
    cadence_s: float = 6.0
    endpoint_url: str = ""
    model_name: str = ""
    api_key: str = ""
    max_tokens: int = 2400
    temperature: float = 0.25
    force_if_exact: bool = False


@dataclass
class SynthAttempt:
    iter: int
    ts: int
    target_kind: str
    target_id: int
    target_name: str
    model: str
    hypothesis: str
    label: str
    outcome: str
    installed: bool = False
    tx_id: int = 0
    compile_ms: float = 0.0
    total_ms: float = 0.0
    baseline_us: float = 0.0
    candidate_us: float = 0.0
    gain_pct: float = 0.0
    bit_exact: bool = False
    max_abs_err: float = 0.0
    cand_tgem: int = 0
    cand_occ: int = 0
    code_sha256: str = ""
    compiler_log: str = ""
    diff_preview: str = ""


def parse_synthesis_reply(text: str) -> tuple[str, str, str | None]:
    """Extracts (hypothesis, label, metal_source) from a synthesizer LLM completion."""
    hyp_m = _HYP_RE.search(text)
    lbl_m = _LBL_RE.search(text)
    code_m = _CODE_RE.search(text)
    hyp = hyp_m.group(1).strip()[:200] if hyp_m else "Synthesized Metal 4 micro-architecture variant"
    lbl_raw = lbl_m.group(1).strip() if lbl_m else "SYNTH"
    lbl = re.sub(r"[^A-Za-z0-9_.-]", "_", lbl_raw)[:24] or "SYNTH"
    src = code_m.group(1).strip() if code_m else None
    if src and not src.endswith("\n"):
        src += "\n"
    return hyp, lbl, src


def load_is_idle(data: object) -> bool:
    """The engine's /v1/load publishes `running` and `waiting`; idle needs both present and zero."""
    if not isinstance(data, dict):
        return False
    running, waiting = data.get("running"), data.get("waiting")
    if isinstance(running, bool) or isinstance(waiting, bool):
        return False
    return isinstance(running, int) and isinstance(waiting, int) and running == 0 and waiting == 0


def compact_diff(before: str, after: str, max_lines: int = 24) -> str:
    """Produces a short unified diff snippet for UI auditability."""
    diff = list(difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        fromfile="active.metal",
        tofile="candidate.metal",
        n=1,
        lineterm="",
    ))
    if len(diff) <= max_lines:
        return "\n".join(diff)
    return "\n".join(diff[:max_lines] + [f"... ({len(diff) - max_lines} more diff lines)"])


class SelfSynthesizer:
    """Asks a model for faster kernels while the engine is idle; the engine installs one only if its output bytes match."""

    def __init__(
        self,
        engine_root: Callable[[], str],
        engine_key: Callable[[], str | None],
        on_win: Callable[[str, int], None] | None = None,
        external_allowed: Callable[[], bool] = lambda: False,
        allowed_endpoint: Callable[[], str] = lambda: "",
    ) -> None:
        self._engine_root = engine_root
        self._engine_key = engine_key
        self._on_win = on_win
        self._external_allowed = external_allowed
        self._allowed_endpoint = allowed_endpoint
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._cfg = SynthConfig()
        self._attempts: deque[SynthAttempt] = deque(maxlen=40)
        self._iter = 0
        self._phase = "idle"
        self._live_target = ""
        self._live_hypothesis = ""
        self._last_error = ""
        self._busy = False
        self._stagnation: dict[tuple[str, int], int] = {}
        self._thread: threading.Thread | None = None

    def start_background(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="myelin-self-synth", daemon=True)
            self._thread.start()

    def stop_background(self) -> None:
        self._stop.set()
        self._wake.set()

    @staticmethod
    def _is_loopback_url(url: str) -> bool:
        if not url:
            return True
        host = urlsplit(url).hostname or ""
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def validate_endpoint(self, url: str) -> str:
        """Validates a synthesizer endpoint: empty/loopback stay local; external HTTPS needs Settings opt-in."""
        cleaned = url.strip().rstrip("/")
        if not cleaned:
            return ""
        if not registry_url_allowed(cleaned):
            raise ValueError("a synthesizer endpoint URL must be https://, http:// to loopback, or empty")
        if self._is_loopback_url(cleaned):
            return cleaned
        pinned = self._allowed_endpoint().strip().rstrip("/")
        if not self._external_allowed() or not pinned or cleaned != pinned:
            raise PermissionError(
                "external synthesizer endpoints require myelin_synth_external=true and matching myelin_synth_endpoint in Settings"
            )
        return cleaned

    def configure(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            endpoint = None                     # checked before anything changes: a refused patch applies nothing
            if "endpoint_url" in patch and isinstance(patch["endpoint_url"], str):
                endpoint = self.validate_endpoint(patch["endpoint_url"].strip())
            if "enabled" in patch and isinstance(patch["enabled"], bool):
                self._cfg.enabled = patch["enabled"]
            if "target_kind" in patch and patch["target_kind"] in ("auto", "matmul", "open"):
                self._cfg.target_kind = str(patch["target_kind"])
            if "target_id" in patch and isinstance(patch["target_id"], int) and patch["target_id"] >= 0:
                self._cfg.target_id = patch["target_id"]
            if "cadence_s" in patch and isinstance(patch["cadence_s"], (int, float)):
                self._cfg.cadence_s = max(2.0, min(120.0, float(patch["cadence_s"])))
            if endpoint is not None:
                self._cfg.endpoint_url = endpoint
            if "model_name" in patch and isinstance(patch["model_name"], str):
                self._cfg.model_name = patch["model_name"].strip()
            if "api_key" in patch and isinstance(patch["api_key"], str):
                self._cfg.api_key = patch["api_key"].strip()
            if "temperature" in patch and isinstance(patch["temperature"], (int, float)):
                self._cfg.temperature = max(0.0, min(1.2, float(patch["temperature"])))
            if "force_if_exact" in patch and isinstance(patch["force_if_exact"], bool):
                self._cfg.force_if_exact = patch["force_if_exact"]
            enabled = self._cfg.enabled
        if enabled:
            self.start_background()
            self._wake.set()
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            attempts = [asdict(a) for a in self._attempts]
            wins = sum(1 for a in self._attempts if a.installed)
            comp_errs = sum(1 for a in self._attempts if a.outcome == "compile_error")
            exact_errs = sum(1 for a in self._attempts if a.outcome == "exactness_failed")
            best_gain = max((a.gain_pct for a in self._attempts if a.installed), default=0.0)
            cfg = asdict(self._cfg)
            cfg["has_api_key"] = bool(cfg.pop("api_key", ""))
            return {
                "config": cfg,
                "busy": self._busy,
                "phase": self._phase,
                "live_target": self._live_target,
                "live_hypothesis": self._live_hypothesis,
                "last_error": self._last_error,
                "stats": {
                    "iterations": self._iter,
                    "wins": wins,
                    "compile_errors": comp_errs,
                    "exact_fails": exact_errs,
                    "best_gain_pct": round(best_gain, 2),
                },
                "attempts": attempts,
            }

    def trigger_once(self, target_kind: str | None = None, target_id: int | None = None) -> dict[str, Any]:
        """Runs one synchronous self-synthesis iteration immediately (for manual button / API tests)."""
        with self._lock:
            if self._busy:
                return {"ok": False, "error": "Self-synthesizer iteration already in progress"}
            self._busy = True
            cfg = SynthConfig(**asdict(self._cfg))
        if target_kind in ("auto", "matmul", "open"):
            cfg.target_kind = target_kind
        if isinstance(target_id, int) and target_id >= 0:
            cfg.target_id = target_id
        try:
            att = self._run_one(cfg, require_idle=False)
            return {"ok": True, "attempt": asdict(att) if att else None, "status": self.status()}
        except Exception as exc:  # noqa: BLE001 - reported cleanly in API response
            with self._lock:
                self._last_error = str(exc)[:240]
                self._phase = "idle"
            return {"ok": False, "error": str(exc)[:240], "status": self.status()}
        finally:
            with self._lock:
                self._busy = False
                self._phase = "idle"

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                enabled = self._cfg.enabled
                cadence = self._cfg.cadence_s
                busy = self._busy
            if not enabled:
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue
            if not busy:
                with self._lock:
                    self._busy = True
                    cfg = SynthConfig(**asdict(self._cfg))
                try:
                    self._run_one(cfg, require_idle=True)
                except Exception as exc:  # noqa: BLE001 - keep daemon alive
                    with self._lock:
                        self._last_error = str(exc)[:240]
                finally:
                    with self._lock:
                        self._busy = False
                        self._phase = "idle"
            self._wake.wait(timeout=cadence)
            self._wake.clear()

    def _engine_headers(self) -> dict[str, str]:
        key = self._engine_key()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _is_engine_idle(self, client: httpx.Client, root: str) -> bool:
        """Idle only when the engine's /v1/load says nothing runs or waits; any doubt counts as busy."""
        try:
            r = client.get(f"{root}/v1/load", headers=self._engine_headers(), timeout=3.0)
            if r.status_code != 200:
                return False
            return load_is_idle(r.json())
        except (httpx.HTTPError, ValueError):
            return False

    def _pick_target(self, status: dict[str, Any], cfg: SynthConfig) -> tuple[str, int, dict[str, Any]] | None:
        opens = status.get("open_kernels") or []
        shapes = status.get("shapes") or []
        if cfg.target_kind == "open" and cfg.target_id > 0:
            found = next((o for o in opens if o.get("id") == cfg.target_id), None)
            return ("open", cfg.target_id, found) if found else None
        if cfg.target_kind == "matmul" and cfg.target_id > 0:
            found = next((s for s in shapes if s.get("id") == cfg.target_id), None)
            return ("matmul", cfg.target_id, found) if found else None

        buckets = (status.get("model_profile") or {}).get("buckets") or {}
        candidates: list[tuple[float, str, int, dict[str, Any]]] = []
        for o in opens:
            oid = int(o.get("id", 0))
            if oid <= 0:
                continue
            kind_name = str(o.get("kind", ""))
            boost = 1.0
            if kind_name.startswith("gdn"):
                boost += float(buckets.get("deltanet_pct", 0.0)) * 0.25
            elif kind_name.startswith("attn"):
                boost += float(buckets.get("attention_pct", 0.0)) * 0.25
            elif kind_name in ("day0_gemm", "day0_gate_up", "day0_qmv", "day0_qmm"):
                boost += 4.0
            elif kind_name.startswith("day0"):
                boost += 2.0
            stag = self._stagnation.get(("open", oid), 0)
            score = (1000.0 + float(o.get("calls", 1))) * boost / (1.0 + stag * 1.5)
            candidates.append((score, "open", oid, o))
        for s in shapes:
            sid = int(s.get("id", 0))
            if sid <= 0:
                continue
            stag = self._stagnation.get(("matmul", sid), 0)
            headroom = max(0.05, 1.0 - float(s.get("bw_pct", 0.0)) / 100.0)
            score = float(s.get("calls", 1)) * float(s.get("weight_mb", 1.0)) * headroom / (1.0 + stag * 1.5)
            candidates.append((score, "matmul", sid, s))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, kind, tid, meta = candidates[0]
        return (kind, tid, meta)

    def _build_user_prompt(self, status: dict[str, Any], kind: str, tid: int, src_payload: dict[str, Any]) -> str:
        with self._lock:
            prior = [a for a in self._attempts if a.target_kind == kind and a.target_id == tid][-5:]
        role = src_payload.get("role", "kernel")
        lines = [
            (
                f"Hardware: {status.get('chip', 'Apple Silicon')} "
                f"({status.get('chip_gbs', 614)} GB/s, {status.get('chip_tflops', 48)} TFLOP/s)"
            ),
            f"Target: {kind} #{tid} ({role}), entry={src_payload.get('entry', 'tf_lane_reg')}",
            (
                f"Current Telemetry: active_us={src_payload.get('active_us', 0):.2f} us, "
                f"baseline_us={src_payload.get('baseline_us', 0):.2f} us, "
                f"tgem={src_payload.get('active_tgem', 0)} B, max_threads={src_payload.get('active_occ', 0)}, "
                f"launch_tg={src_payload.get('launch_tg', [0, 1, 1])}, launch_tgem={src_payload.get('launch_tgem', 0)} B"
            ),
        ]
        if prior:
            lines.append("\nPrior attempts on this target (DO NOT repeat failures):")
            for a in prior:
                detail = f"compiler_error={a.compiler_log[:160]}" if a.outcome == "compile_error" else (
                    f"exactness_fail max_err={a.max_abs_err:.5f}" if a.outcome == "exactness_failed" else
                    f"{a.outcome} {a.baseline_us:.1f}->{a.candidate_us:.1f}us ({a.gain_pct:+.2f}%)"
                )
                lines.append(f"- iter {a.iter} [{a.label}]: {a.hypothesis} => {detail}")
        lines.append("\nCurrent live Metal 4 source:\n```metal\n" + str(src_payload.get("source", "")) + "\n```")
        lines.append("\nProduce ONE focused, 0-ULP bit-exact Metal 4 optimization faster than the active kernel.")
        return "\n".join(lines)

    def _call_llm(self, client: httpx.Client, root: str, cfg: SynthConfig, user_prompt: str) -> tuple[str, str]:
        endpoint = self.validate_endpoint(cfg.endpoint_url)
        if endpoint:
            base = endpoint.rstrip("/")
            # a server root, an OpenAI API base URL ending in /v1, or the full chat completions address
            url = (base if base.endswith("/chat/completions") else
                   f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions")
            headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
            model = cfg.model_name or "default"
        else:
            url = f"{root}/v1/chat/completions"
            headers = self._engine_headers()
            model = cfg.model_name
            if not model:
                mr = client.get(f"{root}/v1/models", headers=headers, timeout=5.0)
                if mr.status_code == 200:
                    data = mr.json().get("data") or []
                    if data:
                        model = str(data[0].get("id", "default"))
            model = model or "default"

        payload: dict[str, Any] = {
            "model": model,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if not cfg.endpoint_url:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        r = client.post(url, json=payload, headers=headers, timeout=90.0)
        r.raise_for_status()
        body = r.json()
        choices = body.get("choices") or []
        msg = choices[0].get("message", {}) if choices else {}
        content = str(msg.get("content") or "") or str(msg.get("reasoning_content") or "")
        return model, content

    def _run_one(self, cfg: SynthConfig, *, require_idle: bool) -> SynthAttempt | None:
        root = self._engine_root().rstrip("/")
        with httpx.Client(trust_env=False) as client:
            if require_idle and not self._is_engine_idle(client, root):
                return None
            with self._lock:
                self._phase = "reading_telemetry"
            sr = client.get(f"{root}/v1/myelin/status", headers=self._engine_headers(), timeout=5.0)
            if sr.status_code != 200:
                return None
            status = sr.json()
            if not status.get("enabled") or status.get("mode") != "myelin":
                return None
            picked = self._pick_target(status, cfg)
            if not picked:
                return None
            kind, tid, _meta = picked
            qparam = f"open_id={tid}" if kind == "open" else f"id={tid}"
            src_r = client.get(f"{root}/v1/myelin/source?{qparam}", headers=self._engine_headers(), timeout=5.0)
            if src_r.status_code != 200:
                return None
            src_payload = src_r.json()
            tname = str(src_payload.get("role", f"{kind}_{tid}"))
            base_source = str(src_payload.get("source", ""))

            with self._lock:
                self._phase = "synthesizing"
                self._live_target = f"{tname} ({kind} #{tid})"
                self._live_hypothesis = "Prompting model for Metal 4 optimization..."
            prompt = self._build_user_prompt(status, kind, tid, src_payload)
            model_used, reply = self._call_llm(client, root, cfg, prompt)
            hyp, lbl, cand_src = parse_synthesis_reply(reply)

            with self._lock:
                self._iter += 1
                it_num = self._iter
                self._live_hypothesis = hyp

            if not cand_src:
                att = SynthAttempt(
                    iter=it_num, ts=int(time.time() * 1000), target_kind=kind, target_id=tid,
                    target_name=tname, model=model_used, hypothesis=hyp, label=lbl,
                    outcome="no_code_block", compiler_log="Synthesizer output lacked a fenced Metal code block",
                )
                self._record_attempt(att)
                return att

            with self._lock:
                self._phase = "verifying"
            inst_body: dict[str, Any] = {
                "source": cand_src,
                "label": f"SYNTH_{lbl}",
                "force_if_exact": cfg.force_if_exact,
            }
            if kind == "open":
                inst_body["open_id"] = tid
            else:
                inst_body["shape_id"] = tid
                inst_body["row_mult"] = int(src_payload.get("row_mult", 1) or 1)
                inst_body["tile_mult"] = int(src_payload.get("tile_mult", 1) or 1)
                inst_body["sg_m"] = int(src_payload.get("sg_m", 1) or 1)
                inst_body["compact_m1"] = bool(src_payload.get("compact_m1", False))
                inst_body["inline_sums"] = bool(src_payload.get("inline_sums", False))

            ir = client.post(f"{root}/v1/myelin/install", json=inst_body, headers=self._engine_headers(), timeout=30.0)
            ir.raise_for_status()
            res = ir.json()

            att = SynthAttempt(
                iter=it_num,
                ts=int(time.time() * 1000),
                target_kind=kind,
                target_id=tid,
                target_name=tname,
                model=model_used,
                hypothesis=hyp,
                label=f"SYNTH_{lbl}",
                outcome=str(res.get("outcome", "unknown")),
                installed=bool(res.get("installed", False)),
                tx_id=int(res.get("tx_id", 0)),
                compile_ms=float(res.get("compile_ms", 0.0)),
                total_ms=float(res.get("total_ms", 0.0)),
                baseline_us=float(res.get("baseline_us", 0.0)),
                candidate_us=float(res.get("candidate_us", 0.0)),
                gain_pct=float(res.get("gain_pct", 0.0)),
                bit_exact=bool(res.get("bit_exact", False)),
                max_abs_err=float(res.get("max_abs_err", 0.0)),
                cand_tgem=int(res.get("cand_tgem", 0)),
                cand_occ=int(res.get("cand_occ", 0)),
                code_sha256=str(res.get("code_sha256", "")),
                compiler_log=str(res.get("compiler_log", ""))[:320],
                diff_preview=compact_diff(base_source, cand_src),
            )
            self._record_attempt(att)
            if att.installed and att.gain_pct >= 0.5 and self._on_win is not None:
                try:
                    self._on_win(kind, tid)
                except Exception:  # noqa: BLE001, S110 - best-effort Hive auto-publish
                    pass
            return att

    def _record_attempt(self, att: SynthAttempt) -> None:
        with self._lock:
            self._attempts.append(att)
            key = (att.target_kind, att.target_id)
            if att.installed:
                self._stagnation[key] = 0
                self._last_error = ""
            else:
                self._stagnation[key] = self._stagnation.get(key, 0) + 1
                if att.outcome == "compile_error":
                    self._last_error = att.compiler_log[:200]
