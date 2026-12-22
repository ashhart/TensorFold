# SPDX-License-Identifier: Apache-2.0
"""Drop-in Bittensor Subnet 64 (Chutes) Chute serving TensorFold inference.

Features:
- Supports hardened TensorFold `cuda` and `vulkan_tf` backends.
- Fail-closed pinned `@sha256:<64-hex>` base image validation (`TENSORFOLD_BASE_IMAGE`).
- Fail-closed SHA-256 verification of the TensorFold binary (`TENSORFOLD_SHA256`).
- Fail-closed 40-char Hugging Face commit SHA pin (`org/repo@<sha40>`).
- Symlink-safe runtime directory & socket validation via `os.lstat` plus
  fail-closed Linux `/proc/mounts` `tmpfs`/`ramfs` verification before any
  `os.makedirs` / file operations (with `HF_HOME`, `HOME`, `TMPDIR`, and
  `XDG_CACHE_HOME` placed strictly under the verified RAM directory, never
  container disk `/tmp/hf-cache`).
- Zero-log flags (`--no-request-log --no-journal --no-saved-conversations
  --no-vision-urls --confidential --execution-witness`) with owner-only (`0600`)
  Unix-socket IPC inside RAM-backed `/run/tensorfold` (or set
  `TENSORFOLD_RUNTIME_DIR=/dev/shm/tensorfold` on Chutes nodes where `/dev/shm`
  is the `tmpfs` mount; never unauthenticated `0.0.0.0`).
- Async-safe non-blocking worker startup and request proxying (`asyncio.to_thread`
  and `asyncio.sleep`; never blocks the asyncio event loop).
- No `preexec_fn` and no import-time signal-handler clobbering.

Security notice:
  Standard GPU container RAM is software defense-in-depth and NOT a hardware
  TEE. Hardware-encrypted GPU and host memory requires NVIDIA Confidential
  Computing (see `deploy/cuda/cc-compose.yml`).
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import http.client
import json
import logging
import os
import re
import resource
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from typing import Any

try:
    from chutes.chute import Chute, NodeSelector
    from chutes.image import Image
except ImportError:  # pragma: no cover - allows syntax/unit validation outside Chutes runtime
    Chute = None  # type: ignore[assignment]
    NodeSelector = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]

try:
    from fastapi import Response as FastAPIResponse
except ImportError:  # pragma: no cover - allows syntax/unit validation outside Chutes runtime
    FastAPIResponse = None  # type: ignore[assignment]

# Disable module-local logger without clobbering global logging/signal state on import.
logging.getLogger(__name__).disabled = True

PINNED_MODEL_RE = re.compile(
    r"\A[A-Za-z0-9_-](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?/"
    r"[A-Za-z0-9_-](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?@[0-9a-f]{40}\Z"
)
PINNED_IMAGE_RE = re.compile(r"\A[^\s@]+@sha256:([0-9a-f]{64})\Z")
SHA256_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
HEX64_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
P256_UNCOMPRESSED_HEX_RE = re.compile(r"\A04[0-9a-fA-F]{128}\Z")
HEADER_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
MOUNT_OCTAL_ESCAPE_RE = re.compile(r"\\([0-7]{3})")
RAM_FS_TYPES = frozenset({"tmpfs", "ramfs"})
ALLOWED_BACKENDS = frozenset({"cuda", "vulkan_tf"})
E2E_V4_REQUEST_HEADERS = (
    "x-tensorfold-e2e-v4",
    "x-tensorfold-model",
    "x-tensorfold-client-epk",
    "x-tensorfold-buyer-epk",
    "x-tensorfold-response-salt",
)
E2E_V4_RESPONSE_HEADERS = (
    "x-tensorfold-e2e-v4",
    "x-tensorfold-e2e-v4-response",
    "x-tensorfold-response-salt",
    "x-tensorfold-receipt",
    "x-tensorfold-receipt-sig",
)
MAX_HEADER_VALUE_LEN = 512
MIN_RESPONSE_BYTES = 1024
MAX_ALLOWED_RESPONSE_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024 * 1024

TENSORFOLD_BIN = os.environ.get("TENSORFOLD_BIN", "/usr/local/bin/tensorfold")
TENSORFOLD_SHA256 = os.environ.get("TENSORFOLD_SHA256", "")
TENSORFOLD_BACKEND = os.environ.get("TENSORFOLD_BACKEND", "cuda")
TENSORFOLD_MODEL = os.environ.get(
    "TENSORFOLD_MODEL",
    "tensorfold-org/example-70b-tfq4@1111111111111111111111111111111111111111",
)
TENSORFOLD_RUNTIME_DIR = os.environ.get("TENSORFOLD_RUNTIME_DIR", "/run/tensorfold")
TENSORFOLD_UNIX_SOCKET = os.path.join(TENSORFOLD_RUNTIME_DIR, "worker.sock")
STARTUP_TIMEOUT_SECONDS = float(os.environ.get("TENSORFOLD_STARTUP_TIMEOUT_S", "120"))
MAX_RESPONSE_BYTES = int(
    os.environ.get("TENSORFOLD_MAX_RESPONSE_BYTES", str(DEFAULT_MAX_RESPONSE_BYTES))
)

_worker_proc: subprocess.Popen[bytes] | None = None
_ephemeral_scratch_dir: str | None = None
_startup_verified: bool = False
_signal_handlers_installed: bool = False
_atexit_registered: bool = False


def _validate_pinned_base_image(image_ref: str) -> str:
    """Require an immutable non-zero @sha256:<64-hex> digest on TENSORFOLD_BASE_IMAGE."""
    if not isinstance(image_ref, str) or not image_ref:
        raise RuntimeError(
            "TENSORFOLD_BASE_IMAGE must be set to a pinned image@sha256:<64-hex> digest"
        )
    if "REPLACE_WITH_" in image_ref or "change-me" in image_ref.lower():
        raise RuntimeError(
            "TENSORFOLD_BASE_IMAGE cannot use a placeholder value; pin a verified @sha256 digest"
        )
    match = PINNED_IMAGE_RE.match(image_ref)
    if not match or match.group(1) == "0" * 64:
        raise RuntimeError(
            "TENSORFOLD_BASE_IMAGE must be pinned to a non-zero @sha256:<64-lowercase-hex> digest "
            "(unpinned tags are refused)"
        )
    return image_ref


def _validate_model_ref(model_ref: str) -> None:
    """Validate pinned org/repo@<sha40> and fail closed on zero SHA, path traversal, or trailing newlines."""
    if not isinstance(model_ref, str) or not PINNED_MODEL_RE.match(model_ref):
        raise RuntimeError(
            "TENSORFOLD_MODEL must be pinned to safe org/repo@<40-char-lowercase-hex-sha>; "
            "mutable refs and traversal segments are refused"
        )
    repo_part, sha_part = model_ref.split("@", 1)
    if sha_part == "0" * 40:
        raise RuntimeError("TENSORFOLD_MODEL commit SHA cannot be all zeros")
    if ".." in repo_part:
        raise RuntimeError("TENSORFOLD_MODEL must not contain '..' path traversal segments")
    for segment in repo_part.split("/"):
        if segment in ("", ".", "..") or segment.startswith(".") or segment.endswith("."):
            raise RuntimeError(
                "TENSORFOLD_MODEL segments must not be '.'/'..' or start/end with '.'"
            )


def _reject_symlink_path(raw_path: str, label: str, *, check_ancestors: bool = True) -> str:
    """Validate an absolute path with os.lstat and reject any symlink before file operations."""
    if not isinstance(raw_path, str) or not raw_path or "\n" in raw_path or "\x00" in raw_path:
        raise RuntimeError(f"{label} must be a non-empty single-line absolute path")
    if not os.path.isabs(raw_path):
        raise RuntimeError(f"{label} ({raw_path}) must be an absolute path")
    parts = [p for p in raw_path.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise RuntimeError(f"{label} ({raw_path}) must not contain '.' or '..' traversal segments")

    normalized = "/" + "/".join(parts)
    if check_ancestors:
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}"
            try:
                st = os.lstat(cur)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"{label} contains forbidden symlink component: {cur}")
    else:
        try:
            st = os.lstat(normalized)
        except FileNotFoundError:
            st = None
        if st is not None and stat.S_ISLNK(st.st_mode):
            raise RuntimeError(f"{label} ({normalized}) must not be a symlink")
    return normalized


def _unescape_proc_mount(raw: str) -> str:
    """Decode octal escape sequences used in Linux /proc/mounts mountpoint fields."""
    return MOUNT_OCTAL_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 8)), raw)


def _verify_ram_backed_path(
    path: str,
    label: str = "TENSORFOLD_RAM_DIR",
    *,
    mounts_file: str = "/proc/mounts",
    platform: str | None = None,
) -> str:
    """Fail closed unless path resides on Linux tmpfs/ramfs in /proc/mounts.

    Set TF_ALLOW_NON_RAM_SCRATCH=1 only for non-tmpfs local development.
    """
    allow_non_ram = os.environ.get("TF_ALLOW_NON_RAM_SCRATCH", "0")
    if allow_non_ram not in ("0", "1"):
        raise RuntimeError(
            f"TF_ALLOW_NON_RAM_SCRATCH must be 0 or 1 (got: {allow_non_ram!r})"
        )

    normalized = _reject_symlink_path(path, label, check_ancestors=True)
    if allow_non_ram == "1":
        return normalized

    eff_platform = sys.platform if platform is None else platform
    if not eff_platform.startswith("linux"):
        raise RuntimeError(
            f"{label} ({normalized}) cannot be verified as Linux tmpfs/ramfs on "
            f"platform {eff_platform!r}; set TF_ALLOW_NON_RAM_SCRATCH=1 only for dev"
        )

    try:
        with open(mounts_file, "r", encoding="utf-8") as fh:
            mount_lines = fh.readlines()
    except OSError as exc:
        raise RuntimeError(
            f"Unable to read {mounts_file} to verify tmpfs/ramfs backing for {label} ({normalized}): {exc}"
        ) from exc

    best_mp = ""
    best_fstype = ""
    for raw_line in mount_lines:
        parts = raw_line.split()
        if len(parts) < 3:
            continue
        mp = _unescape_proc_mount(parts[1])
        mp_norm = "/" if mp == "/" else mp.rstrip("/")
        if mp_norm == "/" or normalized == mp_norm or normalized.startswith(mp_norm + "/"):
            if len(mp_norm) >= len(best_mp):
                best_mp = mp_norm
                best_fstype = parts[2]

    if best_fstype not in RAM_FS_TYPES:
        raise RuntimeError(
            f"{label} ({normalized}) must reside on tmpfs/ramfs "
            f"(mounted on {best_fstype or 'unknown'} at {best_mp or 'unmounted'}; "
            "use a tmpfs mount such as /dev/shm or set TF_ALLOW_NON_RAM_SCRATCH=1 only for dev)"
        )
    return normalized


def _prepare_runtime_dir(
    runtime_dir: str,
    label: str = "TENSORFOLD_RUNTIME_DIR",
    *,
    mounts_file: str = "/proc/mounts",
    platform: str | None = None,
) -> str:
    """Reject symlinks and non-RAM paths BEFORE os.makedirs and enforce UID ownership + 0700 mode."""
    normalized = _reject_symlink_path(runtime_dir, label, check_ancestors=True)
    if normalized in ("/", "/tmp", "/private/tmp", "/dev/shm"):
        raise RuntimeError(
            f"{label} ({normalized}) must be a dedicated subdirectory, not /, /tmp, or /dev/shm"
        )
    _verify_ram_backed_path(normalized, label, mounts_file=mounts_file, platform=platform)
    try:
        pre_st = os.lstat(normalized)
    except FileNotFoundError:
        pre_st = None
    if pre_st is not None:
        if stat.S_ISLNK(pre_st.st_mode) or not stat.S_ISDIR(pre_st.st_mode):
            raise RuntimeError(
                f"{label} ({normalized}) must be a real non-symlink directory"
            )
    else:
        os.makedirs(normalized, mode=0o700, exist_ok=True)

    dir_st = os.lstat(normalized)
    if stat.S_ISLNK(dir_st.st_mode) or not stat.S_ISDIR(dir_st.st_mode):
        raise RuntimeError(
            f"{label} ({normalized}) must be a real non-symlink directory"
        )
    _verify_ram_backed_path(normalized, label, mounts_file=mounts_file, platform=platform)
    if dir_st.st_uid != os.getuid():
        raise RuntimeError(
            f"{label} ({normalized}) must be owned by UID {os.getuid()} (got {dir_st.st_uid})"
        )
    os.chmod(normalized, 0o700)
    post_st = os.lstat(normalized)
    if stat.S_IMODE(post_st.st_mode) != 0o700:
        raise RuntimeError(
            f"{label} ({normalized}) must have mode 0o700 (got {oct(stat.S_IMODE(post_st.st_mode))})"
        )
    return normalized


def _prepare_ram_scratch(
    runtime_dir: str,
    ram_dir_override: str | None = None,
    *,
    mounts_file: str = "/proc/mounts",
    platform: str | None = None,
) -> dict[str, str]:
    """Prepare verified RAM-backed scratch, HF_HOME, and XDG_CACHE_HOME directories."""
    raw_ram = (
        ram_dir_override
        if ram_dir_override is not None
        else os.environ.get("TENSORFOLD_RAM_DIR", "").strip()
    )
    target_ram = raw_ram if raw_ram else os.path.join(runtime_dir, "scratch")
    ram_dir = _prepare_runtime_dir(
        target_ram,
        label="TENSORFOLD_RAM_DIR",
        mounts_file=mounts_file,
        platform=platform,
    )
    hf_home = _prepare_runtime_dir(
        os.path.join(ram_dir, "hf-cache"),
        label="HF_HOME",
        mounts_file=mounts_file,
        platform=platform,
    )
    xdg_cache = _prepare_runtime_dir(
        os.path.join(ram_dir, "cache"),
        label="XDG_CACHE_HOME",
        mounts_file=mounts_file,
        platform=platform,
    )
    return {
        "ram_dir": ram_dir,
        "hf_home": hf_home,
        "xdg_cache": xdg_cache,
    }


def _verify_owner_socket(
    socket_path: str,
    *,
    require_owner_only_mode: bool = True,
) -> os.stat_result:
    """Verify via lstat that socket_path is a real AF_UNIX socket owned by the current UID."""
    st = os.lstat(socket_path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        raise RuntimeError(f"Unix socket path is not a socket (or is a symlink): {socket_path}")
    expected_uid = os.getuid()
    if st.st_uid != expected_uid:
        raise RuntimeError(
            f"Unix socket owner UID mismatch (expected {expected_uid}, got {st.st_uid})"
        )
    if require_owner_only_mode and stat.S_IMODE(st.st_mode) != 0o600:
        raise RuntimeError(
            f"Unix socket has invalid mode {oct(stat.S_IMODE(st.st_mode))} (expected exact 0o600)"
        )
    return st


def _sanitize_header_value(name: str, value: str) -> str:
    """Reject control characters, empty values, or oversized header values."""
    trimmed = value.strip()
    if not trimmed or len(trimmed) > MAX_HEADER_VALUE_LEN or HEADER_CTRL_RE.search(trimmed):
        raise RuntimeError(f"Invalid header value for {name}")
    return trimmed


def _extract_e2e_headers(
    headers: Mapping[str, str] | None,
    allowed: tuple[str, ...],
) -> dict[str, str]:
    """Extract and validate E2EE v4 pass-through headers cleanly."""
    if not headers:
        return {}
    allowed_set = frozenset(allowed)
    extracted: dict[str, str] = {}
    for raw_key, raw_val in headers.items():
        key = raw_key.lower()
        if key not in allowed_set:
            continue
        if not isinstance(raw_val, str):
            raise RuntimeError(f"Invalid non-string header value for {key}")
        clean_val = _sanitize_header_value(key, raw_val)
        if key == "x-tensorfold-model" and (
            ".." in clean_val or clean_val.startswith(".") or clean_val.endswith(".")
        ):
            raise RuntimeError("Invalid x-tensorfold-model header: traversal segment rejected")
        extracted[key] = clean_val
    return extracted


class UnixHTTPConnection(http.client.HTTPConnection):
    """Minimal stdlib HTTP/1.1 client over an owner-only AF_UNIX socket."""

    def __init__(self, socket_path: str, timeout: float = 120.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        _verify_owner_socket(self._socket_path, require_owner_only_mode=True)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _harden_process() -> None:
    """Disable core dumps, suppress Python logging, and enforce owner-only umask before spawn.

    Applied in the parent before spawning so child processes inherit umask 077 and
    RLIMIT_CORE=(0, 0) safely via posix_spawn without unsafe multi-threaded preexec_fn.
    """
    logging.disable(logging.CRITICAL)
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _validate_inputs() -> None:
    """Fail closed on unpinned models, unpinned base images, invalid backends, or unverified binaries."""
    if TENSORFOLD_BACKEND not in ALLOWED_BACKENDS:
        raise RuntimeError(
            f"Unsupported TENSORFOLD_BACKEND={TENSORFOLD_BACKEND!r}; expected one of {sorted(ALLOWED_BACKENDS)}"
        )

    _validate_model_ref(TENSORFOLD_MODEL)

    base_image_env = os.environ.get("TENSORFOLD_BASE_IMAGE")
    if base_image_env is not None:
        _validate_pinned_base_image(base_image_env)

    if not (MIN_RESPONSE_BYTES <= MAX_RESPONSE_BYTES <= MAX_ALLOWED_RESPONSE_BYTES):
        raise RuntimeError(
            f"TENSORFOLD_MAX_RESPONSE_BYTES must be between {MIN_RESPONSE_BYTES} and {MAX_ALLOWED_RESPONSE_BYTES}"
        )

    if not SHA256_RE.match(TENSORFOLD_SHA256) or set(TENSORFOLD_SHA256) == {"0"}:
        raise RuntimeError(
            "TENSORFOLD_SHA256 must be set to a valid non-zero 64-character hex digest"
        )

    bin_path = _reject_symlink_path(TENSORFOLD_BIN, "TENSORFOLD_BIN", check_ancestors=False)
    try:
        bin_st = os.lstat(bin_path)
    except FileNotFoundError as exc:
        raise RuntimeError(f"TensorFold binary not found at {bin_path}") from exc
    if stat.S_ISLNK(bin_st.st_mode) or not stat.S_ISREG(bin_st.st_mode):
        raise RuntimeError(f"TensorFold binary at {bin_path} must be a regular non-symlink file")
    if not os.access(bin_path, os.X_OK):
        raise RuntimeError(f"TensorFold binary at {bin_path} is not executable")

    digest = hashlib.sha256()
    with open(bin_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    if actual != TENSORFOLD_SHA256.lower():
        raise RuntimeError("TensorFold binary SHA-256 verification failed")


def _unix_request(
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
) -> tuple[int, dict[str, str], bytes]:
    """Send an HTTP request over the local owner-only Unix socket with bounded response reads."""
    if not (MIN_RESPONSE_BYTES <= max_response_bytes <= MAX_ALLOWED_RESPONSE_BYTES):
        raise RuntimeError("Configured max_response_bytes is out of allowed bounds")
    conn = UnixHTTPConnection(TENSORFOLD_UNIX_SOCKET, timeout=timeout)
    try:
        req_headers = {"Host": "localhost"}
        if headers:
            req_headers.update(headers)
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        payload = resp.read(max_response_bytes + 1)
        if len(payload) > max_response_bytes:
            raise RuntimeError(
                f"TensorFold response exceeded maximum allowed size ({max_response_bytes} bytes)"
            )
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, payload
    finally:
        conn.close()


def _cleanup_worker() -> None:
    """Terminate the TensorFold subprocess and remove ephemeral Unix socket and RAM scratch."""
    global _worker_proc, _ephemeral_scratch_dir, _startup_verified
    _startup_verified = False
    proc = _worker_proc
    _worker_proc = None
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    try:
        st = os.lstat(TENSORFOLD_UNIX_SOCKET)
        if stat.S_ISSOCK(st.st_mode) and st.st_uid == os.getuid():
            os.unlink(TENSORFOLD_UNIX_SOCKET)
    except OSError:
        pass
    scratch_root = _ephemeral_scratch_dir
    _ephemeral_scratch_dir = None
    if scratch_root:
        try:
            rst = os.lstat(scratch_root)
            if not stat.S_ISLNK(rst.st_mode) and stat.S_ISDIR(rst.st_mode) and rst.st_uid == os.getuid():
                for dirpath, dirnames, filenames in os.walk(scratch_root, topdown=False, followlinks=False):
                    for fname in filenames:
                        fpath = os.path.join(dirpath, fname)
                        try:
                            os.unlink(fpath)
                        except OSError:
                            pass
                    for dname in dirnames:
                        dpath = os.path.join(dirpath, dname)
                        try:
                            dst = os.lstat(dpath)
                            if stat.S_ISLNK(dst.st_mode):
                                os.unlink(dpath)
                            else:
                                os.rmdir(dpath)
                        except OSError:
                            pass
        except OSError:
            pass


def install_signal_handlers() -> None:
    """Install worker-cleanup signal handlers explicitly at runtime start (never on import)."""
    global _signal_handlers_installed
    if _signal_handlers_installed or threading.current_thread() is not threading.main_thread():
        return
    for sig in (signal.SIGTERM, signal.SIGINT):
        prev = signal.getsignal(sig)

        def _chained(signum: int, frame: Any, _prev: Any = prev) -> None:
            _cleanup_worker()
            if callable(_prev):
                _prev(signum, frame)
            elif _prev == signal.SIG_DFL:
                raise SystemExit(0)

        signal.signal(sig, _chained)
    _signal_handlers_installed = True


def verify_backend_startup() -> dict[str, Any]:
    """Verify /v1/capabilities and /v1/execution/witness over the Unix socket."""
    cap_status, _, cap_raw = _unix_request("GET", "/v1/capabilities", timeout=10.0)
    if cap_status != 200:
        raise RuntimeError(f"/v1/capabilities returned HTTP {cap_status}")
    caps = json.loads(cap_raw.decode("utf-8"))

    backend = caps.get("backend")
    if backend != TENSORFOLD_BACKEND:
        raise RuntimeError(f"Expected backend {TENSORFOLD_BACKEND!r}, got {backend!r}")
    if caps.get("confidential") is not True:
        raise RuntimeError("/v1/capabilities must report confidential=true")
    if caps.get("execution_witness") is not True:
        raise RuntimeError("/v1/capabilities must report execution_witness=true")
    if caps.get("e2e_v4_key_exchange") is not True:
        raise RuntimeError("/v1/capabilities must report e2e_v4_key_exchange=true")

    wit_status, _, wit_raw = _unix_request("GET", "/v1/execution/witness", timeout=10.0)
    if wit_status != 200:
        raise RuntimeError(f"/v1/execution/witness returned HTTP {wit_status}")
    witness = json.loads(wit_raw.decode("utf-8"))

    if witness.get("files_changed") is not False:
        raise RuntimeError("/v1/execution/witness reported files_changed != false")
    digest = witness.get("witness") or witness.get("witness_digest") or ""
    if not isinstance(digest, str) or not HEX64_RE.match(digest) or set(digest) == {"0"}:
        raise RuntimeError("/v1/execution/witness missing valid non-zero 64-hex witness digest")
    signing_pubkey = witness.get("signing_pubkey") or ""
    if not isinstance(signing_pubkey, str) or not P256_UNCOMPRESSED_HEX_RE.match(signing_pubkey):
        raise RuntimeError("/v1/execution/witness missing valid 130-hex P-256 signing_pubkey")

    return {"capabilities": caps, "witness": witness}


def _spawn_worker_process() -> None:
    """Validate inputs, prepare RAM-verified runtime/scratch dirs, and launch TensorFold safely."""
    global _worker_proc, _ephemeral_scratch_dir, _atexit_registered

    _harden_process()
    _validate_inputs()
    runtime_dir = _prepare_runtime_dir(TENSORFOLD_RUNTIME_DIR)
    scratch = _prepare_ram_scratch(runtime_dir)
    _ephemeral_scratch_dir = scratch["ram_dir"]
    socket_path = os.path.join(runtime_dir, "worker.sock")
    try:
        existing_st = os.lstat(socket_path)
    except FileNotFoundError:
        existing_st = None
    if existing_st is not None:
        if (
            stat.S_ISLNK(existing_st.st_mode)
            or not stat.S_ISSOCK(existing_st.st_mode)
            or existing_st.st_uid != os.getuid()
        ):
            raise RuntimeError(
                f"Refusing to remove symlink, non-socket, or foreign path at {socket_path}"
            )
        os.unlink(socket_path)

    child_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": scratch["ram_dir"],
        "TMPDIR": scratch["ram_dir"],
        "HF_HOME": scratch["hf_home"],
        "XDG_CACHE_HOME": scratch["xdg_cache"],
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "CUDA_CACHE_DISABLE": "1",
        "MESA_SHADER_CACHE_DISABLE": "true",
        "RLIMIT_CORE": "0",
        "TF_BACKEND": TENSORFOLD_BACKEND,
        "TF_ZERO_LOG": "1",
    }
    for passthrough in ("NVIDIA_VISIBLE_DEVICES", "VK_ICD_FILENAMES", "LD_LIBRARY_PATH"):
        if passthrough in os.environ:
            val = os.environ[passthrough]
            if "\n" not in val and "\x00" not in val:
                child_env[passthrough] = val

    cmd = [
        TENSORFOLD_BIN,
        "serve",
        "--backend",
        TENSORFOLD_BACKEND,
        "--model",
        TENSORFOLD_MODEL,
        "--unix-socket",
        socket_path,
        "--no-request-log",
        "--no-journal",
        "--no-saved-conversations",
        "--no-vision-urls",
        "--confidential",
        "--execution-witness",
    ]

    # Do NOT use preexec_fn (unsafe in multi-threaded Python processes).
    # umask(0o077) and RLIMIT_CORE=(0, 0) are inherited from _harden_process().
    _worker_proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=child_env,
        close_fds=True,
        start_new_session=True,
    )
    if not _atexit_registered:
        atexit.register(_cleanup_worker)
        _atexit_registered = True


def _probe_worker_ready_once() -> dict[str, Any] | None:
    """Check socket creation, enforce 0600, and run startup verification if socket exists."""
    global _startup_verified
    if _worker_proc is None or _worker_proc.poll() is not None:
        _cleanup_worker()
        raise RuntimeError("TensorFold exited prematurely during startup")
    try:
        st = os.lstat(TENSORFOLD_UNIX_SOCKET)
    except FileNotFoundError:
        return None
    _verify_owner_socket(TENSORFOLD_UNIX_SOCKET, require_owner_only_mode=False)
    if stat.S_IMODE(st.st_mode) != 0o600:
        os.chmod(TENSORFOLD_UNIX_SOCKET, 0o600)
    _verify_owner_socket(TENSORFOLD_UNIX_SOCKET, require_owner_only_mode=True)
    report = verify_backend_startup()
    _startup_verified = True
    return report


def start_tensorfold_backend() -> dict[str, Any]:
    """Synchronously launch hardened TensorFold on an owner-only Unix socket and run self-checks."""
    install_signal_handlers()
    _spawn_worker_process()

    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            report = _probe_worker_ready_once()
            if report is not None:
                return report
        except RuntimeError as exc:
            if "exited prematurely" in str(exc):
                raise
            last_error = exc
        except Exception as exc:  # noqa: BLE001 - retry until startup deadline
            last_error = exc
        time.sleep(0.5)

    _cleanup_worker()
    raise RuntimeError(
        f"TensorFold failed startup verification within {STARTUP_TIMEOUT_SECONDS}s: {last_error}"
    )


async def start_tensorfold_backend_async() -> dict[str, Any]:
    """Async-safe launcher that never blocks the event loop with sync HTTP or time.sleep."""
    install_signal_handlers()
    await asyncio.to_thread(_spawn_worker_process)

    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            report = await asyncio.to_thread(_probe_worker_ready_once)
            if report is not None:
                return report
        except RuntimeError as exc:
            if "exited prematurely" in str(exc):
                raise
            last_error = exc
        except Exception as exc:  # noqa: BLE001 - retry until startup deadline
            last_error = exc
        await asyncio.sleep(0.5)

    await asyncio.to_thread(_cleanup_worker)
    raise RuntimeError(
        f"TensorFold failed startup verification within {STARTUP_TIMEOUT_SECONDS}s: {last_error}"
    )


def proxy_chat_completions(
    body: bytes,
    *,
    content_type: str = "application/json",
    incoming_headers: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Forward chat completion payloads and E2EE v4 headers over the owner-only Unix socket."""
    if not _startup_verified:
        raise RuntimeError("TensorFold backend has not passed startup verification")
    req_headers: dict[str, str] = {
        "Content-Type": _sanitize_header_value("content-type", content_type),
    }
    req_headers.update(_extract_e2e_headers(incoming_headers, E2E_V4_REQUEST_HEADERS))
    status, resp_headers, resp_body = _unix_request(
        "POST",
        "/v1/chat/completions",
        body=body,
        headers=req_headers,
    )
    out_headers = _extract_e2e_headers(resp_headers, E2E_V4_RESPONSE_HEADERS)
    if "content-type" in resp_headers:
        out_headers["content-type"] = _sanitize_header_value(
            "content-type", resp_headers["content-type"]
        )
    return status, out_headers, resp_body


# ---------------------------------------------------------------------------
# Bittensor Subnet 64 (Chutes) Chute Definition
# ---------------------------------------------------------------------------
if Chute is not None and NodeSelector is not None and Image is not None:
    _pinned_base_image = _validate_pinned_base_image(
        os.environ.get("TENSORFOLD_BASE_IMAGE", "")
    )
    image = (
        Image(
            username=os.environ.get("CHUTES_USERNAME", "tensorfold"),
            name="tensorfold-zero-log",
            tag=os.environ.get("TENSORFOLD_VERSION", "0.1.0"),
            readme="Hardened zero-log TensorFold inference image (Apache-2.0).",
        )
        .from_base(_pinned_base_image)
    )

    chute = Chute(
        username=os.environ.get("CHUTES_USERNAME", "tensorfold"),
        name=os.environ.get("CHUTE_NAME", "tensorfold-zero-log-inference"),
        tagline="Zero-log OpenAI-compatible TensorFold inference with pinned models and execution witness",
        readme=(
            "Runs TensorFold over an owner-only 0600 Unix socket with zero request "
            "logging, pinned Hugging Face commit SHAs, and P-256 execution witness "
            "self-checks. Standard container RAM is not a hardware TEE."
        ),
        image=image,
        node_selector=NodeSelector(
            gpu_count=int(os.environ.get("CHUTES_GPU_COUNT", "1")),
            min_vram_gb_per_gpu=int(os.environ.get("CHUTES_MIN_VRAM_GB", "24")),
        ),
        concurrency=int(os.environ.get("CHUTES_CONCURRENCY", "16")),
    )

    @chute.on_startup()
    async def on_startup(self: Any) -> None:
        await start_tensorfold_backend_async()

    @chute.cord(public_api_path="/v1/chat/completions", public_api_method="POST")
    async def chat_completions(
        self: Any,
        payload: dict[str, Any] | bytes,
        headers: Mapping[str, str] | None = None,
        request: Any = None,
        response: Any = None,
    ) -> Any:
        """Proxy OpenAI-compatible and E2EE v4 chat completions without blocking the event loop."""
        incoming: dict[str, str] = {}
        if request is not None and hasattr(request, "headers"):
            incoming.update({str(k): str(v) for k, v in request.headers.items()})
        if headers:
            incoming.update({str(k): str(v) for k, v in headers.items()})
        content_type = incoming.get("content-type") or incoming.get("Content-Type")
        if isinstance(payload, (bytes, bytearray)):
            encoded = bytes(payload)
            effective_ct = content_type or "application/octet-stream"
        else:
            encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            effective_ct = content_type or "application/json"
        status, out_headers, body = await asyncio.to_thread(
            proxy_chat_completions,
            encoded,
            content_type=effective_ct,
            incoming_headers=incoming,
        )
        if status != 200:
            raise RuntimeError(f"TensorFold inference error (HTTP {status})")
        if response is not None and hasattr(response, "headers"):
            for key, val in out_headers.items():
                if key != "content-type":
                    response.headers[key] = val
        is_e2e_response = (
            "x-tensorfold-e2e-v4-response" in out_headers
            or "x-tensorfold-e2e-v4" in out_headers
            or not out_headers.get("content-type", "application/json")
            .lower()
            .startswith("application/json")
        )
        if is_e2e_response:
            media_type = out_headers.get("content-type", "application/octet-stream")
            if FastAPIResponse is not None:
                return FastAPIResponse(
                    content=body,
                    status_code=status,
                    headers={k: v for k, v in out_headers.items() if k != "content-type"},
                    media_type=media_type,
                )
            return body
        return json.loads(body.decode("utf-8"))

    @chute.cord(public_api_path="/v1/models", public_api_method="GET")
    async def list_models(self: Any) -> dict[str, Any]:
        status, _, body = await asyncio.to_thread(_unix_request, "GET", "/v1/models", timeout=10.0)
        if status != 200:
            raise RuntimeError(f"/v1/models returned HTTP {status}")
        return json.loads(body.decode("utf-8"))

    @chute.cord(public_api_path="/v1/capabilities", public_api_method="GET")
    async def capabilities(self: Any) -> dict[str, Any]:
        status, _, body = await asyncio.to_thread(
            _unix_request, "GET", "/v1/capabilities", timeout=10.0
        )
        if status != 200:
            raise RuntimeError(f"/v1/capabilities returned HTTP {status}")
        return json.loads(body.decode("utf-8"))

    @chute.cord(public_api_path="/v1/execution/witness", public_api_method="GET")
    async def execution_witness(self: Any) -> dict[str, Any]:
        status, _, body = await asyncio.to_thread(
            _unix_request, "GET", "/v1/execution/witness", timeout=10.0
        )
        if status != 200:
            raise RuntimeError(f"/v1/execution/witness returned HTTP {status}")
        return json.loads(body.decode("utf-8"))

    @chute.cord(public_api_path="/v1/e2e/key", public_api_method="GET")
    async def e2e_key(self: Any) -> dict[str, Any]:
        status, _, body = await asyncio.to_thread(
            _unix_request, "GET", "/v1/e2e/key", timeout=10.0
        )
        if status != 200:
            raise RuntimeError(f"/v1/e2e/key returned HTTP {status}")
        return json.loads(body.decode("utf-8"))

    @chute.cord(public_api_path="/health", public_api_method="GET")
    async def health(self: Any) -> dict[str, Any]:
        report = await asyncio.to_thread(verify_backend_startup)
        return {
            "status": "ok",
            "backend": report["capabilities"]["backend"],
            "confidential": True,
            "execution_witness": True,
            "files_changed": False,
        }


if __name__ == "__main__":
    start_tensorfold_backend()
