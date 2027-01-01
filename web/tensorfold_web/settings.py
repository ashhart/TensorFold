"""TensorFold Web settings on disk: the engine's address, the memory budget, the chosen model, launch flags and the API key."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import secrets
import threading
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_ENGINE = "http://127.0.0.1:8080"
MODEL_CHARS = 4096
API_KEY_CHARS = 400


def config_dir() -> Path:
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Application Support" / "TensorFold Web"
    if platform.system() == "Windows":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "TensorFold Web"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "tensorfold-web"


def engine_root(url: str) -> str:
    """Accept an OpenAI API base URL while keeping the server's reverse-proxy prefix."""

    with contextlib.suppress(ValueError):
        parts = urlsplit(url)
        path = parts.path.rstrip("/")
        if parts.scheme in ("http", "https") and parts.netloc and path.endswith("/v1"):
            return parts._replace(path=path.removesuffix("/v1")).geturl()
    return url.rstrip("/")


@dataclass
class Settings:
    engine_url: str = DEFAULT_ENGINE
    remote: bool = False                 # the engine runs elsewhere; TensorFold Web only watches it
    model: str | None = None             # the checkpoint to serve
    budget_fraction: float | None = None # None: TensorFold's default (70%)
    context: int | None = None           # None: let TensorFold size it
    thinking: str = "default"            # "default", "on", "off"
    extra_args: list[str] = field(default_factory=list)
    share: bool = False                  # bind the engine on every interface; the API key then protects it
    api_key: str | None = None           # the engine's API key, generated when sharing is turned on
    # Cortheon's reasoning and web research in the engine (1.0.9 on; 1.0.11 for its fixes)
    cortheon: bool = False
    theme: str = "system"
    energy_price: float | None = None    # electricity, per kWh, for the Bench's energy cost
    currency: str = "EUR"
    setup_hidden: bool = False           # the first-run checklist put away; Settings keeps the same checks
    release_notice: bool = False         # with `--release-notice`: show when GitHub lists a newer engine release

    def to_dict(self, *, mask: bool = False) -> dict:
        d = asdict(self)
        if mask and d.get("api_key"):
            d["api_key"] = "•" * 8
        d["api_key_set"] = bool(self.api_key)
        return d

    def engine_port(self) -> int:
        return urlsplit(self.engine_url).port or 8080


THINKING = ("default", "on", "off")
THEMES = ("system", "light", "dark")
EXACT_KV_MODES = frozenset({"bf16", "fp16"})
EXACT_PROMPT_MODES = frozenset({"bf16", "fp16", "fp32"})
KV_PRECISION_FLAGS = frozenset({"--kv-cache", "--kv-cache-type", "--kv-cache-dtype"})


def _refuse_lossy_extra_args(args: list[str]) -> None:
    """Refuse retired lossy runtime flags in extra_args under the Zero-Lossy Pledge."""
    i = 0
    while i < len(args):
        raw = args[i].strip()
        flag, sep, inline_val = raw.partition("=")
        low_flag = flag.lower()
        if (low_flag in ("--layer-skip", "--early-exit", "--fast-math", "--use-fast-math", "--use_fast_math",
                         "--expert-drop", "--drop-experts", "--kv-evict",
                         "--attention-sink-drop", "--kv-quant", "--w4a8", "--w8a8")
                or (low_flag.startswith("-") and ("lossy" in low_flag or "approx" in low_flag)
                    and "zero-lossy" not in low_flag and not low_flag.startswith("--no-"))):
            raise ValueError(f"{flag} is refused under TensorFold's Zero-Lossy Pledge")
        if low_flag in KV_PRECISION_FLAGS:
            val = inline_val if sep else (args[i + 1] if i + 1 < len(args) else "")
            if val.strip().lower() not in EXACT_KV_MODES:
                raise ValueError(f"{flag} {val!r} is refused: only verbatim bf16 or fp16 KV cache is allowed")
            if not sep and i + 1 < len(args):
                i += 1
        elif low_flag == "--prompt-precision":
            val = inline_val if sep else (args[i + 1] if i + 1 < len(args) else "")
            if val.strip().lower() not in EXACT_PROMPT_MODES:
                raise ValueError(f"{flag} {val!r} is refused under TensorFold's Zero-Lossy Pledge")
            if not sep and i + 1 < len(args):
                i += 1
        i += 1


def validate(patch: dict) -> dict:
    """The fields a client may set, with their types checked; raises ValueError naming the first bad one."""

    out: dict = {}
    for key, value in patch.items():
        if key not in Settings.__dataclass_fields__:
            continue                                   # unknown fields are ignored
        if key == "engine_url":
            out[key] = _engine_url(value)
        elif key == "api_key":
            if value is not None and (not isinstance(value, str) or not value.strip() or
                                      len(value) > API_KEY_CHARS or any(not 32 <= ord(c) <= 126 for c in value)):
                raise ValueError(f"api_key must be 1 to {API_KEY_CHARS} printable ASCII characters, or null to forget it")
            out[key] = value.strip() if value else None
        elif key in ("remote", "share", "setup_hidden", "cortheon", "release_notice"):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            out[key] = value
        elif key == "model":
            if value is not None and (not isinstance(value, str) or not 0 < len(value) <= MODEL_CHARS or
                                      any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} or c in "\u2028\u2029" for c in value)):
                raise ValueError(f"model must be 1 to {MODEL_CHARS} characters without controls or newlines, or null")
            out[key] = value
        elif key == "budget_fraction":
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not 0.3 <= value <= 0.95):
                raise ValueError("budget_fraction must be between 0.3 and 0.95, or null")
            out[key] = None if value is None else float(value)
        elif key == "context":
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1024):
                raise ValueError("context must be at least 1024 tokens, or null")
            out[key] = value
        elif key == "thinking":
            if value not in THINKING:
                raise ValueError(f"thinking must be one of {', '.join(THINKING)}")
            out[key] = value
        elif key == "energy_price":
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not 0 < value <= 10):
                raise ValueError("energy_price must be a price per kWh above 0 and at most 10, or null")
            out[key] = None if value is None else float(value)
        elif key == "currency":
            # ASCII letters only: isalpha() takes "ÄÖÜ" too, a code the page cannot format a price in
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z]{3}", value.strip()):
                raise ValueError("currency must be a three-letter code, such as EUR or USD")
            out[key] = value.strip().upper()
        elif key == "theme":
            if value not in THEMES:
                raise ValueError(f"theme must be one of {', '.join(THEMES)}")
            out[key] = value
        elif key == "extra_args":
            if not isinstance(value, list) or not all(isinstance(a, str) for a in value):
                raise ValueError("extra_args must be a list of strings")
            if len(value) > 64 or any(len(a) > 1024 or any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in a) for a in value):
                raise ValueError("extra_args takes at most 64 one-line values without control characters")
            from . import native  # whatever engine runs them: TensorFold Web sets these itself

            for a in value:
                flag = a.partition("=")[0]
                if flag in native.SECRET:
                    raise ValueError(f"{flag} would put a secret on the command line: {native.SECRET[flag]}")
                if native.managed(flag):
                    raise ValueError(f"{flag} is set by TensorFold Web: {native.managed(flag)}")
            _refuse_lossy_extra_args(value)
            out[key] = value
    return out


def _engine_url(value: object) -> str:
    """An http(s) address with a host and, when given, a numeric port; the trailing slash dropped."""

    if not isinstance(value, str) or not value.startswith(("http://", "https://")):
        raise ValueError("engine_url must start with http:// or https://")
    if len(value) > 2048 or any(ord(ch) <= 0x20 or ord(ch) == 0x7f or not ch.isascii() for ch in value):
        raise ValueError("engine_url must be one line of plain ASCII, without spaces or control characters")
    parts = urlsplit(value)
    if not parts.hostname:
        raise ValueError("engine_url needs a host, such as http://spark.local:8080")
    if not re.fullmatch(r"[a-z0-9._-]+|[0-9a-f:.]+", parts.hostname):
        raise ValueError("engine_url's host must be a name or an IP address, such as http://spark.local:8080")
    if "?" in value or "#" in value or not re.fullmatch(r"[A-Za-z0-9._~/-]*", parts.path):
        raise ValueError("engine_url takes a scheme, host, port and plain path only, such as http://spark.local:8080")
    if parts.username or parts.password:
        raise ValueError("engine_url must not carry a user or password: put the key in the API key field")
    try:
        parts.port  # noqa: B018  (raises on a port that is not a number)
    except ValueError as exc:
        raise ValueError("engine_url has a port that is not a number") from exc
    if parts.path.rstrip("/").endswith("/engine") or "/engine/" in parts.path:
        raise ValueError("engine_url is a TensorFold Web's relay (/engine): give the engine's own address, such as "
                         "http://127.0.0.1:8080")
    return value.rstrip("/")


def new_api_key() -> str:
    return "tf-" + secrets.token_urlsafe(24)


def path() -> Path:
    return config_dir() / "settings.json"


def _bounded_json(text: str, limit: int = 64) -> bool:
    depth, quoted, escaped = 0, False, False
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
            if depth > limit:
                return False
        elif char in "]}":
            depth -= 1
    return True


def load() -> Settings:
    try:
        text = path().read_text()
        if not _bounded_json(text):
            return Settings()
        data = json.loads(text)
    except (OSError, ValueError):
        return Settings()
    if not isinstance(data, dict):
        return Settings()
    s = Settings(**{k: v for k, v in data.items() if k in Settings.__dataclass_fields__})
    try:
        _engine_url(s.engine_url)                       # checked as the settings API checks it; kept as saved
    except ValueError:                                  # a file edited by hand: the default address, not a broken one
        s.engine_url = Settings().engine_url
    if isinstance(s.extra_args, list):
        try:
            _refuse_lossy_extra_args([a for a in s.extra_args if isinstance(a, str)])
        except ValueError:
            s.extra_args = []
    return s


def secure_config_dir() -> Path:

    p = config_dir()
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        os.chmod(p, 0o700)
        for f in [*p.glob("*.sqlite*"), *p.glob("*.log*"), *p.glob("*.json")]:
            with contextlib.suppress(OSError):
                if f.is_file():
                    os.chmod(f, 0o600)
    return p


def write_private(p: Path, text: str) -> None:

    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}-{os.getpid()}-{threading.get_ident()}.tmp")   # one writer, one temporary file
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)                    # a leftover file of the same name keeps its old mode otherwise
        with os.fdopen(fd, "w") as f:
            f.write(text)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(p)


def save(s: Settings) -> None:
    """Atomic, and readable by this user only: the file may hold the engine's API key."""

    write_private(path(), json.dumps(asdict(s), indent=1))
