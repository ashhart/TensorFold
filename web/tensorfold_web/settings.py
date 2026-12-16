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
    # Myelin (macOS): the engine's --myelin kernel search; installs only kernels whose output bytes match
    myelin: bool = False
    # The Myelin Hive: signed kernel genomes from pinned publishers (off: no key file, no network)
    myelin_hive: bool = False
    myelin_hive_publishers: list[str] = field(default_factory=list)   # Ed25519 public keys, 64 hex digits each
    # External Myelin synthesizer endpoint: off by default; when on, sends kernel source, chip and timings there
    myelin_synth_external: bool = False
    myelin_synth_endpoint: str = ""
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
        elif key in ("remote", "share", "setup_hidden", "cortheon", "myelin", "myelin_hive", "myelin_synth_external",
                     "release_notice"):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            out[key] = value
        elif key == "myelin_hive_publishers":
            listed = isinstance(value, list) and all(isinstance(k, str) for k in value)
            keys = [k.strip().lower() for k in value] if listed else None
            if keys is None or not all(len(k) == 64 and all(c in "0123456789abcdef" for c in k) for k in keys):
                raise ValueError("myelin_hive_publishers must be a list of Ed25519 public keys, 64 hex digits each")
            out[key] = sorted(set(keys))
        elif key == "myelin_synth_endpoint":
            from .myelin_hive import registry_url_allowed

            if not isinstance(value, str):
                raise ValueError("myelin_synth_endpoint must be a URL string")
            cleaned = value.strip().rstrip("/")
            if not registry_url_allowed(cleaned):
                raise ValueError("myelin_synth_endpoint must be https://, http:// to loopback, or empty")
            out[key] = cleaned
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
            from . import native  # whatever engine runs them: TensorFold Web sets these itself

            for a in value:
                flag = a.partition("=")[0]
                if flag in native.SECRET:
                    raise ValueError(f"{flag} would put a secret on the command line: {native.SECRET[flag]}")
                if native.managed(flag):
                    raise ValueError(f"{flag} is set by TensorFold Web: {native.managed(flag)}")
            out[key] = value
    return out


def _engine_url(value: object) -> str:
    """An http(s) address with a host and, when given, a numeric port; the trailing slash dropped."""

    if not isinstance(value, str) or not value.startswith(("http://", "https://")):
        raise ValueError("engine_url must start with http:// or https://")
    parts = urlsplit(value)
    if not parts.hostname:
        raise ValueError("engine_url needs a host, such as http://spark.local:8080")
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
    return Settings(**{k: v for k, v in data.items() if k in Settings.__dataclass_fields__})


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
