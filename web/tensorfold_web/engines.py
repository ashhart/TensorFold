
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Protocol
from urllib.parse import urlsplit

import httpx
from httpx import URL, InvalidURL

from . import native
from .settings import Settings, engine_root

_MAX_JSON_DEPTH = 128


@dataclass
class Launch:
    kind: str                        # "native" or "python"
    cmd: list[str]
    env: dict[str, str]
    notes: list[str] = field(default_factory=list)


class Launcher(Protocol):
    kind: str

    def available(self) -> bool: ...

    def launch(self, model: str, s: Settings, drafter: str | None = None, slide: str | None = None) -> Launch: ...


class NativeLauncher:
    kind = "native"

    def available(self) -> bool:
        return native.find_binary() is not None

    def launch(self, model: str, s: Settings, drafter: str | None = None, slide: str | None = None) -> Launch:
        binary = native.find_binary()
        if binary is None:
            raise RuntimeError("TensorFold's native engine is not installed (brew install ashhart/tensorfold/tensorfold)")
        cmd, env, notes = native.build_command(binary, model, s, drafter=drafter, slide=slide)
        return Launch("native", cmd, env, notes)


class PythonLauncher:
    kind = "python"

    def available(self) -> bool:
        from .engine import tensorfold_command

        return tensorfold_command() is not None

    def launch(self, model: str, s: Settings, drafter: str | None = None, slide: str | None = None) -> Launch:
        # the Python line finds a model's drafter itself
        from .engine import build_command

        cmd, env = build_command(model, s)
        _, dropped = native.safe_extra(list(s.extra_args))
        notes = [f"extra flag {f} left out: TensorFold Web sets it itself" for f in dropped]
        return Launch("python", cmd, env, notes)


def choose(native_model: bool) -> Launcher:
    """The launcher for a model: the native engine when the model is qualified there and it is installed."""

    if native_model:
        launcher: Launcher = NativeLauncher()
        if not launcher.available():
            raise RuntimeError("this model runs on TensorFold's native engine, which is not installed "
                               "(brew install ashhart/tensorfold/tensorfold)")
        return launcher
    launcher = PythonLauncher()
    if not launcher.available():
        raise RuntimeError("this model still needs TensorFold's Python line (0.6.6), which is not installed")
    return launcher


# -- engines TensorFold Web only reaches -------------------------------------------------------------------------------

# `owned_by` in /v1/models, as each server fills it
OWNED_BY = {"tensorfold": "TensorFold", "vllm": "vLLM", "sglang": "SGLang", "llamacpp": "llama.cpp",
            "llama.cpp": "llama.cpp", "mlx-lm": "MLX-LM"}


@dataclass
class Endpoint:
    url: str
    engine: str | None = None        # None: nothing answers, or not an OpenAI-compatible server
    version: str | None = None
    models: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)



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
                raise ValueError("JSON nesting exceeds the limit")
        elif char in "]}":
            depth -= 1


def _response_json(response: httpx.Response) -> object:
    text = response.content.decode(json.detect_encoding(response.content))
    _check_json_depth(text)
    return json.loads(text)


def _json(client: httpx.Client, url: str, headers: dict) -> dict | None:
    try:
        r = client.get(url, headers=headers)
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        body = _response_json(r)
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def identify(url: str, *, key: str | None = None, client: httpx.Client | None = None) -> Endpoint:

    try:
        if not isinstance(url, str) or any(ord(c) <= 32 or ord(c) == 127 for c in url):
            raise ValueError("invalid engine address")
        parts = urlsplit(url)
        if parts.port == 0:
            raise ValueError("invalid engine port")
        parsed = URL(url)
        if parsed.scheme not in ("http", "https") or not parsed.host or parsed.userinfo:
            raise ValueError("engine address needs an HTTP host without credentials")
        if key is not None and (not isinstance(key, str) or not key.isascii() or
                                any(ord(c) < 32 or ord(c) == 127 for c in key)):
            raise ValueError("invalid API key header")
    except (ValueError, InvalidURL) as exc:
        return Endpoint(url if isinstance(url, str) else "", error=str(exc)[:200])
    base = engine_root(url)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    own = client or httpx.Client(trust_env=False, timeout=3.0)
    try:
        try:
            r = own.get(base + "/v1/models", headers=headers)
        except httpx.HTTPError as exc:
            return Endpoint(base, error=f"nothing answers: {exc}"[:200])
        if r.status_code == 401:
            return Endpoint(base, error="the server wants an API key")
        if r.status_code != 200:
            return Endpoint(base, error=f"/v1/models answered {r.status_code}")
        try:
            data = _response_json(r).get("data")
        except (ValueError, AttributeError):
            return Endpoint(base, error="/v1/models is not OpenAI-compatible")
        if data is None:  # No "data", or null: the server lists no models.
            data = []
        if not isinstance(data, list):
            return Endpoint(base, error="/v1/models is not OpenAI-compatible")
        # an id is the text a request names the model by: a number or an object there is no model name
        ep = Endpoint(base, models=[m["id"] for m in data
                                    if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]])
        owners = {str(m.get("owned_by", "")).lower() for m in data if isinstance(m, dict)}
        ep.engine = next((OWNED_BY[o] for o in owners if o in OWNED_BY), None)
        if ep.engine is None and (v := _json(own, base + "/api/version", headers)) and "version" in v:
            ep.engine, ep.version = "Ollama", str(v["version"])
        elif ep.engine is None and (p := _json(own, base + "/props", headers)) and (
                "default_generation_settings" in p or "build_info" in p):
            ep.engine, ep.version = "llama.cpp", p.get("build_info")
        elif ep.engine is None and (g := _json(own, base + "/get_server_info", headers)) and "version" in g:
            ep.engine, ep.version = "SGLang", str(g["version"])
        elif ep.engine is None and (v := _json(own, base + "/version", headers)) and "version" in v:
            ep.engine, ep.version = "vLLM", str(v["version"])
        if ep.engine == "vLLM" and ep.version is None and (v := _json(own, base + "/version", headers)) and v.get("version"):
            ep.version = str(v["version"])
        ep.engine = ep.engine or "OpenAI-compatible"
        return ep
    finally:
        if client is None:
            own.close()
