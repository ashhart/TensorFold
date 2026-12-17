"""Local native-server transport for the exact draft parity device check."""
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
from urllib.parse import urlsplit
import urllib.request


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _positive_timeout(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a positive finite number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return parsed


def _valid_port(value, allow_zero=False):
    minimum = 0 if allow_zero else 1
    require(type(value) is int and minimum <= value <= 65535, "invalid TCP port")
    return value


def _valid_http_url(url):
    require(isinstance(url, str) and bool(url), "invalid HTTP URL")
    parsed = urlsplit(url)
    require(parsed.scheme in ("http", "https") and bool(parsed.hostname), "only HTTP(S) URLs are allowed")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("invalid HTTP URL port") from exc
    require(port != 0, "invalid HTTP URL port")


MAX_DEPTH = 64


def read_json(text):
    def invalid(value):
        raise ValueError(f"nonfinite JSON number: {value}")
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="strict")
    elif not isinstance(text, str):
        raise ValueError("JSON input must be str or bytes")
    try:
        parsed = json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid)
    except RecursionError as exc:
        raise ValueError("JSON nesting limit exceeded") from exc
    stack = [(parsed, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise ValueError("JSON nesting limit exceeded")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("nonfinite JSON number")
        if isinstance(item, dict):
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)
    return parsed


def save_json(path, value):
    path = Path(path)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_identity(path):
    path = Path(path)
    configs = {name: sha256(path / name) for name in ("config.json", "model.safetensors.index.json", "tokenizer.json",
                                                                  "tokenizer_config.json", "generation_config.json",
                                                                  "special_tokens_map.json")
               if (path / name).is_file()}
    weights = []
    for item in sorted(path.glob("*.safetensors")):
        stat = item.stat()
        weights.append([item.name, stat.st_size, stat.st_mtime_ns, stat.st_ino])
    return {"config_sha256": configs, "root_weight_metadata": weights,
            "scope": "config/index hashes and root safetensors metadata; not a full weight digest"}


def unused_port(requested):
    _valid_port(requested, allow_zero=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", requested))
        return probe.getsockname()[1]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("local server redirect refused")


def fetch(opener, url, body, timeout):
    _valid_http_url(url)
    timeout = _positive_timeout(timeout, "timeout")
    data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with opener.open(request, timeout=timeout) as response:
            data = response.read((16 << 20) + 1)
            remaining = getattr(response, "length", None)
    except http.client.HTTPException as exc:
        raise OSError(f"native HTTP response incomplete or invalid: {exc}") from exc
    require(len(data) <= 16 << 20, "native response exceeds 16 MiB")
    if type(remaining) is int and remaining > 0:
        raise OSError("native HTTP response incomplete or truncated")
    return read_json(data)


def startup_drafts(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    labels = re.findall(r"\bserving [^\r\n]*; drafts:\s*([^;\r\n]+); context:", text)
    return labels[0].strip() if labels else None


class NativeServer:
    def __init__(self, command, model_name, port, directory, environ, startup_timeout, request_timeout):
        require(isinstance(command, (list, tuple)) and bool(command) and all(isinstance(part, str) and bool(part) for part in command),
                "server command must be a non-empty sequence of strings")
        require(isinstance(model_name, str) and bool(model_name), "model_name must be a non-empty string")
        _valid_port(port, allow_zero=False)
        self.command, self.model_name, self.port = list(command), model_name, port
        self.directory, self.environ = Path(directory), environ
        self.startup_timeout = _positive_timeout(startup_timeout, "startup_timeout")
        self.request_timeout = _positive_timeout(request_timeout, "request_timeout")
        self.log_path = self.directory / "server.log"
        self.process = self.log = None
        self.health = None
        self.returncode = None
        self.killed = False
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def alive(self):
        if self.process is None:
            raise RuntimeError("native server is not running")
        code = self.process.poll()
        if code is not None:
            raise RuntimeError(f"native server exited {code}; see {self.log_path.name}")

    def __enter__(self):
        self.log = self.log_path.open("wb")
        try:
            self.process = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT,
                                            cwd=Path.cwd(), env=self.environ)
            deadline = time.monotonic() + self.startup_timeout
            while time.monotonic() < deadline:
                self.alive()
                try:
                    health = fetch(self.opener, f"http://127.0.0.1:{self.port}/health", None, 1)
                except (urllib.error.URLError, TimeoutError, OSError):
                    time.sleep(0.1)
                    continue
                require(isinstance(health, dict) and health.get("model") == self.model_name,
                        "health does not identify the newly started server")
                if health.get("status") == "ok" and health.get("warming") is False:
                    self.alive()
                    self.health = health
                    return self
                time.sleep(0.1)
            raise TimeoutError("native server startup timed out")
        except BaseException:
            self.close()
            raise

    def request(self, body):
        require(isinstance(body, dict), "request body must be a JSON object")
        self.alive()
        result = fetch(self.opener, f"http://127.0.0.1:{self.port}/v1/" + ("chat/completions" if "messages" in body else "completions"),
                       body, self.request_timeout)
        self.alive()
        return result

    def close(self):
        try:
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        self.killed = True
                        self.process.kill()
                        try:
                            self.process.wait(timeout=10)
                        except subprocess.TimeoutExpired as exc:
                            raise TimeoutError("owned native process did not exit after kill") from exc
                self.returncode = self.process.poll()
        finally:
            if self.log is not None and not self.log.closed:
                self.log.close()

    def draft_label(self):
        return startup_drafts(self.log_path) if self.log_path.exists() else None

    def __exit__(self, kind, value, traceback):
        try:
            if kind is None:
                self.alive()
        finally:
            self.close()
        return False
