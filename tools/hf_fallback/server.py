"""Experimental opt-in HTTP bridge for architectures absent from TensorFold's native registry."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import socket
import stat
import sys
from urllib.parse import urlsplit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.hf_fallback.runtime import Runtime

MAX_BODY_BYTES = 16 << 20


def loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def read_key(path):
    if not path:
        return None
    if Path(path).is_symlink():
        raise ValueError("API key file must be an owner-only regular file; use chmod 600")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (os.name != "nt" and (st.st_mode & 0o077)):
            raise ValueError("API key file must be an owner-only regular file; use chmod 600")
        data = bytearray()
        while len(data) < 4097:
            chunk = os.read(fd, 4097 - len(data))
            if not chunk:
                break
            data.extend(chunk)
        if len(data) > 4096:
            raise ValueError("API key file exceeds 4096 bytes")
    finally:
        os.close(fd)
    key = bytes(data).strip()
    if not key or any(c < 33 or c > 126 for c in key):
        raise ValueError("API key file must contain one nonempty ASCII bearer token of at most 4096 bytes")
    return key


def chunks(result):
    base = {key: result[key] for key in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    choice = result["choices"][0]
    message = choice["message"]
    deltas = [{"role": "assistant"}]
    for name in ("reasoning_content", "content"):
        value = message.get(name)
        if value:
            deltas.extend({name: value[i:i + 64]} for i in range(0, len(value), 64))
    if message.get("tool_calls"):
        deltas.append({"tool_calls": [dict(call, index=i) for i, call in enumerate(message["tool_calls"])]})
    for delta in deltas:
        yield dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}])
    yield dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
               usage=result["usage"])


class Handler(BaseHTTPRequestHandler):
    server_version = "TensorFoldHFFallback/1"
    sys_version = ""

    def log_message(self, format, *args):
        pass

    def send_json(self, status, value):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.send_json(status, {"error": {"message": message, "type": "invalid_request_error"}})

    def authorized(self):
        headers = self.headers.get_all("Host", [])
        try:
            if len(headers) != 1 or any(c.isspace() for c in headers[0]):
                raise ValueError("invalid Host")
            parsed = urlsplit("//" + headers[0])
            host = parsed.hostname
            if not host or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
                raise ValueError("invalid Host")
            if parsed.port not in (None, self.server.server_port):
                raise ValueError("invalid Host port")
            if self.server.loopback_only:
                if host not in ("127.0.0.1", "::1", "localhost"):
                    raise ValueError("loopback Host required")
        except ValueError:
            self.error(403, "untrusted Host header")
            return False
        key = self.server.api_key
        auth = self.headers.get_all("Authorization", [])
        supplied = auth[0].encode("utf-8") if len(auth) == 1 else b""
        if key and not hmac.compare_digest(supplied, b"Bearer " + key):
            self.error(401, "bearer authentication required")
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        runtime = self.server.runtime
        if self.path == "/health":
            self.send_json(200, runtime.health())
        elif self.path == "/v1/models":
            info = runtime.health()
            item = {"id": runtime.model_id, "object": "model", "created": 0, "owned_by": "local",
                    **{key: info[key] for key in ("backend", "device", "model_type", "capabilities")}}
            self.send_json(200, {"object": "list", "data": [item]})
        else:
            self.error(404, "unknown endpoint")

    def do_POST(self):
        if not self.authorized():
            return
        methods = {"/v1/chat/completions": self.server.runtime.chat,
                   "/v1/embeddings": self.server.runtime.embeddings, "/v1/rerank": self.server.runtime.rerank}
        if self.path not in methods:
            return self.error(404, "unknown endpoint")
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            return self.error(400, "one numeric Content-Length is required; chunked bodies are unsupported")
        if len(lengths[0]) > 8:
            return self.error(413, "request body too large")
        length = int(lengths[0])
        if length > MAX_BODY_BYTES:
            return self.error(413, "request body too large")
        try:
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("incomplete request body")
            request = json.loads(data)
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
            if request.get("model", self.server.runtime.model_id) != self.server.runtime.model_id:
                raise ValueError("model does not match the served model")
            if "stream" in request and type(request["stream"]) is not bool:
                raise ValueError("stream must be a boolean")
            result = methods[self.path](request)
        except (ValueError, TypeError, KeyError) as exc:
            return self.error(400, str(exc))
        except Exception:
            return self.error(500, "Transformers inference failed; check model compatibility and available memory")
        if self.path == "/v1/chat/completions" and request.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                for chunk in chunks(result):
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_json(200, result)

    def setup(self):
        super().setup()
        self.connection.settimeout(30)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, runtime, api_key=None):
        self.bind_host = address[0]
        self.loopback_only = loopback(self.bind_host)
        if not self.loopback_only and not api_key:
            raise ValueError("non-loopback binding requires --api-key-file")
        self.runtime, self.api_key = runtime, api_key
        if ":" in self.bind_host:
            self.address_family = socket.AF_INET6
        super().__init__(address, Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Vision input accepts base64 image data URIs only; local paths and remote URLs are refused."))
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", choices=("auto", "cuda", "rocm", "mps", "cpu"), default="auto")
    parser.add_argument("--cache-dir")
    parser.add_argument("--api-key-file")
    parser.add_argument("--revision")
    args = parser.parse_args(argv)
    try:
        key = read_key(args.api_key_file)
        if not loopback(args.host) and not key:
            raise ValueError("non-loopback binding requires --api-key-file")
        runtime = Runtime(args.model, args.device, args.cache_dir, args.revision)
        with Server((args.host, args.port), runtime, key) as server:
            print(f"Hugging Face fallback: {runtime.model_type} on {runtime.device}", file=sys.stderr)
            server.serve_forever()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(str(exc).replace("\n", " "), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
