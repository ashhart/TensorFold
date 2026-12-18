"""Bridge tests exercise HTTP and inference contracts with no optional dependencies."""
import concurrent.futures
import contextlib
import hashlib
import http.client
import importlib
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.hf_fallback.cache import ResponseCache
from tools.hf_fallback.fakes import Config, libraries
from tools.hf_fallback import runtime as adapter
from tools.hf_fallback import server


class MemoryConnection:
    def __init__(self, request):
        self.input = io.BytesIO(request)
        self.output = io.BytesIO()

    def makefile(self, *args):
        return self.input

    def sendall(self, data):
        self.output.write(data)

    def settimeout(self, timeout):
        pass


class Devices(unittest.TestCase):
    def test_auto_priority_and_exact_backend(self):
        for cuda, rocm, mps, expected in ((True, False, True, "cuda"), (True, True, True, "rocm"),
                                          (False, False, True, "mps"), (False, False, False, "cpu")):
            torch = libraries(cuda, rocm, mps)[0]
            self.assertEqual(expected, adapter.select_device("auto", torch))
            self.assertEqual(expected, adapter.select_device(expected, torch))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            adapter.select_device("cuda", libraries()[0])
        with self.assertRaises(ValueError):
            adapter.select_device("cuda", libraries(True, True)[0])
        with self.assertRaises(ValueError):
            adapter.select_device("bad", libraries()[0])

    def test_import_has_no_optional_dependencies(self):
        with patch.dict("sys.modules", {"torch": None, "transformers": None}):
            importlib.reload(server)
            importlib.reload(adapter)
            with self.assertRaisesRegex(RuntimeError, "pip install torch transformers accelerate"):
                adapter.dependencies()
            output = io.StringIO()
            with contextlib.redirect_stderr(output):
                self.assertEqual(2, server.main(["--model", "unused"]))
            self.assertEqual(1, len(output.getvalue().splitlines()))

    def test_native_type_exclusions_cover_all_registered_backends(self):
        root = Path(__file__).resolve().parents[2]
        protected = set(re.findall(r'"([a-z0-9_-]+)"', (root / "zig/src/cli/hf_native_types.zig").read_text()))
        paths = list((root / "zig/src/native").glob("*_families.zig"))
        paths += [root / "zig/src/native" / (name + ".zig") for name in ("cpu", "xpu", "vulkan", "dsv41")]
        paths += [p for p in (root / "zig/src/families").rglob("*.zig") if "test" not in p.stem]
        for path in paths:
            if path.exists():
                types = set(re.findall(r'\.model_type\s*=\s*"([^"]+)"', path.read_text().split("\ntest ")[0])) if path.parent.name == "native" else set()
                source = path.read_text().split("\ntest ")[0]
                if path.parent.name != "native":
                    types.update(re.findall(r'pub const model_type\s*(?::[^=]+)?=\s*"([^"]+)"', source))
                    for aliases in re.findall(r'pub const (?:cuda_)?also_model_types\s*[^=;]*=\s*&?\.\{([^}]+)', source):
                        types.update(re.findall(r'"([^"]+)"', aliases))
                self.assertFalse(types - protected, f"unprotected native types in {path.name}: {types - protected}")


class Cache(unittest.TestCase):
    def test_hit_miss_corruption_identity_and_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = ResponseCache(directory)
            key = cache.key("model", "rev", {"b": 2, "a": 1}, {"temperature": 0})
            self.assertEqual(key, cache.key("model", "rev", {"a": 1, "b": 2}, {"temperature": 0}))
            self.assertIsNone(cache.get(key))
            self.assertNotEqual(key, cache.key("model", "rev2", {"a": 1, "b": 2}, {"temperature": 0}))
            self.assertNotEqual(key, cache.key("model2", "rev", {"a": 1, "b": 2}, {"temperature": 0}))
            self.assertNotEqual(key, cache.key("model", "rev", {"a": 1, "b": 2}, {"temperature": 1}))
            cache.put(key, {"answer": "hello"})
            self.assertEqual({"answer": "hello"}, cache.get(key))
            path = Path(directory, key + ".json")
            if os.name != "nt":
                self.assertEqual(0o700, stat.S_IMODE(Path(directory).stat().st_mode))
                self.assertEqual(0o600, stat.S_IMODE(path.stat().st_mode))
            path.write_text('{"torn":')
            self.assertIsNone(cache.get(key))
            cache.put(key, {"answer": "recovered"})
            record = json.loads(path.read_text())
            record["value"]["answer"] = "tampered"
            path.write_text(json.dumps(record))
            self.assertIsNone(cache.get(key))
            cache.put(key, {"answer": "recovered"})
            self.assertEqual({"answer": "recovered"}, cache.get(key))
            self.assertEqual([key + ".json"], os.listdir(directory))

    def test_atomic_publication_failure_and_concurrent_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = ResponseCache(directory)
            key = cache.key("model", "rev", "prompt", {})
            cache.put(key, {"value": "old"})
            with patch("os.replace", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    cache.put(key, {"value": "new"})
            self.assertEqual({"value": "old"}, cache.get(key))
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                list(pool.map(lambda i: cache.put(key, {"value": i}), range(16)))
            self.assertIn(cache.get(key)["value"], range(16))
            self.assertEqual([key + ".json"], os.listdir(directory))

    def test_symlink_cache_file_is_a_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = ResponseCache(directory)
            key = cache.key("m", "r", "p", {})
            try:
                Path(directory, key + ".json").symlink_to("missing")
            except OSError:
                if os.name == "nt":
                    self.skipTest("symlinks unavailable on Windows")
                raise
            self.assertIsNone(cache.get(key))

    def test_cache_works_without_posix_uid_or_open_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(os, "getuid", None, create=True), \
                    patch.object(os, "O_NOFOLLOW", 0, create=True), \
                    patch.object(os, "O_NONBLOCK", 0, create=True):
                cache = ResponseCache(directory)
                key = cache.key("m", "r", "p", {})
                cache.put(key, {"answer": "win"})
                self.assertEqual({"answer": "win"}, cache.get(key))


class Bridge(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.libs = libraries()
        self.dependencies = patch.object(adapter, "dependencies", return_value=self.libs[:2])
        self.dependencies.start()
        self.addCleanup(self.dependencies.stop)
        self.runtime = adapter.Runtime("Org/DayZero", cache_dir=self.temporary.name)
        self.httpd = SimpleNamespace(runtime=self.runtime, api_key=None, server_port=8080,
                                     loopback_only=True, bind_host="127.0.0.1")

    def request(self, method, path, payload=None, headers=None, raw=None):
        data = raw if raw is not None else json.dumps(payload) if payload is not None else ""
        headers = dict(headers or {})
        headers.setdefault("Host", "127.0.0.1:8080")
        if method == "POST":
            headers.setdefault("Content-Length", str(len(data.encode())))
        head = f"{method} {path} HTTP/1.1\r\n"
        head += "".join(f"{key}: {value}\r\n" for key, value in headers.items())
        connection = MemoryConnection((head + "\r\n" + data).encode())
        server.Handler(connection, ("127.0.0.1", 12345), self.httpd)
        response = http.client.HTTPResponse(MemoryConnection(connection.output.getvalue()))
        response.begin()
        return response.status, response.getheader("Content-Type"), response.read().decode()

    def chat(self, **overrides):
        return {"messages": [{"role": "user", "content": "hello"}], "temperature": 0, **overrides}

    def test_health_models_and_lazy_weight_loading(self):
        status, _, data = self.request("GET", "/health")
        health = json.loads(data)
        self.assertEqual(200, status)
        self.assertEqual("hf_transformers_fallback", health["backend"])
        self.assertEqual("cpu", health["device"])
        self.assertEqual("day_zero", health["model_type"])
        self.assertTrue(all(health["capabilities"][k] for k in ("chat", "embeddings", "rerank", "ssd_cache")))
        listing = json.loads(self.request("GET", "/v1/models")[2])
        self.assertEqual("Org/DayZero", listing["data"][0]["id"])
        self.assertEqual("cpu", listing["data"][0]["device"])
        self.assertEqual([], self.libs[4])
        self.assertEqual(404, self.request("GET", "/missing")[0])

    def test_nonstreaming_greedy_reasoning_and_cache(self):
        status, _, data = self.request("POST", "/v1/chat/completions", self.chat(max_tokens=12))
        result = json.loads(data)
        self.assertEqual(200, status, data)
        self.assertEqual("Answer", result["choices"][0]["message"]["content"])
        self.assertEqual("analysis", result["choices"][0]["message"]["reasoning_content"])
        self.assertEqual({"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}, result["usage"])
        model = self.libs[4][0]
        self.assertFalse(model.calls[0]["do_sample"])
        self.assertEqual(1, model.calls[0]["num_beams"])
        self.assertNotIn("temperature", model.calls[0])
        self.assertEqual(12, model.calls[0]["max_new_tokens"])
        self.assertFalse(self.libs[2].tokenize_options["add_special_tokens"])
        self.assertFalse(self.libs[5][0]["trust_remote_code"])
        second = json.loads(self.request("POST", "/v1/chat/completions", self.chat(max_tokens=12))[2])
        self.assertEqual(1, len(model.calls))
        self.assertNotEqual(result["id"], second["id"])
        self.assertEqual(200, self.request("POST", "/v1/chat/completions", self.chat(max_tokens=13))[0])
        self.assertEqual(2, len(model.calls))
        self.assertEqual(200, self.request("POST", "/v1/chat/completions", self.chat(temperature=0.7))[0])
        self.assertTrue(model.calls[-1]["do_sample"])
        self.assertEqual(0.7, model.calls[-1]["temperature"])

    def test_omitted_temperature_uses_greedy_generation_and_cache(self):
        request = {"messages": [{"role": "user", "content": "hello"}]}
        status, _, data = self.request("POST", "/v1/chat/completions", request)
        self.assertEqual(200, status, data)
        first = json.loads(data)
        model = self.libs[4][0]
        self.assertFalse(model.calls[0]["do_sample"])
        self.assertEqual(1, model.calls[0]["num_beams"])
        self.assertNotIn("temperature", model.calls[0])
        self.assertEqual(1, len(list(Path(self.temporary.name).glob("*.json"))))
        for payload in (request, dict(request, temperature=0)):
            status, _, data = self.request("POST", "/v1/chat/completions", payload)
            self.assertEqual(200, status, data)
            result = json.loads(data)
            self.assertEqual(first["choices"], result["choices"])
            self.assertNotEqual(first["id"], result["id"])
            self.assertEqual(1, len(model.calls))
        for _ in range(2):
            status, _, data = self.request("POST", "/v1/chat/completions", dict(request, temperature=0.7))
            self.assertEqual(200, status, data)
            self.assertTrue(model.calls[-1]["do_sample"])
            self.assertEqual(0.7, model.calls[-1]["temperature"])
        self.assertEqual(3, len(model.calls))
        self.assertEqual(1, len(list(Path(self.temporary.name).glob("*.json"))))

    def test_concurrent_greedy_requests_share_one_complete_cache_record(self):
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: self.runtime.chat(self.chat()), range(8)))
        self.assertEqual(1, len(self.libs[4][0].calls))
        self.assertEqual(8, len({r["id"] for r in results}))
        self.assertTrue(all(r["choices"][0]["message"]["content"] == "Answer" for r in results))

    def test_selected_devices_reach_health_and_rocm_uses_torch_cuda(self):
        for cuda, rocm, mps, backend in ((True, False, False, "cuda"), (True, True, False, "rocm"),
                                         (False, False, True, "mps"), (False, False, False, "cpu")):
            libs = libraries(cuda, rocm, mps)
            with patch.object(adapter, "dependencies", return_value=libs[:2]):
                current = adapter.Runtime("Org/DayZero")
                self.httpd.runtime = current
                health = json.loads(self.request("GET", "/health")[2])
                self.assertEqual(backend, health["device"])
                current.chat(self.chat())
                self.assertEqual("cuda" if rocm else backend, libs[4][0].target)

    def test_streaming_reasoning_content_finish_and_done(self):
        status, content_type, data = self.request("POST", "/v1/chat/completions", self.chat(stream=True))
        self.assertEqual(200, status)
        self.assertEqual("text/event-stream", content_type)
        chunks = [json.loads(line[6:]) for line in data.splitlines() if line.startswith("data: {")]
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
        self.assertEqual("assistant", deltas[0]["role"])
        self.assertEqual("analysis", "".join(d.get("reasoning_content", "") for d in deltas))
        self.assertEqual("Answer", "".join(d.get("content", "") for d in deltas))
        self.assertEqual("stop", chunks[-1]["choices"][0]["finish_reason"])
        self.assertTrue(data.endswith("data: [DONE]\n\n"))

    def test_tool_response_and_stream_format(self):
        self.libs[2].text = '<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>'
        tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
        result = json.loads(self.request("POST", "/v1/chat/completions", self.chat(tools=tools))[2])
        choice = result["choices"][0]
        self.assertEqual("tool_calls", choice["finish_reason"])
        call = choice["message"]["tool_calls"][0]
        self.assertEqual({"city": "Paris"}, json.loads(call["function"]["arguments"]))
        self.assertEqual("weather", call["function"]["name"])
        self.assertEqual(tools, self.libs[2].tools)
        data = self.request("POST", "/v1/chat/completions", self.chat(tools=tools, stream=True))[2]
        chunks = [json.loads(line[6:]) for line in data.splitlines() if line.startswith("data: {")]
        tool_delta = next(c["choices"][0]["delta"] for c in chunks if "tool_calls" in c["choices"][0]["delta"])
        self.assertEqual(0, tool_delta["tool_calls"][0]["index"])

    def test_embeddings_mask_padding_and_normalize(self):
        status, _, data = self.request("POST", "/v1/embeddings", {"input": ["north", "south"]})
        self.assertEqual(200, status, data)
        result = json.loads(data)
        self.assertEqual([1.0, 0.0], result["data"][0]["embedding"])
        self.assertEqual([0.0, 1.0], result["data"][1]["embedding"])
        self.assertEqual("embedding", result["data"][1]["object"])
        self.assertEqual(1, result["data"][1]["index"])
        self.assertEqual({"prompt_tokens": 3, "total_tokens": 3}, result["usage"])

    def test_rerank_sorted_and_top_n(self):
        status, _, data = self.request("POST", "/v1/rerank", {"query": "north", "documents": ["south", "north"]})
        self.assertEqual(200, status, data)
        result = json.loads(data)["results"]
        self.assertEqual([1, 0], [r["index"] for r in result])
        self.assertEqual([1.0, 0.0], [r["relevance_score"] for r in result])
        result = self.runtime.rerank({"query": "north", "documents": ["south", "north"], "top_n": 1})
        self.assertEqual(1, len(result["results"]))

    def test_host_and_bearer_auth_enforced_for_all_endpoints(self):
        for host in ("attacker.example", "127.0.0.1.attacker.example", "user@127.0.0.1", "127.0.0.1/path"):
            self.assertEqual(403, self.request("GET", "/health", headers={"Host": host})[0])
        for host in ("127.0.0.1", "localhost", "[::1]"):
            self.assertEqual(200, self.request("GET", "/health", headers={"Host": host})[0])
        self.httpd.api_key = b"secret-token"
        for method, path in (("GET", "/health"), ("GET", "/v1/models"), ("POST", "/v1/chat/completions"),
                             ("POST", "/v1/embeddings"), ("POST", "/v1/rerank")):
            self.assertEqual(401, self.request(method, path, self.chat() if method == "POST" else None)[0])
        self.assertEqual(401, self.request("GET", "/health", headers={"Authorization": "Bearer wrong"})[0])
        self.assertEqual(200, self.request("GET", "/health", headers={"Authorization": "Bearer secret-token"})[0])
        with self.assertRaisesRegex(ValueError, "requires --api-key-file"):
            server.Server(("0.0.0.0", 0), self.runtime)
        self.httpd.loopback_only = False
        self.assertEqual(401, self.request("GET", "/health", headers={"Host": "bridge.example"})[0])
        self.assertEqual(200, self.request("GET", "/health", headers={
            "Host": "bridge.example", "Authorization": "Bearer secret-token"})[0])

    def test_request_limits_and_validation(self):
        self.assertEqual(413, self.request("POST", "/v1/chat/completions", raw="", headers={
            "Content-Length": str(server.MAX_BODY_BYTES + 1)})[0])
        for headers in ({"Transfer-Encoding": "chunked"}, {"Content-Length": "-1"},
                        {"Content-Length": "1\r\nContent-Length: 1"}):
            self.assertEqual(400, self.request("POST", "/v1/chat/completions", raw="", headers=headers)[0])
        self.assertEqual(403, self.request("GET", "/health", headers={
            "Host": "127.0.0.1\r\nHost: localhost"})[0])
        for raw in ("{bad", "[]", "null"):
            self.assertEqual(400, self.request("POST", "/v1/chat/completions", raw=raw)[0])
        for params in ({"temperature": -1}, {"temperature": float("nan")}, {"max_tokens": 0},
                       {"max_tokens": True}, {"messages": []}, {"model": "other"}, {"stream": "yes"},
                       {"top_p": 0.5}):
            self.assertEqual(400, self.request("POST", "/v1/chat/completions", self.chat(**params))[0])
        self.assertEqual(400, self.request("POST", "/v1/embeddings", {"input": []})[0])
        self.assertEqual(400, self.request("POST", "/v1/rerank", {"query": "x", "documents": []})[0])
        self.assertEqual(400, self.request("POST", "/v1/embeddings", {"input": "x", "encoding_format": "base64"})[0])

    def test_images_data_uri_reaches_processor_and_text_models_refuse_images(self):
        config = Config()
        config.vision_config = {"enabled": True}
        self.libs[1].AutoConfig.from_pretrained = lambda *a, **k: config
        vision = adapter.Runtime("Org/Vision")
        with self.assertRaisesRegex(ValueError, "no vision processor"):
            self.runtime.chat({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "image.png"}}]}]})
        class Image:
            width, height = 1, 1
            def load(self):
                pass
            def convert(self, mode):
                return self
        with patch.dict("sys.modules", {"PIL": type("PIL", (), {"Image": type("Loader", (), {
                "open": lambda data: Image()})})}):
            image, digest = adapter.image_input("data:image/png;base64,eA==")
            self.assertEqual(hashlib.sha256(b"x").hexdigest(), digest)
            self.assertIsInstance(image, Image)
            self.httpd.runtime = vision
            status, _, data = self.request("POST", "/v1/chat/completions", {"messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
                    {"type": "text", "text": "describe"}]}]})
            self.assertEqual(200, status, data)
            self.assertIsInstance(self.libs[3].messages[0]["content"][0]["image"], Image)
        for url in ("https://example.org/image.png", "data:image/png;base64,!bad"):
            with self.assertRaises(ValueError):
                adapter.image_input(url)

    def test_local_image_paths_are_refused_over_http_before_filesystem_access(self):
        config = Config()
        config.vision_config = {"enabled": True}
        self.libs[1].AutoConfig.from_pretrained = lambda *a, **k: config
        self.httpd.runtime = adapter.Runtime("Org/Vision")
        path = Path(self.temporary.name, "image.png")
        path.write_bytes(b"x")
        urls = [str(path), "image.png", "../image.png"]
        link = Path(self.temporary.name, "linked.png")
        try:
            link.symlink_to(path)
            urls.append(str(link))
        except OSError:
            if os.name != "nt":
                raise
        for url in urls:
            with self.subTest(url=url), patch.object(Path, "is_file") as probe, patch.object(Path, "open") as opened:
                status, _, data = self.request("POST", "/v1/chat/completions", {"messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]})
                self.assertEqual(400, status, data)
                self.assertIn("local image paths are disabled", json.loads(data)["error"]["message"])
                probe.assert_not_called()
                opened.assert_not_called()
        self.assertEqual([], self.libs[4])

    def test_key_file_validation(self):
        path = Path(self.temporary.name, "key")
        path.write_text("secret-token\n")
        path.chmod(0o600)
        self.assertEqual(b"secret-token", server.read_key(path))
        self.assertIsNone(server.read_key(None))
        for value in ("", "two\ntokens", "x" * 4097):
            path.write_text(value)
            with self.assertRaises(ValueError):
                server.read_key(path)

    def test_key_file_requires_private_regular_file_and_refuses_symlinks(self):
        path = Path(self.temporary.name, "key")
        path.write_bytes(b"secret-token")
        if os.name != "nt":
            for mode in (0o644, 0o620, 0o602, 0o601):
                path.chmod(mode)
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "owner-only regular file"):
                    server.read_key(path)
        path.chmod(0o600)
        link = Path(self.temporary.name, "key-link")
        try:
            link.symlink_to(path)
        except OSError:
            if os.name != "nt":
                raise
        else:
            with self.assertRaises((OSError, ValueError)):
                server.read_key(link)
        with self.assertRaises((OSError, ValueError)):
            server.read_key(self.temporary.name)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes require POSIX")
    def test_key_file_refuses_fifo_without_blocking(self):
        path = Path(self.temporary.name, "key-pipe")
        os.mkfifo(path, 0o600)
        open_file = os.open
        def checked_open(path, flags):
            self.assertTrue(flags & os.O_NONBLOCK)
            return open_file(path, flags)
        with patch.object(os, "open", side_effect=checked_open):
            with self.assertRaisesRegex(ValueError, "owner-only regular file"):
                server.read_key(path)

    def test_key_file_size_is_checked_before_stripping_and_reads_reach_eof(self):
        path = Path(self.temporary.name, "key")
        path.write_bytes(b"secret-token\n")
        path.chmod(0o600)
        read_file = os.read
        with patch.object(os, "read", side_effect=lambda fd, size: read_file(fd, min(size, 2))):
            self.assertEqual(b"secret-token", server.read_key(path))
        path.write_bytes(b"x" * 4096)
        self.assertEqual(b"x" * 4096, server.read_key(path))
        for value in (b"x" * 4096 + b"\n", b"secret-token" + b" " * 4096 + b"trailing-token"):
            path.write_bytes(value)
            with self.subTest(size=len(value)), self.assertRaisesRegex(ValueError, "exceeds 4096 bytes"):
                server.read_key(path)


if __name__ == "__main__":
    unittest.main()
